/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// KV Cache Quantization/Dequantization CPU implementation
// Supports INT8, FP8_E4M3, FP8_E5M2, and INT4 quantization formats.
// Per-row absmax symmetric quantization.
//

#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <ops/declarable/helpers/kv_window.h>
#include <ops/declarable/helpers/abs_max_fold.h>
#include <helpers/AttentionCacheWindow.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <graph/kernelspec/NativeFloatStorage.h>

#include <system/Environment.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <type_traits>
#include <vector>

#include <execution/KernelStatusRecord.h>

// The quantize/dequantize helpers back kv_cache_quantize/kv_cache_dequantize; the in-place INT8/FP8/INT4
// write and the quantised decode read back dot_product_attention_v2's INT8/FP8/INT4 KV cache path.
#if NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
    NOT_EXCLUDED(OP_dot_product_attention_v2)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
static inline bool kvQuantIsDenseC_(NDArray* arr) {
    if (arr == nullptr) return true;
    const LongType* shapeInfo = arr->shapeInfo();
    if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) {
        return false;
    }
    const int rank = shape::rank(shapeInfo);
    const LongType* shp = shape::shapeOf(shapeInfo);
    const LongType* str = shape::stride(shapeInfo);
    LongType expected = 1;
    for (int d = rank - 1; d >= 0; --d) {
        if (shp[d] > 1 && str[d] != expected) return false;
        expected *= shp[d];
    }
    return true;
}

template <typename Fn>
static void kvQuantRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
    if (totalTasks <= 0) return;
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    if (totalTasks <= 1 || physMax <= 1 || totalWork < 8192) {
        fn(0, totalTasks);
        return;
    }
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType total;
        int workers;
    };
    auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->total / c->workers;
        const LongType rem = c->total % c->workers;
        const LongType s = tid * base + (tid < rem ? tid : rem);
        const LongType e = s + base + (tid < rem ? 1 : 0);
        if (s < e) (*c->fn)(s, e);
    };
    if (totalWork < 262144) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}

// 256-entry L1-resident LUT for FP8 byte -> float decode (0-ULP bit-identical to float8_e4m3 / float8_e5m2).
static const float* fp8DecodeLut_(int fp8Format) {
    static const std::array<float, 256> kE4M3 = []() {
        std::array<float, 256> lut{};
        for (int b = 0; b < 256; ++b) {
            lut[static_cast<size_t>(b)] = static_cast<float>(float8_e4m3(quarter_e4m3{static_cast<unsigned char>(b)}));
        }
        return lut;
    }();
    static const std::array<float, 256> kE5M2 = []() {
        std::array<float, 256> lut{};
        for (int b = 0; b < 256; ++b) {
            lut[static_cast<size_t>(b)] = static_cast<float>(float8_e5m2(quarter_e5m2{static_cast<unsigned char>(b)}));
        }
        return lut;
    }();
    return (fp8Format == FP8_QUANT_FORMAT_E5M2) ? kE5M2.data() : kE4M3.data();
}

template <typename AccT>
static SD_INLINE AccT dequantizeFp8Fast_(int8_t code, AccT scaleAcc, const float* lut) {
    return reproducible::multiply<AccT>(static_cast<AccT>(lut[static_cast<unsigned char>(code)]), scaleAcc);
}
}  // namespace

//////////////////////////////////////////////////////////////////////////////
// Rows run along the last dimension (layout contract in kv_cache_quantize.h). TAD r along that
// dimension is the same logical row in every operand whatever its order or strides, and each
// element is reached through the operand's own last-dimension stride. tadForDimensions treats -1
// as "the whole array", so the last dimension is passed as a non-negative index.
//////////////////////////////////////////////////////////////////////////////
static std::shared_ptr<TadPack> kvRows(NDArray* array) {
    return ConstantTadHelper::getInstance().tadForDimensions(array->shapeInfo(),
                                                             static_cast<LongType>(array->rankOf() - 1));
}

//////////////////////////////////////////////////////////////////////////////
// INT8 quantization: scale = max(abs(row)) / 127.0
//////////////////////////////////////////////////////////////////////////////
// ADR 0107 V2 ROW-INLINE: when `scales` is null the output is a row-inline tensor whose rows are
// rowLen+4 int8 elements — rowLen quantized values followed by that row's float32 scale (inside
// the logical tensor, so staging/copies preserve it). Non-null scales = legacy separate mode.
template <typename T>
static void kvCacheQuantizeInt8Cpu_(NDArray* input, NDArray* quantized, NDArray* scales) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType rowLen = input->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);

    const T* x = input->bufferAsT<T>();
    int8_t* q = reinterpret_cast<int8_t*>(quantized->buffer());
    float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();

    const bool denseC = kvQuantIsDenseC_(input) && kvQuantIsDenseC_(quantized) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (input->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 4, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const T* xRow = x + row * rowLen;
                int8_t* qRow = q + row * qRowWidth;

                AbsMaxFold<AccT> absMax;
                for (LongType i = 0; i < rowLen; ++i) {
                    absMax.offer(static_cast<AccT>(xRow[i]), i);
                }

                float scale = static_cast<float>(absMax.value() / static_cast<AccT>(127));
                if (scale == 0.0f) scale = 1.0f;
                if (inlineScale) {
                    std::memcpy(qRow + rowLen, &scale, sizeof(float));
                } else {
                    s[row] = scale;
                }

                const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(scale);
                for (LongType i = 0; i < rowLen; ++i) {
                    AccT val = static_cast<AccT>(xRow[i]) * invScale;
                    val = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), val));
                    qRow[i] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(val));
                }
            }
        });
        return;
    }

    auto inRows = kvRows(input);
    auto quantRows = kvRows(quantized);
    const LongType* xOffsets = inRows->primaryOffsets();
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType xStride = input->strideAt(-1);
    const LongType qStride = quantized->strideAt(-1);
    const LongType numRows = inRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 4, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const T* xRow = x + xOffsets[row];
            int8_t* qRow = q + qOffsets[row];

            AbsMaxFold<AccT> absMax;
            for (LongType i = 0; i < rowLen; ++i) {
                absMax.offer(static_cast<AccT>(xRow[i * xStride]), i);
            }

            float scale = static_cast<float>(absMax.value() / static_cast<AccT>(127));
            if (scale == 0.0f) scale = 1.0f;
            if (inlineScale) {
                std::memcpy(qRow + rowLen, &scale, sizeof(float));
            } else {
                s[kvRowScaleOffset(sShapeInfo, row)] = scale;
            }

            const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(scale);
            for (LongType i = 0; i < rowLen; ++i) {
                AccT val = static_cast<AccT>(xRow[i * xStride]) * invScale;
                val = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), val));
                qRow[i * qStride] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(val));
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// INT8 dequantization: output = quantized * scale
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheDequantizeInt8Cpu_(NDArray* quantized, NDArray* scales, NDArray* output) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType rowLen = output->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);

    const int8_t* q = reinterpret_cast<const int8_t*>(quantized->buffer());
    const float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    T* z = output->bufferAsT<T>();

    const bool denseC = kvQuantIsDenseC_(quantized) && kvQuantIsDenseC_(output) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (output->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const int8_t* qRow = q + row * qRowWidth;
                T* zRow = z + row * rowLen;
                float storedScale;
                if (inlineScale) {
                    std::memcpy(&storedScale, qRow + rowLen, sizeof(float));
                } else {
                    storedScale = s[row];
                }
                const AccT scale = static_cast<AccT>(storedScale);
                for (LongType i = 0; i < rowLen; ++i) {
                    zRow[i] = static_cast<T>(static_cast<AccT>(qRow[i]) * scale);
                }
            }
        });
        return;
    }

    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType* zOffsets = outRows->primaryOffsets();
    const LongType qStride = quantized->strideAt(-1);
    const LongType zStride = output->strideAt(-1);
    const LongType numRows = outRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const int8_t* qRow = q + qOffsets[row];
            T* zRow = z + zOffsets[row];
            float storedScale;
            if (inlineScale) {
                std::memcpy(&storedScale, qRow + rowLen, sizeof(float));
            } else {
                storedScale = s[kvRowScaleOffset(sShapeInfo, row)];
            }
            const AccT scale = static_cast<AccT>(storedScale);
            for (LongType i = 0; i < rowLen; ++i) {
                zRow[i * zStride] = static_cast<T>(static_cast<AccT>(qRow[i * qStride]) * scale);
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// INT4 quantization: scale = max(abs(row)) / 7.0, pack 2 values per byte
// Element pair (2j, 2j+1) of a row packs into byte j of that same row; the row is exactly
// packedRowLen = ceil(rowLen / 2) bytes wide (the compact layout of kv_cache_quantize.h), every byte of it written.
// ROW-INLINE: when `scales` is null the row is packedRowLen+4 unit-stride bytes whose trailing 4 hold the float32
// scale, right after the packed bytes. The scale, the code of every element and the packing are the shared helpers of
// kv_cache_quantize.h (kvInt4ScaleFromAbsMax, kvQuantizeInt4Value, kvPackInt4), which the CUDA kernels and the
// in-place quantised write use too, so every writer produces the same bytes.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheQuantizeInt4Cpu_(NDArray* input, NDArray* quantized, NDArray* scales) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType rowLen = input->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);
    const LongType packedRowLen = kvRowCodeBytes(KV_RESOLVED_INT4, rowLen);

    const T* x = input->bufferAsT<T>();
    uint8_t* q = reinterpret_cast<uint8_t*>(quantized->buffer());
    float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();

    const bool denseC = kvQuantIsDenseC_(input) && kvQuantIsDenseC_(quantized) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (input->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 4, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const T* xRow = x + row * rowLen;
                uint8_t* qRow = q + row * qRowWidth;

                AbsMaxFold<AccT> absMax;
                for (LongType i = 0; i < rowLen; ++i) {
                    absMax.offer(static_cast<AccT>(xRow[i]), i);
                }

                const float scale = kvInt4ScaleFromAbsMax<AccT>(absMax.value());
                if (inlineScale) {
                    std::memcpy(qRow + packedRowLen, &scale, sizeof(float));
                } else {
                    s[row] = scale;
                }

                const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(scale);
                for (LongType j = 0; j < packedRowLen; ++j) {
                    const LongType i = 2 * j;
                    const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(xRow[i]) * invScale);
                    const int q1 = i + 1 < rowLen
                                       ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(xRow[i + 1]) * invScale)
                                       : 0;
                    qRow[j] = kvPackInt4(q0, q1);
                }
            }
        });
        return;
    }

    auto inRows = kvRows(input);
    auto quantRows = kvRows(quantized);
    const LongType* xOffsets = inRows->primaryOffsets();
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType xStride = input->strideAt(-1);
    const LongType qStride = quantized->strideAt(-1);
    const LongType numRows = inRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 4, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const T* xRow = x + xOffsets[row];
            uint8_t* qRow = q + qOffsets[row];

            AbsMaxFold<AccT> absMax;
            for (LongType i = 0; i < rowLen; ++i) {
                absMax.offer(static_cast<AccT>(xRow[i * xStride]), i);
            }

            const float scale = kvInt4ScaleFromAbsMax<AccT>(absMax.value());
            if (inlineScale) {
                std::memcpy(qRow + packedRowLen, &scale, sizeof(float));
            } else {
                s[kvRowScaleOffset(sShapeInfo, row)] = scale;
            }

            const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(scale);
            for (LongType j = 0; j < packedRowLen; ++j) {
                const LongType i = 2 * j;
                const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(xRow[i * xStride]) * invScale);
                const int q1 = i + 1 < rowLen
                                   ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(xRow[(i + 1) * xStride]) * invScale)
                                   : 0;
                qRow[j * qStride] = kvPackInt4(q0, q1);
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// INT4 dequantization: unpack byte j of each row into elements 2j, 2j+1 and multiply by scale
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheDequantizeInt4Cpu_(NDArray* quantized, NDArray* scales, NDArray* output) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType rowLen = output->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);
    const LongType packedRowLen = kvRowCodeBytes(KV_RESOLVED_INT4, rowLen);

    const uint8_t* q = reinterpret_cast<const uint8_t*>(quantized->buffer());
    const float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    T* z = output->bufferAsT<T>();

    const bool denseC = kvQuantIsDenseC_(quantized) && kvQuantIsDenseC_(output) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (output->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const uint8_t* qRow = q + row * qRowWidth;
                T* zRow = z + row * rowLen;
                float storedScale;
                if (inlineScale) {
                    std::memcpy(&storedScale, qRow + packedRowLen, sizeof(float));
                } else {
                    storedScale = s[row];
                }
                for (LongType j = 0; j < packedRowLen; ++j) {
                    const uint8_t packed = qRow[j];
                    const LongType i = 2 * j;
                    zRow[i] = static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, false), storedScale));
                    if (i + 1 < rowLen) {
                        zRow[i + 1] = static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, true), storedScale));
                    }
                }
            }
        });
        return;
    }

    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType* zOffsets = outRows->primaryOffsets();
    const LongType qStride = quantized->strideAt(-1);
    const LongType zStride = output->strideAt(-1);
    const LongType numRows = outRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const uint8_t* qRow = q + qOffsets[row];
            T* zRow = z + zOffsets[row];
            float storedScale;
            if (inlineScale) {
                std::memcpy(&storedScale, qRow + packedRowLen, sizeof(float));
            } else {
                storedScale = s[kvRowScaleOffset(sShapeInfo, row)];
            }
            for (LongType j = 0; j < packedRowLen; ++j) {
                const uint8_t packed = qRow[j * qStride];
                const LongType i = 2 * j;
                zRow[i * zStride] = static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, false), storedScale));
                if (i + 1 < rowLen) {
                    zRow[(i + 1) * zStride] =
                        static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, true), storedScale));
                }
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// FP8 quantization: scale = max(abs(row)) / FP8_MAX, codes = real FP8 bytes (E4M3 or E5M2)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheQuantizeFp8Cpu_(NDArray* input, NDArray* quantized, NDArray* scales, int fp8Format) {
    const LongType rowLen = input->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);

    const T* x = input->bufferAsT<T>();
    int8_t* q = reinterpret_cast<int8_t*>(quantized->buffer());
    float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();

    const bool denseC = kvQuantIsDenseC_(input) && kvQuantIsDenseC_(quantized) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (input->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 6, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const T* xRow = x + row * rowLen;
                int8_t* qRow = q + row * qRowWidth;

                AbsMaxFold<float> absMax;
                for (LongType i = 0; i < rowLen; ++i) {
                    absMax.offer(static_cast<float>(xRow[i]), i);
                }

                const float scale = fp8ScaleFromAbsMax(absMax.value(), fp8Format);
                if (inlineScale) {
                    std::memcpy(qRow + rowLen, &scale, sizeof(float));
                } else {
                    s[row] = scale;
                }

                for (LongType i = 0; i < rowLen; ++i) {
                    qRow[i] = quantizeFp8(static_cast<float>(xRow[i]), scale, fp8Format);
                }
            }
        });
        return;
    }

    auto inRows = kvRows(input);
    auto quantRows = kvRows(quantized);
    const LongType* xOffsets = inRows->primaryOffsets();
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType xStride = input->strideAt(-1);
    const LongType qStride = quantized->strideAt(-1);
    const LongType numRows = inRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 6, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const T* xRow = x + xOffsets[row];
            int8_t* qRow = q + qOffsets[row];

            AbsMaxFold<float> absMax;
            for (LongType i = 0; i < rowLen; ++i) {
                absMax.offer(static_cast<float>(xRow[i * xStride]), i);
            }

            const float scale = fp8ScaleFromAbsMax(absMax.value(), fp8Format);
            if (inlineScale) {
                std::memcpy(qRow + rowLen, &scale, sizeof(float));
            } else {
                s[kvRowScaleOffset(sShapeInfo, row)] = scale;
            }

            for (LongType i = 0; i < rowLen; ++i) {
                qRow[i * qStride] = quantizeFp8(static_cast<float>(xRow[i * xStride]), scale, fp8Format);
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// FP8 dequantization: output = decode(code) * scale, the layout of kvCacheDequantizeInt8Cpu_
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheDequantizeFp8Cpu_(NDArray* quantized, NDArray* scales, NDArray* output, int fp8Format) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType rowLen = output->sizeAt(-1);
    const bool inlineScale = (scales == nullptr);
    const float* lut = fp8DecodeLut_(fp8Format);

    const int8_t* q = reinterpret_cast<const int8_t*>(quantized->buffer());
    const float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    T* z = output->bufferAsT<T>();

    const bool denseC = kvQuantIsDenseC_(quantized) && kvQuantIsDenseC_(output) && (inlineScale || kvQuantIsDenseC_(scales));
    if (denseC) {
        const LongType numRows = rowLen > 0 ? (output->lengthOf() / rowLen) : 0;
        const LongType qRowWidth = quantized->sizeAt(-1);
        kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
            for (LongType row = start; row < stop; ++row) {
                const int8_t* qRow = q + row * qRowWidth;
                T* zRow = z + row * rowLen;
                float storedScale;
                if (inlineScale) {
                    std::memcpy(&storedScale, qRow + rowLen, sizeof(float));
                } else {
                    storedScale = s[row];
                }
                const AccT scaleAcc = static_cast<AccT>(storedScale);
                for (LongType i = 0; i < rowLen; ++i) {
                    zRow[i] = static_cast<T>(dequantizeFp8Fast_<AccT>(qRow[i], scaleAcc, lut));
                }
            }
        });
        return;
    }

    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType* qOffsets = quantRows->primaryOffsets();
    const LongType* zOffsets = outRows->primaryOffsets();
    const LongType qStride = quantized->strideAt(-1);
    const LongType zStride = output->strideAt(-1);
    const LongType numRows = outRows->numberOfTads();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const int8_t* qRow = q + qOffsets[row];
            T* zRow = z + zOffsets[row];
            float storedScale;
            if (inlineScale) {
                std::memcpy(&storedScale, qRow + rowLen, sizeof(float));
            } else {
                storedScale = s[kvRowScaleOffset(sShapeInfo, row)];
            }
            const AccT scaleAcc = static_cast<AccT>(storedScale);
            for (LongType i = 0; i < rowLen; ++i) {
                zRow[i * zStride] = static_cast<T>(dequantizeFp8Fast_<AccT>(qRow[i * qStride], scaleAcc, lut));
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// NVFP4 (block-16 E2M1 + UE4M3 block scale) quantization and dequantization
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheQuantizeNvfp4Cpu_(NDArray* input, NDArray* quantized, NDArray* scales) {
    const bool inlineScale = (scales == nullptr);
    const LongType rowLen = input->sizeAt(-1);
    const LongType packedBytes = kvNvfp4PackedBytes(rowLen);
    const LongType numBlocks = kvNvfp4NumBlocks(rowLen);
    const LongType codeBytes = packedBytes + numBlocks;
    const LongType numRows = input->lengthOf() / rowLen;

    auto inRows = kvRows(input);
    auto quantRows = kvRows(quantized);
    const LongType inStride = input->strideAt(-1);
    const LongType qStride = quantized->strideAt(-1);
    const T* x = input->bufferAsT<T>();
    uint8_t* q = reinterpret_cast<uint8_t*>(quantized->buffer());
    float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    const LongType* inOffsets = inRows->platformOffsets();
    const LongType* qOffsets = quantRows->platformOffsets();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 4, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
            const T* xRow = x + inOffsets[r];
            uint8_t* qRow = q + qOffsets[r];
            AbsMaxFold<float> rowAbsMax;
            for (LongType i = 0; i < rowLen; ++i) {
                rowAbsMax.offer(static_cast<float>(xRow[i * inStride]), i);
            }
            const float rowScale = kvNvfp4RowScaleFromAbsMax(rowAbsMax.value());
            if (inlineScale) {
                std::memcpy(qRow + codeBytes, &rowScale, sizeof(float));
            } else {
                s[kvRowScaleOffset(sShapeInfo, r)] = rowScale;
            }
            for (LongType blk = 0; blk < numBlocks; ++blk) {
                const LongType bStart = blk * KV_NVFP4_BLOCK_SIZE;
                const LongType bEnd = sd::math::sd_min<LongType>(bStart + KV_NVFP4_BLOCK_SIZE, rowLen);
                AbsMaxFold<float> blkAbsMax;
                for (LongType i = bStart; i < bEnd; ++i) {
                    const float v = rowScale == 1.0f
                                        ? static_cast<float>(xRow[i * inStride])
                                        : reproducible::divide<float>(static_cast<float>(xRow[i * inStride]), rowScale);
                    blkAbsMax.offer(v, i - bStart);
                }
                const uint8_t scaleByte = kvNvfp4EncodeBlockScale(blkAbsMax.value());
                qRow[(packedBytes + blk) * qStride] = scaleByte;
                const float blkScale = kvNvfp4DecodeBlockScale(scaleByte);
                const float totalScale = rowScale == 1.0f
                                             ? (blkScale == 0.0f ? 1.0f : blkScale)
                                             : reproducible::multiply<float>(rowScale, blkScale == 0.0f ? 1.0f : blkScale);
                for (LongType i = bStart; i < bEnd; i += 2) {
                    const float v0 = reproducible::divide<float>(static_cast<float>(xRow[i * inStride]), totalScale);
                    const uint8_t n0 = kvQuantizeE2m1Nibble(v0);
                    const uint8_t n1 = (i + 1 < bEnd)
                                           ? kvQuantizeE2m1Nibble(reproducible::divide<float>(
                                                 static_cast<float>(xRow[(i + 1) * inStride]), totalScale))
                                           : 0u;
                    qRow[(i >> 1) * qStride] = kvPackNvfp4(n0, n1);
                }
            }
        }
    });
}

template <typename T>
static void kvCacheDequantizeNvfp4Cpu_(NDArray* quantized, NDArray* scales, NDArray* output) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const bool inlineScale = (scales == nullptr);
    const LongType rowLen = output->sizeAt(-1);
    const LongType packedBytes = kvNvfp4PackedBytes(rowLen);
    const LongType codeBytes = kvRowCodeBytes(KV_RESOLVED_NVFP4, rowLen);
    const LongType numRows = output->lengthOf() / rowLen;

    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType qStride = quantized->strideAt(-1);
    const LongType zStride = output->strideAt(-1);
    const uint8_t* q = reinterpret_cast<const uint8_t*>(quantized->buffer());
    const float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    T* z = output->bufferAsT<T>();
    const LongType* qOffsets = quantRows->platformOffsets();
    const LongType* zOffsets = outRows->platformOffsets();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
            const uint8_t* qRow = q + qOffsets[r];
            T* zRow = z + zOffsets[r];
            float rowScale;
            if (inlineScale) {
                std::memcpy(&rowScale, qRow + codeBytes, sizeof(float));
            } else {
                rowScale = s[kvRowScaleOffset(sShapeInfo, r)];
            }
            for (LongType j = 0; j < packedBytes; ++j) {
                const LongType i = 2 * j;
                const uint8_t packed = qRow[j * qStride];
                const uint8_t scaleByte = qRow[(packedBytes + (i >> 4)) * qStride];
                float evenVal = 0.0f;
                float oddVal = 0.0f;
                kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
                zRow[i * zStride] = static_cast<T>(
                    rowScale == 1.0f ? static_cast<AccT>(evenVal)
                                     : reproducible::multiply<AccT>(static_cast<AccT>(evenVal), static_cast<AccT>(rowScale)));
                if (i + 1 < rowLen) {
                    zRow[(i + 1) * zStride] = static_cast<T>(
                        rowScale == 1.0f ? static_cast<AccT>(oddVal)
                                         : reproducible::multiply<AccT>(static_cast<AccT>(oddVal), static_cast<AccT>(rowScale)));
                }
            }
        }
    });
}

template <typename T>
static void kvCacheDequantizeMxfp8Cpu_(NDArray* quantized, NDArray* scales, NDArray* output) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const bool inlineScale = (scales == nullptr);
    const LongType rowLen = output->sizeAt(-1);
    const LongType blocksPerRow = kvMxfp8NumBlocks(rowLen);
    const LongType codeBytes = blocksPerRow * KV_MXFP8_BLOCK_BYTES;
    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType numRows = outRows->numberOfTads();
    const LongType qStride = quantized->strideAt(-1);
    const LongType zStride = output->strideAt(-1);
    const uint8_t* q = reinterpret_cast<const uint8_t*>(quantized->buffer());
    const float* s = inlineScale ? nullptr : scales->bufferAsT<float>();
    const LongType* sShapeInfo = inlineScale ? nullptr : scales->shapeInfo();
    T* z = output->bufferAsT<T>();
    const LongType* qOffsets = quantRows->platformOffsets();
    const LongType* zOffsets = outRows->platformOffsets();

    kvQuantRunSpinOrParallel_(numRows, numRows * rowLen * 2, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
            const uint8_t* qRow = q + qOffsets[r];
            T* zRow = z + zOffsets[r];
            float rowScale;
            if (inlineScale) {
                std::memcpy(&rowScale, qRow + codeBytes, sizeof(float));
            } else {
                rowScale = s[kvRowScaleOffset(sShapeInfo, r)];
            }
            for (LongType blk = 0; blk < blocksPerRow; ++blk) {
                const LongType blkBase = blk * KV_MXFP8_BLOCK_BYTES;
                const float blockScale = kvDecodeUe8m0Scale(qRow[blkBase * qStride]);
                const LongType elemBase = blk * KV_MXFP8_BLOCK_SIZE;
                const LongType elemEnd = (elemBase + KV_MXFP8_BLOCK_SIZE < rowLen) ? (elemBase + KV_MXFP8_BLOCK_SIZE) : rowLen;
                for (LongType i = elemBase; i < elemEnd; ++i) {
                    const uint8_t e4m3Byte = qRow[(blkBase + 1 + (i - elemBase)) * qStride];
                    const float decoded = kvDecodeSignedE4m3fn(e4m3Byte) * blockScale;
                    zRow[i * zStride] = static_cast<T>(
                        rowScale == 1.0f ? static_cast<AccT>(decoded)
                                         : reproducible::multiply<AccT>(static_cast<AccT>(decoded), static_cast<AccT>(rowScale)));
                }
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
void kvCacheQuantize(NDArray* input, NDArray* quantized, NDArray* scales, int quantFormat,
                     LaunchContext* /*context*/) {
    auto format = static_cast<KVQuantFormat>(quantFormat);

    // ADR 0107 V2 ROW-INLINE: null scales = row-inline mode — the per-row float32 scale is written
    // inside each output row, right after its code bytes (kvQuantizedRowWidth).

    // No rows (or only empty rows) to quantize.
    if (input->lengthOf() == 0) return;

    switch (format) {
        case KVQuantFormat::INT8:
            BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeInt8Cpu_, (input, quantized, scales), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::FP8_E4M3:
            BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeFp8Cpu_,
                                  (input, quantized, scales, FP8_QUANT_FORMAT_E4M3), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::FP8_E5M2:
            BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeFp8Cpu_,
                                  (input, quantized, scales, FP8_QUANT_FORMAT_E5M2), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::INT4:
            BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeInt4Cpu_, (input, quantized, scales), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::NVFP4:
            BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeNvfp4Cpu_, (input, quantized, scales), SD_FLOAT_TYPES);
            break;
        default:
            THROW_EXCEPTION("kvCacheQuantize: unsupported quantization format");
    }

    quantized->tickWriteHost();
    quantized->syncToDevice();
    if (scales != nullptr) {
        scales->tickWriteHost();
        scales->syncToDevice();
    }
}

void kvCacheDequantize(NDArray* quantized, NDArray* scales, NDArray* output, int quantFormat,
                       LaunchContext* /*context*/) {
    auto format = static_cast<KVQuantFormat>(quantFormat);

    // The quantized operand is kvQuantizedRowWidth(format, output rowLen, row-inline) wide. An unknown format throws.
    kvValidateDequantizeShapes(quantized, scales, output, kvResolveDequantFormat(quantFormat, "kvCacheDequantize"));

    if (output->lengthOf() == 0) return;

    switch (format) {
        case KVQuantFormat::INT8:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeInt8Cpu_, (quantized, scales, output), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::FP8_E4M3:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeFp8Cpu_,
                                  (quantized, scales, output, FP8_QUANT_FORMAT_E4M3), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::FP8_E5M2:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeFp8Cpu_,
                                  (quantized, scales, output, FP8_QUANT_FORMAT_E5M2), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::INT4:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeInt4Cpu_, (quantized, scales, output), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::NVFP4:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeNvfp4Cpu_, (quantized, scales, output), SD_FLOAT_TYPES);
            break;
        case KVQuantFormat::MXFP8:
            BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeMxfp8Cpu_, (quantized, scales, output), SD_FLOAT_TYPES);
            break;
        default:
            THROW_EXCEPTION("kvCacheDequantize: unsupported quantization format");
    }

    output->tickWriteHost();
    output->syncToDevice();
}

//////////////////////////////////////////////////////////////////////////////
// V2: kvInPlaceWriteQuantisedBSHD (CPU)
// Quantize the W >= 1 rows of a decode window (one K or V row per (batch, window row, kvHead)) into a pre-allocated
// INT8 cache at cachePos + w and store each row's FLOAT32 scale. A window row outside [0, maxKvLen) writes nothing,
// like kvInPlaceWriteBSHD_. Every row is quantized on its own (its own absmax and scale), so row cachePos + w is
// byte-identical to the same row of kv_cache_quantize whatever W is, and W = 1 is the single-row write. newKv keeps
// the model dtype T; the absmax and the quantization run in AccT. All operands are addressed through their own strides.
// fp8Format >= 0 (a per_token_quant.h FP8_QUANT_FORMAT_*) writes the FP8 codes of kv_cache_quantize instead of
// INT8's: scale = absmax / FP8_MAX, the round-to-nearest-even saturating FP8 byte of x / scale, in FLOAT32
// whatever T is (the scale is stored FLOAT32) through the same per_token_quant.h functions as
// kvCacheQuantizeFp8Cpu_, so the row's bytes and scale equal that helper's. fp8Format == KV_RESOLVED_INT4 writes
// the INT4 codes of kv_cache_quantize instead: scale = absmax / 7 (kvInt4ScaleFromAbsMax), the codes of
// kvQuantizeInt4Value in AccT, element pair (2j, 2j+1) packed into byte j by kvPackInt4 into the compact
// ceil(headDim/2)-byte row, through the same helpers as kvCacheQuantizeInt4Cpu_, so the row's bytes and scale
// equal that helper's. Any other fp8Format < 0 is INT8, unchanged.
//
// Layout (INT8_KV / FP8_KV / INT4_KV), codeBytes = headDim (INT8/FP8) or ceil(headDim/2) (INT4):
//   newKv      : T      [batch, W,        kvHeads, headDim]
//   quantCache : INT8   [batch, maxKvLen, kvHeads, codeBytes+4] row-inline (scale at row+codeBytes)
//              | INT8   [batch, maxKvLen, kvHeads, codeBytes]   with a separate scaleCache
//   scaleCache : FLOAT32 [batch, maxKvLen, kvHeads] or nullptr for row-inline
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvInPlaceWriteQuantisedBSHD_(NDArray* quantCache, NDArray* scaleCache, NDArray* newKv,
                                         const LongType* cachePosArr, const LongType cachePosBatchStride,
                                         const int fp8Format) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType batch    = newKv->sizeAt(0);
    const LongType window   = newKv->sizeAt(1);
    const LongType kvHeads  = newKv->sizeAt(2);
    const LongType headDim  = newKv->sizeAt(3);
    // The code bytes of one cache row; a row-inline scale follows them.
    const LongType codeBytes = kvRowCodeBytes(fp8Format, headDim);

    const T* src = newKv->bufferAsT<T>();
    const LongType nkS0 = newKv->strideAt(0), nkS1 = newKv->strideAt(1);
    const LongType nkS2 = newKv->strideAt(2), nkS3 = newKv->strideAt(3);

    int8_t* qBuf = reinterpret_cast<int8_t*>(quantCache->buffer());
    const LongType qcS0 = quantCache->strideAt(0), qcS1 = quantCache->strideAt(1);
    const LongType qcS2 = quantCache->strideAt(2), qcS3 = quantCache->strideAt(3);

    // Row-inline: the float32 scale occupies bytes [codeBytes, codeBytes+4) of the unit-stride row.
    const bool inlineScale = (scaleCache == nullptr);
    float* scaleBuf = inlineScale ? nullptr : scaleCache->bufferAsT<float>();
    const LongType scS0 = inlineScale ? 0 : scaleCache->strideAt(0);
    const LongType scS1 = inlineScale ? 0 : scaleCache->strideAt(1);
    const LongType scS2 = inlineScale ? 0 : scaleCache->strideAt(2);

    const LongType totalUnits = batch * window * kvHeads;
    const bool unitStrides = (nkS3 == 1 && qcS3 == 1);
    kvQuantRunSpinOrParallel_(totalUnits, totalUnits * headDim * 4, [=](LongType start, LongType stop) {
        for (LongType unit = start; unit < stop; ++unit) {
            const LongType h = unit % kvHeads;
            const LongType w = (unit / kvHeads) % window;
            const LongType b = unit / (kvHeads * window);
            const LongType pos = cachePosArr[b * cachePosBatchStride] + w;

            const T* srcRow = src + b * nkS0 + w * nkS1 + h * nkS2;
            int8_t* qRow = qBuf + b * qcS0 + pos * qcS1 + h * qcS2;

            if (fp8Format == KV_RESOLVED_NVFP4) {
                uint8_t* qRowU = reinterpret_cast<uint8_t*>(qRow);
                const LongType packedBytes = kvNvfp4PackedBytes(headDim);
                const LongType numBlocks = kvNvfp4NumBlocks(headDim);
                AbsMaxFold<float> rowAbsMax;
                for (LongType d = 0; d < headDim; ++d) {
                    rowAbsMax.offer(static_cast<float>(srcRow[d * nkS3]), d);
                }
                const float nvRowScale = kvNvfp4RowScaleFromAbsMax(rowAbsMax.value());
                if (inlineScale) {
                    std::memcpy(qRow + codeBytes, &nvRowScale, sizeof(float));
                } else {
                    scaleBuf[b * scS0 + pos * scS1 + h * scS2] = nvRowScale;
                }
                for (LongType blk = 0; blk < numBlocks; ++blk) {
                    const LongType bStart = blk * KV_NVFP4_BLOCK_SIZE;
                    const LongType bEnd = sd::math::sd_min<LongType>(bStart + KV_NVFP4_BLOCK_SIZE, headDim);
                    AbsMaxFold<float> blkAbsMax;
                    for (LongType d = bStart; d < bEnd; ++d) {
                        const float v = nvRowScale == 1.0f
                                            ? static_cast<float>(srcRow[d * nkS3])
                                            : reproducible::divide<float>(static_cast<float>(srcRow[d * nkS3]), nvRowScale);
                        blkAbsMax.offer(v, d - bStart);
                    }
                    const uint8_t scaleByte = kvNvfp4EncodeBlockScale(blkAbsMax.value());
                    qRowU[(packedBytes + blk) * qcS3] = scaleByte;
                    const float blkScale = kvNvfp4DecodeBlockScale(scaleByte);
                    const float totalScale = nvRowScale == 1.0f
                                                 ? (blkScale == 0.0f ? 1.0f : blkScale)
                                                 : reproducible::multiply<float>(nvRowScale, blkScale == 0.0f ? 1.0f : blkScale);
                    for (LongType d = bStart; d < bEnd; d += 2) {
                        const uint8_t n0 = kvQuantizeE2m1Nibble(
                            reproducible::divide<float>(static_cast<float>(srcRow[d * nkS3]), totalScale));
                        const uint8_t n1 = (d + 1 < bEnd)
                                               ? kvQuantizeE2m1Nibble(reproducible::divide<float>(
                                                     static_cast<float>(srcRow[(d + 1) * nkS3]), totalScale))
                                               : 0u;
                        qRowU[(d >> 1) * qcS3] = kvPackNvfp4(n0, n1);
                    }
                }
                continue;
            }

            if (fp8Format == KV_RESOLVED_INT4) {
                uint8_t* qRowU = reinterpret_cast<uint8_t*>(qRow);
                AbsMaxFold<AccT> int4AbsMax;
                if (unitStrides) {
                    for (LongType d = 0; d < headDim; ++d) int4AbsMax.offer(static_cast<AccT>(srcRow[d]), d);
                } else {
                    for (LongType d = 0; d < headDim; ++d) int4AbsMax.offer(static_cast<AccT>(srcRow[d * nkS3]), d);
                }
                const float int4RowScale = kvInt4ScaleFromAbsMax<AccT>(int4AbsMax.value());
                if (inlineScale) {
                    std::memcpy(qRow + codeBytes, &int4RowScale, sizeof(float));
                } else {
                    scaleBuf[b * scS0 + pos * scS1 + h * scS2] = int4RowScale;
                }
                const AccT int4InvScale = static_cast<AccT>(1) / static_cast<AccT>(int4RowScale);
                if (unitStrides) {
                    for (LongType j = 0; j < codeBytes; ++j) {
                        const LongType d = 2 * j;
                        const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[d]) * int4InvScale);
                        const int q1 = d + 1 < headDim
                                           ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[d + 1]) * int4InvScale)
                                           : 0;
                        qRowU[j] = kvPackInt4(q0, q1);
                    }
                } else {
                    for (LongType j = 0; j < codeBytes; ++j) {
                        const LongType d = 2 * j;
                        const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[d * nkS3]) * int4InvScale);
                        const int q1 = d + 1 < headDim
                                           ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[(d + 1) * nkS3]) * int4InvScale)
                                           : 0;
                        qRowU[j * qcS3] = kvPackInt4(q0, q1);
                    }
                }
                continue;
            }

            if (fp8Format >= 0) {
                AbsMaxFold<float> fp8AbsMax;
                if (unitStrides) {
                    for (LongType d = 0; d < headDim; ++d) fp8AbsMax.offer(static_cast<float>(srcRow[d]), d);
                } else {
                    for (LongType d = 0; d < headDim; ++d) fp8AbsMax.offer(static_cast<float>(srcRow[d * nkS3]), d);
                }
                const float fp8RowScale = fp8ScaleFromAbsMax(fp8AbsMax.value(), fp8Format);
                if (inlineScale) {
                    std::memcpy(qRow + codeBytes, &fp8RowScale, sizeof(float));
                } else {
                    scaleBuf[b * scS0 + pos * scS1 + h * scS2] = fp8RowScale;
                }
                if (unitStrides) {
                    for (LongType d = 0; d < headDim; ++d) {
                        qRow[d] = quantizeFp8(static_cast<float>(srcRow[d]), fp8RowScale, fp8Format);
                    }
                } else {
                    for (LongType d = 0; d < headDim; ++d) {
                        qRow[d * qcS3] = quantizeFp8(static_cast<float>(srcRow[d * nkS3]), fp8RowScale, fp8Format);
                    }
                }
                continue;
            }

            AbsMaxFold<AccT> absMax;
            if (unitStrides) {
                for (LongType d = 0; d < headDim; ++d) absMax.offer(static_cast<AccT>(srcRow[d]), d);
            } else {
                for (LongType d = 0; d < headDim; ++d) absMax.offer(static_cast<AccT>(srcRow[d * nkS3]), d);
            }

            float rowScale = static_cast<float>(absMax.value() / static_cast<AccT>(127));
            if (rowScale == 0.0f) rowScale = 1.0f;
            if (inlineScale) {
                std::memcpy(qRow + codeBytes, &rowScale, sizeof(float));
            } else {
                scaleBuf[b * scS0 + pos * scS1 + h * scS2] = rowScale;
            }
            const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(rowScale);

            if (unitStrides) {
                for (LongType d = 0; d < headDim; ++d) {
                    AccT v = static_cast<AccT>(srcRow[d]) * invScale;
                    v = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), v));
                    qRow[d] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(v));
                }
            } else {
                for (LongType d = 0; d < headDim; ++d) {
                    AccT v = static_cast<AccT>(srcRow[d * nkS3]) * invScale;
                    v = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), v));
                    qRow[d * qcS3] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(v));
                }
            }
        }
    });
}

void kvInPlaceWriteQuantisedBSHD(
    NDArray* quantCache,
    NDArray* scaleCache,
    NDArray* newKv,
    const void* cachePosPtr,
    LaunchContext* /*context*/,
    int quantFormat,
    LongType cachePosBatchStride) {

    if (quantCache->dataType() != DataType::INT8) {
        THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: quantCache must be INT8");
    }
    // KV_RESOLVED_INT8, KV_RESOLVED_INT4 or the FP8 format whose bytes the cache holds; an unknown format throws
    // rather than being written as INT8.
    const int fp8Format = kvResolveFp8Format(quantFormat, "kvInPlaceWriteQuantisedBSHD");
    if (scaleCache != nullptr && scaleCache->dataType() != DataType::FLOAT32) {
        THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: scaleCache must be FLOAT32");
    }
    if (newKv->rankOf() != 4 || quantCache->rankOf() != 4) {
        THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: expected newKv [batch, W, kvHeads, headDim] and a rank-4 cache");
    }

    const LongType batch    = newKv->sizeAt(0);
    const LongType window   = newKv->sizeAt(1);
    const LongType kvHeads  = newKv->sizeAt(2);
    const LongType headDim  = newKv->sizeAt(3);
    const LongType maxKvLen = quantCache->sizeAt(1);
    if (quantCache->sizeAt(0) != batch || quantCache->sizeAt(2) != kvHeads) {
        THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: cache batch/kvHeads must match newKv");
    }

    // ADR 0107 V2 ROW-INLINE: null scaleCache → each row's float32 scale follows its code bytes (qRow+codeBytes,
    // inside the logical tensor), so the cache last dim is codeBytes+4. Non-null = legacy separate, last dim
    // codeBytes. codeBytes is headDim for INT8/FP8 and the compact ceil(headDim/2) for INT4.
    const bool inlineScale = (scaleCache == nullptr);
    const LongType rowPitch = quantCache->sizeAt(3);
    const LongType expectedPitch = kvQuantizedRowWidth(fp8Format, headDim, inlineScale);
    if (inlineScale && (rowPitch != expectedPitch || quantCache->strideAt(3) != 1)) {
        THROW_EXCEPTION_FORMATTED("kvInPlaceWriteQuantisedBSHD: row-inline cache must be [batch, maxKvLen, kvHeads, %lld] "
                                  "(code bytes + 4) with a unit last-dimension stride, got last dim %lld",
                                  static_cast<long long>(expectedPitch), static_cast<long long>(rowPitch));
    }
    if (!inlineScale) {
        if (rowPitch != expectedPitch) {
            THROW_EXCEPTION_FORMATTED(
                "kvInPlaceWriteQuantisedBSHD: separate-scale cache last dim must equal the code bytes %lld, got %lld",
                static_cast<long long>(expectedPitch), static_cast<long long>(rowPitch));
        }
        if (scaleCache->rankOf() != 3 || scaleCache->sizeAt(0) != batch || scaleCache->sizeAt(1) != maxKvLen ||
            scaleCache->sizeAt(2) != kvHeads) {
            THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: scaleCache must be [batch, maxKvLen, kvHeads]");
        }
    }

    if (cachePosPtr == nullptr) {
        THROW_EXCEPTION("kvInPlaceWriteQuantisedBSHD: cache position pointer is null");
    }

    const LongType* cachePosArr = reinterpret_cast<const LongType*>(cachePosPtr);
    const KvWindow kvWindow = describeKvWindow(KvWindowLayout::QUANTISED, quantCache, window, fp8Format);
    const LongType checkCount = cachePosBatchStride != 0 ? batch : 1;
    for (LongType b = 0; b < checkCount; ++b) {
        const LongType cp = cachePosArr[b * cachePosBatchStride];
        if (!kvWindow.admits(cp)) throwKernelStatus(kvWindow.refusal(cp));
    }
    if (batch == 0 || window == 0 || kvHeads == 0 || headDim == 0) return;

    BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteQuantisedBSHD_,
                          (quantCache, scaleCache, newKv, cachePosArr, cachePosBatchStride, fp8Format), SD_FLOAT_TYPES);

    quantCache->tickWriteHost();
    if (scaleCache != nullptr) scaleCache->tickWriteHost();
}

//////////////////////////////////////////////////////////////////////////////
// V2: fusedGQADecodeQuantisedCpu — CPU GQA decode (seqQ >= 1) over INT8 / FP8 / INT4 K/V.
// Same contract as the CUDA fusedGQADecodeQuantisedKernel: query, the current window, the bias
// and the output are the model dtype T; each cache row is dequantized with its FLOAT32 scale
// folded into the dot product (K) or the softmax weight (V); scores, softmax and the V sum run in
// AccT. The optional score and logit outputs receive the softmax weights and pre-softmax scores of that same
// computation.
// One work item is one (batch, query row, query head). Query row qi sits at cache row currentStart + qi with a
// current window (right-aligned to the end of the cache without one), attends the written prefix
// [0, min(currentStart + currentSeq, seqKV)) (capped at its own position + 1 when isCausal, so a verify window never
// sees its later rows) and reads its OWN window row currentStart + qi from the float window; every other row it
// attends - the history and the other window rows alike - comes from the quantised cache. That is exactly what the
// single-token decode at position currentStart + qi reads (the history it quantised on its earlier steps, its own
// K/V in float), so window row qi computes what W chained single-token decodes compute, and W = 1 is that decode.
// fp8Format >= 0 (a per_token_quant.h FP8_QUANT_FORMAT_*) means the cache bytes are FP8 codes: every
// element is decode(code) * rowScale (dequantizeFp8, the one FLOAT32 product of per_token_quant.h, as on CUDA)
// and the dot / weighted sum run on those values, in the same order as the float rows. fp8Format ==
// KV_RESOLVED_INT4 means the cache rows are the compact packed nibbles (element 2j in the low and 2j + 1 in the high
// nibble of byte j, kvInt4Code; ceil(headDim / 2) bytes per row, the row-inline scale right after them): every element
// is the code * rowScale (kvDequantizeInt4, the one product kvCacheDequantize forms), consumed like the FP8 values.
// Any other fp8Format < 0 is the INT8 arithmetic above, unchanged.
//////////////////////////////////////////////////////////////////////////////
// The row-inline scale of a cache row follows its codeBytes (headDim, or ceil(headDim / 2) for INT4).
static inline float quantisedRowScale(const int8_t* row, LongType codeBytes, const float* separateScale) {
    if (separateScale != nullptr) return *separateScale;
    float s;
    std::memcpy(&s, row + codeBytes, sizeof(float));
    return s;
}

// B: the bias's own native float storage dtype, converted straight to AccT (the CUDA kernel's rule).
template <typename T, typename B>
static void fusedGQADecodeQuantisedCpu_(NDArray* query, NDArray* quantKeyCache, NDArray* keyScaleCache,
                                        NDArray* quantValCache, NDArray* valScaleCache, NDArray* output,
                                        const double scale, NDArray* attentionBias,
                                        NDArray* currentKeyWindow, NDArray* currentValueWindow,
                                        const void* currentKvPosition, NDArray* attentionScores,
                                        NDArray* attentionLogits, const int fp8Format, const bool isCausal,
                                        const int windowSize,
                                        NDArray* sparseBlockIndices, const int sparseBlockSize,
                                        const LongType currentKvPositionBatchStride) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType batch          = query->sizeAt(0);
    const LongType seqQ           = query->sizeAt(1);
    const LongType numQHeads      = query->sizeAt(2);
    const LongType headDim        = query->sizeAt(3);
    const LongType seqKV          = quantKeyCache->sizeAt(1);
    const LongType numKvHeads     = quantKeyCache->sizeAt(2);
    const LongType headsPerKvHead = numQHeads / numKvHeads;
    // The code bytes of one cache row (headDim, or ceil(headDim / 2) for INT4); a row-inline scale follows them.
    const LongType codeBytes      = kvRowCodeBytes(fp8Format, headDim);

    const T* qBuf = query->bufferAsT<T>();
    const LongType qS0 = query->strideAt(0), qS1 = query->strideAt(1);
    const LongType qS2 = query->strideAt(2), qS3 = query->strideAt(3);
    T* oBuf = output->bufferAsT<T>();
    const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1);
    const LongType oS2 = output->strideAt(2), oS3 = output->strideAt(3);

    // Optional [batch, qHeads, seqQ, seqKV] outputs.
    T* scoresBuf = attentionScores != nullptr ? attentionScores->bufferAsT<T>() : nullptr;
    T* logitsBuf = attentionLogits != nullptr ? attentionLogits->bufferAsT<T>() : nullptr;
    const LongType sS0 = scoresBuf != nullptr ? attentionScores->strideAt(0) : 0;
    const LongType sS1 = scoresBuf != nullptr ? attentionScores->strideAt(1) : 0;
    const LongType sS2 = scoresBuf != nullptr ? attentionScores->strideAt(2) : 0;
    const LongType sS3 = scoresBuf != nullptr ? attentionScores->strideAt(3) : 0;
    const LongType lS0 = logitsBuf != nullptr ? attentionLogits->strideAt(0) : 0;
    const LongType lS1 = logitsBuf != nullptr ? attentionLogits->strideAt(1) : 0;
    const LongType lS2 = logitsBuf != nullptr ? attentionLogits->strideAt(2) : 0;
    const LongType lS3 = logitsBuf != nullptr ? attentionLogits->strideAt(3) : 0;

    const int8_t* kBuf = reinterpret_cast<const int8_t*>(quantKeyCache->buffer());
    const int8_t* vBuf = reinterpret_cast<const int8_t*>(quantValCache->buffer());
    const LongType kS0 = quantKeyCache->strideAt(0), kS1 = quantKeyCache->strideAt(1);
    const LongType kS2 = quantKeyCache->strideAt(2), kS3 = quantKeyCache->strideAt(3);
    const LongType vS0 = quantValCache->strideAt(0), vS1 = quantValCache->strideAt(1);
    const LongType vS2 = quantValCache->strideAt(2), vS3 = quantValCache->strideAt(3);

    // ADR 0107 V2 ROW-INLINE: null scale caches → each cache row carries its float32 scale at
    // row+codeBytes (inside the logical tensor). Non-null = legacy separate [batch, seqKV, kvHeads].
    const bool inlineScales = (keyScaleCache == nullptr);
    const float* ksBuf = inlineScales ? nullptr : keyScaleCache->bufferAsT<float>();
    const float* vsBuf = inlineScales ? nullptr : valScaleCache->bufferAsT<float>();
    const LongType ksS0 = inlineScales ? 0 : keyScaleCache->strideAt(0);
    const LongType ksS1 = inlineScales ? 0 : keyScaleCache->strideAt(1);
    const LongType ksS2 = inlineScales ? 0 : keyScaleCache->strideAt(2);
    const LongType vsS0 = inlineScales ? 0 : valScaleCache->strideAt(0);
    const LongType vsS1 = inlineScales ? 0 : valScaleCache->strideAt(1);
    const LongType vsS2 = inlineScales ? 0 : valScaleCache->strideAt(2);

    // Additive bias, broadcast through zero strides on size-1 dims, in logical [batch, head, query, key] order as
    // cpuDecode4D_ reads it: rank 4 is [batch, heads, query, key], rank 3 [batch, query, key], rank 2 [query, key],
    // rank 1 [key]. A query axis of seqQ rows is indexed by the query row; a size-1 query axis broadcasts.
    const B* biasBuf = nullptr;
    LongType bS0 = 0, bS1 = 0, bS2 = 0, bS3 = 0;
    if (attentionBias != nullptr && !attentionBias->isEmpty()) {
        biasBuf = attentionBias->bufferAsT<B>();
        auto strideIfWide = [attentionBias](int dim) -> LongType {
            return attentionBias->sizeAt(dim) > 1 ? attentionBias->strideAt(dim) : 0;
        };
        const int biasRank = attentionBias->rankOf();
        if (biasRank == 4) {
            bS0 = strideIfWide(0);
            bS1 = strideIfWide(1);
            bS2 = strideIfWide(2);
            bS3 = strideIfWide(3);
        } else if (biasRank == 3) {
            bS0 = strideIfWide(0);
            bS2 = strideIfWide(1);
            bS3 = strideIfWide(2);
        } else if (biasRank == 2) {
            bS2 = strideIfWide(0);
            bS3 = strideIfWide(1);
        } else {
            bS3 = attentionBias->lengthOf() > 1 ? attentionBias->strideAt(0) : 0;
        }
    }

    // "Current window" contract (mirrors fusedGQADecodeKernel): query row qi's OWN row currentStart + qi comes from
    // the pre-quantization window, so this call never reads back the INT8 row it just wrote for that token and the
    // token is not quantized twice. Every other row (the history and the other window rows) is read from the
    // quantised cache, as the chained single-token decode would read it.
    // The shared cache-window rule (AttentionCacheWindow.h); validCurrentWindow means rows are read from the window.
    const bool windowArrays = currentKeyWindow != nullptr && currentValueWindow != nullptr;
    const LongType currentSeq = windowArrays ? currentKeyWindow->sizeAt(1) : 0;
    const LongType* kvPosPtr =
        windowArrays ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr;
    const LongType checkCount = (kvPosPtr != nullptr && currentKvPositionBatchStride != 0) ? batch : 1;
    LongType maxWrittenKV = 0;
    bool anyValidCurrentWindow = false;
    for (LongType bb = 0; bb < checkCount; ++bb) {
        const AttentionCacheWindow cw = attentionCacheWindowForBatch(
            kvPosPtr, currentKvPositionBatchStride, bb, currentSeq, seqKV, seqQ);
        if (cw.positionOutOfRange) {
            throwKernelStatus(KernelStatusReport{KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED, cw.requestedStart,
                                                 cw.startLimit});
        }
        if (cw.writtenKV > maxWrittenKV) maxWrittenKV = cw.writtenKV;
        if (cw.readsWindow) anyValidCurrentWindow = true;
    }
    const AttentionCacheWindow cacheWindow = attentionCacheWindowForBatch(
        kvPosPtr, currentKvPositionBatchStride, 0, currentSeq, seqKV, seqQ);
    const T* curKBuf = anyValidCurrentWindow ? currentKeyWindow->bufferAsT<T>() : nullptr;
    const T* curVBuf = anyValidCurrentWindow ? currentValueWindow->bufferAsT<T>() : nullptr;
    const LongType cK0 = anyValidCurrentWindow ? currentKeyWindow->strideAt(0) : 0;
    const LongType cK1 = anyValidCurrentWindow ? currentKeyWindow->strideAt(1) : 0;
    const LongType cK2 = anyValidCurrentWindow ? currentKeyWindow->strideAt(2) : 0;
    const LongType cK3 = anyValidCurrentWindow ? currentKeyWindow->strideAt(3) : 0;
    const LongType cV0 = anyValidCurrentWindow ? currentValueWindow->strideAt(0) : 0;
    const LongType cV1 = anyValidCurrentWindow ? currentValueWindow->strideAt(1) : 0;
    const LongType cV2 = anyValidCurrentWindow ? currentValueWindow->strideAt(2) : 0;
    const LongType cV3 = anyValidCurrentWindow ? currentValueWindow->strideAt(3) : 0;

    const LongType writtenKV = maxWrittenKV;

    const AccT masked = -DataTypeUtils::maskSentinelOrMax<AccT>();
    const AccT scaleAcc = static_cast<AccT>(scale);
    const LongType rowsPerBatch = seqQ * numQHeads;

    const LongType totalRows = batch * seqQ * numQHeads;
    const LongType totalWork = totalRows * std::max<LongType>(1, writtenKV) * std::max<LongType>(1, headDim) * 2;
    const bool qkUnit = (qS3 == 1 && kS3 == 1);
    const bool qcKUnit = (qS3 == 1 && cK3 == 1);
    const bool vUnit = (vS3 == 1);
    const bool cVUnit = (cV3 == 1);
    const bool oUnit = (oS3 == 1);
    const float* fp8Lut = fp8Format >= 0 ? fp8DecodeLut_(fp8Format) : nullptr;
    const LongType int4Pairs = headDim / 2;
    const bool int4HasOdd = (headDim & 1) != 0;

    // One (batch, query row, query head) per iteration; every iteration writes disjoint output/score/logit rows.
    kvQuantRunSpinOrParallel_(totalRows, totalWork, [=](LongType start, LongType stop) {
        static thread_local std::vector<AccT> tlWeights;
        static thread_local std::vector<AccT> tlAcc;
        const LongType needW = writtenKV > 0 ? writtenKV : 0;
        if (static_cast<LongType>(tlWeights.size()) < needW) {
            tlWeights.resize(static_cast<size_t>(needW));
        }
        if (static_cast<LongType>(tlAcc.size()) < headDim) {
            tlAcc.resize(static_cast<size_t>(headDim));
        }
        AccT* weights = tlWeights.data();
        AccT* acc = tlAcc.data();

        for (LongType row = start; row < stop; ++row) {
            const LongType b = row / rowsPerBatch;
            const LongType qi = (row % rowsPerBatch) / numQHeads;
            const LongType qHead = row % numQHeads;
            const LongType kvHead = qHead / headsPerKvHead;

            const AttentionCacheWindow rowWindow = (currentKvPositionBatchStride != 0 && kvPosPtr != nullptr)
                ? attentionCacheWindowForBatch(kvPosPtr, currentKvPositionBatchStride, b, currentSeq, seqKV, seqQ)
                : cacheWindow;
            const LongType queryPosition = rowWindow.queryPosition(qi);
            LongType boundKV = rowWindow.writtenKV;
            if (isCausal) {
                boundKV = sd::math::sd_min<LongType>(queryPosition + 1, boundKV);
            } else if (windowSize > 0) {
                boundKV = sd::math::sd_min<LongType>(queryPosition + static_cast<LongType>(windowSize), boundKV);
            }
            const LongType maxKV = boundKV > 0 ? boundKV : 0;
            const LongType rawMinKV = windowSize > 0 ? queryPosition - static_cast<LongType>(windowSize) + 1 : 0;
            const LongType minKV = rawMinKV > 0 ? sd::math::sd_min<LongType>(rawMinKV, maxKV) : 0;
            const LongType ownRow = rowWindow.readsWindow && qi < currentSeq ? rowWindow.start + qi : -1;

            const T* Q = qBuf + b * qS0 + qi * qS1 + qHead * qS2;
            const B* biasRow = biasBuf != nullptr ? biasBuf + b * bS0 + qHead * bS1 + qi * bS2 : nullptr;
            T* scoresRow = scoresBuf != nullptr ? scoresBuf + b * sS0 + qHead * sS1 + qi * sS2 : nullptr;
            T* logitsRow = logitsBuf != nullptr ? logitsBuf + b * lS0 + qHead * lS1 + qi * lS2 : nullptr;

            // Rows before this query row's sliding window are never attended.
            for (LongType kvIdx = 0; kvIdx < minKV; ++kvIdx) {
                if (logitsRow != nullptr) logitsRow[kvIdx * lS3] = static_cast<T>(masked);
                if (scoresRow != nullptr) scoresRow[kvIdx * sS3] = static_cast<T>(0);
            }

            // Scores: Q·K * scale + bias (with optional Round 185 compact QSA sparse block mask)
            const bool useSparse =
                (sparseBlockIndices != nullptr && !sparseBlockIndices->isEmpty() &&
                 sparseBlockIndices->dataType() == DataType::INT32 && sparseBlockIndices->rankOf() == 3 &&
                 sparseBlockSize > 0);
            const LongType spTopK = useSparse ? sparseBlockIndices->sizeAt(2) : 0;
            const int32_t* spRow = useSparse
                ? (static_cast<const int32_t*>(sparseBlockIndices->buffer()) + (b * seqQ + qi) * spTopK)
                : nullptr;
            const bool spActive = (spRow != nullptr && spTopK > 0 && spRow[0] != -2);
            const LongType spTailStart = (spActive && queryPosition >= 0)
                ? (((queryPosition + 1) / sparseBlockSize) * sparseBlockSize)
                : 0;
            LongType spCursor = 0;

            AccT maxScore = masked;
            for (LongType kvIdx = minKV; kvIdx < maxKV; ++kvIdx) {
                if (spActive && !(kvIdx >= spTailStart && kvIdx <= queryPosition)) {
                    const LongType blk = kvIdx / sparseBlockSize;
                    while (spCursor < spTopK && spRow[spCursor] >= 0 && static_cast<LongType>(spRow[spCursor]) < blk) {
                        ++spCursor;
                    }
                    if (spCursor >= spTopK || spRow[spCursor] < 0 || static_cast<LongType>(spRow[spCursor]) != blk) {
                        weights[kvIdx] = masked;
                        if (logitsRow != nullptr) logitsRow[kvIdx * lS3] = static_cast<T>(masked);
                        continue;
                    }
                }
                const bool useCurrent = kvIdx == ownRow;
                AccT dot = static_cast<AccT>(0);
                if (useCurrent) {
                    const T* kRow = curKBuf + b * cK0 + qi * cK1 + kvHead * cK2;
                    if (qcKUnit) {
                        for (LongType d = 0; d < headDim; ++d) {
                            dot += static_cast<AccT>(Q[d]) * static_cast<AccT>(kRow[d]);
                        }
                    } else {
                        for (LongType d = 0; d < headDim; ++d) {
                            dot += static_cast<AccT>(Q[d * qS3]) * static_cast<AccT>(kRow[d * cK3]);
                        }
                    }
                } else {
                    const int8_t* kRow = kBuf + b * kS0 + kvIdx * kS1 + kvHead * kS2;
                    const float kRowScale = quantisedRowScale(
                        kRow, codeBytes, inlineScales ? nullptr : ksBuf + b * ksS0 + kvIdx * ksS1 + kvHead * ksS2);
                    if (fp8Format == KV_RESOLVED_NVFP4) {
                        const LongType packedBytes = kvNvfp4PackedBytes(headDim);
                        for (LongType j = 0; j < packedBytes; ++j) {
                            const LongType d = 2 * j;
                            const uint8_t packed = static_cast<uint8_t>(kRow[j * kS3]);
                            const uint8_t scaleByte = static_cast<uint8_t>(kRow[(packedBytes + (d >> 4)) * kS3]);
                            float evenVal = 0.0f;
                            float oddVal = 0.0f;
                            kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
                            const AccT v0 = kRowScale == 1.0f
                                                ? static_cast<AccT>(evenVal)
                                                : reproducible::multiply<AccT>(static_cast<AccT>(evenVal), static_cast<AccT>(kRowScale));
                            dot += static_cast<AccT>(Q[d * qS3]) * v0;
                            if (d + 1 < headDim) {
                                const AccT v1 = kRowScale == 1.0f
                                                    ? static_cast<AccT>(oddVal)
                                                    : reproducible::multiply<AccT>(static_cast<AccT>(oddVal), static_cast<AccT>(kRowScale));
                                dot += static_cast<AccT>(Q[(d + 1) * qS3]) * v1;
                            }
                        }
                    } else if (fp8Format == KV_RESOLVED_INT4) {
                        if (qkUnit) {
                            const auto* kBytes = reinterpret_cast<const uint8_t*>(kRow);
                            for (LongType j = 0; j < int4Pairs; ++j) {
                                const uint8_t packed = kBytes[j];
                                const LongType d = 2 * j;
                                dot += static_cast<AccT>(Q[d]) * kvDequantizeInt4<AccT>(kvUnpackInt4(packed, false), kRowScale);
                                dot += static_cast<AccT>(Q[d + 1]) * kvDequantizeInt4<AccT>(kvUnpackInt4(packed, true), kRowScale);
                            }
                            if (int4HasOdd) {
                                const LongType d = 2 * int4Pairs;
                                dot += static_cast<AccT>(Q[d]) *
                                       kvDequantizeInt4<AccT>(kvUnpackInt4(kBytes[int4Pairs], false), kRowScale);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                dot += static_cast<AccT>(Q[d * qS3]) *
                                       kvDequantizeInt4<AccT>(kvInt4Code(kRow, kS3, d), kRowScale);
                            }
                        }
                    } else if (fp8Format >= 0) {
                        const AccT kScaleAcc = static_cast<AccT>(kRowScale);
                        if (qkUnit) {
                            for (LongType d = 0; d < headDim; ++d) {
                                dot += static_cast<AccT>(Q[d]) * dequantizeFp8Fast_<AccT>(kRow[d], kScaleAcc, fp8Lut);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                dot += static_cast<AccT>(Q[d * qS3]) *
                                       dequantizeFp8Fast_<AccT>(kRow[d * kS3], kScaleAcc, fp8Lut);
                            }
                        }
                    } else {
                        if (qkUnit) {
                            for (LongType d = 0; d < headDim; ++d) {
                                dot += static_cast<AccT>(Q[d]) * static_cast<AccT>(kRow[d]);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                dot += static_cast<AccT>(Q[d * qS3]) * static_cast<AccT>(kRow[d * kS3]);
                            }
                        }
                        dot *= static_cast<AccT>(kRowScale);
                    }
                }
                AccT score = dot * scaleAcc;
                if (biasRow != nullptr) score += static_cast<AccT>(biasRow[kvIdx * bS3]);
                weights[kvIdx] = score;
                if (logitsRow != nullptr) logitsRow[kvIdx * lS3] = static_cast<T>(score);
                if (score > maxScore) maxScore = score;
            }

            // Softmax numerators. A score equal to the mask sentinel (a -inf bias) gets weight 0,
            // so a fully masked row produces zeros instead of NaN.
            AccT sum = static_cast<AccT>(0);
            for (LongType kvIdx = minKV; kvIdx < maxKV; ++kvIdx) {
                const AccT w = weights[kvIdx] == masked
                                   ? static_cast<AccT>(0)
                                   : sd::math::sd_exp_unclamped<AccT, AccT>(weights[kvIdx] - maxScore);
                weights[kvIdx] = w;
                sum += w;
            }
            const AccT invSum = sum > static_cast<AccT>(0) ? static_cast<AccT>(1) / sum : static_cast<AccT>(0);

            if (scoresRow != nullptr) {
                for (LongType kvIdx = minKV; kvIdx < maxKV; ++kvIdx) {
                    scoresRow[kvIdx * sS3] = static_cast<T>(weights[kvIdx] * invSum);
                }
            }
            // Rows past this query row's attended prefix are never attended.
            for (LongType kvIdx = maxKV; kvIdx < seqKV; ++kvIdx) {
                if (logitsRow != nullptr) logitsRow[kvIdx * lS3] = static_cast<T>(masked);
                if (scoresRow != nullptr) scoresRow[kvIdx * sS3] = static_cast<T>(0);
            }

            // Weighted sum over V; the V row scale folds into the weight.
            std::fill_n(acc, headDim, static_cast<AccT>(0));
            for (LongType kvIdx = minKV; kvIdx < maxKV; ++kvIdx) {
                const bool useCurrent = kvIdx == ownRow;
                if (useCurrent) {
                    const T* vRow = curVBuf + b * cV0 + qi * cV1 + kvHead * cV2;
                    const AccT w = weights[kvIdx];
                    if (cVUnit) {
                        PRAGMA_OMP_SIMD
                        for (LongType d = 0; d < headDim; ++d) {
                            acc[d] += w * static_cast<AccT>(vRow[d]);
                        }
                    } else {
                        for (LongType d = 0; d < headDim; ++d) {
                            acc[d] += w * static_cast<AccT>(vRow[d * cV3]);
                        }
                    }
                } else {
                    const int8_t* vRow = vBuf + b * vS0 + kvIdx * vS1 + kvHead * vS2;
                    const float vRowScale = quantisedRowScale(
                        vRow, codeBytes, inlineScales ? nullptr : vsBuf + b * vsS0 + kvIdx * vsS1 + kvHead * vsS2);
                    if (fp8Format == KV_RESOLVED_NVFP4) {
                        const AccT w = weights[kvIdx];
                        const LongType packedBytes = kvNvfp4PackedBytes(headDim);
                        for (LongType j = 0; j < packedBytes; ++j) {
                            const LongType d = 2 * j;
                            const uint8_t packed = static_cast<uint8_t>(vRow[j * vS3]);
                            const uint8_t scaleByte = static_cast<uint8_t>(vRow[(packedBytes + (d >> 4)) * vS3]);
                            float evenVal = 0.0f;
                            float oddVal = 0.0f;
                            kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
                            const AccT v0 = vRowScale == 1.0f
                                                ? static_cast<AccT>(evenVal)
                                                : reproducible::multiply<AccT>(static_cast<AccT>(evenVal), static_cast<AccT>(vRowScale));
                            acc[d] += w * v0;
                            if (d + 1 < headDim) {
                                const AccT v1 = vRowScale == 1.0f
                                                    ? static_cast<AccT>(oddVal)
                                                    : reproducible::multiply<AccT>(static_cast<AccT>(oddVal), static_cast<AccT>(vRowScale));
                                acc[d + 1] += w * v1;
                            }
                        }
                    } else if (fp8Format == KV_RESOLVED_INT4) {
                        const AccT w = weights[kvIdx];
                        if (vUnit) {
                            const auto* vBytes = reinterpret_cast<const uint8_t*>(vRow);
                            for (LongType j = 0; j < int4Pairs; ++j) {
                                const uint8_t packed = vBytes[j];
                                const LongType d = 2 * j;
                                acc[d] += w * kvDequantizeInt4<AccT>(kvUnpackInt4(packed, false), vRowScale);
                                acc[d + 1] += w * kvDequantizeInt4<AccT>(kvUnpackInt4(packed, true), vRowScale);
                            }
                            if (int4HasOdd) {
                                const LongType d = 2 * int4Pairs;
                                acc[d] += w * kvDequantizeInt4<AccT>(kvUnpackInt4(vBytes[int4Pairs], false), vRowScale);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                acc[d] += w * kvDequantizeInt4<AccT>(kvInt4Code(vRow, vS3, d), vRowScale);
                            }
                        }
                    } else if (fp8Format >= 0) {
                        const AccT w = weights[kvIdx];
                        const AccT vScaleAcc = static_cast<AccT>(vRowScale);
                        if (vUnit) {
                            PRAGMA_OMP_SIMD
                            for (LongType d = 0; d < headDim; ++d) {
                                acc[d] += w * dequantizeFp8Fast_<AccT>(vRow[d], vScaleAcc, fp8Lut);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                acc[d] += w * dequantizeFp8Fast_<AccT>(vRow[d * vS3], vScaleAcc, fp8Lut);
                            }
                        }
                    } else {
                        const AccT w = weights[kvIdx] * static_cast<AccT>(vRowScale);
                        if (vUnit) {
                            PRAGMA_OMP_SIMD
                            for (LongType d = 0; d < headDim; ++d) {
                                acc[d] += w * static_cast<AccT>(vRow[d]);
                            }
                        } else {
                            for (LongType d = 0; d < headDim; ++d) {
                                acc[d] += w * static_cast<AccT>(vRow[d * vS3]);
                            }
                        }
                    }
                }
            }

            T* O = oBuf + b * oS0 + qi * oS1 + qHead * oS2;
            if (oUnit) {
                for (LongType d = 0; d < headDim; ++d) {
                    O[d] = static_cast<T>(acc[d] * invSum);
                }
            } else {
                for (LongType d = 0; d < headDim; ++d) {
                    O[d * oS3] = static_cast<T>(acc[d] * invSum);
                }
            }
        }
    });
}

void fusedGQADecodeQuantisedCpu(
    NDArray* query,
    NDArray* quantKeyCache,
    NDArray* keyScaleCache,
    NDArray* quantValCache,
    NDArray* valScaleCache,
    NDArray* output,
    double scale,
    NDArray* attentionBias,
    LaunchContext* /*context*/,
    NDArray* currentKeyWindow,
    NDArray* currentValueWindow,
    const void* currentKvPosition,
    NDArray* attentionScores,
    NDArray* attentionLogits,
    int quantFormat,
    bool isCausal,
    int windowSize,
    NDArray* sparseBlockIndices,
    int sparseBlockSize,
    LongType currentKvPositionBatchStride) {

    // KV_RESOLVED_INT8, KV_RESOLVED_INT4 or the FP8 format whose bytes the caches hold; an unknown format throws
    // rather than being read as INT8.
    const int fp8Format = kvResolveFp8Format(quantFormat, "fusedGQADecodeQuantisedCpu");
    const DataType dtype = query->dataType();
    if (query->rankOf() != 4) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: query must be [batch, seqQ, qHeads, headDim]");
    }
    const LongType batch     = query->sizeAt(0);
    const LongType seqQ      = query->sizeAt(1);
    const LongType numQHeads = query->sizeAt(2);
    const LongType headDim   = query->sizeAt(3);
    if (output->dataType() != dtype || output->rankOf() != 4 || output->sizeAt(0) != batch ||
        output->sizeAt(1) != seqQ || output->sizeAt(2) != numQHeads || output->sizeAt(3) != headDim) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: output must match the query shape and dtype");
    }
    if (quantKeyCache->dataType() != DataType::INT8 || quantValCache->dataType() != DataType::INT8 ||
        quantKeyCache->rankOf() != 4 || !quantKeyCache->isSameShape(quantValCache)) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: key/value caches must be INT8 rank-4 with the same shape");
    }
    if (quantKeyCache->sizeAt(0) != batch) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: cache batch must match the query batch");
    }
    const LongType seqKV      = quantKeyCache->sizeAt(1);
    const LongType numKvHeads = quantKeyCache->sizeAt(2);
    if (numKvHeads <= 0 || numQHeads % numKvHeads != 0) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: qHeads must be a multiple of kvHeads");
    }

    const bool inlineScales = (keyScaleCache == nullptr);
    if (inlineScales != (valScaleCache == nullptr)) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: key and value scale caches must both be set or both be null");
    }
    // The cache rows are kvQuantizedRowWidth wide: headDim (+4 row-inline) for INT8/FP8, ceil(headDim / 2) (+4) for INT4.
    const LongType expectedRowWidth = kvQuantizedRowWidth(fp8Format, headDim, inlineScales);
    if (inlineScales) {
        if (quantKeyCache->sizeAt(3) != expectedRowWidth || quantKeyCache->strideAt(3) != 1 ||
            quantValCache->strideAt(3) != 1) {
            THROW_EXCEPTION_FORMATTED(
                "fusedGQADecodeQuantisedCpu: row-inline caches must be [batch, seqKV, kvHeads, %lld] (code bytes + 4) "
                "with a unit last-dimension stride, got last dim %lld",
                static_cast<long long>(expectedRowWidth), static_cast<long long>(quantKeyCache->sizeAt(3)));
        }
    } else {
        if (quantKeyCache->sizeAt(3) != expectedRowWidth) {
            THROW_EXCEPTION_FORMATTED(
                "fusedGQADecodeQuantisedCpu: separate-scale cache last dim must equal the code bytes %lld, got %lld",
                static_cast<long long>(expectedRowWidth), static_cast<long long>(quantKeyCache->sizeAt(3)));
        }
        const std::vector<LongType> scaleShape = {batch, seqKV, numKvHeads};
        if (keyScaleCache->dataType() != DataType::FLOAT32 || valScaleCache->dataType() != DataType::FLOAT32 ||
            !keyScaleCache->isSameShape(scaleShape) || !valScaleCache->isSameShape(scaleShape)) {
            THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: scale caches must be FLOAT32 [batch, seqKV, kvHeads]");
        }
    }

    const bool hasWindow = currentKeyWindow != nullptr && currentValueWindow != nullptr;
    if (hasWindow) {
        if (currentKeyWindow->dataType() != dtype || currentValueWindow->dataType() != dtype ||
            currentKeyWindow->rankOf() != 4 || !currentKeyWindow->isSameShape(currentValueWindow) ||
            currentKeyWindow->sizeAt(0) != batch || currentKeyWindow->sizeAt(2) != numKvHeads ||
            currentKeyWindow->sizeAt(3) != headDim) {
            THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: current K/V windows must be [batch, seq, kvHeads, headDim] "
                            "in the query dtype");
        }
    }
    const bool hasBias = attentionBias != nullptr && !attentionBias->isEmpty();
    if (hasBias && !kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
        THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: attentionBias must be native float storage (SD_FLOAT_TYPES); "
                        "convert any other dtype to the query's accumulator dtype first");
    }
    // No bias: the bias dtype parameter is the query's (the kernel never reads it).
    const DataType biasType = hasBias ? attentionBias->dataType() : dtype;
    // Same bias contract as fusedGQADecodeQuantisedCuda: a wide last dim must cover the whole
    // cache; the other dims broadcast or match exactly (the query axis is 1 or seqQ).
    if (hasBias) {
        const int biasRank = attentionBias->rankOf();
        auto broadcastsTo = [attentionBias](int dim, LongType full) {
            return attentionBias->sizeAt(dim) == 1 || attentionBias->sizeAt(dim) == full;
        };
        const LongType biasKv = biasRank == 0 ? 1 : attentionBias->sizeAt(biasRank - 1);
        bool biasFits = biasRank <= 4 && (biasKv == 1 || biasKv >= seqKV);
        if (biasRank == 4) {
            biasFits = biasFits && broadcastsTo(0, batch) && broadcastsTo(1, numQHeads) && broadcastsTo(2, seqQ);
        } else if (biasRank == 3) {
            biasFits = biasFits && broadcastsTo(0, batch) && broadcastsTo(1, seqQ);
        } else if (biasRank == 2) {
            biasFits = biasFits && broadcastsTo(0, seqQ);
        }
        if (!biasFits) {
            THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: attentionBias must broadcast to [batch, qHeads, seqQ, seqKV]");
        }
    }
    // Null or empty aux outputs are not requested (the DSP executor passes empty placeholders for
    // dead outputs); requested ones must be the dpa_v2 score layout in the query dtype.
    NDArray* scoresOut = attentionScores != nullptr && !attentionScores->isEmpty() ? attentionScores : nullptr;
    NDArray* logitsOut = attentionLogits != nullptr && !attentionLogits->isEmpty() ? attentionLogits : nullptr;
    const std::vector<LongType> auxShape = {batch, numQHeads, seqQ, seqKV};
    for (NDArray* aux : {scoresOut, logitsOut}) {
        if (aux != nullptr && (aux->dataType() != dtype || !aux->isSameShape(auxShape))) {
            THROW_EXCEPTION("fusedGQADecodeQuantisedCpu: attention scores/logits must be [batch, qHeads, seqQ, seqKV] "
                            "in the query dtype");
        }
    }

    if (batch == 0 || seqQ == 0 || numQHeads == 0 || headDim == 0) return;

    BUILD_DOUBLE_SELECTOR(dtype, biasType, fusedGQADecodeQuantisedCpu_,
                          (query, quantKeyCache, keyScaleCache, quantValCache, valScaleCache, output, scale,
                           attentionBias, hasWindow ? currentKeyWindow : nullptr,
                           hasWindow ? currentValueWindow : nullptr, currentKvPosition, scoresOut, logitsOut,
                           fp8Format, isCausal, windowSize, sparseBlockIndices, sparseBlockSize,
                           currentKvPositionBatchStride),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    output->tickWriteHost();
    if (scoresOut != nullptr) scoresOut->tickWriteHost();
    if (logitsOut != nullptr) logitsOut->tickWriteHost();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif  // NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || NOT_EXCLUDED(OP_dot_product_attention_v2)
