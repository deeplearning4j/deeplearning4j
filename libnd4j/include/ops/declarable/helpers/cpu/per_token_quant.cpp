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
// Per-token FP8 quantization/dequantization and group quantization — CPU impl.
//
// The FP8 codes (scale, saturating round-to-nearest-even encoding, decode) are defined once in
// per_token_quant.h and shared with the CUDA helper, so both backends write the same bytes.
//
// Every operand is a rank 2 [numTokens, hiddenDim] matrix (or the per-token scales) of ANY layout: C- or F-order, a
// transpose, a row/column slice of a larger array, a stepped slice. Elements are reached through each operand's own
// strides, relative to the buffer pointer NDArray hands out (which already includes the view's offset); nothing assumes the
// dense C-order address row * hiddenDim + column.
//
// fp8_quantize backs perTokenQuantFp8 and perTokenGroupQuant, fp8_dequantize backs perTokenDequantFp8: each is rendered
// with its own op.
//

#include <system/op_boilerplate.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/abs_max_fold.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

#if NOT_EXCLUDED(OP_fp8_quantize) || NOT_EXCLUDED(OP_fp8_dequantize)

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

template <typename Fn>
static void ptqRunSpinOrParallel_(LongType numTokens, LongType hiddenDim, Fn&& runRange) {
    if (numTokens <= 0) return;
    const LongType workElems = numTokens * hiddenDim;
    if (numTokens == 1 || workElems < 16384) {
        runRange(0, numTokens);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workElems > 131072;
    const int nW = static_cast<int>(std::min<LongType>(
        numTokens, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                           : std::min<LongType>(8, physMax)));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            LongType total;
            int workers;
        } ctx{&runRange, numTokens, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, numTokens, 1, std::min<LongType>(numTokens, physMax));
}

//////////////////////////////////////////////////////////////////////////////
// Operand layout and contract
//////////////////////////////////////////////////////////////////////////////

// The element strides of a rank 2 [rows, columns] operand: element (r, c) is at r * row + c * column. The stride of a
// size-1 axis is never applied (its only index is 0).
struct PtqStrides {
    LongType row;
    LongType column;
};

static PtqStrides ptqStridesOf(NDArray* matrix) {
    const LongType* strides = matrix->stridesOf();
    return PtqStrides{strides[0], strides[1]};
}

// A rank 2 [numTokens, hiddenDim] matrix whose codes (or activations) have the shape of `like`.
static void ptqCheckMatrix(const char* helper, const char* what, NDArray* matrix, NDArray* like) {
    if (matrix->rankOf() != 2 || matrix->sizeAt(0) != like->sizeAt(0) || matrix->sizeAt(1) != like->sizeAt(1)) {
        THROW_EXCEPTION_FORMATTED("%s: the %s must be a rank 2 matrix of shape [%lld, %lld], got rank %i with %lld elements",
                                  helper, what, (long long)like->sizeAt(0), (long long)like->sizeAt(1),
                                  (int)matrix->rankOf(), (long long)matrix->lengthOf());
    }
}

// The activations of fp8_quantize / the codes of fp8_dequantize: rank 2 [numTokens, hiddenDim].
static void ptqCheckRank2(const char* helper, const char* what, NDArray* matrix) {
    if (matrix->rankOf() != 2) {
        THROW_EXCEPTION_FORMATTED("%s: the %s must be a rank 2 [numTokens, hiddenDim] matrix, got rank %i", helper, what,
                                  (int)matrix->rankOf());
    }
}

static void ptqCheckType(const char* helper, const char* what, NDArray* array, DataType expected) {
    if (array->dataType() != expected) {
        THROW_EXCEPTION_FORMATTED("%s: the %s must be %s, got %s", helper, what, DataTypeUtils::asString(expected).c_str(),
                                  DataTypeUtils::asString(array->dataType()).c_str());
    }
}

// The distance between the per-token scales: 0 for a single scale (never applied), else the stride of the one axis of the
// scales that is longer than 1 (a [n] vector or a [n, 1] / [1, n] one, of any order or slicing). `sharedScale` admits one
// scale for every token (fp8_dequantize's [1]).
static LongType ptqScaleStride(const char* helper, NDArray* scales, LongType numTokens, bool sharedScale) {
    ptqCheckType(helper, "scales", scales, FLOAT32);
    const LongType length = scales->lengthOf();
    if (length != numTokens && !(sharedScale && length == 1)) {
        THROW_EXCEPTION_FORMATTED("%s: the scales must hold %s%lld values (one per token), got %lld", helper,
                                  sharedScale ? "1 or " : "", (long long)numTokens, (long long)length);
    }
    if (length == 1) return 0;
    LongType axis = -1;
    if (!scales->isCommonVector(axis)) {
        THROW_EXCEPTION_FORMATTED("%s: the scales must be a vector (one axis longer than 1), got rank %i", helper,
                                  (int)scales->rankOf());
    }
    return scales->stridesOf()[axis];
}

#if NOT_EXCLUDED(OP_fp8_quantize)

//////////////////////////////////////////////////////////////////////////////
// Per-token FP8 quantization (CPU)
// For each row: scale = max(|row|) / FP8_MAX, quantized = FP8 code of row / scale.
// The codes are real FP8 bytes (E4M3 or E5M2), stored in the INT8 output.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void perTokenQuantFp8Cpu_(NDArray* input, NDArray* quantized, NDArray* scales, LongType scaleStride,
                                 int fp8Format) {
    const LongType numTokens = input->sizeAt(0);
    const LongType hiddenDim = input->sizeAt(1);
    const PtqStrides xStrides = ptqStridesOf(input);
    const PtqStrides qStrides = ptqStridesOf(quantized);

    const T* x = input->bufferAsT<T>();
    int8_t* q = quantized->bufferAsT<int8_t>();
    float* s = scales->bufferAsT<float>();

    ptqRunSpinOrParallel_(numTokens, hiddenDim, [&](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const T* xRow = x + row * xStrides.row;
            int8_t* qRow = q + row * qStrides.row;

            // Pass 1: the absolute maximum, NaN-first (abs_max_fold.h)
            AbsMaxFold<float> absMax;
            for (LongType i = 0; i < hiddenDim; ++i) {
                absMax.offer(static_cast<float>(xRow[i * xStrides.column]), i);
            }

            // scale = absMax / FP8_MAX (1 for an all-zero row)
            const float scale = fp8ScaleFromAbsMax(absMax.value(), fp8Format);
            s[row * scaleStride] = scale;

            // Pass 2: the FP8 code (round to nearest even, saturating) of every element / scale
            for (LongType i = 0; i < hiddenDim; ++i) {
                qRow[i * qStrides.column] = quantizeFp8(static_cast<float>(xRow[i * xStrides.column]), scale, fp8Format);
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Per-token group quantization (CPU)
// Divides hidden dim into groups, each with independent scale: the FP8 scale and code
// of per_token_quant.h with useFp8, symmetric INT8 otherwise. The scales are [numTokens, numGroups].
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void perTokenGroupQuantCpu_(NDArray* input, NDArray* quantized, NDArray* scales,
                                    int groupSize, bool useFp8, int fp8Format) {
    const LongType numTokens = input->sizeAt(0);
    const LongType hiddenDim = input->sizeAt(1);
    const LongType numGroups = (hiddenDim + groupSize - 1) / groupSize;
    const PtqStrides xStrides = ptqStridesOf(input);
    const PtqStrides qStrides = ptqStridesOf(quantized);
    const PtqStrides sStrides = ptqStridesOf(scales);

    const T* x = input->bufferAsT<T>();
    int8_t* q = quantized->bufferAsT<int8_t>();
    float* s = scales->bufferAsT<float>();

    ptqRunSpinOrParallel_(numTokens, hiddenDim, [&](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const T* xRow = x + row * xStrides.row;
            int8_t* qRow = q + row * qStrides.row;
            float* sRow = s + row * sStrides.row;

            for (LongType g = 0; g < numGroups; ++g) {
                LongType gStart = g * groupSize;
                LongType gEnd = sd::math::sd_min<LongType>(gStart + groupSize, hiddenDim);

                // The group's absolute maximum, NaN-first (abs_max_fold.h)
                AbsMaxFold<float> absMax;
                for (LongType i = gStart; i < gEnd; ++i) {
                    absMax.offer(static_cast<float>(xRow[i * xStrides.column]), i);
                }

                const float scale = useFp8 ? fp8ScaleFromAbsMax(absMax.value(), fp8Format)
                                           : symmetricInt8ScaleFromAbsMax(absMax.value());
                sRow[g * sStrides.column] = scale;

                // Quantize group
                for (LongType i = gStart; i < gEnd; ++i) {
                    const float value = static_cast<float>(xRow[i * xStrides.column]);
                    if (useFp8) {
                        qRow[i * qStrides.column] = quantizeFp8(value, scale, fp8Format);
                    } else {
                        qRow[i * qStrides.column] = quantizeSymmetricInt8(value, scale);
                    }
                }
            }
        }
    });
}

#endif  // NOT_EXCLUDED(OP_fp8_quantize)

#if NOT_EXCLUDED(OP_fp8_dequantize)

//////////////////////////////////////////////////////////////////////////////
// Per-token FP8 dequantization (CPU)
// output[row] = decode(quantized[row]) * scale[row]; a single scale ([1]) applies to every row (scaleStride 0).
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void perTokenDequantFp8Cpu_(NDArray* quantized, NDArray* scales, NDArray* output, LongType scaleStride,
                                   int fp8Format) {
    const LongType numTokens = output->sizeAt(0);
    const LongType hiddenDim = output->sizeAt(1);
    const PtqStrides qStrides = ptqStridesOf(quantized);
    const PtqStrides zStrides = ptqStridesOf(output);

    const int8_t* q = quantized->bufferAsT<int8_t>();
    const float* s = scales->bufferAsT<float>();
    T* z = output->bufferAsT<T>();

    ptqRunSpinOrParallel_(numTokens, hiddenDim, [&](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
            const int8_t* qRow = q + row * qStrides.row;
            T* zRow = z + row * zStrides.row;
            const float scale = s[row * scaleStride];

            for (LongType i = 0; i < hiddenDim; ++i) {
                zRow[i * zStrides.column] = static_cast<T>(dequantizeFp8<float>(qRow[i * qStrides.column], scale, fp8Format));
            }
        }
    });
}

#endif  // NOT_EXCLUDED(OP_fp8_dequantize)

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fp8_quantize)

void perTokenQuantFp8(LaunchContext* context,
                       NDArray* input,
                       NDArray* quantized,
                       NDArray* scales,
                       int fp8Format) {
    if (!isFp8QuantFormat(fp8Format)) {
        THROW_EXCEPTION("perTokenQuantFp8: fp8Format must be 0 (E4M3) or 1 (E5M2)");
    }
    ptqCheckRank2("perTokenQuantFp8", "input", input);
    ptqCheckMatrix("perTokenQuantFp8", "quantized output", quantized, input);
    ptqCheckType("perTokenQuantFp8", "quantized output", quantized, INT8);
    const LongType scaleStride = ptqScaleStride("perTokenQuantFp8", scales, input->sizeAt(0), false);

    NDArray::preparePrimaryUse({quantized, scales}, {input});
    BUILD_SINGLE_SELECTOR(input->dataType(), perTokenQuantFp8Cpu_, (input, quantized, scales, scaleStride, fp8Format),
                          SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({quantized, scales}, {input});
}

void perTokenGroupQuant(LaunchContext* context,
                         NDArray* input,
                         NDArray* quantized,
                         NDArray* scales,
                         int groupSize,
                         bool useFp8,
                         int fp8Format) {
    if (groupSize <= 0) {
        THROW_EXCEPTION("perTokenGroupQuant: groupSize must be positive");
    }
    if (useFp8 && !isFp8QuantFormat(fp8Format)) {
        THROW_EXCEPTION("perTokenGroupQuant: fp8Format must be 0 (E4M3) or 1 (E5M2)");
    }
    ptqCheckRank2("perTokenGroupQuant", "input", input);
    ptqCheckMatrix("perTokenGroupQuant", "quantized output", quantized, input);
    ptqCheckType("perTokenGroupQuant", "quantized output", quantized, INT8);
    ptqCheckType("perTokenGroupQuant", "scales", scales, FLOAT32);
    const LongType numGroups = (input->sizeAt(1) + groupSize - 1) / groupSize;
    if (scales->rankOf() != 2 || scales->sizeAt(0) != input->sizeAt(0) || scales->sizeAt(1) != numGroups) {
        THROW_EXCEPTION_FORMATTED("perTokenGroupQuant: the scales must be a rank 2 matrix of shape [%lld, %lld] (one per "
                                  "token and group), got rank %i with %lld elements",
                                  (long long)input->sizeAt(0), (long long)numGroups, (int)scales->rankOf(),
                                  (long long)scales->lengthOf());
    }

    NDArray::preparePrimaryUse({quantized, scales}, {input});
    BUILD_SINGLE_SELECTOR(input->dataType(), perTokenGroupQuantCpu_,
                          (input, quantized, scales, groupSize, useFp8, fp8Format), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({quantized, scales}, {input});
}

#endif  // NOT_EXCLUDED(OP_fp8_quantize)

#if NOT_EXCLUDED(OP_fp8_dequantize)

void perTokenDequantFp8(LaunchContext* context,
                         NDArray* quantized,
                         NDArray* scales,
                         NDArray* output,
                         int fp8Format) {
    if (!isFp8QuantFormat(fp8Format)) {
        THROW_EXCEPTION("perTokenDequantFp8: fp8Format must be 0 (E4M3) or 1 (E5M2)");
    }
    ptqCheckRank2("perTokenDequantFp8", "quantized input", quantized);
    ptqCheckType("perTokenDequantFp8", "quantized input", quantized, INT8);
    ptqCheckMatrix("perTokenDequantFp8", "output", output, quantized);
    const LongType scaleStride = ptqScaleStride("perTokenDequantFp8", scales, output->sizeAt(0), true);

    NDArray::preparePrimaryUse({output}, {quantized, scales});
    BUILD_SINGLE_SELECTOR(output->dataType(), perTokenDequantFp8Cpu_, (quantized, scales, output, scaleStride, fp8Format),
                          SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {quantized, scales});
}

#endif  // NOT_EXCLUDED(OP_fp8_dequantize)

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_fp8_quantize) || NOT_EXCLUDED(OP_fp8_dequantize)
