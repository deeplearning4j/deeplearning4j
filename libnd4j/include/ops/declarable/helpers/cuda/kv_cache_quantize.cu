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
// KV Cache Quantization/Dequantization CUDA implementation
// Per-row absmax symmetric quantization with shared-memory reduction.
//

#include <system/op_boilerplate.h>
#include <cuda_runtime.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <ops/declarable/helpers/kv_window.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <ops/declarable/helpers/abs_max_fold.h>
#include <ops/declarable/helpers/cuda/positional_reduce.cuh>
#include <execution/KernelStatusRecord.h>

#include <vector>

// The quantize/dequantize helpers back kv_cache_quantize/kv_cache_dequantize; the in-place INT8/FP8/INT4
// write backs dot_product_attention_v2's INT8/FP8/INT4 KV cache path.
#if NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
    NOT_EXCLUDED(OP_dot_product_attention_v2)
namespace sd {
namespace ops {
namespace helpers {

constexpr int KVQ_WARP_SIZE = 32;
// A block holds at most 1024 threads, so a block reduction has at most 32 warp partials.
constexpr int KVQ_MAX_WARPS = 1024 / KVQ_WARP_SIZE;
// getKvCacheQuantizeDims clamps every BLOCK (an override included) to [32, 1024] in whole warps, so the static fold
// scratch of KVQ_MAX_WARPS partials covers every launch; the merge itself uses the positional_reduce.cuh bound.
static_assert(KVQ_MAX_WARPS == POSITIONAL_REDUCE_MAX_WARPS, "kv_cache_quantize: fold scratch bound");

// The absolute maximum of a row is abs_max_fold.h's NaN-first fold: each thread offers its elements with their row
// positions, and blockAllMergeAbsMaxFold (positional_reduce.cuh) hands the row's value to every thread and ends with a
// barrier, so the scratch is free for the next row. The result does not depend on the block size.

//////////////////////////////////////////////////////////////////////////////
// Rows run along the last dimension (layout contract in kv_cache_quantize.h). Row r is TAD r
// along that dimension in every operand, whatever its order or strides: each kernel takes the
// operand's device TAD offsets plus its last-dimension element stride, and a block walks rows
// with a block-stride loop. The scale of row r is the C-order element r of `scales`.
//////////////////////////////////////////////////////////////////////////////
static std::shared_ptr<TadPack> kvRows(NDArray* array) {
    // tadForDimensions treats -1 as "the whole array", so pass the last dimension explicitly.
    return ConstantTadHelper::getInstance().tadForDimensions(array->shapeInfo(),
                                                             static_cast<LongType>(array->rankOf() - 1));
}

//////////////////////////////////////////////////////////////////////////////
// INT8 quantize: scale = max(abs(row)) / 127
//////////////////////////////////////////////////////////////////////////////
// ADR 0107 V2 ROW-INLINE: when `scales` is null each quantized row is rowLen+4 unit-stride int8
// elements — rowLen quantized values followed by the row's float32 scale. The scale lives INSIDE
// the logical tensor, so DSP ext-input staging/copies preserve it. The input keeps its dtype T;
// the absmax and the quantization run in AccT.
template <typename T>
SD_KERNEL void kvCacheQuantizeInt8Kernel(
    const T* input, const LongType* inputOffsets, const LongType inputStride,
    int8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    float* scales, const LongType* scalesShapeInfo,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;

    __shared__ ::functions::indexreduce::IndexValue<AccT> foldScratch[KVQ_MAX_WARPS];
    constexpr int kKvRegCap = 4;
    const bool useRegCache = rowLen <= static_cast<LongType>(blockDim.x) * kKvRegCap;
    AccT regVal[kKvRegCap];

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const T* inputRow = input + inputOffsets[row];
        int8_t* quantRow = quantized + quantOffsets[row];

        // Pass 1: absmax, NaN-first, on every thread (abs_max_fold.h, positional_reduce.cuh).
        AbsMaxFold<AccT> threadFold;
        if (useRegCache) {
            int k = 0;
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++k) {
                const AccT v = static_cast<AccT>(inputRow[i * inputStride]);
                regVal[k] = v;
                threadFold.offer(v, i);
            }
        } else {
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
                threadFold.offer(static_cast<AccT>(inputRow[i * inputStride]), i);
            }
        }
        const AccT rowMax = blockAllMergeAbsMaxFold<AccT>(threadFold, foldScratch);

        // The scale is stored as FLOAT32, so every thread quantizes against the stored value.
        float rowScale = static_cast<float>(rowMax / static_cast<AccT>(127));
        if (rowScale == 0.0f) rowScale = 1.0f;
        if (threadIdx.x == 0) {
            if (scales != nullptr) {
                scales[kvRowScaleOffset(scalesShapeInfo, row)] = rowScale;
            } else {
                // The inline slot starts rowLen bytes into the row, which is not float-aligned in general.
                memcpy(quantRow + rowLen, &rowScale, sizeof(float));
            }
        }
        const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(rowScale);

        // Pass 2: quantize (reusing Pass 1 registers when rowLen <= blockDim.x * kKvRegCap)
        if (useRegCache) {
            int k = 0;
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++k) {
                AccT val = regVal[k] * invScale;
                val = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), val));
                quantRow[i * quantStride] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(val));
            }
        } else {
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
                AccT val = static_cast<AccT>(inputRow[i * inputStride]) * invScale;
                val = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), val));
                quantRow[i * quantStride] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(val));
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// INT8 dequantize: output = quantized * scale
//////////////////////////////////////////////////////////////////////////////
// ADR 0107 V2 ROW-INLINE: null `scales` = each quantized row is rowLen+4 unit-stride int8 elements
// whose trailing 4 bytes hold the row's float32 scale (the layout kvCacheQuantizeInt8Kernel writes).
template <typename T>
SD_KERNEL void kvCacheDequantizeInt8Kernel(
    const int8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    const float* scales, const LongType* scalesShapeInfo,
    T* output, const LongType* outputOffsets, const LongType outputStride,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const int8_t* quantRow = quantized + quantOffsets[row];
        T* outputRow = output + outputOffsets[row];
        float storedScale = 0.0f;
        if (laneId == 0) {
            if (scales != nullptr) {
                storedScale = scales[kvRowScaleOffset(scalesShapeInfo, row)];
            } else {
                // The inline slot starts rowLen bytes into the row, which is not float-aligned in general.
                memcpy(&storedScale, quantRow + rowLen, sizeof(float));
            }
        }
        storedScale = __shfl_sync(0xffffffffu, storedScale, 0);
        const AccT scale = static_cast<AccT>(storedScale);

        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            outputRow[i * outputStride] = static_cast<T>(static_cast<AccT>(quantRow[i * quantStride]) * scale);
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// FP8 quantize: scale = max(abs(row)) / FP8_MAX, codes = real FP8 bytes (E4M3 or E5M2)
//////////////////////////////////////////////////////////////////////////////
// The scale, the round-to-nearest-even saturating encoding of x / scale and the decode are the FP8 codes
// of per_token_quant.h (fp8Format is its FP8_QUANT_FORMAT_*), the same functions the CPU helper and
// fp8_quantize use, so every backend writes the same bytes. The layout is INT8's, row-inline included
// (null `scales`: the float32 scale in the trailing 4 bytes of each rowLen+4 row). Arithmetic is FLOAT32
// whatever the input dtype: the scale is stored FLOAT32.
template <typename T>
SD_KERNEL void kvCacheQuantizeFp8Kernel(
    const T* input, const LongType* inputOffsets, const LongType inputStride,
    int8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    float* scales, const LongType* scalesShapeInfo,
    const LongType numRows, const LongType rowLen, const int fp8Format) {
    __shared__ ::functions::indexreduce::IndexValue<float> foldScratch[KVQ_MAX_WARPS];
    constexpr int kKvRegCap = 4;
    const bool useRegCache = rowLen <= static_cast<LongType>(blockDim.x) * kKvRegCap;
    float regVal[kKvRegCap];

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const T* inputRow = input + inputOffsets[row];
        int8_t* quantRow = quantized + quantOffsets[row];

        // Pass 1: absmax, NaN-first, on every thread (abs_max_fold.h, positional_reduce.cuh).
        AbsMaxFold<float> threadFold;
        if (useRegCache) {
            int k = 0;
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++k) {
                const float v = static_cast<float>(inputRow[i * inputStride]);
                regVal[k] = v;
                threadFold.offer(v, i);
            }
        } else {
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
                threadFold.offer(static_cast<float>(inputRow[i * inputStride]), i);
            }
        }
        const float rowMax = blockAllMergeAbsMaxFold<float>(threadFold, foldScratch);

        // scale = absMax / FP8_MAX (1 for an all-zero row). It is stored as FLOAT32, so every thread
        // quantizes against the stored value.
        const float rowScale = fp8ScaleFromAbsMax(rowMax, fp8Format);
        if (threadIdx.x == 0) {
            if (scales != nullptr) {
                scales[kvRowScaleOffset(scalesShapeInfo, row)] = rowScale;
            } else {
                // The inline slot starts rowLen bytes into the row, which is not float-aligned in general.
                memcpy(quantRow + rowLen, &rowScale, sizeof(float));
            }
        }

        // Pass 2: the FP8 code of every element / scale (round to nearest even, saturating)
        if (useRegCache) {
            int k = 0;
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++k) {
                quantRow[i * quantStride] = quantizeFp8(regVal[k], rowScale, fp8Format);
            }
        } else {
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
                quantRow[i * quantStride] =
                    quantizeFp8(static_cast<float>(inputRow[i * inputStride]), rowScale, fp8Format);
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// FP8 dequantize: output = decode(code) * scale (the layout of kvCacheDequantizeInt8Kernel)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvCacheDequantizeFp8Kernel(
    const int8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    const float* scales, const LongType* scalesShapeInfo,
    T* output, const LongType* outputOffsets, const LongType outputStride,
    const LongType numRows, const LongType rowLen, const int fp8Format) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const int8_t* quantRow = quantized + quantOffsets[row];
        T* outputRow = output + outputOffsets[row];
        float storedScale = 0.0f;
        if (laneId == 0) {
            if (scales != nullptr) {
                storedScale = scales[kvRowScaleOffset(scalesShapeInfo, row)];
            } else {
                // The inline slot starts rowLen bytes into the row, which is not float-aligned in general.
                memcpy(&storedScale, quantRow + rowLen, sizeof(float));
            }
        }
        storedScale = __shfl_sync(0xffffffffu, storedScale, 0);

        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            outputRow[i * outputStride] =
                static_cast<T>(dequantizeFp8<AccT>(quantRow[i * quantStride], storedScale, fp8Format));
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// INT4 quantize: scale = max(abs(row)) / 7, two values per byte. Element pair (2j, 2j+1) of a row
// packs into byte j of that same row; the row is exactly packedRowLen = ceil(rowLen/2) bytes wide (the compact
// layout of kv_cache_quantize.h), every byte of it written.
// ROW-INLINE: when `scales` is null each quantized row is packedRowLen+4 unit-stride bytes whose trailing 4 hold the
// row's float32 scale, right after the packed bytes. The scale, every element's code and the packing are the shared
// helpers of kv_cache_quantize.h (kvInt4ScaleFromAbsMax, kvQuantizeInt4Value, kvPackInt4) that the CPU path,
// the in-place quantised write and the fused decode readers use, so every writer produces the same bytes.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvCacheQuantizeInt4Kernel(
    const T* input, const LongType* inputOffsets, const LongType inputStride,
    uint8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    float* scales, const LongType* scalesShapeInfo,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;

    __shared__ ::functions::indexreduce::IndexValue<AccT> foldScratch[KVQ_MAX_WARPS];
    const LongType packedRowLen = kvRowCodeBytes(KV_RESOLVED_INT4, rowLen);
    constexpr int kKvRegCap = 4;
    const bool useRegCache = packedRowLen <= static_cast<LongType>(blockDim.x) * kKvRegCap;
    AccT reg0[kKvRegCap];
    AccT reg1[kKvRegCap];

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const T* inputRow = input + inputOffsets[row];
        uint8_t* quantRow = quantized + quantOffsets[row];

        // Pass 1: absmax, NaN-first, on every thread (abs_max_fold.h, positional_reduce.cuh).
        AbsMaxFold<AccT> threadFold;
        if (useRegCache) {
            int k = 0;
            for (LongType j = threadIdx.x; j < packedRowLen; j += blockDim.x, ++k) {
                const LongType i = 2 * j;
                const AccT v0 = static_cast<AccT>(inputRow[i * inputStride]);
                reg0[k] = v0;
                threadFold.offer(v0, i);
                if (i + 1 < rowLen) {
                    const AccT v1 = static_cast<AccT>(inputRow[(i + 1) * inputStride]);
                    reg1[k] = v1;
                    threadFold.offer(v1, i + 1);
                } else {
                    reg1[k] = static_cast<AccT>(0);
                }
            }
        } else {
            for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
                threadFold.offer(static_cast<AccT>(inputRow[i * inputStride]), i);
            }
        }
        const AccT rowMax = blockAllMergeAbsMaxFold<AccT>(threadFold, foldScratch);

        // The scale is stored as FLOAT32, so every thread quantizes against the stored value.
        const float rowScale = kvInt4ScaleFromAbsMax<AccT>(rowMax);
        if (threadIdx.x == 0) {
            if (scales != nullptr) {
                scales[kvRowScaleOffset(scalesShapeInfo, row)] = rowScale;
            } else {
                // The inline slot starts packedRowLen bytes into the row, which is not float-aligned in general.
                memcpy(quantRow + packedRowLen, &rowScale, sizeof(float));
            }
        }
        const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(rowScale);

        // Pass 2: each thread packs whole bytes (low nibble = even element + 8, high = odd + 8); an odd rowLen packs
        // its last element with code 0.
        if (useRegCache) {
            int k = 0;
            for (LongType j = threadIdx.x; j < packedRowLen; j += blockDim.x, ++k) {
                const LongType i = 2 * j;
                const int q0 = kvQuantizeInt4Value<AccT>(reg0[k] * invScale);
                const int q1 = i + 1 < rowLen ? kvQuantizeInt4Value<AccT>(reg1[k] * invScale) : 0;
                quantRow[j * quantStride] = kvPackInt4(q0, q1);
            }
        } else {
            for (LongType j = threadIdx.x; j < packedRowLen; j += blockDim.x) {
                const LongType i = 2 * j;
                const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(inputRow[i * inputStride]) * invScale);
                const int q1 = i + 1 < rowLen
                                   ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(inputRow[(i + 1) * inputStride]) * invScale)
                                   : 0;
                quantRow[j * quantStride] = kvPackInt4(q0, q1);
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// INT4 dequantize: byte j of each row unpacks into elements 2j and 2j+1
// ROW-INLINE: null `scales` = the row's float32 scale is in bytes [packedRowLen, packedRowLen+4) of its unit-stride
// packedRowLen+4 row, as kvCacheQuantizeInt4Kernel writes it (kvCacheDequantize validates that shape). rowLen is the
// OUTPUT's last dimension: an INT4 row does not determine it (an odd rowLen leaves the last byte's high nibble unused).
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvCacheDequantizeInt4Kernel(
    const uint8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    const float* scales, const LongType* scalesShapeInfo,
    T* output, const LongType* outputOffsets, const LongType outputStride,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const LongType packedRowLen = kvRowCodeBytes(KV_RESOLVED_INT4, rowLen);
    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const uint8_t* quantRow = quantized + quantOffsets[row];
        T* outputRow = output + outputOffsets[row];
        float storedScale = 0.0f;
        if (laneId == 0) {
            if (scales != nullptr) {
                storedScale = scales[kvRowScaleOffset(scalesShapeInfo, row)];
            } else {
                // The inline slot starts packedRowLen bytes into the row, which is not float-aligned in general.
                memcpy(&storedScale, quantRow + packedRowLen, sizeof(float));
            }
        }
        storedScale = __shfl_sync(0xffffffffu, storedScale, 0);

        for (LongType j = threadIdx.x; j < packedRowLen; j += blockDim.x) {
            const uint8_t packed = quantRow[j * quantStride];
            const LongType i = 2 * j;
            outputRow[i * outputStride] = static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, false), storedScale));
            if (i + 1 < rowLen) {
                outputRow[(i + 1) * outputStride] =
                    static_cast<T>(kvDequantizeInt4<AccT>(kvUnpackInt4(packed, true), storedScale));
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// NVFP4 (block-16 E2M1 + UE4M3 block scale) quantize & dequantize kernels
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvCacheQuantizeNvfp4Kernel(
    const T* input, const LongType* inputOffsets, const LongType inputStride,
    uint8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    float* scales, const LongType* scalesShapeInfo,
    const LongType numRows, const LongType rowLen) {
    __shared__ ::functions::indexreduce::IndexValue<float> foldScratch[KVQ_MAX_WARPS];
    const LongType packedBytes = kvNvfp4PackedBytes(rowLen);
    const LongType numBlocks = kvNvfp4NumBlocks(rowLen);
    const LongType codeBytes = packedBytes + numBlocks;

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const T* inputRow = input + inputOffsets[row];
        uint8_t* quantRow = quantized + quantOffsets[row];

        AbsMaxFold<float> threadFold;
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            threadFold.offer(static_cast<float>(inputRow[i * inputStride]), i);
        }
        const float rowMax = blockAllMergeAbsMaxFold<float>(threadFold, foldScratch);
        const float rowScale = kvNvfp4RowScaleFromAbsMax(rowMax);
        if (threadIdx.x == 0) {
            if (scales != nullptr) {
                scales[kvRowScaleOffset(scalesShapeInfo, row)] = rowScale;
            } else {
                memcpy(quantRow + codeBytes, &rowScale, sizeof(float));
            }
        }
        for (LongType blk = threadIdx.x; blk < numBlocks; blk += blockDim.x) {
            const LongType bStart = blk * KV_NVFP4_BLOCK_SIZE;
            const LongType bEnd = sd::math::sd_min<LongType>(bStart + KV_NVFP4_BLOCK_SIZE, rowLen);
            AbsMaxFold<float> blkAbsMax;
            for (LongType i = bStart; i < bEnd; ++i) {
                const float v = rowScale == 1.0f
                                    ? static_cast<float>(inputRow[i * inputStride])
                                    : reproducible::divide<float>(static_cast<float>(inputRow[i * inputStride]), rowScale);
                blkAbsMax.offer(v, i - bStart);
            }
            const uint8_t scaleByte = kvNvfp4EncodeBlockScale(blkAbsMax.value());
            quantRow[(packedBytes + blk) * quantStride] = scaleByte;
            const float blkScale = kvNvfp4DecodeBlockScale(scaleByte);
            const float totalScale = rowScale == 1.0f
                                         ? (blkScale == 0.0f ? 1.0f : blkScale)
                                         : reproducible::multiply<float>(rowScale, blkScale == 0.0f ? 1.0f : blkScale);
            for (LongType i = bStart; i < bEnd; i += 2) {
                const uint8_t n0 = kvQuantizeE2m1Nibble(
                    reproducible::divide<float>(static_cast<float>(inputRow[i * inputStride]), totalScale));
                const uint8_t n1 = (i + 1 < bEnd)
                                       ? kvQuantizeE2m1Nibble(reproducible::divide<float>(
                                             static_cast<float>(inputRow[(i + 1) * inputStride]), totalScale))
                                       : 0u;
                quantRow[(i >> 1) * quantStride] = kvPackNvfp4(n0, n1);
            }
        }
    }
}

template <typename T>
SD_KERNEL void kvCacheDequantizeNvfp4Kernel(
    const uint8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    const float* scales, const LongType* scalesShapeInfo,
    T* output, const LongType* outputOffsets, const LongType outputStride,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const LongType packedBytes = kvNvfp4PackedBytes(rowLen);
    const LongType codeBytes = kvRowCodeBytes(KV_RESOLVED_NVFP4, rowLen);

    for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
        const uint8_t* quantRow = quantized + quantOffsets[row];
        T* outputRow = output + outputOffsets[row];
        float storedScale = 1.0f;
        if (laneId == 0) {
            if (scales != nullptr) {
                storedScale = scales[kvRowScaleOffset(scalesShapeInfo, row)];
            } else {
                memcpy(&storedScale, quantRow + codeBytes, sizeof(float));
            }
        }
        storedScale = __shfl_sync(0xffffffffu, storedScale, 0);

        for (LongType j = threadIdx.x; j < packedBytes; j += blockDim.x) {
            const LongType i = 2 * j;
            const uint8_t packed = quantRow[j * quantStride];
            const uint8_t scaleByte = quantRow[(packedBytes + (i >> 4)) * quantStride];
            float evenVal = 0.0f;
            float oddVal = 0.0f;
            kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
            outputRow[i * outputStride] = static_cast<T>(
                storedScale == 1.0f
                    ? static_cast<AccT>(evenVal)
                    : reproducible::multiply<AccT>(static_cast<AccT>(evenVal), static_cast<AccT>(storedScale)));
            if (i + 1 < rowLen) {
                outputRow[(i + 1) * outputStride] = static_cast<T>(
                    storedScale == 1.0f
                        ? static_cast<AccT>(oddVal)
                        : reproducible::multiply<AccT>(static_cast<AccT>(oddVal), static_cast<AccT>(storedScale)));
            }
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Launchers
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void kvCacheQuantizeLauncher(const dim3& launchDims, const cudaStream_t* stream, const KVQuantFormat format,
                                    const void* vInput, const LongType* inputOffsets, const LongType inputStride,
                                    void* vQuantized, const LongType* quantOffsets, const LongType quantStride,
                                    float* scales, const LongType* scalesShapeInfo,
                                    const LongType numRows, const LongType rowLen) {
    auto input = reinterpret_cast<const T*>(vInput);
    if (format == KVQuantFormat::NVFP4) {
        kvCacheQuantizeNvfp4Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            input, inputOffsets, inputStride, reinterpret_cast<uint8_t*>(vQuantized), quantOffsets, quantStride,
            scales, scalesShapeInfo, numRows, rowLen);
    } else if (format == KVQuantFormat::INT4) {
        kvCacheQuantizeInt4Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            input, inputOffsets, inputStride, reinterpret_cast<uint8_t*>(vQuantized), quantOffsets, quantStride,
            scales, scalesShapeInfo, numRows, rowLen);
    } else if (format == KVQuantFormat::FP8_E4M3 || format == KVQuantFormat::FP8_E5M2) {
        const int fp8Format =
            format == KVQuantFormat::FP8_E5M2 ? FP8_QUANT_FORMAT_E5M2 : FP8_QUANT_FORMAT_E4M3;
        kvCacheQuantizeFp8Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            input, inputOffsets, inputStride, reinterpret_cast<int8_t*>(vQuantized), quantOffsets, quantStride,
            scales, scalesShapeInfo, numRows, rowLen, fp8Format);
    } else {
        kvCacheQuantizeInt8Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            input, inputOffsets, inputStride, reinterpret_cast<int8_t*>(vQuantized), quantOffsets, quantStride,
            scales, scalesShapeInfo, numRows, rowLen);
    }
}

template <typename T>
SD_KERNEL void kvCacheDequantizeMxfp8Kernel(
    const uint8_t* quantized, const LongType* quantOffsets, const LongType quantStride,
    const float* scales, const LongType* scalesShapeInfo,
    T* output, const LongType* outputOffsets, const LongType outputStride,
    const LongType numRows, const LongType rowLen) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType blocksPerRow = kvMxfp8NumBlocks(rowLen);
    if (blocksPerRow <= 0 || numRows <= 0) return;
    const LongType totalBlocks = numRows * blocksPerRow;
    const int warpInBlock = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const int warpsPerBlock = static_cast<int>(blockDim.x) >> 5;
    const LongType gridWarpStride = static_cast<LongType>(gridDim.x) * static_cast<LongType>(warpsPerBlock);
    const LongType startBlock = static_cast<LongType>(blockIdx.x) * static_cast<LongType>(warpsPerBlock) + warpInBlock;
    const LongType codeBytes = blocksPerRow * KV_MXFP8_BLOCK_BYTES;

    for (LongType flatBlock = startBlock; flatBlock < totalBlocks; flatBlock += gridWarpStride) {
        const LongType row = flatBlock / blocksPerRow;
        const LongType blk = flatBlock - row * blocksPerRow;
        const LongType elemIdx = blk * KV_MXFP8_BLOCK_SIZE + static_cast<LongType>(laneId);
        if (elemIdx >= rowLen) continue;

        const uint8_t* quantRow = quantized + quantOffsets[row];
        T* outRow = output + outputOffsets[row];
        const LongType blkByteBase = blk * KV_MXFP8_BLOCK_BYTES;

        const uint8_t ue8m0 = (quantStride == 1)
            ? __ldg(quantRow + blkByteBase)
            : quantRow[blkByteBase * quantStride];
        const uint8_t e4m3Byte = (quantStride == 1)
            ? __ldg(quantRow + blkByteBase + 1 + laneId)
            : quantRow[(blkByteBase + 1 + laneId) * quantStride];

        float rowScale = 1.0f;
        if (scales == nullptr) {
            memcpy(&rowScale, quantRow + codeBytes, sizeof(float));
        } else {
            rowScale = scales[kvRowScaleOffset(scalesShapeInfo, row)];
        }

        const float blockScale = kvDecodeUe8m0Scale(ue8m0);
        const float decoded = kvDecodeSignedE4m3fn(e4m3Byte) * blockScale;
        const AccT finalVal = rowScale == 1.0f
            ? static_cast<AccT>(decoded)
            : reproducible::multiply<AccT>(static_cast<AccT>(decoded), static_cast<AccT>(rowScale));
        outRow[elemIdx * outputStride] = static_cast<T>(finalVal);
    }
}

template <typename T>
static void kvCacheDequantizeLauncher(const dim3& launchDims, const cudaStream_t* stream, const KVQuantFormat format,
                                      const void* vQuantized, const LongType* quantOffsets, const LongType quantStride,
                                      const float* scales, const LongType* scalesShapeInfo,
                                      void* vOutput, const LongType* outputOffsets, const LongType outputStride,
                                      const LongType numRows, const LongType rowLen) {
    auto output = reinterpret_cast<T*>(vOutput);
    if (format == KVQuantFormat::MXFP8) {
        const LongType blocksPerRow = kvMxfp8NumBlocks(rowLen);
        const LongType totalBlocks = numRows * blocksPerRow;
        constexpr unsigned int kThreads = 256u;
        constexpr LongType kWarpsPerCta = 8;
        const LongType rawGrid = (totalBlocks + kWarpsPerCta - 1) / kWarpsPerCta;
        const unsigned int gridX = static_cast<unsigned int>(rawGrid > 65535 ? 65535 : (rawGrid < 1 ? 1 : rawGrid));
        kvCacheDequantizeMxfp8Kernel<T><<<gridX, kThreads, 0, *stream>>>(
            reinterpret_cast<const uint8_t*>(vQuantized), quantOffsets, quantStride, scales, scalesShapeInfo,
            output, outputOffsets, outputStride, numRows, rowLen);
    } else if (format == KVQuantFormat::NVFP4) {
        kvCacheDequantizeNvfp4Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            reinterpret_cast<const uint8_t*>(vQuantized), quantOffsets, quantStride, scales, scalesShapeInfo,
            output, outputOffsets, outputStride, numRows, rowLen);
    } else if (format == KVQuantFormat::INT4) {
        kvCacheDequantizeInt4Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            reinterpret_cast<const uint8_t*>(vQuantized), quantOffsets, quantStride, scales, scalesShapeInfo,
            output, outputOffsets, outputStride, numRows, rowLen);
    } else if (format == KVQuantFormat::FP8_E4M3 || format == KVQuantFormat::FP8_E5M2) {
        const int fp8Format =
            format == KVQuantFormat::FP8_E5M2 ? FP8_QUANT_FORMAT_E5M2 : FP8_QUANT_FORMAT_E4M3;
        kvCacheDequantizeFp8Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            reinterpret_cast<const int8_t*>(vQuantized), quantOffsets, quantStride, scales, scalesShapeInfo,
            output, outputOffsets, outputStride, numRows, rowLen, fp8Format);
    } else {
        kvCacheDequantizeInt8Kernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
            reinterpret_cast<const int8_t*>(vQuantized), quantOffsets, quantStride, scales, scalesShapeInfo,
            output, outputOffsets, outputStride, numRows, rowLen);
    }
}

static void validateKvQuantFormat(const KVQuantFormat format, const char* message) {
    if (format != KVQuantFormat::INT8 && format != KVQuantFormat::FP8_E4M3 &&
        format != KVQuantFormat::FP8_E5M2 && format != KVQuantFormat::INT4 &&
        format != KVQuantFormat::NVFP4) {
        THROW_EXCEPTION(message);
    }
}

static void validateKvDequantFormat(const KVQuantFormat format, const char* message) {
    if (format == KVQuantFormat::MXFP8) return;
    validateKvQuantFormat(format, message);
}

//////////////////////////////////////////////////////////////////////////////
// Public interface: kvCacheQuantize
//////////////////////////////////////////////////////////////////////////////
void kvCacheQuantize(NDArray* input, NDArray* quantized, NDArray* scales,
                     int quantFormat, LaunchContext* context) {
    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();
    const auto format = static_cast<KVQuantFormat>(quantFormat);
    validateKvQuantFormat(format, "kvCacheQuantize: unsupported quantization format");

    // ADR 0107 V2 ROW-INLINE: when scales is null, `quantized` is a row-inline tensor whose last
    // dimension is kvQuantizedRowWidth(...) — each row holds its code bytes (rowLen INT8 / FP8 codes, or for INT4 the
    // compact ceil(rowLen/2) packed bytes) followed by that row's float32 scale. The scale rides INSIDE the logical
    // tensor so DSP staging/copies preserve it.
    const bool inlineScale = (scales == nullptr);

    // No rows (or only empty rows) to quantize.
    if (input->lengthOf() == 0) return;

    const LongType rowLen = input->sizeAt(-1);
    auto inRows = kvRows(input);
    auto quantRows = kvRows(quantized);
    const LongType numRows = inRows->numberOfTads();

    if (inlineScale) {
        NDArray::prepareSpecialUse({quantized}, {input});
    } else {
        NDArray::prepareSpecialUse({quantized, scales}, {input});
    }

    const dim3 launchDims = getKvCacheQuantizeDims(numRows, rowLen);
    float* scalesBuf = inlineScale ? nullptr : reinterpret_cast<float*>(scales->specialBuffer());
    const LongType* scalesShapeInfo = inlineScale ? nullptr : scales->specialShapeInfo();

    cudaStream_t* stream = context->getCudaStream();
    BUILD_SINGLE_SELECTOR(input->dataType(), kvCacheQuantizeLauncher,
                          (launchDims, stream, format,
                           input->specialBuffer(), inRows->specialOffsets(), input->strideAt(-1),
                           quantized->specialBuffer(), quantRows->specialOffsets(), quantized->strideAt(-1),
                           scalesBuf, scalesShapeInfo, numRows, rowLen),
                          SD_FLOAT_TYPES);

    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("kvCacheQuantize failed");
    if (inlineScale) {
        NDArray::registerSpecialUse({quantized}, {input});
    } else {
        NDArray::registerSpecialUse({quantized, scales}, {input});
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public interface: kvCacheDequantize
//////////////////////////////////////////////////////////////////////////////
void kvCacheDequantize(NDArray* quantized, NDArray* scales, NDArray* output,
                       int quantFormat, LaunchContext* context) {
    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();
    const auto format = static_cast<KVQuantFormat>(quantFormat);
    validateKvDequantFormat(format, "kvCacheDequantize: unsupported quantization format");

    // ADR 0107 V2 ROW-INLINE: null scales = each quantized row carries its float32 scale right after its code bytes
    // (same contract as the CPU helper, see kv_cache_quantize.h: the quantized last dim is kvQuantizedRowWidth of the
    // output's rowLen, ceil(rowLen / 2) (+4) for INT4, ceil(rowLen / 32) * 33 for MXFP8).
    const bool inlineScale = (scales == nullptr);
    kvValidateDequantizeShapes(quantized, scales, output, kvResolveDequantFormat(quantFormat, "kvCacheDequantize"));

    if (output->lengthOf() == 0) return;

    const LongType rowLen = output->sizeAt(-1);
    auto quantRows = kvRows(quantized);
    auto outRows = kvRows(output);
    const LongType numRows = outRows->numberOfTads();

    if (inlineScale) {
        NDArray::prepareSpecialUse({output}, {quantized});
    } else {
        NDArray::prepareSpecialUse({output}, {quantized, scales});
    }

    const dim3 launchDims = getKvCacheQuantizeDims(numRows, rowLen);
    const float* scalesBuf = inlineScale ? nullptr : reinterpret_cast<const float*>(scales->specialBuffer());
    const LongType* scalesShapeInfo = inlineScale ? nullptr : scales->specialShapeInfo();
    cudaStream_t* stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(output->dataType(), kvCacheDequantizeLauncher,
                          (launchDims, stream, format,
                           quantized->specialBuffer(), quantRows->specialOffsets(), quantized->strideAt(-1),
                           scalesBuf, scalesShapeInfo,
                           output->specialBuffer(), outRows->specialOffsets(), output->strideAt(-1),
                           numRows, rowLen),
                          SD_FLOAT_TYPES);

    // Capture-aware: the dequantize also runs inside the INT8 attention route, which may be captured.
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("kvCacheDequantize failed");
    if (inlineScale) {
        NDArray::registerSpecialUse({output}, {quantized});
    } else {
        NDArray::registerSpecialUse({output}, {quantized, scales});
    }
}


//////////////////////////////////////////////////////////////////////////////
// V2: kvInPlaceWriteQuantisedBSHDKernel
//
// One block per (batch, window row, kvHead) triple.  Within each block:
//   1. Block absmax reduction over headDim elements in AccT (pass 1).
//   2. Thread 0 stores the FLOAT32 row scale and broadcasts invScale through shared memory.
//   3. INT8 scatter write to quantCache[b, cachePos + w, kvHead, :] (pass 2).
//
// newKv keeps the model dtype T; every operand is addressed through its own strides. A window of W >= 1 rows
// (W = 1 for a plain decode step, K + 1 for a speculative verify window) is written in one launch: window row w lands
// at cachePos + w and is quantized on its own, so it is byte-identical to the same row of kv_cache_quantize.
//
// CUDA-graph safe:
//   - cachePos is read from a device-side LongType pointer at kernel runtime.
//   - No cudaMalloc / dynamic allocation.
//   - All output addresses are fixed pre-allocated buffers.
//   - Per-row block reduction with NO cross-row atomics; every block owns the bytes of exactly one cache row.
//////////////////////////////////////////////////////////////////////////////
// ADR 0107 V2 ROW-INLINE: when `scaleCache` is null the cache is a row-inline tensor
// [batch, maxKvLen, kvHeads, headDim+4] — each unit-stride row holds headDim int8 values followed
// by that row's float32 scale (written at dstRow+headDim). When `scaleCache` is non-null (legacy
// separate-scale mode), the cache last dim is headDim and the scale goes to
// scaleCache[batch, cachePos + w, kvHead].
template <typename T>
SD_KERNEL void kvInPlaceWriteQuantisedBSHDKernel(
    const T* newKv,                 // [batch, W, kvHeads, headDim]
    int8_t* quantCache,             // [batch, maxKvLen, kvHeads, headDim(+4)]
    float* scaleCache,              // [batch, maxKvLen, kvHeads] or null (row-inline)
    const LongType* cachePosPtr,
    const LongType cachePosBatchStride,
    const LongType batch,
    const KvWindow kvWindow,
    const LongType kvHeads,
    const LongType headDim,
    const LongType nkStride0, const LongType nkStride1, const LongType nkStride2, const LongType nkStride3,
    const LongType qcStride0, const LongType qcStride1, const LongType qcStride2, const LongType qcStride3,
    const LongType scStride0, const LongType scStride1, const LongType scStride2,
    int32_t* status) {
    using AccT = typename simdOps::AggregateType<T>::type;

    // Grid: (blockIdx.x = kvHead, blockIdx.y = batch, blockIdx.z = window row)
    const LongType kvHead   = blockIdx.x;
    const LongType batchIdx = blockIdx.y;
    const LongType w        = blockIdx.z;

    // Whole-window admission: every batch lane's [windowStart, windowStart + window) must fit the cache, or no row
    // is written and block (0, 0, 0) records the refusal.
    if (cachePosBatchStride == 0) {
        const LongType ws = *cachePosPtr;
        if (!kvWindow.admits(ws)) {
            if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType ws = cachePosPtr[bb * cachePosBatchStride];
            if (!kvWindow.admits(ws)) {
                if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
                }
                return;
            }
        }
    }
    const LongType window = kvWindow.rows;
    // A call without rows (or with empty rows) launches one block, for the check above, and writes nothing.
    if (batchIdx >= batch || kvHead >= kvHeads || w >= window || headDim == 0) return;

    // Window row w lands at windowStart + w, inside the cache by the admission above.
    const LongType windowStart = cachePosPtr[batchIdx * cachePosBatchStride];
    const LongType cachePos = windowStart + w;

    __shared__ ::functions::indexreduce::IndexValue<AccT> foldScratch[KVQ_MAX_WARPS];
    __shared__ AccT invScale;

    // Source row: newKv[batchIdx, w, kvHead, :]
    const T* srcRow = newKv + batchIdx * nkStride0 + w * nkStride1 + kvHead * nkStride2;
    // Destination row: quantCache[batchIdx, cachePos, kvHead, :]
    int8_t* dstRow = quantCache + batchIdx * qcStride0 + cachePos * qcStride1 + kvHead * qcStride2;

    // Pass 1: absmax over headDim, NaN-first (abs_max_fold.h, positional_reduce.cuh); every thread holds it, thread 0
    // uses it.
    AbsMaxFold<AccT> threadFold;
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        threadFold.offer(static_cast<AccT>(srcRow[i * nkStride3]), i);
    }
    const AccT rowMax = blockAllMergeAbsMaxFold<AccT>(threadFold, foldScratch);

    if (threadIdx.x == 0) {
        // The scale is stored as FLOAT32, so quantize against the stored value.
        float rowScale = static_cast<float>(rowMax / static_cast<AccT>(127));
        if (rowScale == 0.0f) rowScale = 1.0f;
        if (scaleCache != nullptr) {
            scaleCache[batchIdx * scStride0 + cachePos * scStride1 + kvHead * scStride2] = rowScale;
        } else {
            // The inline slot starts headDim bytes into the row, which is not float-aligned in general.
            memcpy(dstRow + headDim, &rowScale, sizeof(float));
        }
        invScale = static_cast<AccT>(1) / static_cast<AccT>(rowScale);
    }
    __syncthreads();

    // Pass 2: quantize + scatter
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        AccT v = static_cast<AccT>(srcRow[i * nkStride3]) * invScale;
        v = sd::math::sd_max<AccT>(static_cast<AccT>(-127), sd::math::sd_min<AccT>(static_cast<AccT>(127), v));
        dstRow[i * qcStride3] = sd::sd_cast<AccT, int8_t>(sd::math::sd_rint<AccT, AccT>(v));
    }
}

template <typename T>
static void kvInPlaceWriteQuantisedBSHDLauncher(const dim3& grid, const int threads, const cudaStream_t* stream,
                                                NDArray* newKv, NDArray* quantCache, NDArray* scaleCache,
                                                const void* cachePosPtr, const LongType cachePosBatchStride,
                                                const KvWindow& kvWindow, int32_t* status) {
    const bool inlineScale = (scaleCache == nullptr);
    kvInPlaceWriteQuantisedBSHDKernel<T><<<grid, threads, 0, *stream>>>(
        reinterpret_cast<const T*>(newKv->specialBuffer()),
        reinterpret_cast<int8_t*>(quantCache->specialBuffer()),
        inlineScale ? nullptr : reinterpret_cast<float*>(scaleCache->specialBuffer()),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        newKv->sizeAt(0), kvWindow, newKv->sizeAt(2), newKv->sizeAt(3),
        newKv->strideAt(0), newKv->strideAt(1), newKv->strideAt(2), newKv->strideAt(3),
        quantCache->strideAt(0), quantCache->strideAt(1), quantCache->strideAt(2), quantCache->strideAt(3),
        inlineScale ? 0 : scaleCache->strideAt(0),
        inlineScale ? 0 : scaleCache->strideAt(1),
        inlineScale ? 0 : scaleCache->strideAt(2),
        status);
}

//////////////////////////////////////////////////////////////////////////////
// V2: kvInPlaceWriteQuantisedFp8BSHDKernel — the FP8 twin of kvInPlaceWriteQuantisedBSHDKernel
//
// Same grid (blockIdx.x = kvHead, blockIdx.y = batch, blockIdx.z = window row), layout (row-inline or separate
// scales), device-side cache position and capture safety. The row's codes are the FP8 codes of per_token_quant.h in
// FLOAT32 whatever T is (the scale is stored FLOAT32): absmax (NaN-first, abs_max_fold.h), scale = absmax / FP8_MAX
// (1 for an all-zero row), then the round-to-nearest-even saturating FP8 byte of every element / scale. They are the
// same functions kvCacheQuantizeFp8Kernel and the CPU helpers use, so a row's bytes and scale equal kv_cache_quantize's.
// A separate kernel keeps the INT8 kernel (AccT scratch and arithmetic) untouched.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvInPlaceWriteQuantisedFp8BSHDKernel(
    const T* newKv,                 // [batch, W, kvHeads, headDim]
    int8_t* quantCache,             // [batch, maxKvLen, kvHeads, headDim(+4)]
    float* scaleCache,              // [batch, maxKvLen, kvHeads] or null (row-inline)
    const LongType* cachePosPtr,
    const LongType cachePosBatchStride,
    const LongType batch,
    const KvWindow kvWindow,
    const LongType kvHeads,
    const LongType headDim,
    const LongType nkStride0, const LongType nkStride1, const LongType nkStride2, const LongType nkStride3,
    const LongType qcStride0, const LongType qcStride1, const LongType qcStride2, const LongType qcStride3,
    const LongType scStride0, const LongType scStride1, const LongType scStride2,
    const int fp8Format, int32_t* status) {
    const LongType kvHead   = blockIdx.x;
    const LongType batchIdx = blockIdx.y;
    const LongType w        = blockIdx.z;

    if (cachePosBatchStride == 0) {
        const LongType ws = *cachePosPtr;
        if (!kvWindow.admits(ws)) {
            if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType ws = cachePosPtr[bb * cachePosBatchStride];
            if (!kvWindow.admits(ws)) {
                if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
                }
                return;
            }
        }
    }
    const LongType window = kvWindow.rows;
    if (batchIdx >= batch || kvHead >= kvHeads || w >= window || headDim == 0) return;

    const LongType windowStart = cachePosPtr[batchIdx * cachePosBatchStride];
    const LongType cachePos = windowStart + w;

    __shared__ ::functions::indexreduce::IndexValue<float> foldScratch[KVQ_MAX_WARPS];

    const T* srcRow = newKv + batchIdx * nkStride0 + w * nkStride1 + kvHead * nkStride2;
    int8_t* dstRow = quantCache + batchIdx * qcStride0 + cachePos * qcStride1 + kvHead * qcStride2;

    // Pass 1: absmax, NaN-first, on every thread (abs_max_fold.h, positional_reduce.cuh).
    AbsMaxFold<float> threadFold;
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        threadFold.offer(static_cast<float>(srcRow[i * nkStride3]), i);
    }
    const float rowMax = blockAllMergeAbsMaxFold<float>(threadFold, foldScratch);

    // scale = absMax / FP8_MAX (1 for an all-zero row). It is stored as FLOAT32, so every thread quantizes
    // against the stored value.
    const float rowScale = fp8ScaleFromAbsMax(rowMax, fp8Format);
    if (threadIdx.x == 0) {
        if (scaleCache != nullptr) {
            scaleCache[batchIdx * scStride0 + cachePos * scStride1 + kvHead * scStride2] = rowScale;
        } else {
            // The inline slot starts headDim bytes into the row, which is not float-aligned in general.
            memcpy(dstRow + headDim, &rowScale, sizeof(float));
        }
    }

    // Pass 2: the FP8 code of every element / scale (round to nearest even, saturating)
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        dstRow[i * qcStride3] = quantizeFp8(static_cast<float>(srcRow[i * nkStride3]), rowScale, fp8Format);
    }
}

template <typename T>
static void kvInPlaceWriteQuantisedFp8BSHDLauncher(const dim3& grid, const int threads, const cudaStream_t* stream,
                                                   NDArray* newKv, NDArray* quantCache, NDArray* scaleCache,
                                                   const void* cachePosPtr, const LongType cachePosBatchStride,
                                                   const int fp8Format, const KvWindow& kvWindow, int32_t* status) {
    const bool inlineScale = (scaleCache == nullptr);
    kvInPlaceWriteQuantisedFp8BSHDKernel<T><<<grid, threads, 0, *stream>>>(
        reinterpret_cast<const T*>(newKv->specialBuffer()),
        reinterpret_cast<int8_t*>(quantCache->specialBuffer()),
        inlineScale ? nullptr : reinterpret_cast<float*>(scaleCache->specialBuffer()),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        newKv->sizeAt(0), kvWindow, newKv->sizeAt(2), newKv->sizeAt(3),
        newKv->strideAt(0), newKv->strideAt(1), newKv->strideAt(2), newKv->strideAt(3),
        quantCache->strideAt(0), quantCache->strideAt(1), quantCache->strideAt(2), quantCache->strideAt(3),
        inlineScale ? 0 : scaleCache->strideAt(0),
        inlineScale ? 0 : scaleCache->strideAt(1),
        inlineScale ? 0 : scaleCache->strideAt(2),
        fp8Format, status);
}

//////////////////////////////////////////////////////////////////////////////
// V2: kvInPlaceWriteQuantisedInt4BSHDKernel — the INT4 twin of kvInPlaceWriteQuantisedBSHDKernel
//
// Same grid (blockIdx.x = kvHead, blockIdx.y = batch, blockIdx.z = window row), layout (row-inline or separate
// scales), device-side cache position and capture safety. The row's bytes are those of kvCacheQuantizeInt4Kernel:
// scale = absmax / 7 (kvInt4ScaleFromAbsMax, FLOAT32 whatever T is), the codes of kvQuantizeInt4Value in AccT, element
// pair (2j, 2j+1) packed into byte j by kvPackInt4 into the compact ceil(headDim/2)-byte row (the row-inline scale
// right after it). They are the shared helpers of kv_cache_quantize.h that the CPU path and the other kernels use, so
// a row's bytes and scale equal kv_cache_quantize's. Each thread writes whole bytes; a separate kernel keeps the INT8
// and FP8 kernels untouched.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void kvInPlaceWriteQuantisedInt4BSHDKernel(
    const T* newKv,                 // [batch, W, kvHeads, headDim]
    uint8_t* quantCache,            // [batch, maxKvLen, kvHeads, ceil(headDim/2)(+4)] packed nibbles
    float* scaleCache,              // [batch, maxKvLen, kvHeads] or null (row-inline)
    const LongType* cachePosPtr,
    const LongType cachePosBatchStride,
    const LongType batch,
    const KvWindow kvWindow,
    const LongType kvHeads,
    const LongType headDim,
    const LongType nkStride0, const LongType nkStride1, const LongType nkStride2, const LongType nkStride3,
    const LongType qcStride0, const LongType qcStride1, const LongType qcStride2, const LongType qcStride3,
    const LongType scStride0, const LongType scStride1, const LongType scStride2,
    int32_t* status) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType kvHead   = blockIdx.x;
    const LongType batchIdx = blockIdx.y;
    const LongType w        = blockIdx.z;

    if (cachePosBatchStride == 0) {
        const LongType ws = *cachePosPtr;
        if (!kvWindow.admits(ws)) {
            if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType ws = cachePosPtr[bb * cachePosBatchStride];
            if (!kvWindow.admits(ws)) {
                if (kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
                }
                return;
            }
        }
    }
    const LongType window = kvWindow.rows;
    if (batchIdx >= batch || kvHead >= kvHeads || w >= window || headDim == 0) return;

    const LongType windowStart = cachePosPtr[batchIdx * cachePosBatchStride];
    const LongType cachePos = windowStart + w;

    __shared__ ::functions::indexreduce::IndexValue<AccT> foldScratch[KVQ_MAX_WARPS];

    const T* srcRow = newKv + batchIdx * nkStride0 + w * nkStride1 + kvHead * nkStride2;
    uint8_t* dstRow = quantCache + batchIdx * qcStride0 + cachePos * qcStride1 + kvHead * qcStride2;
    const LongType packedRowLen = kvRowCodeBytes(KV_RESOLVED_INT4, headDim);

    // Pass 1: absmax, NaN-first, on every thread (abs_max_fold.h, positional_reduce.cuh).
    AbsMaxFold<AccT> threadFold;
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        threadFold.offer(static_cast<AccT>(srcRow[i * nkStride3]), i);
    }
    const AccT rowMax = blockAllMergeAbsMaxFold<AccT>(threadFold, foldScratch);

    // The scale is stored as FLOAT32, so every thread quantizes against the stored value.
    const float rowScale = kvInt4ScaleFromAbsMax<AccT>(rowMax);
    if (threadIdx.x == 0) {
        if (scaleCache != nullptr) {
            scaleCache[batchIdx * scStride0 + cachePos * scStride1 + kvHead * scStride2] = rowScale;
        } else {
            // The inline slot starts packedRowLen bytes into the row, which is not float-aligned in general.
            memcpy(dstRow + packedRowLen, &rowScale, sizeof(float));
        }
    }
    const AccT invScale = static_cast<AccT>(1) / static_cast<AccT>(rowScale);

    // Pass 2: each thread packs whole bytes (low nibble = even element + 8, high = odd + 8); an odd headDim packs its
    // last element with code 0.
    for (LongType j = threadIdx.x; j < packedRowLen; j += blockDim.x) {
        const LongType i = 2 * j;
        const int q0 = kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[i * nkStride3]) * invScale);
        const int q1 = i + 1 < headDim
                           ? kvQuantizeInt4Value<AccT>(static_cast<AccT>(srcRow[(i + 1) * nkStride3]) * invScale)
                           : 0;
        dstRow[j * qcStride3] = kvPackInt4(q0, q1);
    }
}

template <typename T>
static void kvInPlaceWriteQuantisedInt4BSHDLauncher(const dim3& grid, const int threads, const cudaStream_t* stream,
                                                    NDArray* newKv, NDArray* quantCache, NDArray* scaleCache,
                                                    const void* cachePosPtr, const LongType cachePosBatchStride,
                                                    const KvWindow& kvWindow, int32_t* status) {
    const bool inlineScale = (scaleCache == nullptr);
    kvInPlaceWriteQuantisedInt4BSHDKernel<T><<<grid, threads, 0, *stream>>>(
        reinterpret_cast<const T*>(newKv->specialBuffer()),
        reinterpret_cast<uint8_t*>(quantCache->specialBuffer()),
        inlineScale ? nullptr : reinterpret_cast<float*>(scaleCache->specialBuffer()),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        newKv->sizeAt(0), kvWindow, newKv->sizeAt(2), newKv->sizeAt(3),
        newKv->strideAt(0), newKv->strideAt(1), newKv->strideAt(2), newKv->strideAt(3),
        quantCache->strideAt(0), quantCache->strideAt(1), quantCache->strideAt(2), quantCache->strideAt(3),
        inlineScale ? 0 : scaleCache->strideAt(0),
        inlineScale ? 0 : scaleCache->strideAt(1),
        inlineScale ? 0 : scaleCache->strideAt(2),
        status);
}

template <typename T>
SD_KERNEL void kvInPlaceWriteQuantisedNvfp4BSHDKernel(
    const T* newKv,
    uint8_t* quantCache,
    float* scaleCache,
    const LongType* cachePosPtr,
    const LongType cachePosBatchStride,
    const LongType batch,
    const KvWindow kvWindow,
    const LongType kvHeads,
    const LongType headDim,
    const LongType nkStride0, const LongType nkStride1, const LongType nkStride2, const LongType nkStride3,
    const LongType qcStride0, const LongType qcStride1, const LongType qcStride2, const LongType qcStride3,
    const LongType scStride0, const LongType scStride1, const LongType scStride2,
    int32_t* status) {
    const LongType kvHead = blockIdx.x;
    const LongType batchIdx = blockIdx.y;
    const LongType w = blockIdx.z;

    if (cachePosBatchStride == 0) {
        const LongType ws = *cachePosPtr;
        if (!kvWindow.admits(ws)) {
            if (status != nullptr && kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType ws = cachePosPtr[bb * cachePosBatchStride];
            if (!kvWindow.admits(ws)) {
                if (status != nullptr && kvHead == 0 && batchIdx == 0 && w == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, kvWindow.code, ws, kvWindow.maxStart());
                }
                return;
            }
        }
    }
    if (kvHead >= kvHeads || batchIdx >= batch || w >= kvWindow.rows || headDim == 0) return;
    const LongType basePos = cachePosPtr[batchIdx * cachePosBatchStride];
    const LongType cachePos = basePos + w;

    __shared__ ::functions::indexreduce::IndexValue<float> foldScratch[KVQ_MAX_WARPS];
    const T* srcRow = newKv + batchIdx * nkStride0 + w * nkStride1 + kvHead * nkStride2;
    uint8_t* dstRow = quantCache + batchIdx * qcStride0 + cachePos * qcStride1 + kvHead * qcStride2;
    const LongType packedBytes = kvNvfp4PackedBytes(headDim);
    const LongType numBlocks = kvNvfp4NumBlocks(headDim);
    const LongType codeBytes = packedBytes + numBlocks;

    AbsMaxFold<float> threadFold;
    for (LongType i = threadIdx.x; i < headDim; i += blockDim.x) {
        threadFold.offer(static_cast<float>(srcRow[i * nkStride3]), i);
    }
    const float rowMax = blockAllMergeAbsMaxFold<float>(threadFold, foldScratch);
    const float rowScale = kvNvfp4RowScaleFromAbsMax(rowMax);
    if (threadIdx.x == 0) {
        if (scaleCache != nullptr) {
            scaleCache[batchIdx * scStride0 + cachePos * scStride1 + kvHead * scStride2] = rowScale;
        } else {
            memcpy(dstRow + codeBytes, &rowScale, sizeof(float));
        }
    }
    for (LongType blk = threadIdx.x; blk < numBlocks; blk += blockDim.x) {
        const LongType bStart = blk * KV_NVFP4_BLOCK_SIZE;
        const LongType bEnd = sd::math::sd_min<LongType>(bStart + KV_NVFP4_BLOCK_SIZE, headDim);
        AbsMaxFold<float> blkAbsMax;
        for (LongType i = bStart; i < bEnd; ++i) {
            const float v = rowScale == 1.0f
                                ? static_cast<float>(srcRow[i * nkStride3])
                                : reproducible::divide<float>(static_cast<float>(srcRow[i * nkStride3]), rowScale);
            blkAbsMax.offer(v, i - bStart);
        }
        const uint8_t scaleByte = kvNvfp4EncodeBlockScale(blkAbsMax.value());
        dstRow[(packedBytes + blk) * qcStride3] = scaleByte;
        const float blkScale = kvNvfp4DecodeBlockScale(scaleByte);
        const float totalScale = rowScale == 1.0f
                                     ? (blkScale == 0.0f ? 1.0f : blkScale)
                                     : reproducible::multiply<float>(rowScale, blkScale == 0.0f ? 1.0f : blkScale);
        for (LongType i = bStart; i < bEnd; i += 2) {
            const uint8_t n0 = kvQuantizeE2m1Nibble(
                reproducible::divide<float>(static_cast<float>(srcRow[i * nkStride3]), totalScale));
            const uint8_t n1 = (i + 1 < bEnd)
                                   ? kvQuantizeE2m1Nibble(reproducible::divide<float>(
                                         static_cast<float>(srcRow[(i + 1) * nkStride3]), totalScale))
                                   : 0u;
            dstRow[(i >> 1) * qcStride3] = kvPackNvfp4(n0, n1);
        }
    }
}

template <typename T>
static void kvInPlaceWriteQuantisedNvfp4BSHDLauncher(const dim3& grid, const int threads, const cudaStream_t* stream,
                                                     NDArray* newKv, NDArray* quantCache, NDArray* scaleCache,
                                                     const void* cachePosPtr, const LongType cachePosBatchStride,
                                                     const KvWindow& kvWindow, int32_t* status) {
    const bool inlineScale = (scaleCache == nullptr);
    kvInPlaceWriteQuantisedNvfp4BSHDKernel<T><<<grid, threads, 0, *stream>>>(
        reinterpret_cast<const T*>(newKv->specialBuffer()),
        reinterpret_cast<uint8_t*>(quantCache->specialBuffer()),
        inlineScale ? nullptr : reinterpret_cast<float*>(scaleCache->specialBuffer()),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        newKv->sizeAt(0), kvWindow, newKv->sizeAt(2), newKv->sizeAt(3),
        newKv->strideAt(0), newKv->strideAt(1), newKv->strideAt(2), newKv->strideAt(3),
        quantCache->strideAt(0), quantCache->strideAt(1), quantCache->strideAt(2), quantCache->strideAt(3),
        inlineScale ? 0 : scaleCache->strideAt(0),
        inlineScale ? 0 : scaleCache->strideAt(1),
        inlineScale ? 0 : scaleCache->strideAt(2),
        status);
}

//////////////////////////////////////////////////////////////////////////////
// Public: kvInPlaceWriteQuantisedBSHD (CUDA)
//////////////////////////////////////////////////////////////////////////////
void kvInPlaceWriteQuantisedBSHD(
    NDArray* quantCache,
    NDArray* scaleCache,
    NDArray* newKv,
    const void* cachePosPtr,
    LaunchContext* context,
    int quantFormat,
    LongType cachePosBatchStride) {

    // The header defaults nothing for the context, but a caller may pass none: resolve it, never dereference a null
    // stream.
    if (context == nullptr) context = LaunchContext::defaultContext();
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

    // ADR 0107 V2 ROW-INLINE: null scaleCache → each row's float32 scale follows its code bytes (dstRow+codeBytes,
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
    // The window (newKv's W rows on the cache's sequence axis) and this format's writer code, from the one window
    // decode the CPU writer, the op and the plan's guard use (helpers/kv_window.h). The kernels take it by value,
    // so the device check is the same function.
    const KvWindow kvWindow = describeKvWindow(KvWindowLayout::QUANTISED, quantCache, window, fp8Format);
    // The position is device-resident, so the whole-window admission runs in the kernel, even for a call that
    // writes no row.
    int32_t* status = kernelStatusDeviceWords(context);

    std::vector<NDArray*> outputs = {quantCache};
    if (!inlineScale) outputs.push_back(scaleCache);
    NDArray::prepareSpecialUse(outputs, {newKv});

    // Grid: one block per (kvHead, batch, window row) triple, at least one block per axis so a call without rows
    // still runs the admission. The kernel reads the device-resident cache position of window row 0 at run time and
    // writes no row unless the whole window fits.
    const int threads = static_cast<int>(getKvCacheQuantizeDims(1, headDim).y);
    const dim3 grid(static_cast<unsigned>(kvHeads > 0 ? kvHeads : 1), static_cast<unsigned>(batch > 0 ? batch : 1),
                    static_cast<unsigned>(window > 0 ? window : 1));
    cudaStream_t* stream = context->getCudaStream();
    if (fp8Format == KV_RESOLVED_NVFP4) {
        BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteQuantisedNvfp4BSHDLauncher,
                              (grid, threads, stream, newKv, quantCache, scaleCache, cachePosPtr, cachePosBatchStride, kvWindow, status),
                              SD_FLOAT_TYPES);
    } else if (fp8Format == KV_RESOLVED_INT4) {
        BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteQuantisedInt4BSHDLauncher,
                              (grid, threads, stream, newKv, quantCache, scaleCache, cachePosPtr, cachePosBatchStride, kvWindow, status),
                              SD_FLOAT_TYPES);
    } else if (fp8Format >= 0) {
        BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteQuantisedFp8BSHDLauncher,
                              (grid, threads, stream, newKv, quantCache, scaleCache, cachePosPtr, cachePosBatchStride, fp8Format, kvWindow, status),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(newKv->dataType(), kvInPlaceWriteQuantisedBSHDLauncher,
                              (grid, threads, stream, newKv, quantCache, scaleCache, cachePosPtr, cachePosBatchStride, kvWindow, status),
                              SD_FLOAT_TYPES);
    }

    // Capture-aware, like kvCacheQuantize: the write is part of the captured decode step.
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("kvInPlaceWriteQuantisedBSHD failed");
    NDArray::registerSpecialUse(outputs, {newKv});
    // No host wait: a refusal reaches the host mirror asynchronously (skipped under capture).
    publishKernelStatus(context, static_cast<void*>(stream));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif  // NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || NOT_EXCLUDED(OP_dot_product_attention_v2)
