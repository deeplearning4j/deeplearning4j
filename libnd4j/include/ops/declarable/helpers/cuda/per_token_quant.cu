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
// Per-token FP8 quantization/dequantization CUDA kernels.
// Quantizes activations to real FP8 codes (E4M3 or E5M2) with per-token scale factors.
// Companion kernel for FP8 GEMM inference pipelines.
//
// The FP8 codes (scale, saturating round-to-nearest-even encoding, decode) are defined once in
// per_token_quant.h and shared with the CPU helper, so both backends write the same bytes.
//
// Every operand is a rank 2 [numTokens, hiddenDim] matrix (or the per-token scales) of ANY layout: C- or F-order, a
// transpose, a row/column slice of a larger array, a stepped slice. Each kernel takes the strides of every operand and
// addresses element (r, c) at r * row + c * column of the pointer specialBuffer() hands out (which already includes the
// view's offset); nothing assumes the dense C-order address row * hiddenDim + column.
//
// fp8_quantize backs perTokenQuantFp8 and perTokenGroupQuant, fp8_dequantize backs perTokenDequantFp8: each is rendered
// with its own op.
//

#include <system/op_boilerplate.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <array/NDArray.h>
#include <algorithm>
#include <types/float16.h>
#include <ops/declarable/helpers/abs_max_fold.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <ops/declarable/helpers/cuda/positional_reduce.cuh>

#if NOT_EXCLUDED(OP_fp8_quantize) || NOT_EXCLUDED(OP_fp8_dequantize)

namespace sd {
namespace ops {
namespace helpers {

constexpr int PTQ_WARP_SIZE = 32;
// The block kernel's static fold scratch holds POSITIONAL_REDUCE_MAX_WARPS partials. Its BLOCK comes from
// getGridStrideLaunchDims, which throws before the launch on any value outside [1, 1024], and ptqNamedDims throws on a
// BLOCK that is not a multiple of 32, so a block never has more warps than the scratch holds.
static_assert(POSITIONAL_REDUCE_MAX_WARPS * PTQ_WARP_SIZE == 1024,
              "per_token_quant: the fold scratch must cover the 1024-thread block bound getGridStrideLaunchDims enforces");

// The absolute maximum of a row or group is abs_max_fold.h's NaN-first fold; the threads of a row merge their partials
// through positional_reduce.cuh (warpAllMergeAbsMaxFold / blockAllMergeAbsMaxFold), so the result does not depend on
// how the row is split over threads.

// The element strides of a rank 2 [rows, columns] operand: element (r, c) is at r * row + c * column. The stride of a
// size-1 axis is never applied (its only index is 0).
struct PtqStrides {
    LongType row;
    LongType column;
};

#if NOT_EXCLUDED(OP_fp8_quantize)

//////////////////////////////////////////////////////////////////////////////
// Per-token FP8 quantize kernel: one block per token (row)
// Two-pass: (1) find abs-max, (2) the FP8 code of every element / scale
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void perTokenQuantFp8Kernel(
    const T* __restrict__ input,
    int8_t* __restrict__ quantized,
    float* __restrict__ scales,
    const LongType numTokens,
    const LongType hiddenDim,
    const PtqStrides inStrides,
    const PtqStrides quantStrides,
    const LongType scaleStride,
    const int fp8Format) {

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    __shared__ ::functions::indexreduce::IndexValue<float> foldScratch[POSITIONAL_REDUCE_MAX_WARPS];
    constexpr int kPtqRegCap = 16;
    const bool useRegCache = hiddenDim <= static_cast<LongType>(blockDim.x) * kPtqRegCap;
    float regVal[kPtqRegCap];

    const T* tokenInput = input + token * inStrides.row;
    int8_t* tokenOut = quantized + token * quantStrides.row;

    // Pass 1: the per-token absolute maximum, NaN-first (abs_max_fold.h), on every thread
    AbsMaxFold<float> threadFold;
    if (useRegCache) {
        int k = 0;
        for (LongType i = threadIdx.x; i < hiddenDim; i += blockDim.x, ++k) {
            const float v = static_cast<float>(tokenInput[i * inStrides.column]);
            regVal[k] = v;
            threadFold.offer(v, i);
        }
    } else {
        for (LongType i = threadIdx.x; i < hiddenDim; i += blockDim.x) {
            threadFold.offer(static_cast<float>(tokenInput[i * inStrides.column]), i);
        }
    }

    // blockAllMergeAbsMaxFold delivers tokenMax to every thread; compute tokenScale uniformly without an extra barrier.
    const float tokenMax = blockAllMergeAbsMaxFold<float>(threadFold, foldScratch);
    const float tokenScale = fp8ScaleFromAbsMax(tokenMax, fp8Format);
    if (threadIdx.x == 0) {
        scales[token * scaleStride] = tokenScale;
    }

    // Pass 2: the FP8 code of every element / scale (round to nearest even, saturating), stored as its raw byte
    if (useRegCache) {
        int k = 0;
        for (LongType i = threadIdx.x; i < hiddenDim; i += blockDim.x, ++k) {
            tokenOut[i * quantStrides.column] = quantizeFp8(regVal[k], tokenScale, fp8Format);
        }
    } else {
        for (LongType i = threadIdx.x; i < hiddenDim; i += blockDim.x) {
            tokenOut[i * quantStrides.column] =
                quantizeFp8(static_cast<float>(tokenInput[i * inStrides.column]), tokenScale, fp8Format);
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Warp-local variant: 8 tokens per block for small batches
// More efficient when numTokens < SM count
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void perTokenQuantFp8WarpLocalKernel(
    const T* __restrict__ input,
    int8_t* __restrict__ quantized,
    float* __restrict__ scales,
    const LongType numTokens,
    const LongType hiddenDim,
    const PtqStrides inStrides,
    const PtqStrides quantStrides,
    const LongType scaleStride,
    const int fp8Format) {

    // Each warp handles one token
    const int warpId = threadIdx.x / PTQ_WARP_SIZE;
    const int lane = threadIdx.x % PTQ_WARP_SIZE;
    const int warpsPerBlock = blockDim.x / PTQ_WARP_SIZE;
    const LongType token = static_cast<LongType>(blockIdx.x) * warpsPerBlock + warpId;

    if (token >= numTokens) return;

    const T* tokenInput = input + token * inStrides.row;
    int8_t* tokenOut = quantized + token * quantStrides.row;

    constexpr int kPtqWarpRegCap = 8;
    const bool useRegCache = hiddenDim <= static_cast<LongType>(PTQ_WARP_SIZE) * kPtqWarpRegCap;
    float regVal[kPtqWarpRegCap];

    // Pass 1: the absolute maximum, NaN-first (abs_max_fold.h); the warp merge leaves it on every lane
    AbsMaxFold<float> laneFold;
    if (useRegCache) {
        int k = 0;
        for (LongType i = lane; i < hiddenDim; i += PTQ_WARP_SIZE, ++k) {
            const float v = static_cast<float>(tokenInput[i * inStrides.column]);
            regVal[k] = v;
            laneFold.offer(v, i);
        }
    } else {
        for (LongType i = lane; i < hiddenDim; i += PTQ_WARP_SIZE) {
            laneFold.offer(static_cast<float>(tokenInput[i * inStrides.column]), i);
        }
    }
    warpAllMergeAbsMaxFold<float>(laneFold);

    // absmax / FP8_MAX (1 for an all-zero row), the same on every lane
    const float tokenScale = fp8ScaleFromAbsMax(laneFold.value(), fp8Format);

    if (lane == 0) {
        scales[token * scaleStride] = tokenScale;
    }

    // Pass 2: the FP8 code of every element / scale (round to nearest even, saturating), stored as its raw byte
    if (useRegCache) {
        int k = 0;
        for (LongType i = lane; i < hiddenDim; i += PTQ_WARP_SIZE, ++k) {
            tokenOut[i * quantStrides.column] = quantizeFp8(regVal[k], tokenScale, fp8Format);
        }
    } else {
        for (LongType i = lane; i < hiddenDim; i += PTQ_WARP_SIZE) {
            tokenOut[i * quantStrides.column] =
                quantizeFp8(static_cast<float>(tokenInput[i * inStrides.column]), tokenScale, fp8Format);
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Per-token group quantization kernel: one scale per (token, group), the FP8 scale and code of
// per_token_quant.h with useFp8 and symmetric INT8 otherwise. The scales are [numTokens, numGroups].
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void perTokenGroupQuantKernel(
    const T* __restrict__ input,
    int8_t* __restrict__ quantized,
    float* __restrict__ scales,
    const LongType numTokens,
    const LongType hiddenDim,
    const PtqStrides inStrides,
    const PtqStrides quantStrides,
    const PtqStrides scaleStrides,
    const int groupSize,
    const bool useFp8,
    const int fp8Format) {

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    const int numGroups = (hiddenDim + groupSize - 1) / groupSize;
    const T* tokenInput = input + token * inStrides.row;
    int8_t* tokenOut = quantized + token * quantStrides.row;
    float* tokenScales = scales + token * scaleStrides.row;

    // Process each group
    for (int g = threadIdx.x; g < numGroups; g += blockDim.x) {
        const LongType gStart = static_cast<LongType>(g) * groupSize;
        const LongType gEnd = min(gStart + groupSize, hiddenDim);

        // The group's absolute maximum, NaN-first (abs_max_fold.h): one thread scans the group in order
        AbsMaxFold<float> groupFold;
        for (LongType i = gStart; i < gEnd; i++) {
            groupFold.offer(static_cast<float>(tokenInput[i * inStrides.column]), i);
        }

        const float groupScale = useFp8 ? fp8ScaleFromAbsMax(groupFold.value(), fp8Format)
                                        : symmetricInt8ScaleFromAbsMax(groupFold.value());
        tokenScales[static_cast<LongType>(g) * scaleStrides.column] = groupScale;

        // Quantize group
        for (LongType i = gStart; i < gEnd; i++) {
            const float value = static_cast<float>(tokenInput[i * inStrides.column]);
            if (useFp8) {
                tokenOut[i * quantStrides.column] = quantizeFp8(value, groupScale, fp8Format);
            } else {
                tokenOut[i * quantStrides.column] = quantizeSymmetricInt8(value, groupScale);
            }
        }
    }
}

#endif  // NOT_EXCLUDED(OP_fp8_quantize)

#if NOT_EXCLUDED(OP_fp8_dequantize)

//////////////////////////////////////////////////////////////////////////////
// Per-token FP8 dequantize kernel: decode(code) * scale. scaleStride is 0 for a single scale ([1]) shared by
// every token, else the distance between the per-token scales.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void perTokenDequantFp8Kernel(
    const int8_t* __restrict__ quantized,
    const float* __restrict__ scales,
    T* __restrict__ output,
    const LongType numTokens,
    const LongType hiddenDim,
    const PtqStrides quantStrides,
    const PtqStrides outStrides,
    const LongType scaleStride,
    const int fp8Format) {

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    const int8_t* tokenIn = quantized + token * quantStrides.row;
    T* tokenOut = output + token * outStrides.row;
    const float scale = scales[token * scaleStride];

    for (LongType i = threadIdx.x; i < hiddenDim; i += blockDim.x) {
        tokenOut[i * outStrides.column] =
            static_cast<T>(dequantizeFp8<float>(tokenIn[i * quantStrides.column], scale, fp8Format));
    }
}

#endif  // NOT_EXCLUDED(OP_fp8_dequantize)

//////////////////////////////////////////////////////////////////////////////
// Operand layout and contract (host)
//////////////////////////////////////////////////////////////////////////////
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

//////////////////////////////////////////////////////////////////////////////
// Launcher helpers
//////////////////////////////////////////////////////////////////////////////
static int ptqChooseThreads(LongType hiddenDim) {
    if (hiddenDim <= 128) return 128;
    if (hiddenDim <= 256) return 256;
    if (hiddenDim <= 512) return 512;
    return 1024;
}

// Named launch dims of one per-token kernel (registry keys "per_token_quant_warp_local", "per_token_quant",
// "per_token_group_quant"; GRID unused -- the grids are exactly the token / warp counts; BLOCK = threads per block or its cap;
// SHARED = floor on the dynamic bytes). The shared validator bounds BLOCK to [1, 1024] and SHARED to [0, 48 KiB]; every
// kernel here needs whole warps, so BLOCK % 32 == 0 is checked on top. Called before the caller's first prepareSpecialUse.
static dim3 ptqNamedDims(const char* key, LongType tokens) {
    const dim3 dims = getGridStrideLaunchDims(key, tokens);
    if (dims.y % PTQ_WARP_SIZE != 0) {
        THROW_EXCEPTION("per_token_quant: the block size must be a multiple of 32");
    }
    return dims;
}

#if NOT_EXCLUDED(OP_fp8_quantize)

// Type-erased launchers dispatched over the floating types with BUILD_SINGLE_SELECTOR.
template <typename T>
static void perTokenQuantWarpLocalLauncher_(const void* input, void* quantized, void* scales, LongType numTokens,
                                            LongType hiddenDim, PtqStrides inStrides, PtqStrides quantStrides,
                                            LongType scaleStride, int fp8Format, const dim3& dims,
                                            cudaStream_t stream) {
    const int blockThreads = static_cast<int>(dims.y);
    const int warpsPerBlock = blockThreads / PTQ_WARP_SIZE;
    const int blocks = static_cast<int>((numTokens + warpsPerBlock - 1) / warpsPerBlock);
    perTokenQuantFp8WarpLocalKernel<T><<<blocks, blockThreads, dims.z, stream>>>(
        static_cast<const T*>(input), static_cast<int8_t*>(quantized), static_cast<float*>(scales), numTokens,
        hiddenDim, inStrides, quantStrides, scaleStride, fp8Format);
}

template <typename T>
static void perTokenQuantBlockLauncher_(const void* input, void* quantized, void* scales, LongType numTokens,
                                        LongType hiddenDim, PtqStrides inStrides, PtqStrides quantStrides,
                                        LongType scaleStride, int fp8Format, int threads, size_t smem,
                                        cudaStream_t stream) {
    perTokenQuantFp8Kernel<T><<<numTokens, threads, smem, stream>>>(
        static_cast<const T*>(input), static_cast<int8_t*>(quantized), static_cast<float*>(scales), numTokens,
        hiddenDim, inStrides, quantStrides, scaleStride, fp8Format);
}

template <typename T>
static void perTokenGroupQuantLauncher_(const void* input, void* quantized, void* scales, LongType numTokens,
                                        LongType hiddenDim, PtqStrides inStrides, PtqStrides quantStrides,
                                        PtqStrides scaleStrides, int groupSize, bool useFp8, int fp8Format,
                                        int threads, size_t smem, cudaStream_t stream) {
    perTokenGroupQuantKernel<T><<<numTokens, threads, smem, stream>>>(
        static_cast<const T*>(input), static_cast<int8_t*>(quantized), static_cast<float*>(scales), numTokens,
        hiddenDim, inStrides, quantStrides, scaleStrides, groupSize, useFp8, fp8Format);
}

//////////////////////////////////////////////////////////////////////////////
// Public: perTokenQuantFp8
//////////////////////////////////////////////////////////////////////////////
void perTokenQuantFp8(LaunchContext* context,
                      NDArray* input,
                      NDArray* quantized,
                      NDArray* scales,
                      int fp8Format) {
    // Everything that can throw runs before the bracket opens.
    const auto dtype = input->dataType();
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("perTokenQuantFp8: unsupported data type (floating types only)");
    }
    if (!isFp8QuantFormat(fp8Format)) {
        THROW_EXCEPTION("perTokenQuantFp8: fp8Format must be 0 (E4M3) or 1 (E5M2)");
    }
    ptqCheckRank2("perTokenQuantFp8", "input", input);
    ptqCheckMatrix("perTokenQuantFp8", "quantized output", quantized, input);
    ptqCheckType("perTokenQuantFp8", "quantized output", quantized, INT8);
    const LongType numTokens = input->sizeAt(0);
    const LongType hiddenDim = input->sizeAt(1);
    const LongType scaleStride = ptqScaleStride("perTokenQuantFp8", scales, numTokens, false);
    const PtqStrides inStrides = ptqStridesOf(input);
    const PtqStrides quantStrides = ptqStridesOf(quantized);
    // No work: nothing to quantize, and no zero-sized launch.
    if (input->lengthOf() == 0) return;

    // Auto-dispatch: warp-local for small batches, block-per-token for large
    int smCount = 0;
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, context->getDeviceID());
    const bool useWarpLocal = (numTokens < smCount * 4) && (hiddenDim <= 1024);

    // Registry keys: warp-local BLOCK = warpsPerBlock * 32 (one warp per token); block-per-token BLOCK caps the threads
    // ptqChooseThreads picks for hiddenDim, and SHARED is the dynamic-byte floor (the fold scratch is static).
    const dim3 dims = useWarpLocal ? ptqNamedDims("per_token_quant_warp_local", numTokens)
                                   : ptqNamedDims("per_token_quant", numTokens);
    const int threads = std::min(ptqChooseThreads(hiddenDim), static_cast<int>(dims.y));
    const size_t smem = static_cast<size_t>(dims.z);

    NDArray::prepareSpecialUse({quantized, scales}, {input});

    auto stream = context->getCudaStream();

    if (useWarpLocal) {
        BUILD_SINGLE_SELECTOR(dtype, perTokenQuantWarpLocalLauncher_,
                              (input->specialBuffer(), quantized->specialBuffer(), scales->specialBuffer(), numTokens,
                               hiddenDim, inStrides, quantStrides, scaleStride, fp8Format, dims, *stream),
                              SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(dtype, perTokenQuantBlockLauncher_,
                              (input->specialBuffer(), quantized->specialBuffer(), scales->specialBuffer(), numTokens,
                               hiddenDim, inStrides, quantStrides, scaleStride, fp8Format, threads, smem, *stream),
                              SD_FLOAT_TYPES);
    }

    DebugHelper::checkGlobalErrorCode("perTokenQuantFp8 failed");
    NDArray::registerSpecialUse({quantized, scales}, {input});
}

//////////////////////////////////////////////////////////////////////////////
// Public: perTokenGroupQuant
//////////////////////////////////////////////////////////////////////////////
void perTokenGroupQuant(LaunchContext* context,
                        NDArray* input,
                        NDArray* quantized,
                        NDArray* scales,
                        int groupSize,
                        bool useFp8,
                        int fp8Format) {
    // Everything that can throw runs before the bracket opens.
    const auto dtype = input->dataType();
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("perTokenGroupQuant: unsupported data type (floating types only)");
    }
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
    const LongType numTokens = input->sizeAt(0);
    const LongType hiddenDim = input->sizeAt(1);
    const LongType numGroups = (hiddenDim + groupSize - 1) / groupSize;
    if (scales->rankOf() != 2 || scales->sizeAt(0) != numTokens || scales->sizeAt(1) != numGroups) {
        THROW_EXCEPTION_FORMATTED("perTokenGroupQuant: the scales must be a rank 2 matrix of shape [%lld, %lld] (one per "
                                  "token and group), got rank %i with %lld elements",
                                  (long long)numTokens, (long long)numGroups, (int)scales->rankOf(),
                                  (long long)scales->lengthOf());
    }
    const PtqStrides inStrides = ptqStridesOf(input);
    const PtqStrides quantStrides = ptqStridesOf(quantized);
    const PtqStrides scaleStrides = ptqStridesOf(scales);
    // No work: nothing to quantize, and no zero-sized launch.
    if (input->lengthOf() == 0) return;

    // Registry key "per_token_group_quant": BLOCK caps the threads (one per group); the 32-thread floor below needs BLOCK >= 32.
    const dim3 dims = ptqNamedDims("per_token_group_quant", numTokens);

    NDArray::prepareSpecialUse({quantized, scales}, {input});

    auto stream = context->getCudaStream();

    int threads = std::min(static_cast<int>(numGroups), static_cast<int>(dims.y));
    if (threads < PTQ_WARP_SIZE) threads = PTQ_WARP_SIZE;

    BUILD_SINGLE_SELECTOR(dtype, perTokenGroupQuantLauncher_,
                          (input->specialBuffer(), quantized->specialBuffer(), scales->specialBuffer(), numTokens,
                           hiddenDim, inStrides, quantStrides, scaleStrides, groupSize, useFp8, fp8Format, threads,
                           static_cast<size_t>(dims.z), *stream),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("perTokenGroupQuant failed");
    NDArray::registerSpecialUse({quantized, scales}, {input});
}

#endif  // NOT_EXCLUDED(OP_fp8_quantize)

#if NOT_EXCLUDED(OP_fp8_dequantize)

template <typename T>
static void perTokenDequantLauncher_(const void* quantized, const void* scales, void* output, LongType numTokens,
                                     LongType hiddenDim, PtqStrides quantStrides, PtqStrides outStrides,
                                     LongType scaleStride, int fp8Format, int threads, size_t smem,
                                     cudaStream_t stream) {
    perTokenDequantFp8Kernel<T><<<numTokens, threads, smem, stream>>>(
        static_cast<const int8_t*>(quantized), static_cast<const float*>(scales), static_cast<T*>(output), numTokens,
        hiddenDim, quantStrides, outStrides, scaleStride, fp8Format);
}

//////////////////////////////////////////////////////////////////////////////
// Public: perTokenDequantFp8
//////////////////////////////////////////////////////////////////////////////
void perTokenDequantFp8(LaunchContext* context,
                        NDArray* quantized,
                        NDArray* scales,
                        NDArray* output,
                        int fp8Format) {
    // Everything that can throw runs before the bracket opens.
    const auto dtype = output->dataType();
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("perTokenDequantFp8: unsupported data type (floating types only)");
    }
    if (!isFp8QuantFormat(fp8Format)) {
        THROW_EXCEPTION("perTokenDequantFp8: fp8Format must be 0 (E4M3) or 1 (E5M2)");
    }
    ptqCheckRank2("perTokenDequantFp8", "quantized input", quantized);
    ptqCheckType("perTokenDequantFp8", "quantized input", quantized, INT8);
    ptqCheckMatrix("perTokenDequantFp8", "output", output, quantized);
    const LongType numTokens = output->sizeAt(0);
    const LongType hiddenDim = output->sizeAt(1);
    // One scale per token, or a single scale ([1]) shared by every token.
    const LongType scaleStride = ptqScaleStride("perTokenDequantFp8", scales, numTokens, true);
    const PtqStrides quantStrides = ptqStridesOf(quantized);
    const PtqStrides outStrides = ptqStridesOf(output);
    // No work: nothing to dequantize, and no zero-sized launch.
    if (output->lengthOf() == 0) return;

    // Registry key "per_token_quant": BLOCK caps the threads ptqChooseThreads picks; SHARED is an unused reservation.
    const dim3 dims = ptqNamedDims("per_token_quant", numTokens);
    const int threads = std::min(ptqChooseThreads(hiddenDim), static_cast<int>(dims.y));

    NDArray::prepareSpecialUse({output}, {quantized, scales});

    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(dtype, perTokenDequantLauncher_,
                          (quantized->specialBuffer(), scales->specialBuffer(), output->specialBuffer(), numTokens,
                           hiddenDim, quantStrides, outStrides, scaleStride, fp8Format, threads,
                           static_cast<size_t>(dims.z), *stream),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("perTokenDequantFp8 failed");
    NDArray::registerSpecialUse({output}, {quantized, scales});
}

#endif  // NOT_EXCLUDED(OP_fp8_dequantize)

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_fp8_quantize) || NOT_EXCLUDED(OP_fp8_dequantize)
