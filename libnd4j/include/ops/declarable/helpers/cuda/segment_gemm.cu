/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// CUDA implementation of segment_gemm.
//
// input, weights and output share one floating type T; the segment tables are INT64 (the op converts operands of
// any other admitted type before calling in). Sums run in AccT = AccType<T> (double for double, float otherwise)
// and are cast to T once, at the store.
//
// Row ownership, identical to the CPU helper for every segment table, valid or not: a token belongs to the FIRST
// expert (in expert order) whose segment [offset, offset + size) holds it, so overlapping segments never write a
// row twice and a segment reaching outside the token range touches no row outside it. A token no segment holds
// gets a zero row, so the whole output is written (the op is FULLY_WRITING).
//

#include <ops/declarable/helpers/segment_gemm.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/BlasDelegation.h>
#include <helpers/DebugHelper.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <vector>

#include "execution/cuda/LaunchDims.h"
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_segment_gemm)

// Defined (global scope) in NativeDynamicShapePlan_batchgemm.cu — true when DSP's
// CublasGapStreamGuard already configured the cuBLAS handle stream + workspace.
extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

/**
 * Segmented GEMM CUDA kernel (general / capture / blasDelegationOff fallback).
 *
 * Grid: (ceil(outDim / blockDim.x), min(totalTokens, maxGridDimY))
 * Each block handles a tile of output columns for its token row (striding rows by gridDim.y),
 * staging input[tokenIdx, k0..k0+255] once in shared memory so all threads reuse it in exact
 * ascending k order (0-ULP identical to CPU reference, 100% barrier-safe).
 */
template <typename T>
static SD_KERNEL void segmentGemmKernel(const void* vInput,
                                         const void* vWeights,
                                         const void* vSegmentOffsets,
                                         const void* vSegmentSizes,
                                         void* vOutput,
                                         const LongType numExperts,
                                         const LongType inDim,
                                         const LongType outDim,
                                         const LongType totalTokens,
                                         const LongType inputRowStride,
                                         const LongType inputElemStride,
                                         const LongType weightsExpertStride,
                                         const LongType weightsRowStride,
                                         const LongType weightsColStride,
                                         const LongType outputRowStride,
                                         const LongType outputElemStride,
                                         const LongType offsetsStride,
                                         const LongType sizesStride) {
    using AccT = typename AccType<T>::type;
    constexpr int kInputTile = 256;
    __shared__ AccT sInput[kInputTile];

    auto input = reinterpret_cast<const T*>(vInput);
    auto weights = reinterpret_cast<const T*>(vWeights);
    auto offsets = reinterpret_cast<const LongType*>(vSegmentOffsets);
    auto sizes = reinterpret_cast<const LongType*>(vSegmentSizes);
    auto output = reinterpret_cast<T*>(vOutput);

    const LongType j = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

    // Row loop depends only on blockIdx.y -> block-uniform across all threads so barriers are always safe.
    for (LongType tokenIdx = static_cast<LongType>(blockIdx.y); tokenIdx < totalTokens; tokenIdx += gridDim.y) {
        // Find which expert this token belongs to: the first expert whose segment [off, off + sz) holds it.
        // Block-uniform because every thread in the block shares tokenIdx.
        LongType expertIdx = -1;
        for (LongType e = 0; e < numExperts; e++) {
            const LongType off = offsets[e * offsetsStride];
            const LongType sz = sizes[e * sizesStride];
            if (sz > 0 && tokenIdx >= off &&
                static_cast<unsigned long long>(tokenIdx) - static_cast<unsigned long long>(off) <
                    static_cast<unsigned long long>(sz)) {
                expertIdx = e;
                break;
            }
        }

        if (expertIdx < 0) {
            if (j < outDim) {
                output[tokenIdx * outputRowStride + j * outputElemStride] = static_cast<T>(static_cast<AccT>(0));
            }
            continue;
        }

        const LongType inputBase = tokenIdx * inputRowStride;
        const LongType weightBase = expertIdx * weightsExpertStride;
        AccT sum = static_cast<AccT>(0);

        for (LongType k0 = 0; k0 < inDim; k0 += kInputTile) {
            const int tileLen = static_cast<int>((inDim - k0) < kInputTile ? (inDim - k0) : kInputTile);
            for (int kk = threadIdx.x; kk < tileLen; kk += blockDim.x) {
                sInput[kk] = static_cast<AccT>(input[inputBase + (k0 + kk) * inputElemStride]);
            }
            __syncthreads();
            if (j < outDim) {
                const LongType colOff = weightBase + j * weightsColStride;
                for (int kk = 0; kk < tileLen; ++kk) {
                    const AccT wVal = static_cast<AccT>(weights[colOff + (k0 + kk) * weightsRowStride]);
                    sum += sInput[kk] * wVal;
                }
            }
            __syncthreads();
        }

        if (j < outDim) {
            output[tokenIdx * outputRowStride + j * outputElemStride] = static_cast<T>(sum);
        }
    }
}

static void clipSegmentRange(LongType offset, LongType size, LongType totalTokens, LongType& lo, LongType& hi) {
    lo = 0;
    hi = 0;
    if (size <= 0 || offset >= totalTokens) return;
    LongType end;
    if (offset < 0) {
        end = offset + size;
    } else {
        end = size > totalTokens - offset ? totalTokens : offset + size;
    }
    if (end > totalTokens) end = totalTokens;
    const LongType begin = offset < 0 ? 0 : offset;
    if (end <= begin) return;
    lo = begin;
    hi = end;
}

static bool segmentGemmCublasTypes(DataType dtype, cudaDataType* cudaType, cublasComputeType_t* computeType) {
    switch (dtype) {
        case DataType::FLOAT32:
            *cudaType = CUDA_R_32F;
            *computeType = CUBLAS_COMPUTE_32F;
            return true;
        case DataType::HALF:
            *cudaType = CUDA_R_16F;
            *computeType = CUBLAS_COMPUTE_32F;
            return true;
        case DataType::BFLOAT16:
            *cudaType = CUDA_R_16BF;
            *computeType = CUBLAS_COMPUTE_32F;
            return true;
        case DataType::DOUBLE:
            *cudaType = CUDA_R_64F;
            *computeType = CUBLAS_COMPUTE_64F;
            return true;
        default:
            return false;
    }
}

// Fast per-expert cuBLAS GEMM path for dense C-order operands outside CUDA graph capture.
// Copies the small [numExperts] segment tables to host, verifies segments are disjoint
// (preserving exact first-expert row ownership; overlapping tables fall back to GPU kernel),
// zeroes any uncovered token rows, and runs cublasGemmEx per non-empty expert.
static bool tryLaunchSegmentGemmCublas(LaunchContext* context,
                                       NDArray* input, NDArray* weights,
                                       NDArray* segmentOffsets, NDArray* segmentSizes,
                                       NDArray* output, cudaStream_t* stream, bool capturing) {
    if (capturing) return false;
    if (sd::blasDelegationOff() || !sd::Environment::getInstance().isEnableBlas() || !sd::env_helpersAllowed()) {
        return false;
    }

    const LongType numExperts = weights->sizeAt(0);
    const LongType inDim = weights->sizeAt(1);
    const LongType outDim = weights->sizeAt(2);
    const LongType totalTokens = input->sizeAt(0);
    if (totalTokens <= 0 || inDim <= 0 || outDim <= 0 || numExperts <= 0) return false;
    if (totalTokens > INT_MAX || inDim > INT_MAX || outDim > INT_MAX) return false;

    if (!kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC() ||
        !kernelspec::VendorTensorLayout::fromShapeInfo(weights->shapeInfo()).isDenseC() ||
        !kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) {
        return false;
    }
    if (segmentOffsets->strideAt(0) != 1 || segmentSizes->strideAt(0) != 1) return false;

    cudaDataType cudaType = CUDA_R_32F;
    cublasComputeType_t computeType = CUBLAS_COMPUTE_32F;
    if (!segmentGemmCublasTypes(input->dataType(), &cudaType, &computeType)) return false;

    // Fetch small [numExperts] segment tables from device on the launch stream.
    std::vector<LongType> hOffsets(static_cast<size_t>(numExperts));
    std::vector<LongType> hSizes(static_cast<size_t>(numExperts));
    const size_t tableBytes = static_cast<size_t>(numExperts) * sizeof(LongType);
    if (cudaMemcpyAsync(hOffsets.data(), segmentOffsets->specialBuffer(), tableBytes,
                        cudaMemcpyDeviceToHost, *stream) != cudaSuccess ||
        cudaMemcpyAsync(hSizes.data(), segmentSizes->specialBuffer(), tableBytes,
                        cudaMemcpyDeviceToHost, *stream) != cudaSuccess ||
        cudaStreamSynchronize(*stream) != cudaSuccess) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "segment_gemm table D2H");
        return false;
    }

    struct ExpertRange {
        LongType lo;
        LongType hi;
        LongType expert;
    };
    std::vector<ExpertRange> ranges;
    ranges.reserve(static_cast<size_t>(numExperts));
    for (LongType e = 0; e < numExperts; ++e) {
        LongType lo = 0, hi = 0;
        clipSegmentRange(hOffsets[static_cast<size_t>(e)], hSizes[static_cast<size_t>(e)], totalTokens, lo, hi);
        if (hi > lo) {
            ranges.push_back({lo, hi, e});
        }
    }

    // Verify disjointness so per-expert GEMMs never disagree with first-expert ownership.
    std::sort(ranges.begin(), ranges.end(),
              [](const ExpertRange& a, const ExpertRange& b) { return a.lo < b.lo; });
    LongType covered = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (i > 0 && ranges[i].lo < ranges[i - 1].hi) {
            return false;  // overlapping segments -> exact first-expert GPU kernel
        }
        covered += (ranges[i].hi - ranges[i].lo);
    }

    const size_t elemBytes = DataTypeUtils::sizeOf(input->dataType());
    auto* outBase = reinterpret_cast<uint8_t*>(output->specialBuffer());
    if (covered < totalTokens) {
        const size_t totalOutBytes = static_cast<size_t>(totalTokens) * static_cast<size_t>(outDim) * elemBytes;
        if (cudaMemsetAsync(outBase, 0, totalOutBytes, *stream) != cudaSuccess) {
            return false;
        }
    }
    if (ranges.empty()) return true;

    cublasHandle_t handle = *reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
    if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {
        const cublasStatus_t streamStatus = cublasSetStream(handle, *stream);
        if (streamStatus != CUBLAS_STATUS_SUCCESS) {
            std::string msg = "segment_gemm CUDA failed [cublasSetStream]; Error code: [" +
                              std::to_string(streamStatus) + "]";
            THROW_EXCEPTION(msg.c_str());
        }
    }

    const float alphaF = 1.0f, betaF = 0.0f;
    const double alphaD = 1.0, betaD = 0.0;
    const void* alphaPtr = (computeType == CUBLAS_COMPUTE_64F)
        ? static_cast<const void*>(&alphaD) : static_cast<const void*>(&alphaF);
    const void* betaPtr = (computeType == CUBLAS_COMPUTE_64F)
        ? static_cast<const void*>(&betaD) : static_cast<const void*>(&betaF);
    const cublasGemmAlgo_t gemmAlgo = tl_cublasLtDisabled
        ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    const auto* inBase = reinterpret_cast<const uint8_t*>(input->specialBuffer());
    const auto* wBase = reinterpret_cast<const uint8_t*>(weights->specialBuffer());
    const size_t expertWeightBytes = static_cast<size_t>(inDim) * static_cast<size_t>(outDim) * elemBytes;

    for (const auto& r : ranges) {
        const int segM = static_cast<int>(r.hi - r.lo);
        // Row-major: C[segM, outDim] = A[segM, inDim] * W_e[inDim, outDim]
        // Column-major: C_cm[outDim, segM] = W_cm[outDim, inDim] * A_cm[inDim, segM] (OP_N, OP_N)
        const cublasStatus_t gemmStatus = cublasGemmEx(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(outDim), segM, static_cast<int>(inDim),
            alphaPtr,
            wBase + static_cast<size_t>(r.expert) * expertWeightBytes, cudaType, static_cast<int>(outDim),
            inBase + static_cast<size_t>(r.lo) * static_cast<size_t>(inDim) * elemBytes, cudaType, static_cast<int>(inDim),
            betaPtr,
            outBase + static_cast<size_t>(r.lo) * static_cast<size_t>(outDim) * elemBytes, cudaType, static_cast<int>(outDim),
            computeType,
            gemmAlgo);
        if (gemmStatus != CUBLAS_STATUS_SUCCESS) {
            std::string msg = "segment_gemm CUDA failed [cublasGemmEx]; Error code: [" +
                              std::to_string(gemmStatus) + "]";
            THROW_EXCEPTION(msg.c_str());
        }
    }
    return true;
}

template <typename T>
static void segmentGemmLauncher(LaunchContext* context,
                                 NDArray* input, NDArray* weights,
                                 NDArray* segmentOffsets, NDArray* segmentSizes,
                                 NDArray* output, const dim3& dims, int maxGridY, bool capturing) {
    auto stream = context->getCudaStream();

    auto numExperts = weights->sizeAt(0);
    auto inDim = weights->sizeAt(1);
    auto outDim = weights->sizeAt(2);
    auto totalTokens = input->sizeAt(0);

    // No token or no output columns: nothing to write (a zero-block launch is an invalid configuration).
    if (totalTokens <= 0 || outDim <= 0) return;

    auto inputStrides = input->stridesOf();
    auto weightsStrides = weights->stridesOf();
    auto outputStrides = output->stridesOf();

    // Registry key "segment_gemm": BLOCK = threads per column tile, SHARED = unused dynamic bytes.
    const unsigned int blockSize = dims.y;
    const unsigned int colBlocks = static_cast<unsigned int>((outDim + blockSize - 1) / blockSize);
    const unsigned int rowBlocks =
        static_cast<unsigned int>(totalTokens < static_cast<LongType>(maxGridY) ? totalTokens : maxGridY);
    dim3 grid(colBlocks, rowBlocks);

    segmentGemmKernel<T><<<grid, blockSize, dims.z, *stream>>>(
        input->specialBuffer(),
        weights->specialBuffer(),
        segmentOffsets->specialBuffer(),
        segmentSizes->specialBuffer(),
        output->specialBuffer(),
        numExperts, inDim, outDim, totalTokens,
        inputStrides[0], inputStrides[1],
        weightsStrides[0], weightsStrides[1], weightsStrides[2],
        outputStrides[0], outputStrides[1],
        segmentOffsets->strideAt(0), segmentSizes->strideAt(0));
    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("segmentGemmKernel failed");
    }
}

void segmentGemm(LaunchContext* context,
                      NDArray* input, NDArray* weights,
                      NDArray* segmentOffsets, NDArray* segmentSizes,
                      NDArray* output) {
    // The kernel addresses every operand as raw elements of one type: refuse anything else instead of misreading it.
    if (weights->dataType() != input->dataType() || output->dataType() != input->dataType()) {
        THROW_EXCEPTION("segment_gemm: input, weights and output must share one floating type");
    }
    if (segmentOffsets->dataType() != sd::DataType::INT64 || segmentSizes->dataType() != sd::DataType::INT64) {
        THROW_EXCEPTION("segment_gemm: segmentOffsets and segmentSizes must be INT64");
    }

    // The geometry and device limits are validated before the bracket opens.
    const dim3 dims = getGridStrideLaunchDims("segment_gemm", input->sizeAt(0));
    int maxGridY = 0;
    if (cudaDeviceGetAttribute(&maxGridY, cudaDevAttrMaxGridDimY, context->getDeviceID()) != cudaSuccess ||
        maxGridY <= 0) {
        THROW_EXCEPTION("segment_gemm CUDA: cannot read the device's grid-y limit");
    }

    auto stream = context->getCudaStream();
    const bool capturing = DebugHelper::streamIsBeingCaptured(stream);

    NDArray::prepareSpecialUse({output}, {input, weights, segmentOffsets, segmentSizes});
    if (!tryLaunchSegmentGemmCublas(context, input, weights, segmentOffsets, segmentSizes, output, stream, capturing)) {
        BUILD_SINGLE_SELECTOR(input->dataType(), segmentGemmLauncher,
                              (context, input, weights, segmentOffsets, segmentSizes, output, dims, maxGridY, capturing),
                              SD_FLOAT_TYPES);
    }
    NDArray::registerSpecialUse({output}, {input, weights, segmentOffsets, segmentSizes});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_segment_gemm)
