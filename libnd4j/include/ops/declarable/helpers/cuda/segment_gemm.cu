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
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <cuda_runtime.h>
#include <cfloat>

#include "execution/cuda/LaunchDims.h"
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_segment_gemm)

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

/**
 * Segmented GEMM CUDA kernel.
 *
 * Each block handles one token row (threads stride the output columns).
 * Grid: (totalTokens)
 *
 * The kernel finds which expert each token belongs to by scanning
 * segmentOffsets, then performs the matmul for that expert's weight matrix.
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

    auto input = reinterpret_cast<const T*>(vInput);
    auto weights = reinterpret_cast<const T*>(vWeights);
    auto offsets = reinterpret_cast<const LongType*>(vSegmentOffsets);
    auto sizes = reinterpret_cast<const LongType*>(vSegmentSizes);
    auto output = reinterpret_cast<T*>(vOutput);

    LongType tokenIdx = blockIdx.x;
    if (tokenIdx >= totalTokens) return;

    // Find which expert this token belongs to: the first expert whose segment [off, off + sz) holds it. The
    // distance is taken unsigned (tokenIdx >= off, so it is exact) and no sum off + sz is formed: no signed
    // overflow for any segment table.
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
        // Token not held by any segment: its output row is zero.
        for (LongType j = threadIdx.x; j < outDim; j += blockDim.x) {
            output[tokenIdx * outputRowStride + j * outputElemStride] = static_cast<T>(static_cast<AccT>(0));
        }
        return;
    }

    // Each thread computes one output element
    for (LongType j = threadIdx.x; j < outDim; j += blockDim.x) {
        AccT sum = static_cast<AccT>(0);
        LongType inputBase = tokenIdx * inputRowStride;
        LongType weightBase = expertIdx * weightsExpertStride;

        for (LongType k = 0; k < inDim; k++) {
            AccT inVal = static_cast<AccT>(input[inputBase + k * inputElemStride]);
            AccT wVal = static_cast<AccT>(weights[weightBase + k * weightsRowStride + j * weightsColStride]);
            sum += inVal * wVal;
        }
        output[tokenIdx * outputRowStride + j * outputElemStride] = static_cast<T>(sum);
    }
}

template <typename T>
static void segmentGemmLauncher(LaunchContext* context,
                                 NDArray* input, NDArray* weights,
                                 NDArray* segmentOffsets, NDArray* segmentSizes,
                                 NDArray* output, const dim3& dims) {
    auto stream = context->getCudaStream();

    auto numExperts = weights->sizeAt(0);
    auto inDim = weights->sizeAt(1);
    auto outDim = weights->sizeAt(2);
    auto totalTokens = input->sizeAt(0);

    // No token, nothing to write (a zero-block launch is an invalid configuration).
    if (totalTokens <= 0) return;

    auto inputStrides = input->stridesOf();
    auto weightsStrides = weights->stridesOf();
    auto outputStrides = output->stridesOf();

    // Registry key "segment_gemm": GRID unused (one block per token), BLOCK = threads striding the output columns,
    // SHARED = unused dynamic bytes.
    int blockSize = static_cast<int>(dims.y);
    int gridSize = static_cast<int>(totalTokens);

    segmentGemmKernel<T><<<gridSize, blockSize, dims.z, *stream>>>(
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
    DebugHelper::checkGlobalErrorCode("segmentGemmKernel failed");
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

    // The geometry is validated before the bracket opens.
    const dim3 dims = getGridStrideLaunchDims("segment_gemm", input->sizeAt(0));
    NDArray::prepareSpecialUse({output}, {input, weights, segmentOffsets, segmentSizes});
    BUILD_SINGLE_SELECTOR(input->dataType(), segmentGemmLauncher,
                          (context, input, weights, segmentOffsets, segmentSizes, output, dims),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {input, weights, segmentOffsets, segmentSizes});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_segment_gemm)
