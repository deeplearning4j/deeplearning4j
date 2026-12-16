/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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
// @author Eclipse Deeplearning4j
//
// CUDA implementation of moe_weighted_sum helpers.
//
// Dense kernel: one CUDA block per token; threads tile over D.
// Flat kernel:  one CUDA block per row; threads tile over D (scatter-add via atomicAdd).
//
// T is the data type of expertOutputs and of the output. Products and sums run in AccT = AccType<T> (double for
// double, float for the half-width types) and are cast to T once, at the store. The weights are read as AccT: a
// weights array stored at another floating type (the descriptor admits any) is converted first, so no element
// is ever read at the wrong width.
//
// Flat layout: a row whose {token, k} entry lies outside [0, numTokens) x [0, topK) -- negative padding, or a
// corrupt route table -- selects no weight and no accumulator row, so it contributes nothing. This is the
// accumulate-by-index contract of ADR 0128 and matches the CPU helper; a kernel cannot raise an error.
//

#include <array/DataTypeUtils.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/moe_weighted_sum.h>
#include <system/op_boilerplate.h>
#include <system/selective_rendering.h>
#include <execution/cuda/LaunchDims.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <type_traits>

#if NOT_EXCLUDED(OP_moe_weighted_sum)

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// The weights as an AccT array: nullptr when the array already is one, otherwise a converted copy that the
// caller owns and deletes once its reads are registered.
template <typename AccT>
static NDArray* moeWeightsAsAcc(NDArray* weights) {
    const sd::DataType accType = sd::DataTypeUtils::fromT<AccT>();
    return weights->dataType() == accType ? nullptr : weights->cast(accType);
}

// ─────────────────────────────────────────────────────────────────────────────
// Dense layout kernel  [T, topK, D]  →  [T, D]
//
// Grid:  (T) blocks, one block per token
// Block: BLOCK_SIZE_MOE_WEIGHTED_SUM threads tiling over D
// Shmem: topK AccT values for the weights of this token
// ─────────────────────────────────────────────────────────────────────────────

template <typename T>
SD_KERNEL __launch_bounds__(256, 2)
static void moeWeightedSumDenseKernel(
    const T*          expertOutputs,   // [T, topK, D]
    const typename AccType<T>::type* weights,  // [T, topK], in the accumulator type
    T*                output,          // [T, D]
    const sd::LongType T_tokens,
    const sd::LongType topK,
    const sd::LongType D,
    const sd::LongType eoStrideT,
    const sd::LongType eoStrideK,
    const sd::LongType eoStrideD,
    const sd::LongType wStrideT,
    const sd::LongType wStrideK,
    const sd::LongType outStrideT,
    const sd::LongType outStrideD) {

    using AccT = typename AccType<T>::type;

    const sd::LongType t = blockIdx.x;
    if (t >= T_tokens) return;

    // Load this token's topK weights into shared memory (AccT for accumulation precision)
    extern __shared__ char sharedBuf[];
    AccT* sWeights = reinterpret_cast<AccT*>(sharedBuf);

    // Strided over the block: topK may exceed the block size.
    for (sd::LongType k = threadIdx.x; k < topK; k += blockDim.x) {
        sWeights[k] = weights[t * wStrideT + k * wStrideK];
    }
    __syncthreads();

    // Vectorized 128-bit float4 fast path for contiguous float32 rows (D multiple of 4, 16-byte aligned).
    if constexpr (std::is_same<T, float>::value) {
        const T* eoToken = expertOutputs + t * eoStrideT;
        T* outToken = output + t * outStrideT;
        if (eoStrideD == 1 && outStrideD == 1 && (D & 3) == 0 && (eoStrideK & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(eoToken) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(outToken) & 15u) == 0u)) {
            const sd::LongType vecD = D >> 2;
            const sd::LongType eoVecStrideK = eoStrideK >> 2;
            const float4* eoVec = reinterpret_cast<const float4*>(eoToken);
            float4* outVec = reinterpret_cast<float4*>(outToken);
            for (sd::LongType v = threadIdx.x; v < vecD; v += blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (sd::LongType k = 0; k < topK; k++) {
                    const float wk = sWeights[k];
                    const float4 e = eoVec[k * eoVecStrideK + v];
                    acc.x += wk * e.x;
                    acc.y += wk * e.y;
                    acc.z += wk * e.z;
                    acc.w += wk * e.w;
                }
                outVec[v] = acc;
            }
            return;
        }
    }

    // Each thread handles a contiguous tile of D elements
    for (sd::LongType d = threadIdx.x; d < D; d += blockDim.x) {
        AccT acc = static_cast<AccT>(0);
        for (sd::LongType k = 0; k < topK; k++) {
            const T eoVal = expertOutputs[t * eoStrideT + k * eoStrideK + d * eoStrideD];
            acc += sWeights[k] * static_cast<AccT>(eoVal);
        }
        output[t * outStrideT + d * outStrideD] = static_cast<T>(acc);
    }
}

template <typename T>
static void moeWeightedSumDenseCuda_(sd::LaunchContext* context,
                                      NDArray* expertOutputs,
                                      NDArray* weights,
                                      NDArray*       output) {
    using AccT = typename AccType<T>::type;

    const sd::LongType T_tokens = expertOutputs->sizeAt(0);
    const sd::LongType topK     = expertOutputs->sizeAt(1);
    const sd::LongType D        = expertOutputs->sizeAt(2);

    // No token, nothing to write (a zero-block launch is an invalid configuration).
    if (T_tokens == 0) return;

    // The kernel reads the weights as AccT.
    NDArray* weightsOwned = moeWeightsAsAcc<AccT>(weights);
    NDArray* weightsAcc   = weightsOwned != nullptr ? weightsOwned : weights;
    if (weightsOwned != nullptr) NDArray::prepareSpecialUse({}, {weightsOwned});

    const sd::LongType eoStrideT  = expertOutputs->strideAt(0);
    const sd::LongType eoStrideK  = expertOutputs->strideAt(1);
    const sd::LongType eoStrideD  = expertOutputs->strideAt(2);
    const sd::LongType wStrideT   = weightsAcc->strideAt(0);
    const sd::LongType wStrideK   = weightsAcc->strideAt(1);
    const sd::LongType outStrideT = output->strideAt(0);
    const sd::LongType outStrideD = output->strideAt(1);

    const dim3 dims = getLaunchDims("moe_weighted_sum");
    const int  blockSize  = static_cast<int>(dims.y);
    // Shmem: topK AccT values for per-token weights
    const size_t shmem = static_cast<size_t>(topK) * sizeof(AccT);

    const T*    eoPtr  = expertOutputs->specialBufferasT<T>();
    const AccT* wPtr   = weightsAcc->specialBufferasT<AccT>();
    T*          outPtr = output->specialBufferasT<T>();

    moeWeightedSumDenseKernel<T><<<(int)T_tokens, blockSize, shmem, *context->getCudaStream()>>>(
        eoPtr, wPtr, outPtr,
        T_tokens, topK, D,
        eoStrideT, eoStrideK, eoStrideD,
        wStrideT, wStrideK,
        outStrideT, outStrideD);
    sd::DebugHelper::checkErrorCode(context->getCudaStream(), "moeWeightedSumDenseKernel failed");

    if (weightsOwned != nullptr) {
        NDArray::registerSpecialUse({}, {weightsOwned});
        // the kernel enqueued above reads the converted weights: retire them on the stream, not by a plain delete
        MmulHelper::deleteTemporary(weightsOwned);
    }
}

void moeWeightedSumDense(sd::LaunchContext* context,
                          NDArray* expertOutputs,
                          NDArray* weights,
                          NDArray*       output) {
    NDArray::prepareSpecialUse({output}, {expertOutputs, weights});
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeWeightedSumDenseCuda_,
                          (context, expertOutputs, weights, output),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {expertOutputs, weights});
}

// ─────────────────────────────────────────────────────────────────────────────
// Sorted-flat layout kernel  [totalRows, D]  →  [T, D] via rowIndex
//
// Grid:  (totalRows) blocks, one block per sorted row
// Block: BLOCK_SIZE_MOE_WEIGHTED_SUM threads tiling over D
//
// Every element type: scatter-accumulate into a temporary AccT buffer [T, D], then cast it to T in a second
// pass. This avoids half-precision atomicAdd (none before sm70) and keeps every sum at the accumulation type.
// ─────────────────────────────────────────────────────────────────────────────

template <typename T, typename IdxT>
SD_KERNEL __launch_bounds__(256, 2)
static void moeWeightedSumFlatAccumKernel(
    const T*           expertOutputs,     // [totalRows, D]
    const typename AccType<T>::type* weights,  // [numTokens, topK], in the accumulator type
    const IdxT*        rowIndex,          // [totalRows, 2]
    typename AccType<T>::type* accumOut,  // [numTokens, D] contiguous accumulator, zero-initialised
    const sd::LongType totalRows,
    const sd::LongType numTokens,
    const sd::LongType topK,
    const sd::LongType D,
    const sd::LongType eoStrideRow,
    const sd::LongType eoStrideD,
    const sd::LongType wStrideT,
    const sd::LongType wStrideK,
    const sd::LongType riStrideRow,
    const sd::LongType riStrideCol) {

    using AccT = typename AccType<T>::type;

    const sd::LongType r = blockIdx.x;
    if (r >= totalRows) return;

    const sd::LongType token_idx = static_cast<sd::LongType>(rowIndex[r * riStrideRow]);
    const sd::LongType k_idx     = static_cast<sd::LongType>(rowIndex[r * riStrideRow + riStrideCol]);

    // An entry outside the weights addresses neither a weight nor an accumulator row: the row contributes
    // nothing. The condition is uniform over the block (no barrier follows), so the whole block leaves together.
    if (token_idx < 0 || token_idx >= numTokens || k_idx < 0 || k_idx >= topK) return;

    const AccT w      = weights[token_idx * wStrideT + k_idx * wStrideK];
    const T*   eo_r   = expertOutputs + r * eoStrideRow;
    // accumOut is contiguous [numTokens, D], row = token_idx * D
    AccT* out_row = accumOut + token_idx * D;

    for (sd::LongType d = threadIdx.x; d < D; d += blockDim.x) {
        sd::math::atomics::sd_atomicAdd<AccT>(out_row + d, w * static_cast<AccT>(eo_r[d * eoStrideD]));
    }
}

// Cast AccT accumulator → T output kernel
template <typename T>
SD_KERNEL __launch_bounds__(256, 2)
static void moeWeightedSumFlatCastKernel(
    const typename AccType<T>::type* accumOut,  // [T*D] contiguous
    T*           output,    // [T, D]
    const sd::LongType T_tokens,
    const sd::LongType D,
    const sd::LongType outStrideT,
    const sd::LongType outStrideD) {

    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType total = T_tokens * D;
    if (tid >= total) return;

    if (outStrideD == 1 && outStrideT == D) {
        output[tid] = static_cast<T>(accumOut[tid]);
        return;
    }

    const sd::LongType t = tid / D;
    const sd::LongType d = tid % D;
    output[t * outStrideT + d * outStrideD] = static_cast<T>(accumOut[tid]);
}

template <typename T, typename IdxT>
static void moeWeightedSumFlatCuda_(sd::LaunchContext* context,
                                     NDArray* expertOutputs,
                                     NDArray* weights,
                                     NDArray* rowIndex,
                                     NDArray*       output) {
    using AccT = typename AccType<T>::type;

    const sd::LongType totalRows = expertOutputs->sizeAt(0);
    const sd::LongType D         = expertOutputs->sizeAt(1);
    const sd::LongType T_tokens  = output->sizeAt(0);
    const sd::LongType topK      = weights->sizeAt(1);

    // An empty output has nothing to write (a zero-block launch is an invalid configuration).
    if (T_tokens == 0 || D == 0) return;

    const sd::LongType eoStrideRow = expertOutputs->strideAt(0);
    const sd::LongType eoStrideD   = expertOutputs->strideAt(1);
    const sd::LongType riStrideRow = rowIndex->strideAt(0);
    const sd::LongType riStrideCol = rowIndex->strideAt(1);
    const sd::LongType outStrideT  = output->strideAt(0);
    const sd::LongType outStrideD  = output->strideAt(1);

    const dim3 dims      = getLaunchDims("moe_weighted_sum");
    const int  blockSize = static_cast<int>(dims.y);

    cudaStream_t stream = *context->getCudaStream();
    const sd::LongType accumElems = T_tokens * D;

    // When output is already contiguous AccT (FLOAT32/DOUBLE dense C-order), accumulate directly into output,
    // eliminating the temporary device allocation, cudaFree, and full-tensor cast pass.
    const bool directIntoOutput = std::is_same<T, AccT>::value && outStrideD == 1 && outStrideT == D;
    PointersManager pm(context, "moeWeightedSumFlat");
    AccT* d_accum = nullptr;
    if (directIntoOutput) {
        d_accum = reinterpret_cast<AccT*>(output->specialBuffer());
    } else {
        d_accum = reinterpret_cast<AccT*>(pm.allocateDevMem(accumElems * sizeof(AccT)));
    }
    auto zeroStatus = sd::memory::CudaMemoryPool::memsetAsync(d_accum, 0, accumElems * sizeof(AccT), stream);
    if (zeroStatus != cudaSuccess) {
        std::string msg = std::string("moe_weighted_sum (flat, CUDA): zeroing the accumulator failed: ") +
                          cudaGetErrorString(zeroStatus);
        THROW_EXCEPTION(msg.c_str());
    }

    // The kernel reads the weights as AccT.
    NDArray* weightsOwned = moeWeightsAsAcc<AccT>(weights);
    NDArray* weightsAcc   = weightsOwned != nullptr ? weightsOwned : weights;
    if (weightsOwned != nullptr) NDArray::prepareSpecialUse({}, {weightsOwned});

    // Scatter-accumulate into the AccT buffer
    if (totalRows > 0) {
        moeWeightedSumFlatAccumKernel<T, IdxT><<<(int)totalRows, blockSize, 0, stream>>>(
            expertOutputs->specialBufferasT<T>(),
            weightsAcc->specialBufferasT<AccT>(),
            rowIndex->specialBufferasT<IdxT>(),
            d_accum,
            totalRows, T_tokens, topK, D,
            eoStrideRow, eoStrideD,
            weightsAcc->strideAt(0), weightsAcc->strideAt(1),
            riStrideRow, riStrideCol);
        sd::DebugHelper::checkErrorCode(context->getCudaStream(), "moeWeightedSumFlatAccumKernel failed");
    }

    // Cast the accumulator to the output type (skipped when we accumulated directly into output)
    if (!directIntoOutput) {
        const sd::LongType castTotal = T_tokens * D;
        const int castBlocks = static_cast<int>((castTotal + blockSize - 1) / blockSize);
        moeWeightedSumFlatCastKernel<T><<<castBlocks, blockSize, 0, stream>>>(
            d_accum, output->specialBufferasT<T>(),
            T_tokens, D, outStrideT, outStrideD);
        sd::DebugHelper::checkErrorCode(context->getCudaStream(), "moeWeightedSumFlatCastKernel failed");
    }

    if (weightsOwned != nullptr) {
        NDArray::registerSpecialUse({}, {weightsOwned});
        // the kernel enqueued above reads the converted weights: retire them on the stream, not by a plain delete
        MmulHelper::deleteTemporary(weightsOwned);
    }
}

// Outer dispatch: index type then element type
template <typename T>
static void moeWeightedSumFlatDispatchIdx_(sd::LaunchContext* context,
                                            NDArray* expertOutputs,
                                            NDArray* weights,
                                            NDArray* rowIndex,
                                            NDArray*       output) {
    if (rowIndex->dataType() == sd::DataType::INT64) {
        moeWeightedSumFlatCuda_<T, sd::LongType>(context, expertOutputs, weights, rowIndex, output);
    } else {
        moeWeightedSumFlatCuda_<T, int>(context, expertOutputs, weights, rowIndex, output);
    }
}

void moeWeightedSumFlat(sd::LaunchContext* context,
                         NDArray* expertOutputs,
                         NDArray* weights,
                         NDArray* rowIndex,
                         NDArray*       output) {
    NDArray::prepareSpecialUse({output}, {expertOutputs, weights, rowIndex});
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeWeightedSumFlatDispatchIdx_,
                          (context, expertOutputs, weights, rowIndex, output),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {expertOutputs, weights, rowIndex});
}

// Explicit instantiations for the linker
BUILD_SINGLE_TEMPLATE(void moeWeightedSumDenseCuda_,
    (sd::LaunchContext*, NDArray*, NDArray*, NDArray*),
    SD_FLOAT_TYPES);

BUILD_SINGLE_TEMPLATE(void moeWeightedSumFlatDispatchIdx_,
    (sd::LaunchContext*, NDArray*, NDArray*, NDArray*, NDArray*),
    SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_moe_weighted_sum)
