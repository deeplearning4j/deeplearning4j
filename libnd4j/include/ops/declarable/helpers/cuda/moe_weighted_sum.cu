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
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

// Raw 16-bit bit-pattern extraction for half-width floating storage types so 128-bit uint4
// vectorized stores preserve the exact conversion semantics of static_cast<T>(acc).
template <typename T>
SD_INLINE SD_DEVICE uint16_t moeHalfToRawBits(T v);

template <>
SD_INLINE SD_DEVICE uint16_t moeHalfToRawBits<bfloat16>(bfloat16 v) {
    return v._data;
}

template <>
SD_INLINE SD_DEVICE uint16_t moeHalfToRawBits<float16>(float16 v) {
    return v.data.getX();
}

// ─────────────────────────────────────────────────────────────────────────────
// Dense layout kernel  [T, topK, D]  →  [T, D]
//
// Grid:  dim3(T, colTiles, 1) — disjoint column-tiled blocks per token (zero atomics)
// Block: up to BLOCK_SIZE_MOE_WEIGHTED_SUM threads (32/64-thread tiles at small T for SM spread)
// Shmem: 0 (router weights are warp-uniform per token and broadcast directly from L1)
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

    const sd::LongType t = static_cast<sd::LongType>(blockIdx.x);
    if (t >= T_tokens) return;

    const AccT* wToken = weights + t * wStrideT;
    const sd::LongType colIdx    = static_cast<sd::LongType>(blockIdx.y) * blockDim.x + threadIdx.x;
    const sd::LongType colStride = static_cast<sd::LongType>(gridDim.y) * blockDim.x;

    // Vectorized 128-bit uint4 fast path for contiguous bfloat16/float16 rows
    // (8 elements per 128-bit load/store; D and eoStrideK multiples of 8, 16-byte aligned).
    if constexpr (std::is_same<T, bfloat16>::value || std::is_same<T, float16>::value) {
        static_assert(sizeof(T) == 2, "Expected 16-bit half-precision storage type");
        const T* eoToken = expertOutputs + t * eoStrideT;
        T* outToken = output + t * outStrideT;
        if (eoStrideD == 1 && outStrideD == 1 && (D & 7) == 0 && (eoStrideK & 7) == 0 &&
            ((reinterpret_cast<uintptr_t>(eoToken) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(outToken) & 15u) == 0u)) {
            const sd::LongType vecD = D >> 3;
            const sd::LongType eoVecStrideK = eoStrideK >> 3;
            const uint4* eoVec = reinterpret_cast<const uint4*>(eoToken);
            uint4* outVec = reinterpret_cast<uint4*>(outToken);
            for (sd::LongType v = colIdx; v < vecD; v += colStride) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                #pragma unroll 4
                for (sd::LongType k = 0; k < topK; k++) {
                    const float wk = wToken[k * wStrideK];
                    const uint4 packed = eoVec[k * eoVecStrideK + v];
                    if constexpr (std::is_same<T, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
                        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
                        const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
                        const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
                        acc0 += wk * f01.x; acc1 += wk * f01.y;
                        acc2 += wk * f23.x; acc3 += wk * f23.y;
                        acc4 += wk * f45.x; acc5 += wk * f45.y;
                        acc6 += wk * f67.x; acc7 += wk * f67.y;
#else
                        acc0 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.x & 0xFFFFu)));
                        acc1 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.x >> 16)));
                        acc2 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.y & 0xFFFFu)));
                        acc3 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.y >> 16)));
                        acc4 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.z & 0xFFFFu)));
                        acc5 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.z >> 16)));
                        acc6 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.w & 0xFFFFu)));
                        acc7 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.w >> 16)));
#endif
                    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
                        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
                        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
                        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&packed.z));
                        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&packed.w));
                        acc0 += wk * f01.x; acc1 += wk * f01.y;
                        acc2 += wk * f23.x; acc3 += wk * f23.y;
                        acc4 += wk * f45.x; acc5 += wk * f45.y;
                        acc6 += wk * f67.x; acc7 += wk * f67.y;
#else
                        acc0 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.x & 0xFFFFu)));
                        acc1 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.x >> 16)));
                        acc2 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.y & 0xFFFFu)));
                        acc3 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.y >> 16)));
                        acc4 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.z & 0xFFFFu)));
                        acc5 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.z >> 16)));
                        acc6 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.w & 0xFFFFu)));
                        acc7 += wk * static_cast<float>(T::fromBits(static_cast<uint16_t>(packed.w >> 16)));
#endif
                    }
                }
                uint4 res;
                if constexpr (std::is_same<T, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(acc0, acc1));
                    const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(acc2, acc3));
                    const __nv_bfloat162 b45 = __float22bfloat162_rn(make_float2(acc4, acc5));
                    const __nv_bfloat162 b67 = __float22bfloat162_rn(make_float2(acc6, acc7));
                    res.x = *reinterpret_cast<const uint32_t*>(&b01);
                    res.y = *reinterpret_cast<const uint32_t*>(&b23);
                    res.z = *reinterpret_cast<const uint32_t*>(&b45);
                    res.w = *reinterpret_cast<const uint32_t*>(&b67);
#else
                    res.x = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc0))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc1))) << 16);
                    res.y = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc2))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc3))) << 16);
                    res.z = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc4))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc5))) << 16);
                    res.w = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc6))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc7))) << 16);
#endif
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
                    const __half2 h01 = __float22half2_rn(make_float2(acc0, acc1));
                    const __half2 h23 = __float22half2_rn(make_float2(acc2, acc3));
                    const __half2 h45 = __float22half2_rn(make_float2(acc4, acc5));
                    const __half2 h67 = __float22half2_rn(make_float2(acc6, acc7));
                    res.x = *reinterpret_cast<const uint32_t*>(&h01);
                    res.y = *reinterpret_cast<const uint32_t*>(&h23);
                    res.z = *reinterpret_cast<const uint32_t*>(&h45);
                    res.w = *reinterpret_cast<const uint32_t*>(&h67);
#else
                    res.x = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc0))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc1))) << 16);
                    res.y = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc2))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc3))) << 16);
                    res.z = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc4))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc5))) << 16);
                    res.w = static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc6))) |
                            (static_cast<uint32_t>(moeHalfToRawBits<T>(static_cast<T>(acc7))) << 16);
#endif
                }
                outVec[v] = res;
            }
            return;
        }
    }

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
            for (sd::LongType v = colIdx; v < vecD; v += colStride) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll 4
                for (sd::LongType k = 0; k < topK; k++) {
                    const float wk = wToken[k * wStrideK];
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

    // Vectorized 128-bit double2 fast path for contiguous float64 rows (D even, 16-byte aligned).
    if constexpr (std::is_same<T, double>::value) {
        const T* eoToken = expertOutputs + t * eoStrideT;
        T* outToken = output + t * outStrideT;
        if (eoStrideD == 1 && outStrideD == 1 && (D & 1) == 0 && (eoStrideK & 1) == 0 &&
            ((reinterpret_cast<uintptr_t>(eoToken) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(outToken) & 15u) == 0u)) {
            const sd::LongType vecD = D >> 1;
            const sd::LongType eoVecStrideK = eoStrideK >> 1;
            const double2* eoVec = reinterpret_cast<const double2*>(eoToken);
            double2* outVec = reinterpret_cast<double2*>(outToken);
            for (sd::LongType v = colIdx; v < vecD; v += colStride) {
                double2 acc = make_double2(0.0, 0.0);
                #pragma unroll 4
                for (sd::LongType k = 0; k < topK; k++) {
                    const double wk = wToken[k * wStrideK];
                    const double2 e = eoVec[k * eoVecStrideK + v];
                    acc.x += wk * e.x;
                    acc.y += wk * e.y;
                }
                outVec[v] = acc;
            }
            return;
        }
    }

    // General scalar path: handles arbitrary strides, F-order, stepped, and unaligned views.
    for (sd::LongType d = colIdx; d < D; d += colStride) {
        AccT acc = static_cast<AccT>(0);
        for (sd::LongType k = 0; k < topK; k++) {
            const T eoVal = expertOutputs[t * eoStrideT + k * eoStrideK + d * eoStrideD];
            acc += wToken[k * wStrideK] * static_cast<AccT>(eoVal);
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

    // No work to write (a zero-block launch is an invalid configuration).
    if (T_tokens == 0 || D == 0) return;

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

    const dim3 dims         = getLaunchDims("moe_weighted_sum");
    const int  maxBlockSize = dims.y > 0 ? static_cast<int>(dims.y) : 256;

    // Estimate per-row vectorized work items so 2D column-tiling spreads decode batches across SMs
    // without launching under-filled warps. The kernel independently verifies per-token 16B alignment.
    constexpr int vecElems =
        (std::is_same<T, bfloat16>::value || std::is_same<T, float16>::value) ? 8 :
        std::is_same<T, float>::value ? 4 :
        std::is_same<T, double>::value ? 2 : 1;
    const bool vecRowShape = (vecElems > 1) && (eoStrideD == 1) && (outStrideD == 1) &&
                             ((D % vecElems) == 0) && ((eoStrideK % vecElems) == 0);
    const sd::LongType workItems = vecRowShape ? (D / vecElems) : D;

    int launchBlockSize = maxBlockSize;
    int colTiles = 1;
    if (T_tokens <= 16 && workItems >= 128) {
        const int tileBlock = ((workItems <= 512 && T_tokens <= 8) || (workItems <= 1024 && T_tokens <= 4))
                                  ? (maxBlockSize < 32 ? maxBlockSize : 32)
                                  : (maxBlockSize < 64 ? maxBlockSize : 64);
        const int targetBlocks = 128;
        const int maxTilesByTarget = (targetBlocks + static_cast<int>(T_tokens) - 1) / static_cast<int>(T_tokens);
        const sd::LongType maxTilesByWork = workItems / tileBlock;
        const sd::LongType bounded = maxTilesByWork < maxTilesByTarget ? maxTilesByWork : maxTilesByTarget;
        const int chosen = static_cast<int>(bounded < 32 ? bounded : 32);
        if (chosen > 1) {
            colTiles = chosen;
            launchBlockSize = tileBlock;
        }
    } else if (T_tokens <= 64 && workItems >= 512 && maxBlockSize >= 128) {
        const int targetBlocks = 128;
        const int maxTilesByTarget = (targetBlocks + static_cast<int>(T_tokens) - 1) / static_cast<int>(T_tokens);
        const sd::LongType maxTilesByWork = workItems / maxBlockSize;
        const sd::LongType bounded = maxTilesByWork < maxTilesByTarget ? maxTilesByWork : maxTilesByTarget;
        const int chosen = static_cast<int>(bounded < 4 ? bounded : 4);
        if (chosen > 1) {
            colTiles = chosen;
        }
    }

    const dim3 grid(static_cast<unsigned int>(T_tokens), static_cast<unsigned int>(colTiles), 1u);

    const T*    eoPtr  = expertOutputs->specialBufferasT<T>();
    const AccT* wPtr   = weightsAcc->specialBufferasT<AccT>();
    T*          outPtr = output->specialBufferasT<T>();

    moeWeightedSumDenseKernel<T><<<grid, launchBlockSize, 0, *context->getCudaStream()>>>(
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
