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

#include <ops/declarable/helpers/two_way_cross_attention.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <cfloat>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/cuda/two_way_cross_attention_rows.cuh>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int TWA_BP_WARP_SIZE = 32;

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// A block of a whole number of warps for a reduction over n elements, at most `cap` threads (the .cuh helper
// twoWayCrossAttentionThreads(n) is this with cap == 256).
static int twoWayCrossAttentionThreadsCapped(LongType n, int cap) {
  if (n >= cap) return cap;
  const int threads = static_cast<int>((n + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE) * TWA_BP_WARP_SIZE;
  return threads < TWA_BP_WARP_SIZE ? TWA_BP_WARP_SIZE : threads;
}

// Accumulator/scratch type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// The recomputed attention weights: twoWayCrossAttentionLogitsKernel / twoWayCrossAttentionSoftmaxKernel
// (two_way_cross_attention_rows.cuh), the forward's own kernels.

// dL/dAttnWeights = gradOut @ V^T => dLdAttn[i][j] = sum_d(gradOut[i][d] * V[j][d])
template <typename T>
SD_KERNEL void bpDLdAttnKernel(
    const T* __restrict__ gradOut,
    const T* __restrict__ V,
    typename AccType<T>::type* __restrict__ dLdAttn,
    const LongType qLen,
    const LongType kLen,
    const LongType dim) {

    using AccT = typename AccType<T>::type;

    const int i = blockIdx.y;
    const int j = blockIdx.x;
    if (i >= qLen || j >= kLen) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    const int lane = threadIdx.x % TWA_BP_WARP_SIZE;
    const int wid = threadIdx.x / TWA_BP_WARP_SIZE;
    const int numWarps = (blockDim.x + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE;

    AccT threadDot = static_cast<AccT>(0);
    for (LongType d = threadIdx.x; d < dim; d += blockDim.x)
        threadDot += static_cast<AccT>(gradOut[i * dim + d]) * static_cast<AccT>(V[j * dim + d]);

    AccT dot = sd::device::blockReduceSum(threadDot, warpBuf);

    if (threadIdx.x == 0)
        dLdAttn[i * kLen + j] = dot;
}

// dL/dV = attnWeights^T @ gradOut => dLdV[j][d] = sum_i(attnWeights[i][j] * gradOut[i][d])
// Uses a 16x16 shared-memory tiled GEMM (coalesced transpose load of attnWeights) when blockDim.x == 256,
// preserving exact ascending i order (0-ULP identical) with 16x fewer global HBM reads.
template <typename T>
SD_KERNEL void bpDLdVKernel(
    const typename AccType<T>::type* __restrict__ attnWeights,
    const T* __restrict__ gradOut,
    T* __restrict__ dLdV,
    const LongType qLen,
    const LongType kLen,
    const LongType dim) {

    using AccT = typename AccType<T>::type;

    if (blockDim.x == 256) {
        constexpr int TILE = 16;
        __shared__ AccT sA[TILE][TILE + 1];  // sA[jLocal][iLocal] = attnWeights[iBase + iLocal, jBase + jLocal]
        __shared__ AccT sB[TILE][TILE + 1];  // sB[iLocal][dLocal] = gradOut[iBase + iLocal, dBase + dLocal]

        const int ty = static_cast<int>(threadIdx.x) >> 4;
        const int tx = static_cast<int>(threadIdx.x) & 15;
        const LongType tilesM = (kLen + TILE - 1) / TILE;
        const LongType tilesN = (dim + TILE - 1) / TILE;
        const LongType numTiles = tilesM * tilesN;

        for (LongType tileIdx = blockIdx.x; tileIdx < numTiles; tileIdx += gridDim.x) {
            const LongType jBase = (tileIdx / tilesN) * TILE;
            const LongType dBase = (tileIdx % tilesN) * TILE;
            const LongType j = jBase + ty;
            const LongType d = dBase + tx;

            AccT acc = static_cast<AccT>(0);
            for (LongType iBase = 0; iBase < qLen; iBase += TILE) {
                const LongType iLoad = iBase + ty;
                const LongType jLoad = jBase + tx;
                // Coalesced load along kLen, transposed into sA[tx][ty]
                sA[tx][ty] = (iLoad < qLen && jLoad < kLen) ? attnWeights[iLoad * kLen + jLoad] : static_cast<AccT>(0);
                sB[ty][tx] = (iLoad < qLen && d < dim) ? static_cast<AccT>(gradOut[iLoad * dim + d]) : static_cast<AccT>(0);
                __syncthreads();

                const int tileK = (qLen - iBase < TILE) ? static_cast<int>(qLen - iBase) : TILE;
                for (int k = 0; k < tileK; ++k) {
                    acc += sA[ty][k] * sB[k][tx];
                }
                __syncthreads();
            }

            if (j < kLen && d < dim) {
                dLdV[j * dim + d] = static_cast<T>(acc);
            }
        }
        return;
    }

    const LongType total = kLen * dim;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<LongType>(blockDim.x) * gridDim.x) {
        const LongType j = idx / dim;
        const LongType d = idx % dim;

        AccT acc = static_cast<AccT>(0);
        for (LongType i = 0; i < qLen; i++) {
            acc += attnWeights[i * kLen + j] * static_cast<AccT>(gradOut[i * dim + d]);
        }
        dLdV[j * dim + d] = static_cast<T>(acc);
    }
}

// Softmax backward: dL/dLogits = attnWeights * (dLdAttn - rowwise_dot(dLdAttn, attnWeights))
template <typename AccT>
SD_KERNEL void bpSoftmaxBackwardKernel(
    const AccT* __restrict__ attnWeights,
    AccT* __restrict__ dLdAttn,  // in: dL/dAttnWeights, out: dL/dLogits
    const LongType rows,
    const LongType cols) {

    const int i = blockIdx.x;
    if (i >= rows) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    const int lane = threadIdx.x % TWA_BP_WARP_SIZE;
    const int wid = threadIdx.x / TWA_BP_WARP_SIZE;
    const int numWarps = (blockDim.x + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE;

    // Compute dot(dLdAttn[i], attnWeights[i])
    AccT threadDot = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < cols; j += blockDim.x)
        threadDot += dLdAttn[i * cols + j] * attnWeights[i * cols + j];

    threadDot = sd::device::warpReduceSum(threadDot);
    if (lane == 0) warpBuf[wid] = threadDot;
    __syncthreads();

    AccT rowDot = static_cast<AccT>(0);
    if (threadIdx.x < numWarps) rowDot = warpBuf[threadIdx.x];
    rowDot = sd::device::warpReduceSum(rowDot);
    __shared__ AccT sharedDot;
    if (threadIdx.x == 0) sharedDot = rowDot;
    __syncthreads();

    // dL/dLogits[i][j] = softmaxGradient(attnWeights[i][j], dLdAttn[i][j], dot)
    const kernelspec::ScalarSoftmaxLane<AccT> softmax{};
    for (LongType j = threadIdx.x; j < cols; j += blockDim.x)
        dLdAttn[i * cols + j] =
            kernelspec::softmaxGradient(softmax, attnWeights[i * cols + j], dLdAttn[i * cols + j], sharedDot);
}

// dL/dQ = dL/dLogits @ K * scale => dLdQ[i][d] = sum_j(dLdLogits[i][j] * K[j][d]) * scale
template <typename T>
SD_KERNEL void bpDLdQKernel(
    const typename AccType<T>::type* __restrict__ dLdLogits,
    const T* __restrict__ K,
    T* __restrict__ dLdQ,
    const LongType qLen,
    const LongType kLen,
    const LongType dim,
    const typename AccType<T>::type scale) {

    using AccT = typename AccType<T>::type;

    if (blockDim.x == 256) {
        constexpr int TILE = 16;
        __shared__ AccT sA[TILE][TILE + 1];
        __shared__ AccT sB[TILE][TILE + 1];

        const int ty = static_cast<int>(threadIdx.x) >> 4;
        const int tx = static_cast<int>(threadIdx.x) & 15;
        const LongType tilesM = (qLen + TILE - 1) / TILE;
        const LongType tilesN = (dim + TILE - 1) / TILE;
        const LongType numTiles = tilesM * tilesN;

        for (LongType tileIdx = blockIdx.x; tileIdx < numTiles; tileIdx += gridDim.x) {
            const LongType i = (tileIdx / tilesN) * TILE + ty;
            const LongType d = (tileIdx % tilesN) * TILE + tx;

            AccT acc = static_cast<AccT>(0);
            for (LongType jBase = 0; jBase < kLen; jBase += TILE) {
                const LongType jA = jBase + tx;
                sA[ty][tx] = (i < qLen && jA < kLen) ? dLdLogits[i * kLen + jA] : static_cast<AccT>(0);
                const LongType jB = jBase + ty;
                sB[ty][tx] = (jB < kLen && d < dim) ? static_cast<AccT>(K[jB * dim + d]) : static_cast<AccT>(0);
                __syncthreads();

                const int tileK = (kLen - jBase < TILE) ? static_cast<int>(kLen - jBase) : TILE;
                for (int k = 0; k < tileK; ++k) {
                    acc += sA[ty][k] * sB[k][tx];
                }
                __syncthreads();
            }

            if (i < qLen && d < dim) {
                dLdQ[i * dim + d] = static_cast<T>(acc * static_cast<AccT>(scale));
            }
        }
        return;
    }

    const LongType total = qLen * dim;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<LongType>(blockDim.x) * gridDim.x) {
        const LongType i = idx / dim;
        const LongType d = idx % dim;

        AccT acc = static_cast<AccT>(0);
        for (LongType j = 0; j < kLen; j++) {
            acc += dLdLogits[i * kLen + j] * static_cast<AccT>(K[j * dim + d]);
        }
        dLdQ[i * dim + d] = static_cast<T>(acc * static_cast<AccT>(scale));
    }
}

// dL/dK = dL/dLogits^T @ Q * scale => dLdK[j][d] = sum_i(dLdLogits[i][j] * Q[i][d]) * scale
template <typename T>
SD_KERNEL void bpDLdKKernel(
    const typename AccType<T>::type* __restrict__ dLdLogits,
    const T* __restrict__ Q,
    T* __restrict__ dLdK,
    const LongType qLen,
    const LongType kLen,
    const LongType dim,
    const typename AccType<T>::type scale) {

    using AccT = typename AccType<T>::type;

    if (blockDim.x == 256) {
        constexpr int TILE = 16;
        __shared__ AccT sA[TILE][TILE + 1];  // sA[jLocal][iLocal] = dLdLogits[iBase + iLocal, jBase + jLocal]
        __shared__ AccT sB[TILE][TILE + 1];  // sB[iLocal][dLocal] = Q[iBase + iLocal, dBase + dLocal]

        const int ty = static_cast<int>(threadIdx.x) >> 4;
        const int tx = static_cast<int>(threadIdx.x) & 15;
        const LongType tilesM = (kLen + TILE - 1) / TILE;
        const LongType tilesN = (dim + TILE - 1) / TILE;
        const LongType numTiles = tilesM * tilesN;

        for (LongType tileIdx = blockIdx.x; tileIdx < numTiles; tileIdx += gridDim.x) {
            const LongType jBase = (tileIdx / tilesN) * TILE;
            const LongType dBase = (tileIdx % tilesN) * TILE;
            const LongType j = jBase + ty;
            const LongType d = dBase + tx;

            AccT acc = static_cast<AccT>(0);
            for (LongType iBase = 0; iBase < qLen; iBase += TILE) {
                const LongType iLoad = iBase + ty;
                const LongType jLoad = jBase + tx;
                sA[tx][ty] = (iLoad < qLen && jLoad < kLen) ? dLdLogits[iLoad * kLen + jLoad] : static_cast<AccT>(0);
                sB[ty][tx] = (iLoad < qLen && d < dim) ? static_cast<AccT>(Q[iLoad * dim + d]) : static_cast<AccT>(0);
                __syncthreads();

                const int tileK = (qLen - iBase < TILE) ? static_cast<int>(qLen - iBase) : TILE;
                for (int k = 0; k < tileK; ++k) {
                    acc += sA[ty][k] * sB[k][tx];
                }
                __syncthreads();
            }

            if (j < kLen && d < dim) {
                dLdK[j * dim + d] = static_cast<T>(acc * static_cast<AccT>(scale));
            }
        }
        return;
    }

    const LongType total = kLen * dim;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<LongType>(blockDim.x) * gridDim.x) {
        const LongType j = idx / dim;
        const LongType d = idx % dim;

        AccT acc = static_cast<AccT>(0);
        for (LongType i = 0; i < qLen; i++) {
            acc += dLdLogits[i * kLen + j] * static_cast<AccT>(Q[i * dim + d]);
        }
        dLdK[j * dim + d] = static_cast<T>(acc * static_cast<AccT>(scale));
    }
}

template <typename T>
void twoWayCrossAttentionBpCudaLauncher(
    const cudaStream_t* stream,
    const void* vTokenQ, const void* vTokenK, const void* vTokenV,
    const void* vImageQ, const void* vImageK, const void* vImageV,
    const void* vGradTokenOut, const void* vGradImageOut,
    void* vDLdTokenQ, void* vDLdTokenK, void* vDLdTokenV,
    void* vDLdImageQ, void* vDLdImageK, void* vDLdImageV,
    void* vAttn1, void* vAttn2,
    LongType tokenLen, LongType imageLen, LongType dim, double scale,
    dim3 dotDims, dim3 rowDims, dim3 tokDims, dim3 imgDims) {

    auto tokenQ = reinterpret_cast<const T*>(vTokenQ);
    auto tokenK = reinterpret_cast<const T*>(vTokenK);
    auto tokenV = reinterpret_cast<const T*>(vTokenV);
    auto imageQ = reinterpret_cast<const T*>(vImageQ);
    auto imageK = reinterpret_cast<const T*>(vImageK);
    auto imageV = reinterpret_cast<const T*>(vImageV);
    auto gradTokenOut = reinterpret_cast<const T*>(vGradTokenOut);
    auto gradImageOut = reinterpret_cast<const T*>(vGradImageOut);
    auto dLdTokenQ = reinterpret_cast<T*>(vDLdTokenQ);
    auto dLdTokenK = reinterpret_cast<T*>(vDLdTokenK);
    auto dLdTokenV = reinterpret_cast<T*>(vDLdTokenV);
    auto dLdImageQ = reinterpret_cast<T*>(vDLdImageQ);
    auto dLdImageK = reinterpret_cast<T*>(vDLdImageK);
    auto dLdImageV = reinterpret_cast<T*>(vDLdImageV);
    using AccT = typename AccType<T>::type;
    auto attn1 = reinterpret_cast<AccT*>(vAttn1);  // [tokenLen, imageLen]
    auto attn2 = reinterpret_cast<AccT*>(vAttn2);  // [imageLen, tokenLen]

    // dotDims / rowDims / tokDims / imgDims were validated by the public entry before the bracket opened. The dot block cap is the
    // named y; a short embedding keeps its warp-rounded block.
    int dotThreads = static_cast<int>(dotDims.y);
    if (dim < dotThreads) {
        dotThreads = ((dim + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE) * TWA_BP_WARP_SIZE;
        if (dotThreads < TWA_BP_WARP_SIZE) dotThreads = TWA_BP_WARP_SIZE;
    }
    int numWarps = (dotThreads + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE;
    size_t sharedSize = std::max<size_t>(numWarps * sizeof(AccT), dotDims.z);

    // ---- Direction 1: tokenOut = softmax(tokenQ @ imageK^T * scale) @ imageV ----
    {
        // Recompute attention weights
        dim3 grid1(imageLen, tokenLen);
        twoWayCrossAttentionLogitsKernel<T><<<grid1, dotThreads, sharedSize, *stream>>>(
            tokenQ, imageK, attn1, tokenLen, imageLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpLogits1 failed");

        const int smThreads = twoWayCrossAttentionThreadsCapped(imageLen, static_cast<int>(rowDims.y));
        const int smWarps = (smThreads + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE;
        const size_t smShared = std::max<size_t>(smWarps * sizeof(AccT), rowDims.z);
        twoWayCrossAttentionSoftmaxKernel<AccT><<<tokenLen, smThreads, smShared, *stream>>>(
            attn1, tokenLen, imageLen);
        DebugHelper::checkGlobalErrorCode("bpSoftmax1 failed");

        // dL/dImageValue = attn1^T @ gradTokenOut
        bpDLdVKernel<T><<<imgDims.x, imgDims.y, imgDims.z, *stream>>>(
            attn1, gradTokenOut, dLdImageV, tokenLen, imageLen, dim);
        DebugHelper::checkGlobalErrorCode("bpDLdImageV failed");

        // dL/dAttn1 -> stored in attn2 temporarily
        dim3 gridAttn1(imageLen, tokenLen);
        bpDLdAttnKernel<T><<<gridAttn1, dotThreads, sharedSize, *stream>>>(
            gradTokenOut, imageV, attn2, tokenLen, imageLen, dim);
        DebugHelper::checkGlobalErrorCode("bpDLdAttn1 failed");

        // Softmax backward: attn2 = attn1 * (attn2 - rowDot) => dL/dLogits
        bpSoftmaxBackwardKernel<AccT><<<tokenLen, smThreads, smShared, *stream>>>(
            attn1, attn2, tokenLen, imageLen);
        DebugHelper::checkGlobalErrorCode("bpSoftmaxBack1 failed");

        // dL/dTokenQuery = dL/dLogits @ imageKey * scale
        bpDLdQKernel<T><<<tokDims.x, tokDims.y, tokDims.z, *stream>>>(
            attn2, imageK, dLdTokenQ, tokenLen, imageLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpDLdTokenQ failed");

        // dL/dImageKey = dL/dLogits^T @ tokenQuery * scale
        bpDLdKKernel<T><<<imgDims.x, imgDims.y, imgDims.z, *stream>>>(
            attn2, tokenQ, dLdImageK, tokenLen, imageLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpDLdImageK failed");
    }

    // ---- Direction 2: imageOut = softmax(imageQ @ tokenK^T * scale) @ tokenV ----
    {
        // Recompute attention weights
        dim3 grid2(tokenLen, imageLen);
        twoWayCrossAttentionLogitsKernel<T><<<grid2, dotThreads, sharedSize, *stream>>>(
            imageQ, tokenK, attn2, imageLen, tokenLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpLogits2 failed");

        const int smThreads = twoWayCrossAttentionThreadsCapped(tokenLen, static_cast<int>(rowDims.y));
        const int smWarps = (smThreads + TWA_BP_WARP_SIZE - 1) / TWA_BP_WARP_SIZE;
        const size_t smShared = std::max<size_t>(smWarps * sizeof(AccT), rowDims.z);
        twoWayCrossAttentionSoftmaxKernel<AccT><<<imageLen, smThreads, smShared, *stream>>>(
            attn2, imageLen, tokenLen);
        DebugHelper::checkGlobalErrorCode("bpSoftmax2 failed");

        // dL/dTokenValue = attn2^T @ gradImageOut
        bpDLdVKernel<T><<<tokDims.x, tokDims.y, tokDims.z, *stream>>>(
            attn2, gradImageOut, dLdTokenV, imageLen, tokenLen, dim);
        DebugHelper::checkGlobalErrorCode("bpDLdTokenV failed");

        // dL/dAttn2 -> stored in attn1 temporarily
        dim3 gridAttn2(tokenLen, imageLen);
        bpDLdAttnKernel<T><<<gridAttn2, dotThreads, sharedSize, *stream>>>(
            gradImageOut, tokenV, attn1, imageLen, tokenLen, dim);
        DebugHelper::checkGlobalErrorCode("bpDLdAttn2 failed");

        // Softmax backward
        bpSoftmaxBackwardKernel<AccT><<<imageLen, smThreads, smShared, *stream>>>(
            attn2, attn1, imageLen, tokenLen);
        DebugHelper::checkGlobalErrorCode("bpSoftmaxBack2 failed");

        // dL/dImageQuery = dL/dLogits @ tokenKey * scale
        bpDLdQKernel<T><<<imgDims.x, imgDims.y, imgDims.z, *stream>>>(
            attn1, tokenK, dLdImageQ, imageLen, tokenLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpDLdImageQ failed");

        // dL/dTokenKey = dL/dLogits^T @ imageQuery * scale
        bpDLdKKernel<T><<<tokDims.x, tokDims.y, tokDims.z, *stream>>>(
            attn1, imageQ, dLdTokenK, imageLen, tokenLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("bpDLdTokenK failed");
    }
}

BUILD_SINGLE_TEMPLATE(void twoWayCrossAttentionBpCudaLauncher,
                      (const cudaStream_t* stream,
                       const void* vTokenQ, const void* vTokenK, const void* vTokenV,
                       const void* vImageQ, const void* vImageK, const void* vImageV,
                       const void* vGradTokenOut, const void* vGradImageOut,
                       void* vDLdTokenQ, void* vDLdTokenK, void* vDLdTokenV,
                       void* vDLdImageQ, void* vDLdImageK, void* vDLdImageV,
                       void* vAttn1, void* vAttn2,
                       LongType tokenLen, LongType imageLen, LongType dim, double scale,
                       dim3 dotDims, dim3 rowDims, dim3 tokDims, dim3 imgDims),
                      SD_FLOAT_TYPES);

static bool isContiguousC(NDArray* a) {
    if (a == nullptr || a->lengthOf() == 0) return true;
    if (a->offset() != 0) return false;
    const int r = a->rankOf();
    if (r == 0) return true;
    LongType expected = 1;
    for (int d = r - 1; d >= 0; --d) {
        const LongType s = a->sizeAt(d);
        if (s > 1 && a->strideAt(d) != expected) return false;
        expected *= s;
    }
    return true;
}

void twoWayCrossAttentionBp(
    NDArray* tokenQuery, NDArray* tokenKey, NDArray* tokenValue,
    NDArray* imageQuery, NDArray* imageKey, NDArray* imageValue,
    NDArray* gradTokenOut, NDArray* gradImageOut,
    NDArray* dLdTokenQuery, NDArray* dLdTokenKey, NDArray* dLdTokenValue,
    NDArray* dLdImageQuery, NDArray* dLdImageKey, NDArray* dLdImageValue,
    double scale, LaunchContext* context) {

    auto rank = tokenQuery->rankOf();
    auto stream = context->getCudaStream();

    // rank 2: [seq, dim]; rank 3: [batch, seq, dim] (each batch element is processed via pointer arithmetic).
    const LongType batchSize = rank == 2 ? 1 : tokenQuery->sizeAt(0);
    const LongType tokenLen = tokenQuery->sizeAt(rank == 2 ? 0 : 1);
    const LongType imageLen = imageQuery->sizeAt(rank == 2 ? 0 : 1);
    const LongType dim = tokenQuery->sizeAt(rank == 2 ? 1 : 2);

    // Every named geometry is validated before the temps are allocated and before the bracket opens.
    const LongType longerSide = tokenLen > imageLen ? tokenLen : imageLen;
    const dim3 dotDims = namedBlockDims("two_way_cross_attention_rows", longerSide, 32, 1024, 32);
    const dim3 rowDims = namedBlockDims("two_way_cross_attention_rows", longerSide, 32, 1024, 32);
    const dim3 tokDims = getGridStrideLaunchDims("two_way_cross_attention_map", tokenLen * dim);
    const dim3 imgDims = getGridStrideLaunchDims("two_way_cross_attention_map", imageLen * dim);

    auto accDtype = tokenQuery->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;

    NDArray* tqC = isContiguousC(tokenQuery) ? tokenQuery : tokenQuery->dup('c');
    NDArray* tkC = isContiguousC(tokenKey) ? tokenKey : tokenKey->dup('c');
    NDArray* tvC = isContiguousC(tokenValue) ? tokenValue : tokenValue->dup('c');
    NDArray* iqC = isContiguousC(imageQuery) ? imageQuery : imageQuery->dup('c');
    NDArray* ikC = isContiguousC(imageKey) ? imageKey : imageKey->dup('c');
    NDArray* ivC = isContiguousC(imageValue) ? imageValue : imageValue->dup('c');
    NDArray* gtoC = isContiguousC(gradTokenOut) ? gradTokenOut : gradTokenOut->dup('c');
    NDArray* gioC = isContiguousC(gradImageOut) ? gradImageOut : gradImageOut->dup('c');

    auto makeOutC = [&](NDArray* out) -> NDArray* {
        if (isContiguousC(out)) return out;
        std::vector<LongType> dims(static_cast<size_t>(out->rankOf()));
        for (int d = 0; d < out->rankOf(); ++d) dims[static_cast<size_t>(d)] = out->sizeAt(d);
        return NDArrayFactory::create('c', dims, out->dataType(), context);
    };
    NDArray* dTqC = makeOutC(dLdTokenQuery);
    NDArray* dTkC = makeOutC(dLdTokenKey);
    NDArray* dTvC = makeOutC(dLdTokenValue);
    NDArray* dIqC = makeOutC(dLdImageQuery);
    NDArray* dIkC = makeOutC(dLdImageKey);
    NDArray* dIvC = makeOutC(dLdImageValue);

    // attn1 / attn2 are written and read by the kernels: created BEFORE the bracket and listed in it. One pair serves every
    // batch element (single stream: the next element's logits kernel is ordered after this element's last reader).
    auto attn1 = NDArrayFactory::create('c', {tokenLen, imageLen}, accDtype, context);
    auto attn2 = NDArrayFactory::create('c', {imageLen, tokenLen}, accDtype, context);

    NDArray::prepareSpecialUse(
        {dTqC, dTkC, dTvC, dIqC, dIkC, dIvC, attn1, attn2},
        {tqC, tkC, tvC, iqC, ikC, ivC, gtoC, gioC});

    if (rank == 2) {
        BUILD_SINGLE_SELECTOR(tqC->dataType(), twoWayCrossAttentionBpCudaLauncher,
                              (stream,
                               tqC->specialBuffer(), tkC->specialBuffer(),
                               tvC->specialBuffer(),
                               iqC->specialBuffer(), ikC->specialBuffer(),
                               ivC->specialBuffer(),
                               gtoC->specialBuffer(), gioC->specialBuffer(),
                               dTqC->specialBuffer(), dTkC->specialBuffer(),
                               dTvC->specialBuffer(),
                               dIqC->specialBuffer(), dIkC->specialBuffer(),
                               dIvC->specialBuffer(),
                               attn1->specialBuffer(), attn2->specialBuffer(),
                               tokenLen, imageLen, dim, scale, dotDims, rowDims, tokDims, imgDims),
                              SD_FLOAT_TYPES);
    } else {
        auto elemSize = tqC->sizeOfT();
        LongType tokenSliceSize = tokenLen * dim;
        LongType imageSliceSize = imageLen * dim;

        auto dt = tqC->dataType();

        for (LongType b = 0; b < batchSize; b++) {
            LongType tokOff = b * tokenSliceSize * elemSize;
            LongType imgOff = b * imageSliceSize * elemSize;

            const void* tQBuf = static_cast<const int8_t*>(tqC->specialBuffer()) + tokOff;
            const void* tKBuf = static_cast<const int8_t*>(tkC->specialBuffer()) + tokOff;
            const void* tVBuf = static_cast<const int8_t*>(tvC->specialBuffer()) + tokOff;
            const void* iQBuf = static_cast<const int8_t*>(iqC->specialBuffer()) + imgOff;
            const void* iKBuf = static_cast<const int8_t*>(ikC->specialBuffer()) + imgOff;
            const void* iVBuf = static_cast<const int8_t*>(ivC->specialBuffer()) + imgOff;
            const void* gTOBuf = static_cast<const int8_t*>(gtoC->specialBuffer()) + tokOff;
            const void* gIOBuf = static_cast<const int8_t*>(gioC->specialBuffer()) + imgOff;
            void* dTQBuf = static_cast<int8_t*>(dTqC->specialBuffer()) + tokOff;
            void* dTKBuf = static_cast<int8_t*>(dTkC->specialBuffer()) + tokOff;
            void* dTVBuf = static_cast<int8_t*>(dTvC->specialBuffer()) + tokOff;
            void* dIQBuf = static_cast<int8_t*>(dIqC->specialBuffer()) + imgOff;
            void* dIKBuf = static_cast<int8_t*>(dIkC->specialBuffer()) + imgOff;
            void* dIVBuf = static_cast<int8_t*>(dIvC->specialBuffer()) + imgOff;

            BUILD_SINGLE_SELECTOR(dt, twoWayCrossAttentionBpCudaLauncher,
                                  (stream,
                                   tQBuf, tKBuf, tVBuf,
                                   iQBuf, iKBuf, iVBuf,
                                   gTOBuf, gIOBuf,
                                   dTQBuf, dTKBuf, dTVBuf,
                                   dIQBuf, dIKBuf, dIVBuf,
                                   attn1->specialBuffer(), attn2->specialBuffer(),
                                   tokenLen, imageLen, dim, scale, dotDims, rowDims, tokDims, imgDims),
                                  SD_FLOAT_TYPES);
        }
    }

    NDArray::registerSpecialUse(
        {dTqC, dTkC, dTvC, dIqC, dIkC, dIvC, attn1, attn2},
        {tqC, tkC, tvC, iqC, ikC, ivC, gtoC, gioC});

    auto finishOutC = [](NDArray* out, NDArray* outC) {
        if (outC != out) {
            out->assign(outC);
            MmulHelper::deleteTemporary(outC);
        }
    };
    finishOutC(dLdTokenQuery, dTqC);
    finishOutC(dLdTokenKey, dTkC);
    finishOutC(dLdTokenValue, dTvC);
    finishOutC(dLdImageQuery, dIqC);
    finishOutC(dLdImageKey, dIkC);
    finishOutC(dLdImageValue, dIvC);

    if (tqC != tokenQuery) MmulHelper::deleteTemporary(tqC);
    if (tkC != tokenKey) MmulHelper::deleteTemporary(tkC);
    if (tvC != tokenValue) MmulHelper::deleteTemporary(tvC);
    if (iqC != imageQuery) MmulHelper::deleteTemporary(iqC);
    if (ikC != imageKey) MmulHelper::deleteTemporary(ikC);
    if (ivC != imageValue) MmulHelper::deleteTemporary(ivC);
    if (gtoC != gradTokenOut) MmulHelper::deleteTemporary(gtoC);
    if (gioC != gradImageOut) MmulHelper::deleteTemporary(gioC);

    // the kernels enqueued above read and write the attention weights: retire them on the stream, not by a plain delete
    MmulHelper::deleteTemporary(attn1);
    MmulHelper::deleteTemporary(attn2);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
