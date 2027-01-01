/* ******************************************************************************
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
// Multi-head Latent Attention (MLA) CUDA implementation
//
// Each CUDA block handles one (batch, head) pair.
// The kernel performs:
//   1. Latent KV decompression via kvDownProj
//   2. Scaled dot-product attention (Q @ K^T * scale, softmax, @ V)
//   3. GQA head mapping
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <ops/declarable/helpers/mla_attention.h>
#include <types/float16.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

constexpr int MLA_WARP_SIZE = 32;
constexpr int MLA_TILE_S = 128;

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

// Accumulator type: use double when T=double for full precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// Warp/block sum+max reductions come from device_primitives.cuh
// (sd::device::warpReduce* / sd::device::blockReduce*).

//////////////////////////////////////////////////////////////////////////////
// MLA Attention Kernel
//
// One block per (batch, head) pair.
// Steps:
//   1. For each sequence position, decompress K and V from latent via matmul
//   2. Compute Q @ K^T * scale -> attention scores
//   3. Softmax over sequence positions
//   4. Weighted sum of V -> output
//
// Uses online softmax for numerical stability.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(512, 1) void mlaAttentionKernel(
    const T* __restrict__ query,          // [B, numHeads, headDim] (squeezed seq=1)
    const T* __restrict__ latentKVCache,  // [B, maxSeqLen, latentDim]
    const T* __restrict__ kvDownProj,     // [latentDim, 2 * numKvHeads * headDim]
    T* __restrict__ output,               // [B, numHeads, headDim] (squeezed seq=1)
    const int batchSize,
    const int numHeads,
    const int numKvHeads,
    const int headDim,
    const int latentDim,
    const int maxSeqLen,
    const int seqLen,
    const float scale) {

    using AccT = typename AccType<T>::type;

    // Block indices
    const int batchIdx = blockIdx.x / numHeads;
    const int headIdx = blockIdx.x % numHeads;
    if (batchIdx >= batchSize) return;

    const int kvHead = headIdx / (numHeads / numKvHeads);  // GQA mapping
    const int kvProjectedDim = numKvHeads * headDim;
    const int projStride = 2 * kvProjectedDim;

    extern __shared__ char sharedBytes[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedBytes);

    // Pointer to query for this (batch, head)
    const T* qRow = query + (batchIdx * numHeads + headIdx) * headDim;

    // Shared memory layout (O(1) in seqLen — safe at 128K-1M context without overflowing 48 KB smem):
    //   sdata[0 .. numWarps-1]           = warp reduction scratch
    //   tileScores[0 .. MLA_TILE_S-1]    = attention logits / exp weights for the active tile
    //   outAcc[0 .. headDim-1]           = running unnormalized online-softmax output accumulator
    const int numWarps = (blockDim.x + MLA_WARP_SIZE - 1) / MLA_WARP_SIZE;
    AccT* tileScores = sdata + numWarps;
    AccT* outAcc = tileScores + MLA_TILE_S;

    for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
        outAcc[d] = static_cast<AccT>(0);
    }
    __syncthreads();

    AccT runningMax = static_cast<AccT>(-1e30);
    AccT runningSum = static_cast<AccT>(0);

    __shared__ AccT sharedNewMax;
    __shared__ AccT sharedPrevScale;
    __shared__ AccT sharedTileSum;

    for (int tileStart = 0; tileStart < seqLen; tileStart += MLA_TILE_S) {
        const int tileLen = (tileStart + MLA_TILE_S < seqLen) ? MLA_TILE_S : (seqLen - tileStart);

        // Pass 1: Compute Q @ K^T * scale for positions in this tile
        for (int s = threadIdx.x; s < tileLen; s += blockDim.x) {
            const T* latentRow = latentKVCache + (batchIdx * maxSeqLen + (tileStart + s)) * latentDim;

            AccT dot = static_cast<AccT>(0);
            for (int d = 0; d < headDim; ++d) {
                AccT kVal = static_cast<AccT>(0);
                const int kColIdx = kvHead * headDim + d;
                for (int l = 0; l < latentDim; ++l) {
                    kVal += static_cast<AccT>(latentRow[l]) * static_cast<AccT>(kvDownProj[l * projStride + kColIdx]);
                }
                dot += static_cast<AccT>(qRow[d]) * kVal;
            }
            tileScores[s] = dot * static_cast<AccT>(scale);
        }
        __syncthreads();

        // Pass 2: Tile max and online-softmax rescale factor
        AccT localMax = static_cast<AccT>(-1e30);
        for (int s = threadIdx.x; s < tileLen; s += blockDim.x) {
            if (tileScores[s] > localMax) localMax = tileScores[s];
        }
        AccT tileMax = sd::device::blockReduceMax(localMax, sdata);
        if (threadIdx.x == 0) {
            AccT newMax = (tileStart == 0 || tileMax > runningMax) ? tileMax : runningMax;
            sharedNewMax = newMax;
            sharedPrevScale = (tileStart == 0) ? static_cast<AccT>(0)
                                               : sd::math::sd_exp<AccT, AccT>(runningMax - newMax);
        }
        __syncthreads();

        const AccT newMax = sharedNewMax;
        const AccT prevScale = sharedPrevScale;

        // Pass 3: Compute unnormalized exp(score - newMax) and tile sum
        AccT localSum = static_cast<AccT>(0);
        for (int s = threadIdx.x; s < tileLen; s += blockDim.x) {
            AccT w = sd::math::sd_exp<AccT, AccT>(tileScores[s] - newMax);
            tileScores[s] = w;
            localSum += w;
        }
        AccT tileSum = sd::device::blockReduceSum(localSum, sdata);
        if (threadIdx.x == 0) {
            sharedTileSum = tileSum;
        }
        __syncthreads();

        // Pass 4: Rescale previous output accumulator and add this tile's weighted V
        for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
            AccT acc = outAcc[d] * prevScale;
            const int vColIdx = kvProjectedDim + kvHead * headDim + d;
            for (int s = 0; s < tileLen; ++s) {
                const T* latentRow = latentKVCache + (batchIdx * maxSeqLen + (tileStart + s)) * latentDim;
                AccT vVal = static_cast<AccT>(0);
                for (int l = 0; l < latentDim; ++l) {
                    vVal += static_cast<AccT>(latentRow[l]) * static_cast<AccT>(kvDownProj[l * projStride + vColIdx]);
                }
                acc += tileScores[s] * vVal;
            }
            outAcc[d] = acc;
        }
        __syncthreads();

        runningMax = newMax;
        runningSum = runningSum * prevScale + sharedTileSum;
    }

    // Final normalization -> output
    T* outRow = output + (batchIdx * numHeads + headIdx) * headDim;
    const AccT invSum = (runningSum > static_cast<AccT>(0)) ? (static_cast<AccT>(1) / runningSum)
                                                            : static_cast<AccT>(0);
    for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
        outRow[d] = static_cast<T>(outAcc[d] * invSum);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Launcher
//////////////////////////////////////////////////////////////////////////////
template <typename T>
void launchMlaAttentionKernel(
    const void* vQuery,
    const void* vLatentKVCache,
    const void* vKvDownProj,
    void* vOutput,
    int batchSize,
    int numHeads,
    int numKvHeads,
    int headDim,
    int latentDim,
    int maxSeqLen,
    int seqLen,
    float scale,
    cudaStream_t stream,
    dim3 dims) {

    const T* query = reinterpret_cast<const T*>(vQuery);
    const T* latentKVCache = reinterpret_cast<const T*>(vLatentKVCache);
    const T* kvDownProj = reinterpret_cast<const T*>(vKvDownProj);
    T* output = reinterpret_cast<T*>(vOutput);

    // dims comes from the public entry: "mla_attention" (256) or "mla_attention_wide" (512), chosen by the same
    // headDim/seqLen > 256 test the launcher always used.
    int threadsPerBlock = static_cast<int>(dims.y);

    // O(1) shared memory in seqLen: warp reduction scratch + MLA_TILE_S scores + headDim online-softmax accumulator.
    // Use sizeof AccType<T>::type: double when T=double, float otherwise.
    int numWarps = (threadsPerBlock + MLA_WARP_SIZE - 1) / MLA_WARP_SIZE;
    size_t sharedMemSize = std::max<size_t>(
        static_cast<size_t>(numWarps + MLA_TILE_S + headDim) * sizeof(typename AccType<T>::type), dims.z);

    mlaAttentionKernel<T><<<dims.x, threadsPerBlock, sharedMemSize, stream>>>(
        query, latentKVCache, kvDownProj, output,
        batchSize, numHeads, numKvHeads, headDim, latentDim, maxSeqLen, seqLen, scale);

    DebugHelper::checkGlobalErrorCode("mlaAttentionKernel failed");
}

BUILD_SINGLE_TEMPLATE(void launchMlaAttentionKernel,
                      (const void* vQuery, const void* vLatentKVCache, const void* vKvDownProj, void* vOutput,
                       int batchSize, int numHeads, int numKvHeads, int headDim, int latentDim, int maxSeqLen,
                       int seqLen, float scale, cudaStream_t stream, dim3 dims),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
void mlaAttention(
    NDArray* query,
    NDArray* latentKVCache,
    NDArray* kvDownProj,
    NDArray* ropeCache,
    NDArray* output,
    int seqLen,
    const MLAConfig& config,
    LaunchContext* context) {

    const int batchSize = static_cast<int>(query->sizeAt(0));
    const int maxSeqLen = static_cast<int>(latentKVCache->sizeAt(1));
    const float scale = config.attScale > 0.0f
        ? config.attScale
        : 1.0f / sqrtf(static_cast<float>(config.headDim));

    auto dtype = query->dataType();

    // Every THROW precedes the bracket: nothing is prepared, so nothing is left unregistered.
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("mlaAttention: Unsupported data type (need a floating-point type)");
    }

    const dim3 dims = namedBlockDims((config.headDim > 256 || seqLen > 256) ? "mla_attention_wide" : "mla_attention",
                                     static_cast<LongType>(batchSize) * config.numHeads, 32, 512, 32);

    NDArray::prepareSpecialUse({output}, {query, latentKVCache, kvDownProj, ropeCache});

    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();
    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(dtype, launchMlaAttentionKernel,
                          (query->specialBuffer(), latentKVCache->specialBuffer(), kvDownProj->specialBuffer(),
                           output->specialBuffer(), batchSize, config.numHeads, config.numKvHeads, config.headDim,
                           config.latentDim, maxSeqLen, seqLen, scale, *stream, dims),
                          SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({output}, {query, latentKVCache, kvDownProj, ropeCache});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
