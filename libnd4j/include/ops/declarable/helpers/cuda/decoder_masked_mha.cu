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
// Fused Decoder Masked Multi-Head Attention CUDA implementation
// One block per (batch, queryHead) pair.
// Shared memory used for Q vector, partial attention scores, and warp reductions.
//
// Every array shares the hidden-state storage T. The projections, RoPE, scores, softmax, weighted sum and
// the cross-head output accumulation run in the DOUBLE_OR_FLOAT32 accumulator over T
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/decoder_masked_mha.cpp takes. K and V are
// rounded to T once, when they are written to the cache; the query stays in the accumulator and the output
// is rounded to T once. When the accumulator is wider than T the heads add into an accumulator-typed
// scratch buffer that is rounded into the output after the main kernel.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <array/NDArray.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <ops/declarable/helpers/decoder_masked_mha.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

constexpr int MHA_WARP_SIZE = 32;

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

// One thread per element (guarded by idx < size, no stride) with __launch_bounds__(256, 2): the named grid cap must cover
// ceil(size / block) and the block may not exceed 256. getGridStrideLaunchDims validates every axis (environment overrides
// included); the checks below reject what would silently skip elements or break the launch bounds.
static dim3 mhaElementwiseDims(LongType size) {
  const dim3 dims = getGridStrideLaunchDims("decoder_masked_mha_map", size);
  if (dims.y > 256)
    THROW_EXCEPTION((std::string("decoder_masked_mha_map: block ") + std::to_string(dims.y) +
                     " exceeds __launch_bounds__(256, 2)").c_str());
  if (size > 0 && static_cast<LongType>(dims.x) * static_cast<LongType>(dims.y) < size)
    THROW_EXCEPTION((std::string("decoder_masked_mha_map: grid cap ") + std::to_string(dims.x) + " x block " +
                     std::to_string(dims.y) + " does not cover " + std::to_string(size) +
                     " elements; the kernels map one thread per element and do not stride").c_str());
  return dims;
}

// Accumulator over the storage T: double when T is double, float otherwise.
template <typename T>
using DecoderMhaAccT = kernelspec::DoubleOrFloat32AccT<T>;

//////////////////////////////////////////////////////////////////////////////
// Warp/block sum+max reductions come from device_primitives.cuh
// (sd::device::warpReduce* / sd::device::blockReduce*).

//////////////////////////////////////////////////////////////////////////////
// Main fused decoder MHA kernel
// Grid: (batch * numHeads)
// Each block computes attention for one (batch, queryHead) pair
//
// Shared memory layout:
//   AccT qVec[headDim]           - Q vector for this head
//   AccT reductionBuf[numWarps]  - for block reductions
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void decoderMaskedMhaKernel(
    const T* __restrict__ hiddenStates,   // [B, 1, H]
    const T* __restrict__ qkvWeight,      // [H, 3*H]
    const T* __restrict__ oWeight,        // [H, H]
    const T* __restrict__ keyCacheIn,     // [B, numKvHeads, maxSeq, headDim]
    const T* __restrict__ valueCacheIn,   // [B, numKvHeads, maxSeq, headDim]
    const T* __restrict__ maskBuf,        // [B, 1, 1, seqLen] or nullptr
    const T* __restrict__ cosBuf,         // [maxSeq, headDim/2] or nullptr
    const T* __restrict__ sinBuf,         // [maxSeq, headDim/2] or nullptr
    DecoderMhaAccT<T>* __restrict__ outputAcc,  // [B, 1, H] accumulator the heads add into
    T* __restrict__ updatedKBuf,          // [B, numKvHeads, maxSeq, headDim]
    T* __restrict__ updatedVBuf,          // [B, numKvHeads, maxSeq, headDim]
    const int numHeads,
    const int numKvHeads,
    const int headDim,
    const int hiddenDim,
    const int cachePosition,
    const int kvCacheMaxSeq,
    const int ropeType,
    const DecoderMhaAccT<T> attScale,
    const LongType batch) {

    using AccT = DecoderMhaAccT<T>;

    const int blockId = blockIdx.x;
    const int batchIdx = blockId / numHeads;
    const int headIdx = blockId % numHeads;

    if (batchIdx >= batch) return;

    // GQA mapping
    const int kvHeadIdx = headIdx * numKvHeads / numHeads;

    extern __shared__ char sharedMem[];
    AccT* qVec = reinterpret_cast<AccT*>(sharedMem);
    const int tileBufCap = (headDim > static_cast<int>(blockDim.x)) ? headDim : static_cast<int>(blockDim.x);
    AccT* tileBuf = qVec + headDim;
    AccT* reductionBuf = tileBuf + tileBufCap;

    const int seqLen = cachePosition + 1;
    const LongType totalQkvDim = 3 * hiddenDim;
    const LongType qSize = numHeads * headDim;

    // Step 1: Compute Q for this head via QKV projection
    // Q[d] = sum_k hidden[k] * qkvWeight[k, headIdx*headDim + d]
    const T* hRow = hiddenStates + batchIdx * hiddenDim;
    for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
        AccT sum = static_cast<AccT>(0);
        LongType colIdx = headIdx * headDim + d;
        for (int k = 0; k < hiddenDim; ++k) {
            sum += static_cast<AccT>(hRow[k]) * static_cast<AccT>(qkvWeight[k * totalQkvDim + colIdx]);
        }
        qVec[d] = sum;
    }
    __syncthreads();

    // Step 2: Compute K and V for this KV head (only one thread block per KV head group needs to do this).
    // Project K once into tileBuf[0..headDim-1], then apply RoPE in-place so each K channel is projected
    // once instead of twice.
    if (headIdx % (numHeads / numKvHeads) == 0) {
        const LongType cacheOffset =
            ((static_cast<LongType>(batchIdx) * numKvHeads + kvHeadIdx) * kvCacheMaxSeq + cachePosition) * headDim;
        for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
            AccT kSum = static_cast<AccT>(0);
            LongType kColIdx = qSize + kvHeadIdx * headDim + d;
            for (int k = 0; k < hiddenDim; ++k) {
                kSum += static_cast<AccT>(hRow[k]) * static_cast<AccT>(qkvWeight[k * totalQkvDim + kColIdx]);
            }
            tileBuf[d] = kSum;

            AccT vSum = static_cast<AccT>(0);
            LongType vColIdx = qSize + numKvHeads * headDim + kvHeadIdx * headDim + d;
            for (int k = 0; k < hiddenDim; ++k) {
                vSum += static_cast<AccT>(hRow[k]) * static_cast<AccT>(qkvWeight[k * totalQkvDim + vColIdx]);
            }
            updatedVBuf[cacheOffset + d] = static_cast<T>(vSum);
        }
        __syncthreads();

        if (ropeType == 1 && cosBuf != nullptr && sinBuf != nullptr) {
            const int halfDim = headDim / 2;
            for (int i = threadIdx.x; i < halfDim; i += blockDim.x) {
                const AccT c = static_cast<AccT>(cosBuf[cachePosition * halfDim + i]);
                const AccT s = static_cast<AccT>(sinBuf[cachePosition * halfDim + i]);
                const AccT x0 = tileBuf[i];
                const AccT x1 = tileBuf[i + halfDim];
                updatedKBuf[cacheOffset + i] = static_cast<T>(x0 * c - x1 * s);
                updatedKBuf[cacheOffset + i + halfDim] = static_cast<T>(x0 * s + x1 * c);
            }
            if ((headDim & 1) && threadIdx.x == 0) {
                updatedKBuf[cacheOffset + headDim - 1] = static_cast<T>(tileBuf[headDim - 1]);
            }
        } else if (ropeType == 2 && cosBuf != nullptr && sinBuf != nullptr) {
            const int halfDim = headDim / 2;
            for (int i = threadIdx.x; i < halfDim; i += blockDim.x) {
                const AccT c = static_cast<AccT>(cosBuf[cachePosition * halfDim + i]);
                const AccT s = static_cast<AccT>(sinBuf[cachePosition * halfDim + i]);
                const AccT x0 = tileBuf[2 * i];
                const AccT x1 = tileBuf[2 * i + 1];
                updatedKBuf[cacheOffset + 2 * i] = static_cast<T>(x0 * c - x1 * s);
                updatedKBuf[cacheOffset + 2 * i + 1] = static_cast<T>(x0 * s + x1 * c);
            }
            if ((headDim & 1) && threadIdx.x == 0) {
                updatedKBuf[cacheOffset + headDim - 1] = static_cast<T>(tileBuf[headDim - 1]);
            }
        } else {
            for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
                updatedKBuf[cacheOffset + d] = static_cast<T>(tileBuf[d]);
            }
        }
    }
    __syncthreads();

    // Step 3: Apply RoPE to Q in shared memory
    if (ropeType > 0 && cosBuf != nullptr && sinBuf != nullptr) {
        int halfDim = headDim / 2;
        if (ropeType == 1) {
            for (int i = threadIdx.x; i < halfDim; i += blockDim.x) {
                AccT c = static_cast<AccT>(cosBuf[cachePosition * halfDim + i]);
                AccT s = static_cast<AccT>(sinBuf[cachePosition * halfDim + i]);
                AccT x0 = qVec[i];
                AccT x1 = qVec[i + halfDim];
                qVec[i] = x0 * c - x1 * s;
                qVec[i + halfDim] = x0 * s + x1 * c;
            }
        } else if (ropeType == 2) {
            for (int i = threadIdx.x; i < halfDim; i += blockDim.x) {
                AccT c = static_cast<AccT>(cosBuf[cachePosition * halfDim + i]);
                AccT s = static_cast<AccT>(sinBuf[cachePosition * halfDim + i]);
                AccT x0 = qVec[2 * i];
                AccT x1 = qVec[2 * i + 1];
                qVec[2 * i] = x0 * c - x1 * s;
                qVec[2 * i + 1] = x0 * s + x1 * c;
            }
        }
        __syncthreads();
    }

    // Steps 4 & 5: Single-pass tiled online softmax + V accumulation.
    // Computes each Q @ K[pos] dot product and exp() ONCE per position (cached in tileBuf[0..tileLen-1])
    // instead of recomputing Q @ K across all headDim output threads (eliminates ~headDim x redundant K reads).
    const LongType kvHeadBase = (static_cast<LongType>(batchIdx) * numKvHeads + kvHeadIdx) * kvCacheMaxSeq;
    __shared__ AccT sTileMax;
    __shared__ AccT sTileSum;

    if (headDim <= 4 * static_cast<int>(blockDim.x)) {
        AccT oAcc[4] = {static_cast<AccT>(0), static_cast<AccT>(0), static_cast<AccT>(0), static_cast<AccT>(0)};
        AccT runningMax = static_cast<AccT>(0);
        AccT runningSum = static_cast<AccT>(0);

        for (int t0 = 0; t0 < seqLen; t0 += static_cast<int>(blockDim.x)) {
            const int tileLen = (t0 + static_cast<int>(blockDim.x) <= seqLen)
                                    ? static_cast<int>(blockDim.x)
                                    : (seqLen - t0);
            AccT score = -sd::DataTypeUtils::max<AccT>();
            if (static_cast<int>(threadIdx.x) < tileLen) {
                const int pos = t0 + static_cast<int>(threadIdx.x);
                const LongType kOffset = (kvHeadBase + pos) * headDim;
                AccT dot = static_cast<AccT>(0);
                for (int d = 0; d < headDim; ++d) {
                    dot += qVec[d] * static_cast<AccT>(updatedKBuf[kOffset + d]);
                }
                dot *= attScale;
                if (maskBuf != nullptr) {
                    dot += static_cast<AccT>(maskBuf[batchIdx * seqLen + pos]);
                }
                score = dot;
            }

            const AccT reducedMax = sd::device::blockReduceMax(score, reductionBuf);
            if (threadIdx.x == 0) sTileMax = reducedMax;
            __syncthreads();

            const AccT tileMax = sTileMax;
            const AccT newMax = (t0 == 0) ? tileMax : (runningMax > tileMax ? runningMax : tileMax);
            const AccT w = (static_cast<int>(threadIdx.x) < tileLen)
                               ? sd::math::sd_exp<AccT, AccT>(score - newMax)
                               : static_cast<AccT>(0);
            tileBuf[threadIdx.x] = w;

            const AccT reducedSum = sd::device::blockReduceSum(w, reductionBuf);
            if (threadIdx.x == 0) sTileSum = reducedSum;
            __syncthreads();

            const AccT rescale =
                (t0 == 0) ? static_cast<AccT>(0) : sd::math::sd_exp<AccT, AccT>(runningMax - newMax);
            runningSum = runningSum * rescale + sTileSum;
            runningMax = newMax;

            int rIdx = 0;
            for (int d = static_cast<int>(threadIdx.x); d < headDim; d += static_cast<int>(blockDim.x), ++rIdx) {
                AccT acc = oAcc[rIdx] * rescale;
                for (int p = 0; p < tileLen; ++p) {
                    const LongType vOffset = (kvHeadBase + (t0 + p)) * headDim;
                    acc += tileBuf[p] * static_cast<AccT>(updatedVBuf[vOffset + d]);
                }
                oAcc[rIdx] = acc;
            }
            __syncthreads();
        }

        const AccT invSum = static_cast<AccT>(1) / runningSum;
        int rIdx = 0;
        for (int d = static_cast<int>(threadIdx.x); d < headDim; d += static_cast<int>(blockDim.x), ++rIdx) {
            qVec[d] = oAcc[rIdx] * invSum;
        }
        __syncthreads();
    } else {
        // Fallback for very wide headDim > 4 * blockDim.x: two-pass with tiled weights in tileBuf.
        AccT localMax = -sd::DataTypeUtils::max<AccT>();
        for (int pos = threadIdx.x; pos < seqLen; pos += blockDim.x) {
            const LongType kOffset = (kvHeadBase + pos) * headDim;
            AccT dot = static_cast<AccT>(0);
            for (int d = 0; d < headDim; ++d) {
                dot += qVec[d] * static_cast<AccT>(updatedKBuf[kOffset + d]);
            }
            dot *= attScale;
            if (maskBuf != nullptr) {
                dot += static_cast<AccT>(maskBuf[batchIdx * seqLen + pos]);
            }
            if (dot > localMax) localMax = dot;
        }

        const AccT reducedMax = sd::device::blockReduceMax(localMax, reductionBuf);
        if (threadIdx.x == 0) sTileMax = reducedMax;
        __syncthreads();
        const AccT globalMax = sTileMax;

        AccT localSum = static_cast<AccT>(0);
        for (int pos = threadIdx.x; pos < seqLen; pos += blockDim.x) {
            const LongType kOffset = (kvHeadBase + pos) * headDim;
            AccT dot = static_cast<AccT>(0);
            for (int d = 0; d < headDim; ++d) {
                dot += qVec[d] * static_cast<AccT>(updatedKBuf[kOffset + d]);
            }
            dot *= attScale;
            if (maskBuf != nullptr) {
                dot += static_cast<AccT>(maskBuf[batchIdx * seqLen + pos]);
            }
            localSum += sd::math::sd_exp<AccT, AccT>(dot - globalMax);
        }

        const AccT reducedSum = sd::device::blockReduceSum(localSum, reductionBuf);
        if (threadIdx.x == 0) sTileSum = reducedSum;
        __syncthreads();
        const AccT invSum = static_cast<AccT>(1) / sTileSum;

        for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
            AccT acc = static_cast<AccT>(0);
            for (int pos = 0; pos < seqLen; ++pos) {
                const LongType kOffset = (kvHeadBase + pos) * headDim;
                AccT dot = static_cast<AccT>(0);
                for (int dd = 0; dd < headDim; ++dd) {
                    dot += qVec[dd] * static_cast<AccT>(updatedKBuf[kOffset + dd]);
                }
                dot *= attScale;
                if (maskBuf != nullptr) {
                    dot += static_cast<AccT>(maskBuf[batchIdx * seqLen + pos]);
                }
                const AccT weight = sd::math::sd_exp<AccT, AccT>(dot - globalMax) * invSum;
                acc += weight * static_cast<AccT>(updatedVBuf[kOffset + d]);
            }
            qVec[d] = acc;
        }
        __syncthreads();
    }

    // Step 6: Output projection
    for (int j = threadIdx.x; j < hiddenDim; j += blockDim.x) {
        AccT sum = static_cast<AccT>(0);
        for (int d = 0; d < headDim; ++d) {
            LongType wRow = headIdx * headDim + d;
            sum += qVec[d] * static_cast<AccT>(oWeight[wRow * hiddenDim + j]);
        }
        // Atomically add since multiple heads write to the same output
        sd::math::atomics::sd_atomicAdd<AccT>(&outputAcc[batchIdx * hiddenDim + j], sum);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Kernel to zero the output accumulator before the heads add into it
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void zeroOutputKernel(T* output, LongType size) {
    LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = static_cast<T>(0);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Kernel to round the accumulated output into the output storage
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename T>
SD_KERNEL __launch_bounds__(256, 2) void roundOutputKernel(
    const AccT* __restrict__ src,
    T* __restrict__ dst,
    LongType size) {
    LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = static_cast<T>(src[idx]);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Kernel to copy KV cache (existing entries, not the new one)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void copyKvCacheKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    LongType size) {
    LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

//////////////////////////////////////////////////////////////////////////////
// Launcher
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void launchDecoderMaskedMhaKernel(
    NDArray* hiddenStates,
    NDArray* qkvWeight,
    NDArray* oWeight,
    NDArray* keyCache,
    NDArray* valueCache,
    NDArray* mask,
    NDArray* cosCache,
    NDArray* sinCache,
    NDArray* output,
    NDArray* updatedKeyCache,
    NDArray* updatedValueCache,
    const DecoderMhaConfig& config,
    LaunchContext* context,
    dim3 mainDims, dim3 outDims, dim3 kvDims) {

    using AccT = DecoderMhaAccT<T>;

    const LongType batch = hiddenStates->sizeAt(0);
    const int hiddenDim = static_cast<int>(hiddenStates->sizeAt(2));
    const int kvCacheMaxSeq = static_cast<int>(keyCache->sizeAt(2));
    const LongType kvCacheSize = keyCache->lengthOf();
    const LongType outputSize = output->lengthOf();

    // Attention scale in the accumulator; a configured scale (a float) is widened, never narrowed.
    const AccT attScale = config.attScale != 0.0f
                              ? static_cast<AccT>(config.attScale)
                              : static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(config.headDim));

    auto stream = *context->getCudaStream();

    T* outputBuf = reinterpret_cast<T*>(output->specialBuffer());
    T* updatedKBuf = reinterpret_cast<T*>(updatedKeyCache->specialBuffer());
    T* updatedVBuf = reinterpret_cast<T*>(updatedValueCache->specialBuffer());

    // The heads add into an accumulator-typed buffer: the output itself when its storage is the accumulator,
    // otherwise stream-ordered scratch (capture workspace under capture) released when the manager leaves scope.
    PointersManager manager(context, "decoderMaskedMha");
    AccT* outputAcc = nullptr;
    if (std::is_same<AccT, T>::value) {
        outputAcc = reinterpret_cast<AccT*>(outputBuf);
    } else {
        outputAcc = reinterpret_cast<AccT*>(manager.allocateDevMem(static_cast<size_t>(outputSize) * sizeof(AccT)));
    }

    // Zero the output accumulator for atomic accumulation
    {
        zeroOutputKernel<AccT><<<outDims.x, outDims.y, outDims.z, stream>>>(outputAcc, outputSize);
    }

    // Copy existing KV cache
    {
        copyKvCacheKernel<T><<<kvDims.x, kvDims.y, kvDims.z, stream>>>(
            reinterpret_cast<const T*>(keyCache->specialBuffer()), updatedKBuf, kvCacheSize);
        copyKvCacheKernel<T><<<kvDims.x, kvDims.y, kvDims.z, stream>>>(
            reinterpret_cast<const T*>(valueCache->specialBuffer()), updatedVBuf, kvCacheSize);
    }

    // Main kernel: one block per (batch, head); mainDims is "decoder_masked_mha" (128) or "decoder_masked_mha_wide" (256),
    // chosen by the public entry with the same headDim > 128 test.
    int numBlocks = static_cast<int>(mainDims.x);
    int threadsPerBlock = static_cast<int>(mainDims.y);

    // Shared memory: qVec[headDim] + tileBuf[max(headDim, threadsPerBlock)] + reductionBuf[numWarps],
    // all accumulator-typed; the named z is a floor.
    int numWarps = (threadsPerBlock + MHA_WARP_SIZE - 1) / MHA_WARP_SIZE;
    int tileBufCap = std::max(config.headDim, threadsPerBlock);
    size_t sharedMemSize = std::max<size_t>((config.headDim + tileBufCap + numWarps) * sizeof(AccT), mainDims.z);

    decoderMaskedMhaKernel<T><<<numBlocks, threadsPerBlock, sharedMemSize, stream>>>(
        reinterpret_cast<const T*>(hiddenStates->specialBuffer()),
        reinterpret_cast<const T*>(qkvWeight->specialBuffer()),
        reinterpret_cast<const T*>(oWeight->specialBuffer()),
        reinterpret_cast<const T*>(keyCache->specialBuffer()),
        reinterpret_cast<const T*>(valueCache->specialBuffer()),
        mask != nullptr ? reinterpret_cast<const T*>(mask->specialBuffer()) : nullptr,
        cosCache != nullptr ? reinterpret_cast<const T*>(cosCache->specialBuffer()) : nullptr,
        sinCache != nullptr ? reinterpret_cast<const T*>(sinCache->specialBuffer()) : nullptr,
        outputAcc, updatedKBuf, updatedVBuf,
        config.numHeads, config.numKvHeads, config.headDim, hiddenDim,
        config.cachePosition, kvCacheMaxSeq, config.ropeType, attScale, batch);

    DebugHelper::checkGlobalErrorCode("decoderMaskedMhaKernel failed");

    // Round the accumulated heads into the output storage when the accumulator is a separate buffer.
    if (!std::is_same<AccT, T>::value) {
        roundOutputKernel<AccT, T><<<outDims.x, outDims.y, outDims.z, stream>>>(outputAcc, outputBuf, outputSize);
        DebugHelper::checkGlobalErrorCode("decoderMaskedMha roundOutputKernel failed");
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
void decoderMaskedMha(
    NDArray* hiddenStates,
    NDArray* qkvWeight,
    NDArray* oWeight,
    NDArray* keyCache,
    NDArray* valueCache,
    NDArray* mask,
    NDArray* cosCache,
    NDArray* sinCache,
    NDArray* output,
    NDArray* updatedKeyCache,
    NDArray* updatedValueCache,
    const DecoderMhaConfig& config,
    LaunchContext* context) {

    const DataType dtype = hiddenStates->dataType();
    if (qkvWeight->dataType() != dtype || oWeight->dataType() != dtype || keyCache->dataType() != dtype ||
        valueCache->dataType() != dtype || output->dataType() != dtype || updatedKeyCache->dataType() != dtype ||
        updatedValueCache->dataType() != dtype || (mask != nullptr && mask->dataType() != dtype) ||
        (cosCache != nullptr && cosCache->dataType() != dtype) ||
        (sinCache != nullptr && sinCache->dataType() != dtype)) {
        THROW_EXCEPTION("decoderMaskedMha (CUDA): every array must share the hidden-state data type");
    }

    // All named geometry is validated before the bracket opens. The main kernel block-reduces: a multiple of 32 in [32, 256].
    const dim3 mainDims = namedBlockDims(config.headDim > 128 ? "decoder_masked_mha_wide" : "decoder_masked_mha",
                                         hiddenStates->sizeAt(0) * config.numHeads, 32, 256, 32);
    const dim3 outDims = mhaElementwiseDims(output->lengthOf());
    const dim3 kvDims = mhaElementwiseDims(keyCache->lengthOf());

    NDArray::prepareSpecialUse({output, updatedKeyCache, updatedValueCache},
                               {hiddenStates, qkvWeight, oWeight, keyCache, valueCache, mask, cosCache, sinCache});

    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();

    BUILD_SINGLE_SELECTOR(dtype, launchDecoderMaskedMhaKernel,
                          (hiddenStates, qkvWeight, oWeight, keyCache, valueCache,
                           mask, cosCache, sinCache, output, updatedKeyCache, updatedValueCache, config, context,
                           mainDims, outDims, kvDims),
                          SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({output, updatedKeyCache, updatedValueCache},
                                {hiddenStates, qkvWeight, oWeight, keyCache, valueCache, mask, cosCache, sinCache});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
