/* ******************************************************************************
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
* See the NOTICE file distributed with this work for additional
* information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
* WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
* License for the specific language governing permissions and limitations
* under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

//
// Fused Scaled Dot-Product Attention CUDA kernel
// Based on Flash Attention algorithm with online softmax
// Reference: https://arxiv.org/abs/2205.14135
//

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <helpers/DebugHelper.h>
#ifndef SD_FLASH_ATTENTION_GQA_TU
#include <graph/gpu/CapturedDeviceScratch.h>
#endif
#include <graph/DspDiagnostics.h>
#include <helpers/PointersManager.h>
#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionWorkspace.h>
#include <helpers/AttentionCacheWindow.h>
#include <execution/KernelStatusRecord.h>
#include <execution/ZludaRuntime.h>
#include <system/Environment.h>
#include <array/NDArray.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <atomic>
#include <cstdlib>
#include <string>
#include <type_traits>

// Fast exponential for softmax hot paths.
// __expf has ~4 ULP error (vs ~1 ULP for expf), which is irrelevant for softmax
// because the normalization cancels relative error. This maps to a single PTX
// instruction and is ~5x faster than IEEE expf().
// Reference: cuLA (inclusionAI/cuLA) uses exp2f throughout for the same reason.
SD_DEVICE SD_INLINE float sd_fast_exp(float x) {
    return __expf(x);
}

namespace sd {

// Block sizes for tiling - tuned for modern GPUs (Ada Lovelace / Ampere)
// RTX 4090: 128 SMs, 100KB shared memory per SM, 1 TB/s memory bandwidth
constexpr int TILE_SIZE_Q = 64;   // Query tile size (increased from 32)
constexpr int TILE_SIZE_KV = 64;  // Key/Value tile size (increased from 32)
// Scalar GQA decode uses a 256-thread block. Match one KV score to each thread so the
// block is fully occupied and the online-softmax loop needs 4x fewer barriers.
constexpr int GQA_DECODE_TILE_SIZE_KV = 256;
constexpr int WARP_SIZE = 32;

// Attention accumulators follow the same convention as other CUDA transformer
// kernels: double inputs accumulate in double, all other floating types use FP32.
template <typename T>
struct FlashAccType {
  using type = float;
};
template <>
struct FlashAccType<double> {
  using type = double;
};

template <typename AccT>
SD_DEVICE SD_INLINE AccT flashExp(AccT x) {
  return sd::math::sd_exp<AccT, AccT>(x);
}
template <>
SD_DEVICE SD_INLINE float flashExp<float>(float x) {
  return sd_fast_exp(x);
}

// The native lane of graph/kernelspec/OnlineSoftmaxTemplates.h: AccT scalars
// with flashExp as the softmax exponential. Every kernel in this file takes its
// masked score, running max, weights, frame rescale, tile blend and inverse
// mass from those templates. The templates are host/device; only the device
// side is instantiated by these kernels.
template <typename AccT>
struct FlashSoftmaxExp {
  SD_HOST_DEVICE AccT operator()(AccT x) const {
#ifdef __CUDA_ARCH__
    return flashExp<AccT>(x);
#else
    return sd::math::sd_exp<AccT, AccT>(x);
#endif
  }
};
template <typename AccT>
using FlashSoftmaxLane = kernelspec::ScalarSoftmaxLane<AccT, FlashSoftmaxExp<AccT>>;

// Single source of truth for every deferred-reciprocal P@V accumulator in this file: must the
// running output be normalized online (per tile), or can the division by the softmax
// denominator be deferred to one reciprocal multiply after the full KV reduction completes?
//
// Deferring is only safe when the storage type's own maximum magnitude leaves enormous headroom
// under AccT's maximum, because the UNNORMALIZED numerator (sum of still-exponentiated weights
// times V, before dividing by globalSum) can transiently reach roughly (seqKV * max(|V|)) before
// the final reciprocal is applied. AccT is float for every T except double (see FlashAccType
// above), so:
//   - float:    storage max == AccT max (same type)                     -> zero headroom
//   - double:   storage max == AccT max (same type)                     -> zero headroom
//   - bfloat16: storage max (~3.4e38) == AccT=float max (~3.4e38)        -> zero headroom
//   - float16:  storage max (~6.5e4)  vs. AccT=float max (~3.4e38)       -> ~34 orders of
//               magnitude of headroom; no realistic or pathological KV length can overflow
//               AccT=float by accumulating float16-range values unnormalized.
// Only float16 is provably safe to defer. Every other type must normalize online: carry the
// running accumulator as the already-normalized mean (acc/l, which is invariant to the online
// max-rescale applied elsewhere in these kernels) and fold each new tile in with weight
// l_old/l_new, so no reciprocal is ever applied to an unnormalized numerator.
//
// Defined once here and consumed at every deferred-reciprocal accumulation site in this file
// (3D kernel, rank-4 GQA-with-scores kernel, GQA decode kernel, quantized decode kernels) so no
// kernel re-derives (and potentially re-breaks) this per-dtype decision on its own.
//
// This is the native CUDA (compile-time, per-T) expression of the identical cross-lane rule
// exposed at runtime as sd::kernelspec::attentionNormalizeBeforePv(DataType) in
// graph/kernelspec/AttentionContract.h, which the Triton GGUF decode emitter's tiled fallback
// consults instead of re-deriving its own dtype check. Keep both in sync.
template <typename T>
struct FlashNormalizeBeforePv {
  static constexpr bool value = true;
};
template <>
struct FlashNormalizeBeforePv<float16> {
  static constexpr bool value = false;
};

#ifndef SD_FLASH_ATTENTION_GQA_TU

//////////////////////////////////////////////////////////////////////////////
// Fused causal mask + softmax kernel
// A block owns one row at a time (batch*seqQ rows total, each of length seqKV) and grid-strides
// over the rows, so any row count runs within the named "fused_causal_softmax" grid cap.
// Fuses: causal mask application + row-wise softmax
// Every array is addressed through its own [batch, seqQ, seqKV] strides (specialBuffer()
// already includes the array offset), so views, permutes and padded buffers are read and
// written in place; no dense layout is assumed. In place (input == output) stays race free:
// a thread reads and writes only its own key positions j.
//////////////////////////////////////////////////////////////////////////////
struct SoftmaxRowStrides3D {
 LongType in[3];
 LongType out[3];
 LongType logits[3];
};

// input and output alias (the forward3D caller runs it in place), so none of the row pointers
// is __restrict__.
template <typename T>
SD_KERNEL __launch_bounds__(1024, 2) void fusedCausalMaskSoftmaxKernel(
   const T* input,      // [batch, seqQ, seqKV] - logits from Q@K^T
   T* output,           // [batch, seqQ, seqKV] - softmax output (may be input)
   T* logitsOut,        // [batch, seqQ, seqKV] - masked logits (optional)
   const LongType batch,
   const LongType seqQ,
   const LongType seqKV,
   const bool isCausal,
   const int windowSize,     // Sliding window size (0 = no window)
   const SoftmaxRowStrides3D strides) {

 using AccT = typename FlashAccType<T>::type;

 // Shared memory for warp reductions in accumulator precision (numWarps AccT slots).
 extern __shared__ char sharedMem[];
 AccT* sdata = reinterpret_cast<AccT*>(sharedMem);
 __shared__ AccT sharedMax;
 __shared__ AccT sharedSum;

 const LongType numRows = batch * seqQ;
 const LongType inStep = strides.in[2];
 const LongType outStep = strides.out[2];
 const LongType logitsStep = strides.logits[2];
 const LongType causalOffset = (seqKV > seqQ) ? (seqKV - seqQ) : 0;
 const int lane = threadIdx.x % WARP_SIZE;
 const int wid = threadIdx.x / WARP_SIZE;
 const int numWarps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

 // The row loop is block-uniform (every thread of a block walks the same rows), so each barrier
 // below is reached by the whole block.
 for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
   const LongType queryIdx = row % seqQ;
   const LongType batchIdx = row / seqQ;
   // Row bases through each array's own strides; key position j is at base + j * stride[2].
   const T* rowIn = input + batchIdx * strides.in[0] + queryIdx * strides.in[1];
   T* rowOut = output + batchIdx * strides.out[0] + queryIdx * strides.out[1];
   T* rowLogits = logitsOut != nullptr
       ? logitsOut + batchIdx * strides.logits[0] + queryIdx * strides.logits[1]
       : nullptr;
   const LongType queryPos = queryIdx + causalOffset;
   const FlashSoftmaxLane<AccT> softmax{};
   const AccT masked = kernelspec::softmaxMaskedScore(softmax);

   // Pass 1: Apply causal mask and find max.
   AccT threadMax = masked;
   for (LongType j = threadIdx.x; j < seqKV; j += blockDim.x) {
     const AccT val = flashWindowKeyExcluded(queryPos, j, isCausal, windowSize)
         ? masked
         : static_cast<AccT>(rowIn[j * inStep]);
     // Store masked logits if requested
     if (rowLogits != nullptr) {
       rowLogits[j * logitsStep] = static_cast<T>(val);
     }
     threadMax = kernelspec::softmaxRowMax(softmax, threadMax, val);
   }

   // Warp reduce max.
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     threadMax = kernelspec::softmaxRowMax(softmax, threadMax, __shfl_down_sync(0xffffffff, threadMax, offset));
   }
   if (lane == 0) sdata[wid] = threadMax;
   __syncthreads();

   AccT rowMax = masked;
   if (threadIdx.x < numWarps) rowMax = sdata[threadIdx.x];
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     rowMax = kernelspec::softmaxRowMax(softmax, rowMax, __shfl_down_sync(0xffffffff, rowMax, offset));
   }
   if (threadIdx.x == 0) sharedMax = rowMax;
   __syncthreads();
   rowMax = sharedMax;

   // Pass 2: Compute sum of exp(x - max) — NO output writes.
   // This kernel is called with input == output (in-place). Writing exp values
   // to output here would clobber the original logits that later iterations
   // of the same loop (or other threads) still need to read. Instead, we only
   // accumulate the sum and defer all output writes to Pass 3.
   AccT threadSum = static_cast<AccT>(0);
   for (LongType j = threadIdx.x; j < seqKV; j += blockDim.x) {
     AccT val;
     if (rowLogits != nullptr) {
       val = static_cast<AccT>(rowLogits[j * logitsStep]);
     } else if (flashWindowKeyExcluded(queryPos, j, isCausal, windowSize)) {
       val = masked;
     } else {
       val = static_cast<AccT>(rowIn[j * inStep]);
     }
     // Excluded positions (causal or a -inf additive bias) contribute exactly 0; a fully
     // excluded row therefore sums to 0 and Pass 3 writes zeros instead of exp(-inf - -inf) = NaN.
     threadSum += kernelspec::softmaxWeight(softmax, val, rowMax);
   }

   // Warp reduce sum
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     threadSum += __shfl_down_sync(0xffffffff, threadSum, offset);
   }
   if (lane == 0) sdata[wid] = threadSum;
   __syncthreads();

   AccT rowSum = static_cast<AccT>(0);
   if (threadIdx.x < numWarps) rowSum = sdata[threadIdx.x];
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     rowSum += __shfl_down_sync(0xffffffff, rowSum, offset);
   }
   if (threadIdx.x == 0) sharedSum = rowSum;
   __syncthreads();
   const AccT invSum = kernelspec::softmaxInverseMass(softmax, sharedSum);

   // Pass 3: Compute exp and normalize in one pass, write to output.
   // Safe for in-place (input == output): each thread reads input[j] then writes
   // output[j] at the same index. Threads handle non-overlapping j values
   // (stride = blockDim.x), so no thread reads a location another thread has
   // already written in this pass.
   for (LongType j = threadIdx.x; j < seqKV; j += blockDim.x) {
     AccT val;
     if (rowLogits != nullptr) {
       val = static_cast<AccT>(rowLogits[j * logitsStep]);
     } else if (flashWindowKeyExcluded(queryPos, j, isCausal, windowSize)) {
       val = masked;
     } else {
       val = static_cast<AccT>(rowIn[j * inStep]);
     }
     rowOut[j * outStep] = static_cast<T>(kernelspec::softmaxProbability(softmax, val, rowMax, invSum));
   }

   // The next row rewrites sdata, sharedMax and sharedSum: every thread must have read this
   // row's values first.
   __syncthreads();
 }
}

template <typename T>
static void fusedCausalMaskSoftmaxLauncher(cudaStream_t* stream, const void* vInput, void* vOutput,
                                          void* vLogitsOut, LongType batch, LongType seqQ, LongType seqKV,
                                          bool isCausal, int windowSize, SoftmaxRowStrides3D strides) {
 auto input = reinterpret_cast<const T*>(vInput);
 auto output = reinterpret_cast<T*>(vOutput);
 auto logitsOut = vLogitsOut != nullptr ? reinterpret_cast<T*>(vLogitsOut) : nullptr;
 using AccT = typename FlashAccType<T>::type;
 // Named "fused_causal_softmax" dims: x = row-block cap, y = whole-warp block, z = the
 // numWarps * sizeof(AccT) reduction scratch (or the larger SHARED floor).
 const dim3 launchDims = getFusedCausalSoftmaxDims(batch * seqQ, seqKV, static_cast<int>(sizeof(AccT)));
 fusedCausalMaskSoftmaxKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
     input, output, logitsOut, batch, seqQ, seqKV, isCausal, windowSize, strides);
 if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("fusedCausalMaskSoftmax failed");
}

BUILD_SINGLE_TEMPLATE(void fusedCausalMaskSoftmaxLauncher,
                     (cudaStream_t* stream, const void* vInput, void* vOutput, void* vLogitsOut,
                      LongType batch, LongType seqQ, LongType seqKV, bool isCausal, int windowSize,
                      SoftmaxRowStrides3D strides),
                     SD_FLOAT_TYPES);

// Public interface for fused causal mask + softmax.
// input/output/logitsOut are rank 3 [batch, seqQ, seqKV] of the same floating type, any
// strides (each is read/written through its own strides). windowSize > 0 additionally excludes
// keys at or before queryPos - windowSize (see flashWindowKeyExcluded in FlashAttentionHelper.h).
void fusedCausalMaskSoftmaxCuda(NDArray* input, NDArray* output, NDArray* logitsOut,
                               bool isCausal, LaunchContext* context, int windowSize) {
 auto stream = context->getCudaStream();
 if (input->rankOf() != 3 || !output->isSameShape(input)
     || (logitsOut != nullptr && !logitsOut->isSameShape(input))) {
   THROW_EXCEPTION("fusedCausalMaskSoftmaxCuda: input, output and logits must all be rank 3 [batch, seqQ, seqKV]");
 }
 if (output->dataType() != input->dataType()
     || (logitsOut != nullptr && logitsOut->dataType() != input->dataType())) {
   THROW_EXCEPTION("fusedCausalMaskSoftmaxCuda: input, output and logits must share one floating-point type");
 }
 const auto batch = input->sizeAt(0);
 const auto seqQ = input->sizeAt(1);
 const auto seqKV = input->sizeAt(2);
 SoftmaxRowStrides3D strides{};
 for (int i = 0; i < 3; i++) {
   strides.in[i] = input->strideAt(i);
   strides.out[i] = output->strideAt(i);
   strides.logits[i] = logitsOut != nullptr ? logitsOut->strideAt(i) : 0;
 }

 // Zero work: nothing to read or write, and a zero-extent launch is invalid.
 if (batch == 0 || seqQ == 0 || seqKV == 0) return;

 if (logitsOut != nullptr) {
   NDArray::prepareSpecialUse({output, logitsOut}, {input});
 } else {
   NDArray::prepareSpecialUse({output}, {input});
 }

 void* logitsPtr = logitsOut != nullptr ? logitsOut->specialBuffer() : nullptr;

 BUILD_SINGLE_SELECTOR(input->dataType(), fusedCausalMaskSoftmaxLauncher,
                       (stream, input->specialBuffer(), output->specialBuffer(), logitsPtr,
                        batch, seqQ, seqKV, isCausal, windowSize, strides),
                       SD_FLOAT_TYPES);

 if (logitsOut != nullptr) {
   NDArray::registerSpecialUse({output, logitsOut}, {input});
 } else {
   NDArray::registerSpecialUse({output}, {input});
 }
}

//////////////////////////////////////////////////////////////////////////////
// Fused attention kernel for 3D inputs [batch, seqLen, dim]
// Uses online softmax to avoid materializing full attention matrix
// Each block handles one (batch, query_position) pair
// Supports optional additive attention bias for ONNX compatibility
// Q/K/V/output are addressed through their own [batch, seq, dim] strides (specialBuffer() already
// carries each view's offset), so permuted, sliced and padded views are read and written in place.
// Q.K runs over qkDim; V and the output have valueDim features.
//////////////////////////////////////////////////////////////////////////////
struct Attention3DStrides {
 LongType q[3];
 LongType k[3];
 LongType v[3];
 LongType o[3];
};

// B is the bias's own floating storage dtype: each bias element converts straight to AccT, never
// through the query dtype (a FLOAT bias on a HALF query is added at FLOAT precision).
template <typename T, typename B>
SD_KERNEL __launch_bounds__(512, 1) void fusedAttention3DKernel(
   const T* __restrict__ query,    // [batch, seqQ, qkDim]
   const T* __restrict__ key,      // [batch, seqKV, qkDim]
   const T* __restrict__ value,    // [batch, seqKV, valueDim]
   const B* __restrict__ attnBias, // [batch, seqQ, seqKV] or [batch, 1, seqQ, seqKV] or nullptr
   T* __restrict__ output,         // [batch, seqQ, valueDim]
   const LongType batch,
   const LongType seqQ,
   const LongType seqKV,
   const LongType qkDim,
   const LongType valueDim,
   const double scale,
   const bool isCausal,
   const int windowSize,           // Sliding window size (0 = no window)
   const int biasRank,             // 0=no bias, 1=[seqKV], 2=[seqQ,seqKV], 3=[batch,seqQ,seqKV], 4=[batch,1,seqQ,seqKV]
   const LongType biasStride0,     // Stride for batch dimension
   const LongType biasStride1,     // Stride for seqQ (or heads) dimension
   const LongType biasStride2,     // Stride for seqKV dimension
   const Attention3DStrides strides) {

 using AccT = typename FlashAccType<T>::type;
 // See FlashNormalizeBeforePv above: only float16 has enough AccT headroom to defer the
 // reciprocal; every other type must normalize online to avoid an unnormalized-numerator
 // overflow of AccT.
 constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;

 // Each block handles one query position for one batch
 const LongType batchIdx = blockIdx.y;
 const LongType queryIdx = blockIdx.x;

 if (batchIdx >= batch || queryIdx >= seqQ) return;

 // Keep tile scores and the running output accumulator in AccT; only the
 // boundary tensors remain T-typed.
 extern __shared__ char sharedMem[];
 AccT* sharedScores  = reinterpret_cast<AccT*>(sharedMem);
 AccT* sharedOutput  = sharedScores + TILE_SIZE_KV;
 __shared__ AccT warpMaxesBuf[32];
 __shared__ AccT warpSumsBuf[32];
 __shared__ AccT tileOldWeight;
 __shared__ AccT tileInvLNew;

 // Initialize output accumulator to zero
 for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
   sharedOutput[d] = static_cast<AccT>(0);
 }
 __syncthreads();

 // Row/batch bases through each array's own strides.
 const T* Q = query + batchIdx * strides.q[0] + queryIdx * strides.q[1];
 const T* K = key + batchIdx * strides.k[0];
 const T* V = value + batchIdx * strides.v[0];
 T* O = output + batchIdx * strides.o[0] + queryIdx * strides.o[1];

 // Pointer to attention bias for this (batch, query) position
 const B* biasRow = nullptr;
 if (attnBias != nullptr && biasRank > 0) {
   // For rank 3: [batch, seqQ, seqKV] -> offset = batch*biasStride0 + queryIdx*biasStride1
   // For rank 4: [batch, 1, seqQ, seqKV] -> offset = batch*biasStride0 + queryIdx*biasStride1
   biasRow = attnBias + batchIdx * biasStride0 + queryIdx * biasStride1;
 }

 // Global max and sum for this query position in accumulator precision.
 const FlashSoftmaxLane<AccT> softmax{};
 const AccT masked = kernelspec::softmaxMaskedScore(softmax);
 __shared__ AccT globalMax;
 __shared__ AccT globalSum;
 __shared__ AccT tileRescale;
 if (threadIdx.x == 0) {
   globalMax = masked;
   globalSum = static_cast<AccT>(0);
 }
 __syncthreads();

 // Process key/value positions in tiles
 const LongType causalOffset = (seqKV > seqQ) ? (seqKV - seqQ) : 0;
 const LongType queryPos = queryIdx + causalOffset;
 const LongType maxKV = isCausal ? min(queryPos + 1, seqKV) : seqKV;

 // Defensive: ensure maxKV is valid
 if (maxKV <= 0 || valueDim <= 0) return;

 for (LongType kvStart = 0; kvStart < maxKV; kvStart += TILE_SIZE_KV) {
   const LongType kvEnd = min(kvStart + TILE_SIZE_KV, maxKV);
   const int tileSize = static_cast<int>(kvEnd - kvStart);

   // Defensive: ensure tileSize is valid
   if (tileSize <= 0) continue;

   // Step 1: Compute Q @ K^T for this tile + add attention bias.
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     const LongType kvIdx = kvStart + k;
     const T* Krow = K + kvIdx * strides.k[1];

     AccT score = static_cast<AccT>(0);
     for (LongType d = 0; d < qkDim; d++) {
       score += static_cast<AccT>(Q[d * strides.q[2]]) * static_cast<AccT>(Krow[d * strides.k[2]]);
     }
     score *= static_cast<AccT>(scale);

     // Add attention bias if present
     if (biasRow != nullptr) {
       score += static_cast<AccT>(biasRow[kvIdx * biasStride2]);
     }

     // Apply causal/sliding-window mask.
     if (flashWindowKeyExcluded(queryPos, kvIdx, isCausal, windowSize)) {
       score = masked;
     }

     sharedScores[k] = score;
   }
   __syncthreads();

   // Step 2: Find max in this tile (for numerical stability).
   AccT tileMax = masked;
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, sharedScores[k]);
   }

   // Warp reduce to find max.
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   // First thread in each warp writes to shared memory
   if (threadIdx.x % WARP_SIZE == 0) {
     warpMaxesBuf[threadIdx.x / WARP_SIZE] = tileMax;
   }
   __syncthreads();

   // First warp reduces across all warps
   if (threadIdx.x < blockDim.x / WARP_SIZE) {
     tileMax = warpMaxesBuf[threadIdx.x];
   } else {
     tileMax = masked;
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   // Step 3: only thread 0 moves the running (max, sum) frame; the other threads read the rescale
   // factor after the barrier, so no thread compares against globalMax while it changes.
   if (threadIdx.x == 0) {
     const auto frame = kernelspec::onlineSoftmaxFrame(softmax, globalMax, globalSum, tileMax);
     tileRescale = frame.rescale;
     globalSum = frame.mass;
     globalMax = frame.max;
   }
   __syncthreads();

   // Deferred mode: the blend's accumulator weight is the frame rescale, applied here so Step 5
   // only adds. Each thread owns its d values, and Step 5 runs after the next barrier.
   // tileRescale is the shared scalar thread 0 already published above (before this barrier), so
   // every thread reads one post-update value instead of each recomputing it from a globalMax that
   // thread 0 may have already overwritten. Normalized mode folds the old accumulator in through
   // tileOldWeight in Step 5 instead.
   if (!normalizeBeforePv && tileRescale != static_cast<AccT>(1)) {
     for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
       sharedOutput[d] *= tileRescale;
     }
   }

   // Step 4: Compute exp(score - max) and accumulate sum.
   AccT tileSum = static_cast<AccT>(0);
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     // A masked score has zero weight even before any finite tile is seen.
     // Otherwise an all-masked leading tile evaluates -inf - -inf and poisons
     // the online sum/output before later, valid sliding-window tiles arrive.
     const AccT expScore = kernelspec::softmaxWeight(softmax, sharedScores[k], globalMax);
     sharedScores[k] = expScore;
     tileSum += expScore;
   }

   // Reduce sum across threads
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
   }

   if (threadIdx.x % WARP_SIZE == 0) {
     warpSumsBuf[threadIdx.x / WARP_SIZE] = tileSum;
   }
   __syncthreads();

   if (threadIdx.x < blockDim.x / WARP_SIZE) {
     tileSum = warpSumsBuf[threadIdx.x];
   } else {
     tileSum = static_cast<AccT>(0);
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
   }

   // Fold this tile into the frame (globalSum is still the rescaled old mass here). In normalized
   // mode the blend carries the two weights every thread needs below: the surviving weight on the
   // old (already-normalized) accumulator, and the per-tile-score scale that folds the new tile's
   // weighted V sum in already divided by the new mass.
   if (threadIdx.x == 0) {
     const kernelspec::OnlineSoftmaxFrame<AccT> frame{globalMax, globalSum, tileRescale};
     const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, normalizeBeforePv);
     globalSum = blend.mass;
     tileInvLNew = blend.weightScale;
     tileOldWeight = blend.accumulatorWeight;
   }
   __syncthreads();
   if (normalizeBeforePv) {
     for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
       sharedScores[k] *= tileInvLNew;
     }
     __syncthreads();
   }

   // Step 5: Accumulate weighted values: output += exp_scores @ V. In normalized mode
   // sharedScores already carries the /lNew factor, so acc is this tile's contribution to the
   // normalized mean directly, and sharedOutput folds in via tileOldWeight instead of +=.
   for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
     AccT acc = static_cast<AccT>(0);
     for (int k = 0; k < tileSize; k++) {
       const LongType kvIdx = kvStart + k;
       acc += sharedScores[k] * static_cast<AccT>(V[kvIdx * strides.v[1] + d * strides.v[2]]);
     }
     sharedOutput[d] = normalizeBeforePv ? (sharedOutput[d] * tileOldWeight + acc) : (sharedOutput[d] + acc);
   }
   __syncthreads();
 }

 // Step 6: normalized mode already holds the final mean (scale 1); deferred mode still needs the
 // one reciprocal multiply (safe only because FlashNormalizeBeforePv<T> is false here).
 const AccT outputScale = kernelspec::onlineSoftmaxOutputScale(softmax, globalSum, normalizeBeforePv);
 for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
   O[d * strides.o[2]] = static_cast<T>(sharedOutput[d] * outputScale);
 }
}

//////////////////////////////////////////////////////////////////////////////
// Fused rank-4 GQA attention with materialized logits and scores.
//
// Inputs stay in BSHD layout. Each block owns one (batch, query head,
// query position) row and maps that query head to its shared KV head via
// kvHead = qHead / headsPerKvHead. This removes the Q/K/V permute copies and
// the headsPerKvHead-wide K/V materialization used by the workspace fallback.
//////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////
// Broadcast-safe logical [batch, head, query, key] strides for an additive attention
// bias of rank 0-4 (rank 3 = [batch, query, key], rank 2 = [query, key], rank 1 = [key],
// rank 0 = scalar). Size-one dimensions use stride zero. Every rank-4 GQA launcher
// (decode and with-scores) maps the bias through this one function so both kernels
// read the same bias element for the same (batch, head, query, key).
//////////////////////////////////////////////////////////////////////////////
static void gqaBiasStrides4D(NDArray* bias, LongType strides[4]) {
  strides[0] = strides[1] = strides[2] = strides[3] = 0;
  if (bias == nullptr || bias->isEmpty()) return;
  auto broadcastStride = [bias](int dim) -> LongType {
    return bias->sizeAt(dim) > 1 ? bias->strideAt(dim) : 0;
  };
  switch (bias->rankOf()) {
    case 4:
      for (int i = 0; i < 4; i++) strides[i] = broadcastStride(i);
      break;
    case 3:
      strides[0] = broadcastStride(0);
      strides[2] = broadcastStride(1);
      strides[3] = broadcastStride(2);
      break;
    case 2:
      strides[2] = broadcastStride(0);
      strides[3] = broadcastStride(1);
      break;
    case 1:
      strides[3] = broadcastStride(0);
      break;
    default:
      // Rank 0: one value broadcast to every logit.
      break;
  }
}

struct GQAAttentionStrides4D {
  LongType q[4];
  LongType k[4];
  LongType v[4];
  LongType currentK[4];
  LongType currentV[4];
  LongType o[4];
  LongType logits[4];
  LongType scores[4];
  LongType bias[4];
  LongType valueDim;
};

// B: the bias's own floating storage dtype, converted straight to AccT (see fusedAttention3DKernel).
template <typename T, typename B>
SD_KERNEL __launch_bounds__(256, 2) void fusedGQAAttentionWithScores4DKernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    LongType currentSeq,
    const B* __restrict__ attentionBias,
    T* __restrict__ output,
    T* __restrict__ attentionLogits,
    T* __restrict__ attentionScores,
    typename FlashAccType<T>::type* __restrict__ accumulatorScratch,
    LongType batch,
    LongType seqQ,
    LongType seqKV,
    LongType numQHeads,
    LongType numKvHeads,
    LongType headDim,
    LongType headsPerKvHead,
    double scale,
    bool isCausal,
    int windowSize,
    GQAAttentionStrides4D strides,
    // The device's kernel status record (execution/KernelStatusRecord.h)
    int32_t* __restrict__ status) {
  using AccT = typename FlashAccType<T>::type;

  const LongType queryIdx = blockIdx.x;
  const LongType qHead = blockIdx.y;
  const LongType batchIdx = blockIdx.z;
  if (batchIdx >= batch || qHead >= numQHeads || queryIdx >= seqQ) return;

  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const T* qRow = query
      + batchIdx * strides.q[0]
      + queryIdx * strides.q[1]
      + qHead * strides.q[2];
  const T* kBase = key
      + batchIdx * strides.k[0]
      + kvHead * strides.k[2];
  const T* vBase = value
      + batchIdx * strides.v[0]
      + kvHead * strides.v[2];
  // The shared cache-window rule (AttentionCacheWindow.h). The launcher hands currentKvPosition only with a
  // window; a window without rows (currentSeq 0) reads no row and bounds the written prefix at the position.
  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  // A refused window (AttentionCacheWindow.h) attends no key, so every row of this launch outputs zeros; one
  // thread records the refusal in the device's kernel status record for the next consumer.
  if (cacheWindow.positionOutOfRange && status != nullptr && (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }
  const T* currentKBase = validCurrentWindow
      ? currentKeyWindow
          + batchIdx * strides.currentK[0]
          + kvHead * strides.currentK[2]
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow
          + batchIdx * strides.currentV[0]
          + kvHead * strides.currentV[2]
      : nullptr;
  T* outRow = output
      + batchIdx * strides.o[0]
      + queryIdx * strides.o[1]
      + qHead * strides.o[2];
  // Either aux output may be absent (null): the flags are uniform across the block, so every
  // branch below is taken by all threads alike and the barriers stay uniform. With no logits
  // output the T-rounded logit is staged in the scores row (the same thread owns the same kv in
  // passes 1 and 2, so nothing races) and pass 2 overwrites it with the probability; with no
  // scores output the probabilities for the V sum are rebuilt per tile from the logits row.
  // Neither case needs workspace scratch or a second launch.
  const bool hasLogits = attentionLogits != nullptr;
  const bool hasScores = attentionScores != nullptr;
  T* logitsRow = hasLogits
      ? attentionLogits
          + batchIdx * strides.logits[0]
          + qHead * strides.logits[1]
          + queryIdx * strides.logits[2]
      : nullptr;
  T* scoresRow = hasScores
      ? attentionScores
          + batchIdx * strides.scores[0]
          + qHead * strides.scores[1]
          + queryIdx * strides.scores[2]
      : nullptr;
  // Where pass 1 stages the T-rounded logit and pass 2 reads it back.
  T* stagedLogits = hasLogits ? logitsRow : scoresRow;
  const LongType stagedStride = hasLogits ? strides.logits[3] : strides.scores[3];

  // Public HALF/BFLOAT16 auxiliary outputs are observations, not computation
  // scratch. Reloading them quantizes logits and probabilities before P*V.
  // Keep those intermediates in AccT until the final output stores instead.
  const LongType scratchRow = (batchIdx * numQHeads + qHead) * seqQ + queryIdx;
  AccT* logitsAcc = accumulatorScratch != nullptr
      ? accumulatorScratch + scratchRow * 2 * seqKV : nullptr;
  AccT* scoresAcc = logitsAcc != nullptr ? logitsAcc + seqKV : nullptr;

  __shared__ AccT warpMaxes[32];
  __shared__ AccT warpSums[32];
  __shared__ AccT globalMax;
  __shared__ AccT globalSum;
  __shared__ AccT probabilityTile[GQA_DECODE_TILE_SIZE_KV];

  const LongType queryPosition = cacheWindow.queryPosition(queryIdx);
  // The written cache prefix (AttentionCacheWindow.h); rows past it are unwritten or stale, so they are
  // never attended whatever the bias holds.
  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;

  const FlashSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);
  AccT threadMax = masked;
  for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
    AccT logit = masked;
    if (kv < maxKV && !flashWindowKeyExcluded(queryPosition, kv, isCausal, windowSize)) {
      const LongType currentIndex = kv - currentStart;
      const bool useCurrent =
          validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
      const T* kRow = useCurrent
          ? currentKBase + currentIndex * strides.currentK[1]
          : kBase + kv * strides.k[1];
      const LongType kDimStride =
          useCurrent ? strides.currentK[3] : strides.k[3];
      logit = static_cast<AccT>(0);
      for (LongType d = 0; d < headDim; d++) {
        logit += static_cast<AccT>(qRow[d * strides.q[3]])
            * static_cast<AccT>(kRow[d * kDimStride]);
      }
      logit *= static_cast<AccT>(scale);
      if (attentionBias != nullptr) {
        const LongType biasOffset =
            batchIdx * strides.bias[0]
            + qHead * strides.bias[1]
            + queryIdx * strides.bias[2]
            + kv * strides.bias[3];
        logit += static_cast<AccT>(attentionBias[biasOffset]);
      }
    }
    stagedLogits[kv * stagedStride] = static_cast<T>(logit);
    if (logitsAcc != nullptr) logitsAcc[kv] = logit;
    threadMax = kernelspec::softmaxRowMax(softmax, threadMax, logit);
  }

  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    threadMax = kernelspec::softmaxRowMax(softmax, threadMax, __shfl_down_sync(0xffffffff, threadMax, offset));
  }
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int warpCount = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
  if (lane == 0) warpMaxes[warp] = threadMax;
  __syncthreads();

  if (warp == 0) {
    AccT blockMax = lane < warpCount ? warpMaxes[lane] : masked;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      blockMax = kernelspec::softmaxRowMax(softmax, blockMax, __shfl_down_sync(0xffffffff, blockMax, offset));
    }
    if (lane == 0) globalMax = blockMax;
  }
  __syncthreads();

  AccT threadSum = static_cast<AccT>(0);
  for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
    // Pass 1 staged every unattended position (beyond maxKV, causal/window-excluded, or a -inf
    // additive bias) as the masked score, so the shared weight rule gives it exactly 0 -- also in
    // a row with no attendable position at all, whose globalMax is still the masked score and
    // would otherwise evaluate -inf - -inf = NaN. Prefer the AccT scratch (accumulatorScratch) for
    // the logit when the caller provided it (full precision, no T-rounding); otherwise fall back to
    // stagedLogits, which pass 1 always writes regardless of scratch (hasLogits picks whether
    // that staged copy lives in the logits row or the scores row — never null, since the entry
    // point requires at least one of the two aux outputs).
    const AccT logit = logitsAcc != nullptr ? logitsAcc[kv]
        : static_cast<AccT>(stagedLogits[kv * stagedStride]);
    const AccT probability = kernelspec::softmaxWeight(softmax, logit, globalMax);
    if (hasScores) scoresRow[kv * strides.scores[3]] = static_cast<T>(probability);
    if (scoresAcc != nullptr) scoresAcc[kv] = probability;
    threadSum += probability;
  }

  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    threadSum += __shfl_down_sync(0xffffffff, threadSum, offset);
  }
  if (lane == 0) warpSums[warp] = threadSum;
  __syncthreads();

  if (warp == 0) {
    AccT blockSum = lane < warpCount
        ? warpSums[lane]
        : static_cast<AccT>(0);
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      blockSum += __shfl_down_sync(0xffffffff, blockSum, offset);
    }
    if (lane == 0) globalSum = blockSum;
  }
  __syncthreads();

  const AccT invSum = kernelspec::softmaxInverseMass(softmax, globalSum);
  // See FlashNormalizeBeforePv above: only float16's AccT headroom (~34 orders of magnitude
  // over its own storage max) permits the cheaper deferred reciprocal (applied once below,
  // after the P@V sum); float/double/bfloat16 all share AccT's own ceiling and must normalize
  // the AccT weights first.
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  if (hasScores) {
    for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
      const LongType scoreOffset = kv * strides.scores[3];
      scoresRow[scoreOffset] = static_cast<T>(
          (scoresAcc != nullptr ? scoresAcc[kv]
                                : static_cast<AccT>(scoresRow[scoreOffset])) * invSum);
      if (normalizeBeforePv && scoresAcc != nullptr) scoresAcc[kv] *= invSum;
    }
  }
  __syncthreads();

  if (hasScores) {
    for (LongType d = threadIdx.x; d < strides.valueDim; d += blockDim.x) {
      AccT accumulated = static_cast<AccT>(0);
      // Rows >= maxKV carry probability 0 and are never read: unwritten cache rows may
      // hold anything, and 0 * NaN would poison the output, so this stays bounded to maxKV
      // rather than looping the full seqKV and trusting probability 0 to cancel a non-finite V.
      for (LongType kv = 0; kv < maxKV; kv++) {
        const AccT probability = scoresAcc != nullptr ? scoresAcc[kv]
            : static_cast<AccT>(scoresRow[kv * strides.scores[3]]);
        const LongType currentIndex = kv - currentStart;
        const bool useCurrent =
            validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
        const T* vRow = useCurrent
            ? currentVBase + currentIndex * strides.currentV[1]
            : vBase + kv * strides.v[1];
        const LongType vDimStride =
            useCurrent ? strides.currentV[3] : strides.v[3];
        accumulated += probability * static_cast<AccT>(vRow[d * vDimStride]);
      }
      // float16's AccT headroom permits the final reciprocal; every other type requires the
      // normalized AccT weights above (see FlashNormalizeBeforePv).
      outRow[d * strides.o[3]] = static_cast<T>(
          scoresAcc != nullptr && !normalizeBeforePv ? accumulated * invSum : accumulated);
    }
    return;
  }

  // Logits-only: rebuild each normalised probability once per tile into shared memory with the
  // same two T roundings the scores row applies (T(exp) then T(p * invSum)), so the output is
  // bit-identical to the scores path, and accumulate in the same ascending kv order. The d0 and
  // tile loops are block-uniform, so every __syncthreads is reached by all threads. Bounded to
  // maxKV for the same reason as the scores path above: rows past it are never attended, and
  // their V data (an unwritten cache row) may be non-finite.
  for (LongType d0 = 0; d0 < strides.valueDim; d0 += blockDim.x) {
    const LongType d = d0 + threadIdx.x;
    AccT accumulated = static_cast<AccT>(0);
    for (LongType tileStart = 0; tileStart < maxKV; tileStart += GQA_DECODE_TILE_SIZE_KV) {
      const LongType tileLen = min(static_cast<LongType>(GQA_DECODE_TILE_SIZE_KV), maxKV - tileStart);
      for (LongType t = threadIdx.x; t < tileLen; t += blockDim.x) {
        const LongType kv = tileStart + t;
        const AccT logit = logitsAcc != nullptr ? logitsAcc[kv]
            : static_cast<AccT>(logitsRow[kv * strides.logits[3]]);
        const AccT unnormalised =
            static_cast<AccT>(static_cast<T>(kernelspec::softmaxWeight(softmax, logit, globalMax)));
        probabilityTile[t] = static_cast<AccT>(static_cast<T>(unnormalised * invSum));
      }
      __syncthreads();
      if (d < strides.valueDim) {
        for (LongType t = 0; t < tileLen; t++) {
          const LongType kv = tileStart + t;
          const LongType currentIndex = kv - currentStart;
          const bool useCurrent =
              validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
          const T* vRow = useCurrent
              ? currentVBase + currentIndex * strides.currentV[1]
              : vBase + kv * strides.v[1];
          const LongType vDimStride =
              useCurrent ? strides.currentV[3] : strides.v[3];
          accumulated += probabilityTile[t] * static_cast<AccT>(vRow[d * vDimStride]);
        }
      }
      __syncthreads();
    }
    if (d < strides.valueDim) outRow[d * strides.o[3]] = static_cast<T>(accumulated);
  }
}

template <typename T, typename B>
static void fusedGQAAttentionWithScores4DLauncher(
    const cudaStream_t* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* currentKeyWindow,
    const void* currentValueWindow,
    KvPositionArg currentKvPosition,
    LongType currentSeq,
    const void* attentionBias,
    void* output,
    void* attentionLogits,
    void* attentionScores,
    void* accumulatorScratch,
    LongType batch,
    LongType seqQ,
    LongType seqKV,
    LongType numQHeads,
    LongType numKvHeads,
    LongType headDim,
    LongType headsPerKvHead,
    double scale,
    bool isCausal,
    int windowSize,
    GQAAttentionStrides4D strides,
    int32_t* status) {
  // Named "fused_gqa_scores" dims: structural grid (seqQ, qHeads, batch), checked against the
  // per-axis limits; y = whole-warp block <= 256; z = dynamic shared memory (static only, 0).
  const dim3 launchDims = getFusedGQAScoresDims(seqQ, numQHeads, batch);
  dim3 grid(launchDims.x,
            static_cast<unsigned int>(numQHeads),
            static_cast<unsigned int>(batch));
  fusedGQAAttentionWithScores4DKernel<T, B><<<grid, launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<const T*>(query),
      reinterpret_cast<const T*>(key),
      reinterpret_cast<const T*>(value),
      reinterpret_cast<const T*>(currentKeyWindow),
      reinterpret_cast<const T*>(currentValueWindow),
      currentKvPosition,
      currentSeq,
      reinterpret_cast<const B*>(attentionBias),
      reinterpret_cast<T*>(output),
      reinterpret_cast<T*>(attentionLogits),
      reinterpret_cast<T*>(attentionScores),
      reinterpret_cast<typename FlashAccType<T>::type*>(accumulatorScratch),
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
      headsPerKvHead, scale, isCausal, windowSize, strides, status);
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("fusedGQAAttentionWithScores4D failed");
  }
}

//////////////////////////////////////////////////////////////////////////////
// Void*-based launcher for 3D fused attention with optional attention bias
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename B>
static void fusedAttention3DLauncher(
   const void* vQuery, const void* vKey, const void* vValue,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV, LongType qkDim, LongType valueDim,
   double scale, bool isCausal, int windowSize,
   int biasRank, LongType biasStride0, LongType biasStride1, LongType biasStride2,
   Attention3DStrides strides, cudaStream_t* stream) {

 // Named "fused_attention_3d" dims: structural grid (seqQ, batch), checked against the per-axis
 // limits; y = whole-warp block (512, or 256 for tiny inputs) <= 512 (the kernel's launch bound);
 // z = the dynamic AccT layout [TILE_SIZE_KV] scores + [valueDim] output accumulator (or the
 // larger SHARED floor). Reduction staging is static shared AccT inside the kernel.
 using AccT = typename FlashAccType<T>::type;
 const dim3 launchDims = getFusedAttention3DDims(seqQ, batch, seqKV, qkDim, valueDim, TILE_SIZE_KV,
                                                 static_cast<int>(sizeof(AccT)));
 dim3 grid(launchDims.x, static_cast<unsigned int>(batch));

 fusedAttention3DKernel<T, B><<<grid, launchDims.y, launchDims.z, *stream>>>(
     reinterpret_cast<const T*>(vQuery),
     reinterpret_cast<const T*>(vKey),
     reinterpret_cast<const T*>(vValue),
     reinterpret_cast<const B*>(vAttnBias),
     reinterpret_cast<T*>(vOutput),
     batch, seqQ, seqKV, qkDim, valueDim,
     scale, isCausal, windowSize,
     biasRank, biasStride0, biasStride1, biasStride2, strides);

 if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("fusedAttention3D failed");
}

BUILD_DOUBLE_TEMPLATE(void fusedAttention3DLauncher,
                      (const void*, const void*, const void*,
                       const void*, void*,
                       LongType, LongType, LongType, LongType, LongType,
                       double, bool, int,
                       int, LongType, LongType, LongType,
                       Attention3DStrides, cudaStream_t*),
                      SD_FLOAT_TYPES, SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////////
// Public interface - called from FlashAttentionHelper
// Supports optional attention bias for ONNX MultiHeadAttention compatibility
//////////////////////////////////////////////////////////////////////////////
void fusedAttentionCuda(
   NDArray* query,
   NDArray* key,
   NDArray* value,
   NDArray* output,
   double scale,
   bool isCausal,
   LaunchContext* context,
   NDArray* attentionBias,
   int windowSize) {

 auto stream = context->getCudaStream();

 const DataType dtype = query->dataType();
 if (query->rankOf() != 3 || key->rankOf() != 3 || value->rankOf() != 3 || output->rankOf() != 3) {
   THROW_EXCEPTION("fusedAttentionCuda: query, key, value and output must be rank 3 [batch, seq, dim]");
 }
 if (key->dataType() != dtype || value->dataType() != dtype || output->dataType() != dtype) {
   THROW_EXCEPTION("fusedAttentionCuda: key, value and output must have the query dtype");
 }

 const auto batch = query->sizeAt(0);
 const auto seqQ = query->sizeAt(1);
 const auto seqKV = key->sizeAt(1);
 const auto qkDim = query->sizeAt(2);
 const auto valueDim = value->sizeAt(2);
 if (key->sizeAt(0) != batch || key->sizeAt(2) != qkDim || value->sizeAt(0) != batch || value->sizeAt(1) != seqKV
     || output->sizeAt(0) != batch || output->sizeAt(1) != seqQ || output->sizeAt(2) != valueDim) {
   THROW_EXCEPTION("fusedAttentionCuda: expected query [batch, seqQ, d], key [batch, seqKV, d], "
                   "value [batch, seqKV, dv] and output [batch, seqQ, dv]");
 }
 // Zero work: an empty batch/query/output writes nothing, and a zero-extent launch is invalid.
 if (batch == 0 || seqQ == 0 || valueDim == 0) return;
 if (seqKV == 0) {
   // No key attended: every row's weights are empty, so the output is zero (the fully masked
   // row contract).
   output->nullify();
   return;
 }

 // Q/K/V/output strides: the kernel reads and writes each array in place, whatever its layout.
 Attention3DStrides strides{};
 for (int i = 0; i < 3; i++) {
   strides.q[i] = query->strideAt(i);
   strides.k[i] = key->strideAt(i);
   strides.v[i] = value->strideAt(i);
   strides.o[i] = output->strideAt(i);
 }

 // Compute bias strides if bias is provided
 int biasRank = 0;
 LongType biasStride0 = 0, biasStride1 = 0, biasStride2 = 0;
 const void* biasPtr = nullptr;

 if (attentionBias != nullptr && !attentionBias->isEmpty()) {
   if (!kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
     THROW_EXCEPTION("fusedAttentionCuda: the attention bias must be native float storage (SD_FLOAT_TYPES); "
                     "convert any other dtype to the query's accumulator dtype first");
   }
   biasRank = attentionBias->rankOf();

   if (biasRank == 3) {
     // [batch, seqQ, seqKV] - use broadcast-safe strides (0 for size-1 dims)
     biasStride0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
     biasStride1 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
     biasStride2 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
   } else if (biasRank == 4) {
     // [batch, numHeads, seqQ, seqKV] — for 3D attention, skip heads dim
     biasStride0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
     biasStride1 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
     biasStride2 = attentionBias->sizeAt(3) > 1 ? attentionBias->strideAt(3) : 0;
   } else if (biasRank == 2) {
     // [seqQ, seqKV], shared by every batch
     biasStride1 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
     biasStride2 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
   } else if (biasRank == 1) {
     // [seqKV], shared by every batch and query
     biasStride2 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
   }
   // Some ONNX exports give the bias as [..., seqKV, seqQ] (source, target). The cuBLAS path in
   // FlashAttentionHelper::forward3D permutes the trailing pair under this same condition; here
   // that is a swap of the query and key strides, so the bias is read in place.
   if (seqQ != seqKV && biasRank >= 2 && attentionBias->sizeAt(biasRank - 2) == seqKV
       && attentionBias->sizeAt(biasRank - 1) == seqQ) {
     std::swap(biasStride1, biasStride2);
   }
   // IMPORTANT: prepareSpecialUse BEFORE reading specialBuffer().
   // attentionBias may be host-only when first created (specialBuffer() returns host ptr).
   // prepareSpecialUse calls syncToDevice(), which allocates the device buffer and copies
   // data to it. Reading specialBuffer() AFTER ensures we get the valid device pointer.
   NDArray::prepareSpecialUse({output}, {query, key, value, attentionBias});
   biasPtr = attentionBias->specialBuffer();
 } else {
   NDArray::prepareSpecialUse({output}, {query, key, value});
 }

 // No bias: the bias dtype parameter is the query's (the kernel never reads it).
 const DataType biasType = biasPtr != nullptr ? attentionBias->dataType() : dtype;
 BUILD_DOUBLE_SELECTOR(dtype, biasType, fusedAttention3DLauncher,
                       (query->specialBuffer(), key->specialBuffer(),
                        value->specialBuffer(), biasPtr,
                        output->specialBuffer(),
                        batch, seqQ, seqKV, qkDim, valueDim, scale, isCausal, windowSize,
                        biasRank, biasStride0, biasStride1, biasStride2, strides, stream),
                       SD_FLOAT_TYPES, SD_FLOAT_TYPES);

 if (attentionBias != nullptr && !attentionBias->isEmpty()) {
   NDArray::registerSpecialUse({output}, {query, key, value, attentionBias});
 } else {
   NDArray::registerSpecialUse({output}, {query, key, value});
 }
}

#endif  // !SD_FLASH_ATTENTION_GQA_TU

#ifdef SD_FLASH_ATTENTION_GQA_TU

// Loads each thread of a GQA decode block issues per staging pass before it stores any, so a
// pass costs about one memory latency instead of one per element.
constexpr int GQA_DECODE_STAGE_LOADS = 16;
// Dynamic shared memory every CUDA device grants a block without an opt-in.
constexpr size_t GQA_DECODE_SHARED_LIMIT = 48 * 1024;

// Copies rows [firstKv, firstKv + rows) of one KV head into staged[row * pitch + d] as AccT,
// with coalesced loads by the whole block. Rows inside the current producer window come from
// that window, the others from the cache. The conversion to AccT is exact, so a consumer reads
// the same values it would read from global memory.
template <typename T, typename KV, typename AccT>
static SD_DEVICE SD_INLINE void stageGqaDecodeRows(
    AccT* staged, const LongType pitch, const int rows, const LongType firstKv, const LongType headDim,
    const KV* cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  const int width = static_cast<int>(headDim);
  if (width == static_cast<int>(blockDim.x)) {
    const LongType d = static_cast<LongType>(threadIdx.x);
    const LongType cacheColOff = d * cacheDimStride;
    const LongType winColOff = d * windowDimStride;
    for (int rBase = 0; rBase < rows; rBase += GQA_DECODE_STAGE_LOADS) {
      AccT loaded[GQA_DECODE_STAGE_LOADS];
      const int chunk = (rows - rBase < GQA_DECODE_STAGE_LOADS) ? (rows - rBase) : GQA_DECODE_STAGE_LOADS;
#pragma unroll
      for (int j = 0; j < GQA_DECODE_STAGE_LOADS; j++) {
        if (j < chunk) {
          const LongType kvIdx = firstKv + rBase + j;
          const LongType windowIndex = kvIdx - windowStart;
          const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
          loaded[j] = fromWindow
              ? static_cast<AccT>(windowBase[windowIndex * windowRowStride + winColOff])
              : static_cast<AccT>(cacheBase[kvIdx * cacheRowStride + cacheColOff]);
        }
      }
#pragma unroll
      for (int j = 0; j < GQA_DECODE_STAGE_LOADS; j++) {
        if (j < chunk) {
          staged[static_cast<LongType>(rBase + j) * pitch + d] = loaded[j];
        }
      }
    }
    return;
  }
  const int total = rows * width;
  const int passElements = static_cast<int>(blockDim.x) * GQA_DECODE_STAGE_LOADS;
  for (int passStart = 0; passStart < total; passStart += passElements) {
    AccT loaded[GQA_DECODE_STAGE_LOADS];
    int rowArr[GQA_DECODE_STAGE_LOADS];
    int colArr[GQA_DECODE_STAGE_LOADS];
#pragma unroll
    for (int j = 0; j < GQA_DECODE_STAGE_LOADS; j++) {
      const int element = passStart + static_cast<int>(threadIdx.x) + j * static_cast<int>(blockDim.x);
      if (element < total) {
        const unsigned int uElem = static_cast<unsigned int>(element);
        const unsigned int uWidth = static_cast<unsigned int>(width);
        const int row = static_cast<int>(uElem / uWidth);
        const int col = static_cast<int>(uElem - static_cast<unsigned int>(row) * uWidth);
        rowArr[j] = row;
        colArr[j] = col;
        const LongType d = static_cast<LongType>(col);
        const LongType kvIdx = firstKv + row;
        const LongType windowIndex = kvIdx - windowStart;
        const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
        loaded[j] = fromWindow
            ? static_cast<AccT>(windowBase[windowIndex * windowRowStride + d * windowDimStride])
            : static_cast<AccT>(cacheBase[kvIdx * cacheRowStride + d * cacheDimStride]);
      }
    }
#pragma unroll
    for (int j = 0; j < GQA_DECODE_STAGE_LOADS; j++) {
      const int element = passStart + static_cast<int>(threadIdx.x) + j * static_cast<int>(blockDim.x);
      if (element < total) {
        staged[static_cast<LongType>(rowArr[j]) * pitch + static_cast<LongType>(colArr[j])] = loaded[j];
      }
    }
  }
}

// Fused in-place KV cache write executed by one designated block per (batch, kvHead) inside the
// direct decode/verify kernels. Safe without inter-block sync because every block reads
// [currentStart, currentStart + currentSeq) exclusively from currentKBase/currentVBase (never from
// Kbase/Vbase), and past history [0, currentStart) is strictly disjoint from the written rows.
template <typename T, typename KV>
SD_DEVICE SD_INLINE void flashWriteCurrentKvWindow(
    const T* __restrict__ currentKBase,
    const T* __restrict__ currentVBase,
    KV* __restrict__ Kbase,
    KV* __restrict__ Vbase,
    const LongType currentStart,
    const LongType currentSeq,
    const LongType headDim,
    const LongType valueDim,
    const LongType currentKStride1, const LongType currentKStride3,
    const LongType currentVStride1, const LongType currentVStride3,
    const LongType kStride1, const LongType kStride3,
    const LongType vStride1, const LongType vStride3) {
  for (LongType s = 0; s < currentSeq; ++s) {
    const T* __restrict__ srcK = currentKBase + s * currentKStride1;
    KV* __restrict__ dstK = Kbase + (currentStart + s) * kStride1;
    for (LongType d = static_cast<LongType>(threadIdx.x); d < headDim; d += static_cast<LongType>(blockDim.x)) {
      dstK[d * kStride3] = static_cast<KV>(srcK[d * currentKStride3]);
    }
    const T* __restrict__ srcV = currentVBase + s * currentVStride1;
    KV* __restrict__ dstV = Vbase + (currentStart + s) * vStride1;
    for (LongType d = static_cast<LongType>(threadIdx.x); d < valueDim; d += static_cast<LongType>(blockDim.x)) {
      dstV[d * vStride3] = static_cast<KV>(srcV[d * currentVStride3]);
    }
  }
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

struct GqaDecodeRopeParams {
  const void* cosPtr = nullptr;
  const void* sinPtr = nullptr;
  LongType cosStride0 = 0;
  LongType cosStride2 = 0;
  LongType sinStride0 = 0;
  LongType sinStride2 = 0;
  int cosDtype = 0;  // 0 = disabled, 1 = FLOAT32, 2 = HALF, 3 = BFLOAT16, 4 = DOUBLE
  int sinDtype = 0;
};

static inline int gqaRopeDtypeCode(DataType dt) {
  if (dt == DataType::FLOAT32) return 1;
#if defined(HAS_FLOAT16)
  if (dt == DataType::HALF) return 2;
#endif
#if defined(HAS_BFLOAT16)
  if (dt == DataType::BFLOAT16) return 3;
#endif
#if defined(HAS_DOUBLE)
  if (dt == DataType::DOUBLE) return 4;
#endif
  return 0;
}

#ifdef SD_FLASH_ATTENTION_GQA_TU

template <typename AccT>
SD_DEVICE SD_INLINE AccT flashLoadRopeScalar(const void* ptr, LongType idx, int dtypeCode) {
  if (dtypeCode == 1) {
    return static_cast<AccT>(reinterpret_cast<const float*>(ptr)[idx]);
  }
#if defined(HAS_FLOAT16)
  if (dtypeCode == 2) {
    return static_cast<AccT>(reinterpret_cast<const float16*>(ptr)[idx]);
  }
#endif
#if defined(HAS_BFLOAT16)
  if (dtypeCode == 3) {
    return static_cast<AccT>(reinterpret_cast<const bfloat16*>(ptr)[idx]);
  }
#endif
#if defined(HAS_DOUBLE)
  if (dtypeCode == 4) {
    return static_cast<AccT>(reinterpret_cast<const double*>(ptr)[idx]);
  }
#endif
  return static_cast<AccT>(0);
}

template <typename T, typename KV, typename AccT>
SD_DEVICE SD_INLINE void flashWriteCurrentKvWindowWithRope(
    const T* __restrict__ currentKBase,
    const T* __restrict__ currentVBase,
    KV* __restrict__ Kbase,
    KV* __restrict__ Vbase,
    const LongType currentStart,
    const LongType headDim,
    const LongType valueDim,
    const LongType currentKStride3,
    const LongType currentVStride3,
    const LongType kStride1, const LongType kStride3,
    const LongType vStride1, const LongType vStride3,
    const GqaDecodeRopeParams& rope,
    const LongType cosBatchBase,
    const LongType sinBatchBase) {
  const LongType halfDim = headDim >> 1;
  KV* __restrict__ dstK = Kbase + currentStart * kStride1;
  for (LongType pair = static_cast<LongType>(threadIdx.x); pair < halfDim; pair += static_cast<LongType>(blockDim.x)) {
    const AccT x1 = static_cast<AccT>(currentKBase[pair * currentKStride3]);
    const AccT x2 = static_cast<AccT>(currentKBase[(pair + halfDim) * currentKStride3]);
    const AccT cVal = flashLoadRopeScalar<AccT>(rope.cosPtr, cosBatchBase + pair * rope.cosStride2, rope.cosDtype);
    const AccT sVal = flashLoadRopeScalar<AccT>(rope.sinPtr, sinBatchBase + pair * rope.sinStride2, rope.sinDtype);
    AccT first, second;
    sd::ops::helpers::ropeRotatePair<AccT>(x1, x2, cVal, sVal, first, second);
    dstK[pair * kStride3] = static_cast<KV>(static_cast<T>(first));
    dstK[(pair + halfDim) * kStride3] = static_cast<KV>(static_cast<T>(second));
  }
  KV* __restrict__ dstV = Vbase + currentStart * vStride1;
  for (LongType d = static_cast<LongType>(threadIdx.x); d < valueDim; d += static_cast<LongType>(blockDim.x)) {
    dstV[d * vStride3] = static_cast<KV>(currentVBase[d * currentVStride3]);
  }
}

template <typename T, typename AccT, int kMaxCols>
SD_DEVICE SD_INLINE void flashLoadRopeLaneCosSin(
    AccT* cosOut,
    AccT* sinOut,
    const int lane,
    const GqaDecodeRopeParams& rope,
    const LongType cosBatchBase,
    const LongType sinBatchBase) {
  const LongType pairBase = static_cast<LongType>(lane & 15) * kMaxCols;
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const LongType pair = pairBase + c;
    cosOut[c] = flashLoadRopeScalar<AccT>(rope.cosPtr, cosBatchBase + pair * rope.cosStride2, rope.cosDtype);
    sinOut[c] = flashLoadRopeScalar<AccT>(rope.sinPtr, sinBatchBase + pair * rope.sinStride2, rope.sinDtype);
  }
}

template <typename T, typename AccT, int kMaxCols>
SD_DEVICE SD_INLINE void flashApplyRopeLaneColsWithCosSin(
    AccT* vec,
    const AccT* cosVals,
    const AccT* sinVals,
    const int lane) {
  const bool firstHalf = (lane < 16);
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const AccT val = vec[c];
    const AccT mate = __shfl_xor_sync(0xffffffffu, val, 16);
    AccT first, second;
    sd::ops::helpers::ropeRotatePair<AccT>(
        firstHalf ? val : mate, firstHalf ? mate : val, cosVals[c], sinVals[c], first, second);
    vec[c] = static_cast<AccT>(static_cast<T>(firstHalf ? first : second));
  }
}

template <typename T, typename AccT, int kMaxCols>
SD_DEVICE SD_INLINE void flashApplyRopeLaneCols(
    AccT* vec,
    const int lane,
    const GqaDecodeRopeParams& rope,
    const LongType cosBatchBase,
    const LongType sinBatchBase) {
  AccT cosVals[kMaxCols];
  AccT sinVals[kMaxCols];
  flashLoadRopeLaneCosSin<T, AccT, kMaxCols>(cosVals, sinVals, lane, rope, cosBatchBase, sinBatchBase);
  flashApplyRopeLaneColsWithCosSin<T, AccT, kMaxCols>(vec, cosVals, sinVals, lane);
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

// Optional fused output gate (output = attn_out * sigmoid(gate)), passed by value into
// the attention kernel output epilogue. Supports arbitrary 4D BSHD strides (including
// non-contiguous views such as Qwen3.5's interleaved [Q | gate] slice) and all native
// float dtypes with 0-ULP bit-exact parity against separate sigmoid + multiply.
struct GqaOutputGateParams {
  const void* gatePtr = nullptr;
  int gateDtype = 0;  // 0 = disabled, 1 = FLOAT32, 2 = HALF, 3 = BFLOAT16, 4 = DOUBLE
  LongType stride0 = 0;
  LongType stride1 = 0;
  LongType stride2 = 0;
  LongType stride3 = 0;
};

// Round 185: Optional compact QSA selected-block indices (INT32 [batch, seqQ, topK], sorted
// ascending per query; sentinel -2 at index 0 means dense causal [0..qPos]).
struct GqaSparseBlockParams {
  const int32_t* blocks = nullptr;
  LongType topK = 0;
  int blockSize = 0;
};

static constexpr int GQA_SPARSE_BITMAP_WORDS = 256;  // 8,192 KV tiles/window = 262,144 KV tokens at BKV=32 (1 KB SMEM; loops for unlimited ctx)

#ifdef SD_FLASH_ATTENTION_GQA_TU

template <typename T, typename AccT>
SD_DEVICE SD_INLINE T flashApplyOutputGate(
    const AccT rawOut,
    const GqaOutputGateParams& gate,
    const LongType rowBase,
    const LongType d) {
  const T outRounded = static_cast<T>(rawOut);
  if (gate.gateDtype == 0) {
    return outRounded;
  }
  const AccT gVal = flashLoadRopeScalar<AccT>(gate.gatePtr, rowBase + d * gate.stride3, gate.gateDtype);
  const AccT sigAcc = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-gVal));
  const T sigRounded = static_cast<T>(sigAcc);
  return static_cast<T>(static_cast<AccT>(outRounded) * static_cast<AccT>(sigRounded));
}

//////////////////////////////////////////////////////////////////////////////
// Direct GQA attention kernel — 4D BSHD inputs, tiled online softmax.
// Each block handles one (batch, qHead, queryIdx) tuple.
// K/V are indexed via kvHead = qHead / headsPerKvHead, so multi-row GQA
// avoids both K/V head materialization and Q/K/V permutation round-trips.
// NO atomicAdd — each thread owns output dimensions.
// K and V rows pass through shared memory stageRows at a time (stageGqaDecodeRows); every
// score and output sum is still the same sequential chain over the same values, so the
// result does not depend on stageRows and matches the compiled Triton recipe
// (emitNativeOrderedGqaRowAttention). B is the bias's own floating storage dtype, converted
// straight to AccT, as the compiled recipe reads it.
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename KV, typename B>
SD_KERNEL __launch_bounds__(512, 1) void fusedGQADecodeKernel(
   const T* __restrict__ query,      // [batch, seqQ, numQHeads, headDim] BSHD
   KV* __restrict__ key,             // [batch, seqKV, numKvHeads, headDim] BSHD
   KV* __restrict__ value,           // [batch, seqKV, numKvHeads, headDim] BSHD
   const T* __restrict__ currentKeyWindow,
   const T* __restrict__ currentValueWindow,
   KvPositionArg currentKvPosition,
   const LongType currentSeq,
   const B* __restrict__ attnBias,   // [batch, numQHeads, seqQ, seqKV] or nullptr
   T* __restrict__ output,           // [batch, seqQ, numQHeads, headDim] BSHD
   const LongType batch,
   const LongType seqQ,
   const LongType seqKV,
   const LongType numQHeads,
   const LongType numKvHeads,
   const LongType headDim,
   const LongType valueDim,
   const LongType headsPerKvHead,
   const double scale,
   const bool isCausal,
   const int windowSize,     // Sliding window size (0 = no window)
   // Strides for Q [batch, seqQ, numQHeads, headDim]
   const LongType qStride0, const LongType qStride1,
   const LongType qStride2, const LongType qStride3,
   // Strides for K [batch, seqKV, numKvHeads, headDim]
   const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
   // Strides for V [batch, seqKV, numKvHeads, headDim]
   const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
   // Strides for the current K/V producer window [batch, currentSeq, numKvHeads, headDim]
   const LongType currentKStride0, const LongType currentKStride1,
   const LongType currentKStride2, const LongType currentKStride3,
   const LongType currentVStride0, const LongType currentVStride1,
   const LongType currentVStride2, const LongType currentVStride3,
   // Strides for output [batch, seqQ, numQHeads, headDim]
   const LongType oStride0, const LongType oStride1,
   const LongType oStride2, const LongType oStride3,
   // Broadcast-safe strides for bias
   const LongType biasStride0,
   const LongType biasStride1,
   const LongType biasStride2,
   const LongType biasStride3,
   // K/V rows staged per pass
   const int stageRows,
   // Non-zero kernel status code enables fused in-place KV write in block 0 per (batch, kvHead)
   const int32_t writeCurrentToCacheCode,
   // Optional fused output gate (output *= sigmoid(gate))
   const GqaOutputGateParams outputGate,
   // Round 185: Optional compact QSA sparse block list (INT32 [B, Tq, topK], -2 = dense)
   const GqaSparseBlockParams sparseParams,
   // The device's kernel status record (execution/KernelStatusRecord.h)
   int32_t* __restrict__ status) {

 using AccT = typename FlashAccType<T>::type;
 // See FlashNormalizeBeforePv above: float, double and bfloat16 all share AccT's own exponent
 // ceiling (zero headroom), so an unnormalized P@V accumulator can overflow AccT well before the
 // final reciprocal below is applied (two finite max-range V rows can already do it — see
 // fusedGQAAttentionWithScores4DKernel's normalizeBeforePv contract, which this mirrors).
 // Normalize online instead for those types: carry sharedOutput as the already-normalized
 // running mean (acc_old/l_old, invariant to the max-frame rescale below) and fold each tile in
 // with weight l_old/l_new, so no reciprocal is ever applied to an unnormalized numerator.
 // Only float16's huge AccT headroom over its own storage range keeps the cheaper
 // deferred-reciprocal path safe.
 constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;

 // Legacy decode launches (seqQ == 1) use the 2D grid from getFusedGQADecodeDims
 // where blockIdx.x spans numQHeads*batch and blockIdx.y is unused. Multi-row
 // verification launches (seqQ > 1) use the 3D decomposition
 // (blockIdx.x = qHead, blockIdx.y = batch, blockIdx.z = queryIdx) set up by
 // fusedGQADecodeLauncher, so every query row is an independent block instead of
 // all rows aliasing batch row 0.
 const LongType qHead = seqQ <= 1 ? blockIdx.x % numQHeads : blockIdx.x;
 const LongType batchIdx = seqQ <= 1 ? blockIdx.x / numQHeads : blockIdx.y;
 const LongType queryIdx = seqQ <= 1 ? 0 : blockIdx.z;
 if (batchIdx >= batch || qHead >= numQHeads || queryIdx >= seqQ) return;

 const LongType kvHead = qHead / headsPerKvHead;
 if (kvHead >= numKvHeads) return;

 // Shared memory layout, all in accumulator precision: the tile's scores, the output
 // accumulator [valueDim], this tile's P*V subtotals [valueDim], the query row [headDim], and
 // stageRows K or V rows at a pitch of max(headDim,valueDim) + 1, so a warp reading one row per thread and a
 // warp reading one dimension per thread both hit distinct banks.
 extern __shared__ char sharedMem[];
 AccT* sharedScores = reinterpret_cast<AccT*>(sharedMem);
 AccT* sharedOutput = sharedScores + GQA_DECODE_TILE_SIZE_KV;
 AccT* tileOutput = sharedOutput + valueDim;
 AccT* queryRow = tileOutput + valueDim;
 AccT* stagedRows = queryRow + headDim;
 const LongType stagePitch = (headDim > valueDim ? headDim : valueDim) + 1;

 // Q pointer: query[batchIdx, queryIdx, qHead, :] — stride-based indexing
 const T* Q = query + batchIdx * qStride0 + queryIdx * qStride1 + qHead * qStride2;

 // K/V base: key[batchIdx, :, kvHead, :] — stride-based indexing
 KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
 KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
 // The shared cache-window rule (AttentionCacheWindow.h). The launcher hands currentKvPosition only with a
 // window; a window without rows (currentSeq 0) reads no row and bounds the written prefix at the position.
 const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
 const LongType currentStart = cacheWindow.start;
 const bool validCurrentWindow = cacheWindow.readsWindow;
 // A refused window (AttentionCacheWindow.h) attends no key, so every row of this launch outputs zeros; one
 // thread records the refusal in the device's kernel status record for the next consumer.
 if (cacheWindow.positionOutOfRange && status != nullptr && (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
   recordKernelStatus(status,
                      writeCurrentToCacheCode != 0 ? writeCurrentToCacheCode : KERNEL_STATUS_ATTENTION_WINDOW,
                      cacheWindow.requestedStart, cacheWindow.startLimit);
 }
 const T* currentKBase = validCurrentWindow
     ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
     : nullptr;
 const T* currentVBase = validCurrentWindow
     ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
     : nullptr;
 if (writeCurrentToCacheCode != 0 && validCurrentWindow &&
     queryIdx == 0 && (qHead % headsPerKvHead) == 0) {
   flashWriteCurrentKvWindow<T, KV>(
       currentKBase, currentVBase, Kbase, Vbase,
       currentStart, currentSeq, headDim, valueDim,
       currentKStride1, currentKStride3, currentVStride1, currentVStride3,
       kStride1, kStride3, vStride1, vStride3);
 }

 // Output: output[batchIdx, queryIdx, qHead, :]
 T* O = output + batchIdx * oStride0 + queryIdx * oStride1 + qHead * oStride2;

 // Bias row: attnBias[batchIdx, qHead, queryIdx, :]
 const B* biasRow = nullptr;
 if (attnBias != nullptr) {
   biasRow = attnBias + batchIdx * biasStride0 + qHead * biasStride1
       + queryIdx * biasStride2;
 }

 // When a cache-form op supplies the current producer window, query rows are
 // anchored at that device-resident cache position and the written cache prefix
 // ends at currentStart + currentSeq: rows past it are unwritten or stale, so they
 // are never attended whatever the bias holds (the INT8 decode uses the same
 // bound). Otherwise retain the right-aligned semantics used by direct non-cache
 // callers.
 const LongType queryPosition = cacheWindow.queryPosition(queryIdx);
 const LongType writtenKV = cacheWindow.writtenKV;
 const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;

 // Online softmax state (block-wide via shared memory)
 const FlashSoftmaxLane<AccT> softmax{};
 const AccT masked = kernelspec::softmaxMaskedScore(softmax);
 __shared__ AccT globalMax;
 __shared__ AccT globalSum;
 if (threadIdx.x == 0) {
   globalMax = masked;
   globalSum = static_cast<AccT>(0);
 }

 // Initialize output accumulator and stage the query row
 for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
   sharedOutput[d] = static_cast<AccT>(0);
 }
 for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
   queryRow[d] = static_cast<AccT>(Q[d * qStride3]);
 }
 __syncthreads();

 // An empty prefix (seqKV == 0 or nothing written yet) skips the tile loop, and Step 6 writes the
 // zero output of a row with nothing attended.

 // Round 185: Compact QSA sparse block decode (strict O(topK * C) at 32K..1M context!).
 const int32_t* spRow = (sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0)
     ? (sparseParams.blocks + (batchIdx * seqQ + queryIdx) * sparseParams.topK)
     : nullptr;
 const bool useSparseDecode = (spRow != nullptr && spRow[0] != -2);

 if (useSparseDecode) {
   const int spC = sparseParams.blockSize;
   const LongType spSelToks = sparseParams.topK * static_cast<LongType>(spC);
   const LongType spTailStart = (queryPosition >= 0)
       ? (((queryPosition + 1) / static_cast<LongType>(spC)) * static_cast<LongType>(spC))
       : static_cast<LongType>(0);
   const LongType spTailLen = (queryPosition >= spTailStart) ? (queryPosition - spTailStart + 1) : static_cast<LongType>(0);
   const LongType spTotal = spSelToks + spTailLen;

   auto mapSparseKv = [&](LongType sIdx) -> LongType {
     if (sIdx < spSelToks) {
       const int32_t blk = spRow[sIdx / spC];
       return (blk >= 0) ? (static_cast<LongType>(blk) * spC + (sIdx % spC)) : static_cast<LongType>(-1);
     }
     return spTailStart + (sIdx - spSelToks);
   };

   for (LongType sStart = 0; sStart < spTotal; sStart += GQA_DECODE_TILE_SIZE_KV) {
     const int tileSize = static_cast<int>(min(static_cast<LongType>(GQA_DECODE_TILE_SIZE_KV), spTotal - sStart));
     for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
       const LongType kvIdx = mapSparseKv(sStart + k);
       AccT score = masked;
       if (kvIdx >= 0 && kvIdx < maxKV && !flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
         const bool inCur = validCurrentWindow && kvIdx >= currentStart && kvIdx < currentStart + currentSeq;
         score = static_cast<AccT>(0);
         if (inCur) {
           const T* kRow = currentKBase + (kvIdx - currentStart) * currentKStride1;
           for (LongType d = 0; d < headDim; d++) {
             score += queryRow[d] * static_cast<AccT>(kRow[d * currentKStride3]);
           }
         } else {
           const KV* kRow = Kbase + kvIdx * kStride1;
           for (LongType d = 0; d < headDim; d++) {
             score += queryRow[d] * static_cast<AccT>(kRow[d * kStride3]);
           }
         }
         score *= static_cast<AccT>(scale);
       }
       sharedScores[k] = score;
     }
     __syncthreads();

     AccT tileMax = masked;
     for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
       tileMax = kernelspec::softmaxRowMax(softmax, tileMax, sharedScores[k]);
     }
     for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
       tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
     }
     __shared__ AccT spWarpMaxes[32];
     if (threadIdx.x % WARP_SIZE == 0) spWarpMaxes[threadIdx.x / WARP_SIZE] = tileMax;
     __syncthreads();
     tileMax = (threadIdx.x < blockDim.x / WARP_SIZE) ? spWarpMaxes[threadIdx.x] : masked;
     for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
       tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
     }

     __shared__ AccT spTileRescale;
     if (threadIdx.x == 0) {
       const auto frame = kernelspec::onlineSoftmaxFrame(softmax, globalMax, globalSum, tileMax);
       spTileRescale = frame.rescale;
       globalSum = frame.mass;
       globalMax = frame.max;
     }
     __syncthreads();

     if (!normalizeBeforePv && spTileRescale != static_cast<AccT>(1)) {
       for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
         sharedOutput[d] *= spTileRescale;
       }
     }

     AccT tileSum = static_cast<AccT>(0);
     for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
       const AccT expScore = kernelspec::softmaxWeight(softmax, sharedScores[k], globalMax);
       sharedScores[k] = expScore;
       tileSum += expScore;
     }
     for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
       tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
     }
     __shared__ AccT spWarpSums[32];
     if (threadIdx.x % WARP_SIZE == 0) spWarpSums[threadIdx.x / WARP_SIZE] = tileSum;
     __syncthreads();
     tileSum = (threadIdx.x < blockDim.x / WARP_SIZE) ? spWarpSums[threadIdx.x] : static_cast<AccT>(0);
     for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
       tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
     }

     __shared__ AccT spTileOldWeight;
     __shared__ AccT spTileInvLNew;
     if (threadIdx.x == 0) {
       const kernelspec::OnlineSoftmaxFrame<AccT> frame{globalMax, globalSum, spTileRescale};
       const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, normalizeBeforePv);
       globalSum = blend.mass;
       spTileInvLNew = blend.weightScale;
       spTileOldWeight = blend.accumulatorWeight;
     }
     __syncthreads();

     if (normalizeBeforePv) {
       for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
         sharedScores[k] *= spTileInvLNew;
       }
       __syncthreads();
     }

     for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
       AccT acc = static_cast<AccT>(0);
       for (int k = 0; k < tileSize; k++) {
         const AccT w = sharedScores[k];
         if (w == static_cast<AccT>(0)) continue;
         const LongType kvIdx = mapSparseKv(sStart + k);
         if (kvIdx >= 0 && kvIdx < maxKV) {
           const bool inCur = validCurrentWindow && kvIdx >= currentStart && kvIdx < currentStart + currentSeq;
           const AccT val = inCur
               ? static_cast<AccT>(currentVBase[(kvIdx - currentStart) * currentVStride1 + d * currentVStride3])
               : static_cast<AccT>(Vbase[kvIdx * vStride1 + d * vStride3]);
           acc += w * val;
         }
       }
       sharedOutput[d] = normalizeBeforePv
           ? sharedOutput[d] * spTileOldWeight + acc
           : sharedOutput[d] + acc;
     }
     __syncthreads();
   }
 } else
 // Tile only over the device-resident logical prefix. The cache tensor remains max-sized
 // (and therefore capture-stable), while cache_position controls the actual work per replay.
 for (LongType kvStart = 0; kvStart < maxKV; kvStart += GQA_DECODE_TILE_SIZE_KV) {
   const LongType kvEnd = min(kvStart + GQA_DECODE_TILE_SIZE_KV, maxKV);
   const int tileSize = static_cast<int>(kvEnd - kvStart);
   if (tileSize <= 0) continue;

   // Step 1: Compute Q @ K^T scores for this tile + add bias, from K rows staged
   // stageRows at a time. Each score is one sequential chain over d.
   // Positions beyond this query row's causal boundary remain -inf.
   for (int stageStart = 0; stageStart < tileSize; stageStart += stageRows) {
     const int rows = min(stageRows, tileSize - stageStart);
     stageGqaDecodeRows<T, KV, AccT>(stagedRows, stagePitch, rows, kvStart + stageStart, headDim,
                                     Kbase, kStride1, kStride3,
                                     currentKBase, currentKStride1, currentKStride3,
                                     validCurrentWindow, currentStart, currentSeq);
     __syncthreads();

     for (int r = threadIdx.x; r < rows; r += blockDim.x) {
       const int k = stageStart + r;
       const LongType kvIdx = kvStart + k;
       AccT score = masked;
       if (kvIdx < maxKV && !flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
         const AccT* Krow = stagedRows + r * stagePitch;
         score = static_cast<AccT>(0);
#pragma unroll 4
         for (LongType d = 0; d < headDim; d++) {
           score += queryRow[d] * Krow[d];
         }
         score *= static_cast<AccT>(scale);

         if (biasRow != nullptr) {
           score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
         }
       }

       sharedScores[k] = score;
     }
     __syncthreads();
   }

   // Step 2: Find max in this tile
   AccT tileMax = masked;
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, sharedScores[k]);
   }

   // Warp reduce max
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   __shared__ AccT warpMaxes[32];
   if (threadIdx.x % WARP_SIZE == 0) {
     warpMaxes[threadIdx.x / WARP_SIZE] = tileMax;
   }
   __syncthreads();

   if (threadIdx.x < blockDim.x / WARP_SIZE) {
     tileMax = warpMaxes[threadIdx.x];
   } else {
     tileMax = masked;
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   // Step 3: only thread 0 moves the running (max, sum) frame; the other threads read the rescale
   // factor after the barrier, so no thread compares against globalMax while it changes (the
   // previous `newMax > globalMax` test raced with thread 0's globalMax write, and a thread that
   // lost the race skipped rescaling its output dims).
   __shared__ AccT tileRescale;
   if (threadIdx.x == 0) {
     const auto frame = kernelspec::onlineSoftmaxFrame(softmax, globalMax, globalSum, tileMax);
     tileRescale = frame.rescale;
     globalSum = frame.mass;
     globalMax = frame.max;
   }
   __syncthreads();

   // Deferred mode: the blend's accumulator weight is the frame rescale, applied here so Step 5
   // only adds. Each thread owns its d values, and Step 5 runs after the next barrier. The
   // normalized accumulator folds in through tileOldWeight below instead.
   if (!normalizeBeforePv && tileRescale != static_cast<AccT>(1)) {
     for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
       sharedOutput[d] *= tileRescale;
     }
   }

   // Step 4: Compute exp(score - max) and accumulate sum
   AccT tileSum = static_cast<AccT>(0);
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     // A masked score has zero weight even before any finite tile is seen.
     // Otherwise an all-masked leading tile evaluates -inf - -inf and poisons
     // the online sum/output before later, valid sliding-window tiles arrive.
     const AccT expScore = kernelspec::softmaxWeight(softmax, sharedScores[k], globalMax);
     sharedScores[k] = expScore;
     tileSum += expScore;
   }

   // Reduce sum across threads
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
   }

   __shared__ AccT warpSums[32];
   if (threadIdx.x % WARP_SIZE == 0) {
     warpSums[threadIdx.x / WARP_SIZE] = tileSum;
   }
   __syncthreads();

   if (threadIdx.x < blockDim.x / WARP_SIZE) {
     tileSum = warpSums[threadIdx.x];
   } else {
     tileSum = static_cast<AccT>(0);
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileSum += __shfl_down_sync(0xffffffff, tileSum, offset);
   }

   __shared__ AccT tileOldWeight;
   __shared__ AccT tileInvLNew;
   if (threadIdx.x == 0) {
     const kernelspec::OnlineSoftmaxFrame<AccT> frame{globalMax, globalSum, tileRescale};
     const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, normalizeBeforePv);
     globalSum = blend.mass;
     tileInvLNew = blend.weightScale;
     tileOldWeight = blend.accumulatorWeight;
   }
   __syncthreads();

   // BF16: normalize this tile's probabilities by 1/l_new before the P@V dot in Step 5, so
   // sharedOutput keeps accumulating the already-normalized running mean instead of an
   // unnormalized numerator that can exceed FLOAT32_MAX (see normalizeBeforePv above).
   if (normalizeBeforePv) {
     for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
       sharedScores[k] *= tileInvLNew;
     }
     __syncthreads();
   }

   // Step 5: Accumulate weighted V — each thread owns a subset of output dims. A dim's
   // tile subtotal is one chain over k in order, carried in tileOutput across the V rows
   // staged stageRows at a time, and then added to the output accumulator.
   for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
     tileOutput[d] = static_cast<AccT>(0);
   }
   for (int stageStart = 0; stageStart < tileSize; stageStart += stageRows) {
     const int rows = min(stageRows, tileSize - stageStart);
     stageGqaDecodeRows<T, KV, AccT>(stagedRows, stagePitch, rows, kvStart + stageStart, valueDim,
                                     Vbase, vStride1, vStride3,
                                     currentVBase, currentVStride1, currentVStride3,
                                     validCurrentWindow, currentStart, currentSeq);
     __syncthreads();

     for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
       AccT acc = tileOutput[d];
#pragma unroll 4
       for (int r = 0; r < rows; r++) {
         acc += sharedScores[stageStart + r] * stagedRows[r * stagePitch + d];
       }
       tileOutput[d] = acc;
     }
     __syncthreads();
   }
   for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
     sharedOutput[d] = normalizeBeforePv
         ? sharedOutput[d] * tileOldWeight + tileOutput[d]
         : sharedOutput[d] + tileOutput[d];
   }
 }

 // Step 6: Normalize by sum and write output.
 // Guard against globalSum == 0 (all positions masked → exp sums to 0).
 // Output zeros when nothing is attended to, matching PyTorch behavior.
 // The BF16-normalized accumulator already holds the final weighted mean (acc/l folded in
 // per tile above via tileOldWeight); only the deferred-reciprocal dtypes need this multiply.
 const AccT outputScale = kernelspec::onlineSoftmaxOutputScale(softmax, globalSum, normalizeBeforePv);
 const LongType gateRowBase = outputGate.gateDtype != 0
     ? (batchIdx * outputGate.stride0 + queryIdx * outputGate.stride1 + qHead * outputGate.stride2) : 0;
 for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
   O[d * oStride3] = flashApplyOutputGate<T, AccT>(sharedOutput[d] * outputScale, outputGate, gateRowBase, d);
 }
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

//////////////////////////////////////////////////////////////////////////////
// Flash-Decoding Split-KV GQA Decode Kernels
// For single-query decode (seqQ == 1) with long KV caches (seqKV >= 512) and
// small batch * numQHeads (e.g. 9 heads on a 128-SM GPU), launching only
// numQHeads * batch blocks leaves >90% of SMs idle. Splitting [0, maxKV) across
// numSplits blocks per head saturates all SMs, while warp-cooperative coalesced
// loads keep Q in registers and eliminate K/V shared-memory staging barriers.
//////////////////////////////////////////////////////////////////////////////
constexpr int GQA_SPLITK_THREADS = 128;
constexpr int GQA_SPLITK_WARPS = GQA_SPLITK_THREADS / WARP_SIZE;
constexpr int GQA_SPLITK_TILE_KV = 128;
constexpr int GQA_SPLITK_MAX_DIM_PER_LANE = 8;        // supports headDim/valueDim <= 256
constexpr int GQA_SPLITK_WIDE_MAX_DIM_PER_LANE = 18;  // supports headDim/valueDim <= 576 (Gemma-4 512, DeepSeek MLA 576/512)
constexpr int GQA_SPLITK_MAX_GROUP = 8;               // max headsPerKvHead for GQA-grouped Split-KV
constexpr int GQA_SPLITK_MAX_GROUP_VCOLS = 32;        // max G * ceil(valueDim / 32) in registers
constexpr size_t kDefaultMaxSplitKvScratchBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB cap (FA4 #3395)

#ifdef SD_FLASH_ATTENTION_GQA_TU

// GQA-grouped Flash-Decoding Split-KV kernel:
// Grid: (numSplits, numKvHeads, batch). Each block serves all G = headsPerKvHead query heads
// sharing one kvHead, loading each K and V cache row ONCE per kvHead instead of G times and
// increasing numSplits by Gx to saturate all SMs on long KV caches.
// Outputs the exact same (partialOut, partialMax, partialSum) layout consumed by
// fusedGQADecodeSplitCombineKernel.
template <typename ElemT, typename AccT>
SD_DEVICE SD_INLINE void flashUnpackHalfPair(uint32_t packed, AccT& out0, AccT& out1) {
  if constexpr (std::is_same<ElemT, float16>::value) {
    __half2 h2;
    *reinterpret_cast<uint32_t*>(&h2) = packed;
    const float2 f2 = __half22float2(h2);
    out0 = static_cast<AccT>(f2.x);
    out1 = static_cast<AccT>(f2.y);
  } else if constexpr (std::is_same<ElemT, bfloat16>::value) {
    out0 = static_cast<AccT>(__uint_as_float((packed & 0xFFFFu) << 16));
    out1 = static_cast<AccT>(__uint_as_float(packed & 0xFFFF0000u));
  } else {
    out0 = static_cast<AccT>(0);
    out1 = static_cast<AccT>(0);
  }
}

template <typename AccT>
SD_DEVICE SD_INLINE AccT flashLoadScalarLdg(const AccT* ptr) {
  if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
    return __ldg(ptr);
  } else {
    return *ptr;
  }
}

template <typename ElemT, typename AccT, int kCols>
SD_DEVICE SD_INLINE void flashLoadContigLaneCols(const ElemT* __restrict__ row, int lane, AccT (&dst)[kCols]) {
  const ElemT* base = row + static_cast<LongType>(lane) * kCols;
  if constexpr ((std::is_same<ElemT, float16>::value || std::is_same<ElemT, bfloat16>::value) && kCols == 2) {
    if ((reinterpret_cast<uintptr_t>(base) & 0x3u) == 0u) {
      const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(base));
      flashUnpackHalfPair<ElemT, AccT>(p, dst[0], dst[1]);
      return;
    }
  } else if constexpr ((std::is_same<ElemT, float16>::value || std::is_same<ElemT, bfloat16>::value) && kCols == 4) {
    if ((reinterpret_cast<uintptr_t>(base) & 0x7u) == 0u) {
      const uint2 p = __ldg(reinterpret_cast<const uint2*>(base));
      flashUnpackHalfPair<ElemT, AccT>(p.x, dst[0], dst[1]);
      flashUnpackHalfPair<ElemT, AccT>(p.y, dst[2], dst[3]);
      return;
    }
  } else if constexpr ((std::is_same<ElemT, float16>::value || std::is_same<ElemT, bfloat16>::value) && kCols == 8) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      const uint4 p = __ldg(reinterpret_cast<const uint4*>(base));
      flashUnpackHalfPair<ElemT, AccT>(p.x, dst[0], dst[1]);
      flashUnpackHalfPair<ElemT, AccT>(p.y, dst[2], dst[3]);
      flashUnpackHalfPair<ElemT, AccT>(p.z, dst[4], dst[5]);
      flashUnpackHalfPair<ElemT, AccT>(p.w, dst[6], dst[7]);
      return;
    }
  } else if constexpr (std::is_same<ElemT, float>::value && kCols == 2) {
    if ((reinterpret_cast<uintptr_t>(base) & 0x7u) == 0u) {
      const float2 f = __ldg(reinterpret_cast<const float2*>(base));
      dst[0] = static_cast<AccT>(f.x);
      dst[1] = static_cast<AccT>(f.y);
      return;
    }
  } else if constexpr (std::is_same<ElemT, float>::value && kCols == 4) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      const float4 f = __ldg(reinterpret_cast<const float4*>(base));
      dst[0] = static_cast<AccT>(f.x);
      dst[1] = static_cast<AccT>(f.y);
      dst[2] = static_cast<AccT>(f.z);
      dst[3] = static_cast<AccT>(f.w);
      return;
    }
  } else if constexpr (std::is_same<ElemT, float>::value && kCols == 8) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(base));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(base + 4));
      dst[0] = static_cast<AccT>(f0.x);
      dst[1] = static_cast<AccT>(f0.y);
      dst[2] = static_cast<AccT>(f0.z);
      dst[3] = static_cast<AccT>(f0.w);
      dst[4] = static_cast<AccT>(f1.x);
      dst[5] = static_cast<AccT>(f1.y);
      dst[6] = static_cast<AccT>(f1.z);
      dst[7] = static_cast<AccT>(f1.w);
      return;
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    dst[c] = static_cast<AccT>(base[c]);
  }
}

template <typename AccT, int kCols>
SD_DEVICE SD_INLINE void flashStoreContigLaneCols(AccT* __restrict__ row, int lane, const AccT (&src)[kCols]) {
  AccT* base = row + static_cast<LongType>(lane) * kCols;
  if constexpr (std::is_same<AccT, float>::value && kCols == 2) {
    if ((reinterpret_cast<uintptr_t>(base) & 0x7u) == 0u) {
      *reinterpret_cast<float2*>(base) = make_float2(src[0], src[1]);
      return;
    }
  } else if constexpr (std::is_same<AccT, float>::value && kCols == 4) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      *reinterpret_cast<float4*>(base) = make_float4(src[0], src[1], src[2], src[3]);
      return;
    }
  } else if constexpr (std::is_same<AccT, float>::value && kCols == 8) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      *reinterpret_cast<float4*>(base) = make_float4(src[0], src[1], src[2], src[3]);
      *reinterpret_cast<float4*>(base + 4) = make_float4(src[4], src[5], src[6], src[7]);
      return;
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    base[c] = src[c];
  }
}

template <typename T, int kCols>
SD_DEVICE SD_INLINE void flashStoreContigLaneColsTyped(T* __restrict__ row, int lane, const float (&src)[kCols]) {
  T* base = row + static_cast<LongType>(lane) * kCols;
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same<T, float16>::value && kCols == 4) {
    if ((reinterpret_cast<uintptr_t>(base) & 0x7u) == 0u) {
      const __half2 h0 = __float22half2_rn(make_float2(src[0], src[1]));
      const __half2 h1 = __float22half2_rn(make_float2(src[2], src[3]));
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&h0);
      packed.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(base) = packed;
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value && kCols == 8) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      const __half2 h0 = __float22half2_rn(make_float2(src[0], src[1]));
      const __half2 h1 = __float22half2_rn(make_float2(src[2], src[3]));
      const __half2 h2 = __float22half2_rn(make_float2(src[4], src[5]));
      const __half2 h3 = __float22half2_rn(make_float2(src[6], src[7]));
      uint4 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&h0);
      packed.y = *reinterpret_cast<const uint32_t*>(&h1);
      packed.z = *reinterpret_cast<const uint32_t*>(&h2);
      packed.w = *reinterpret_cast<const uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(base) = packed;
      return;
    }
  } else if constexpr (std::is_same<T, float>::value && kCols == 4) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      *reinterpret_cast<float4*>(base) = make_float4(src[0], src[1], src[2], src[3]);
      return;
    }
  } else if constexpr (std::is_same<T, float>::value && kCols == 8) {
    if ((reinterpret_cast<uintptr_t>(base) & 0xFu) == 0u) {
      *reinterpret_cast<float4*>(base) = make_float4(src[0], src[1], src[2], src[3]);
      *reinterpret_cast<float4*>(base + 4) = make_float4(src[4], src[5], src[6], src[7]);
      return;
    }
  }
#endif
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    base[c] = static_cast<T>(src[c]);
  }
}

constexpr int GQA_WARPREG_THREADS = 256;
constexpr int GQA_WARPREG_WARPS = GQA_WARPREG_THREADS / WARP_SIZE;
constexpr int GQA_WARPREG_TILE_KV = 256;

// Warp-cooperative register-Q single-pass attention kernel for low-precision
// decode and small multi-row verify (seqQ in [1, 31], headDim == valueDim in {128, 256}).
// Eliminates fusedGQADecodeKernel's 32-row shared-memory K/V staging passes and 1-thread
// 256-iteration serial dot chains (which leave 7/8 warps idle on headDim=256).
// Keeps Q and per-warp running output accumulators in registers, streams K/V directly
// via 16B coalesced __ldg loads across all 8 warps, and reduces across warps once at exit.
template <typename T, typename KV, typename B, int kCols>
SD_KERNEL __launch_bounds__(GQA_WARPREG_THREADS, 2) void fusedGQADecodeWarpRegKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1, const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride2, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    const GqaOutputGateParams outputGate,
    int32_t* __restrict__ status) {
  constexpr int kDim = kCols * WARP_SIZE;
  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType batchIdx = static_cast<LongType>(blockIdx.y);
  const LongType queryIdx = static_cast<LongType>(blockIdx.z);
  if (qHead >= numQHeads || batchIdx >= batch || queryIdx >= seqQ) return;
  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status,
                       writeCurrentToCacheCode != 0 ? writeCurrentToCacheCode : KERNEL_STATUS_ATTENTION_WINDOW,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType queryPosition = cacheWindow.queryPosition(queryIdx);
  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType rawMaxKV = isCausal ? (queryPosition + 1 < writtenKV ? queryPosition + 1 : writtenKV) : writtenKV;
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;

  const int tid = static_cast<int>(threadIdx.x);
  const int warpId = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;

  const T* Q = query + batchIdx * qStride0 + queryIdx * qStride1 + qHead * qStride2;
  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const T* currentKBase = validCurrentWindow
      ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
      : nullptr;
  if (writeCurrentToCacheCode != 0 && validCurrentWindow &&
      queryIdx == 0 && (qHead % headsPerKvHead) == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, kDim, kDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
  }
  const B* biasRow = attnBias != nullptr
      ? attnBias + batchIdx * biasStride0 + qHead * biasStride1 + queryIdx * biasStride2
      : nullptr;
  T* O = output + batchIdx * oStride0 + queryIdx * oStride1 + qHead * oStride2;

  float qReg[kCols];
  if (qStride3 == 1) {
    flashLoadContigLaneCols<T, float, kCols>(Q, lane, qReg);
  } else {
    const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      qReg[c] = static_cast<float>(Q[(dBase + c) * qStride3]);
    }
  }

  __shared__ float sharedScores[GQA_WARPREG_TILE_KV];
  __shared__ float warpMax[GQA_WARPREG_WARPS];
  __shared__ float warpSum[GQA_WARPREG_WARPS];
  __shared__ float warpBuf[GQA_WARPREG_WARPS * kDim];

  float runMax = masked;
  float runSum = 0.0f;
  float warpAcc[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    warpAcc[c] = 0.0f;
  }

  for (LongType kvStart = 0; kvStart < maxKV; kvStart += GQA_WARPREG_TILE_KV) {
    const LongType remaining = maxKV - kvStart;
    const int tileSize = remaining < GQA_WARPREG_TILE_KV ? static_cast<int>(remaining) : GQA_WARPREG_TILE_KV;

    // Step 1: 8-warp cooperative Q @ K^T with coalesced 16B __ldg K loads.
    for (int r = warpId; r < tileSize; r += GQA_WARPREG_WARPS) {
      const LongType kvIdx = kvStart + r;
      if (flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
        if (lane == 0) sharedScores[r] = masked;
        continue;
      }
      const LongType windowIndex = kvIdx - currentStart;
      const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
      float kReg[kCols];
      if (fromWindow) {
        const T* Krow = currentKBase + windowIndex * currentKStride1;
        if (currentKStride3 == 1) {
          flashLoadContigLaneCols<T, float, kCols>(Krow, lane, kReg);
        } else {
          const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            kReg[c] = static_cast<float>(Krow[(dBase + c) * currentKStride3]);
          }
        }
      } else {
        const KV* Krow = Kbase + kvIdx * kStride1;
        if (kStride3 == 1) {
          flashLoadContigLaneCols<KV, float, kCols>(Krow, lane, kReg);
        } else {
          const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            kReg[c] = static_cast<float>(Krow[(dBase + c) * kStride3]);
          }
        }
      }
      float dot = 0.0f;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        dot += qReg[c] * kReg[c];
      }
      for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
      }
      if (lane == 0) {
        float score = dot * static_cast<float>(scale);
        if (biasRow != nullptr) {
          score += static_cast<float>(biasRow[kvIdx * biasStride3]);
        }
        sharedScores[r] = score;
      }
    }
    __syncthreads();

    // Steps 2 & 3: Online softmax (single-warp 1-barrier fast path when tileSize <= 32).
    float accWeight = 0.0f;
    float wScale = 0.0f;
    if (tileSize <= WARP_SIZE) {
      if (warpId == 0) {
        const float scoreVal = (lane < tileSize) ? sharedScores[lane] : masked;
        float localMax = scoreVal;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
        }
        decltype(kernelspec::onlineSoftmaxFrame(softmax, runMax, runSum, runMax)) frame{};
        float frameMax = masked;
        if (lane == 0) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, masked);
          frame = kernelspec::onlineSoftmaxFrame(softmax, runMax, runSum, localMax);
          frameMax = frame.max;
        }
        frameMax = __shfl_sync(0xffffffff, frameMax, 0);
        const float expScore = (lane < tileSize)
            ? kernelspec::softmaxWeight(softmax, scoreVal, frameMax)
            : 0.0f;
        if (lane < tileSize) sharedScores[lane] = expScore;
        float localSum = expScore;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localSum += __shfl_down_sync(0xffffffff, localSum, offset);
        }
        if (lane == 0) {
          const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, localSum, /*normalizeBeforePv=*/true);
          warpMax[0] = blend.accumulatorWeight;
          warpMax[1] = blend.weightScale;
          warpMax[2] = frame.max;
          warpMax[3] = blend.mass;
        }
      }
      __syncthreads();
      accWeight = warpMax[0];
      wScale = warpMax[1];
      runMax = warpMax[2];
      runSum = warpMax[3];
    } else {
      const float scoreVal = (tid < tileSize) ? sharedScores[tid] : masked;
      float localMax = scoreVal;
      for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
      }
      if (lane == 0) warpMax[warpId] = localMax;
      __syncthreads();

      float tileMax = warpMax[0];
#pragma unroll
      for (int w = 1; w < GQA_WARPREG_WARPS; ++w) {
        tileMax = kernelspec::softmaxRowMax(softmax, tileMax, warpMax[w]);
      }
      const auto frame = kernelspec::onlineSoftmaxFrame(softmax, runMax, runSum, tileMax);
      const float expScore = (tid < tileSize)
          ? kernelspec::softmaxWeight(softmax, scoreVal, frame.max)
          : 0.0f;
      if (tid < tileSize) sharedScores[tid] = expScore;
      float localSum = expScore;
      for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        localSum += __shfl_down_sync(0xffffffff, localSum, offset);
      }
      if (lane == 0) warpSum[warpId] = localSum;
      __syncthreads();

      const float tileSum = ((warpSum[0] + warpSum[1]) + (warpSum[2] + warpSum[3])) +
                            ((warpSum[4] + warpSum[5]) + (warpSum[6] + warpSum[7]));
      const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, /*normalizeBeforePv=*/true);
      accWeight = blend.accumulatorWeight;
      wScale = blend.weightScale;
      runMax = frame.max;
      runSum = blend.mass;
    }

    // Step 4: 8-warp cooperative P @ V accumulated directly in per-warp registers.
    float tileV[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      tileV[c] = 0.0f;
    }
    for (int r = warpId; r < tileSize; r += GQA_WARPREG_WARPS) {
      const float w = sharedScores[r] * wScale;
      if (w == 0.0f) continue;
      const LongType kvIdx = kvStart + r;
      const LongType windowIndex = kvIdx - currentStart;
      const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
      float vReg[kCols];
      if (fromWindow) {
        const T* Vrow = currentVBase + windowIndex * currentVStride1;
        if (currentVStride3 == 1) {
          flashLoadContigLaneCols<T, float, kCols>(Vrow, lane, vReg);
        } else {
          const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            vReg[c] = static_cast<float>(Vrow[(dBase + c) * currentVStride3]);
          }
        }
      } else {
        const KV* Vrow = Vbase + kvIdx * vStride1;
        if (vStride3 == 1) {
          flashLoadContigLaneCols<KV, float, kCols>(Vrow, lane, vReg);
        } else {
          const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            vReg[c] = static_cast<float>(Vrow[(dBase + c) * vStride3]);
          }
        }
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        tileV[c] += w * vReg[c];
      }
    }
    if (kvStart == 0) {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        warpAcc[c] = tileV[c];
      }
    } else {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        warpAcc[c] = warpAcc[c] * accWeight + tileV[c];
      }
    }
    if (kvStart + GQA_WARPREG_TILE_KV < maxKV) {
      __syncthreads();
    }
  }

  // Final single-barrier cross-warp reduction and vectorized output store.
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    warpBuf[warpId * kDim + c * WARP_SIZE + lane] = warpAcc[c];
  }
  __syncthreads();
  if (warpId == 0) {
    float outVals[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      const int idx = c * WARP_SIZE + lane;
      const float s0 = warpBuf[0 * kDim + idx] + warpBuf[1 * kDim + idx];
      const float s1 = warpBuf[2 * kDim + idx] + warpBuf[3 * kDim + idx];
      const float s2 = warpBuf[4 * kDim + idx] + warpBuf[5 * kDim + idx];
      const float s3 = warpBuf[6 * kDim + idx] + warpBuf[7 * kDim + idx];
      outVals[c] = (s0 + s1) + (s2 + s3);
    }
    if (outputGate.gateDtype == 0) {
      if (oStride3 == 1) {
        flashStoreContigLaneColsTyped<T, kCols>(O, lane, outVals);
      } else {
        const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          O[(dBase + c) * oStride3] = static_cast<T>(outVals[c]);
        }
      }
    } else {
      const LongType gateRowBase =
          batchIdx * outputGate.stride0 + queryIdx * outputGate.stride1 + qHead * outputGate.stride2;
      const LongType dBase = static_cast<LongType>(lane) * kCols;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const LongType d = dBase + c;
        O[d * oStride3] = flashApplyOutputGate<T, float>(outVals[c], outputGate, gateRowBase, d);
      }
    }
  }
}

template <int kMaxG, typename AccT>
SD_DEVICE SD_INLINE AccT flashSelectReg(const AccT (&arr)[kMaxG], int idx) {
  AccT val = arr[0];
#pragma unroll
  for (int i = 1; i < kMaxG; ++i) {
    if (idx == i) val = arr[i];
  }
  return val;
}

template <typename T, typename KV, typename B, int kG = 0, int kDimCols = 0, bool kFusedRope = false>
SD_KERNEL __launch_bounds__(GQA_SPLITK_THREADS, (kG * kDimCols >= 16) ? 3 : 4) void fusedGQADecodeGqaSplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    typename FlashAccType<T>::type* __restrict__ partialOut,
    typename FlashAccType<T>::type* __restrict__ partialMax,
    typename FlashAccType<T>::type* __restrict__ partialSum,
    const LongType batch,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1, const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1, const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    const GqaDecodeRopeParams rope,
    int32_t* __restrict__ status) {
  using AccT = typename FlashAccType<T>::type;
  constexpr int kMaxG = (kG > 0) ? kG : GQA_SPLITK_MAX_GROUP;
  constexpr int kMaxCols = (kDimCols > 0) ? kDimCols : GQA_SPLITK_MAX_DIM_PER_LANE;
  constexpr int kMaxGroupVCols = (kG > 0 && kDimCols > 0) ? (kG * kDimCols) : GQA_SPLITK_MAX_GROUP_VCOLS;
  constexpr bool kRegQ = (kG > 0 && kDimCols > 0 && (kG * kDimCols) <= 32);

  const int splitIdx = static_cast<int>(blockIdx.x);
  const LongType kvHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int G = (kG > 0) ? kG : static_cast<int>(headsPerKvHead);
  const LongType h0 = kvHead * static_cast<LongType>(G);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, 1);
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status,
                       writeCurrentToCacheCode != 0 ? writeCurrentToCacheCode : KERNEL_STATUS_ATTENTION_WINDOW,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const T* currentKBase = validCurrentWindow
      ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
      : nullptr;
  const LongType cosBatchBase = kFusedRope ? (batchIdx * rope.cosStride0) : 0;
  const LongType sinBatchBase = kFusedRope ? (batchIdx * rope.sinStride0) : 0;
  if (writeCurrentToCacheCode != 0 && validCurrentWindow && splitIdx == 0) {
    if constexpr (kFusedRope) {
      if (currentSeq == 1) {
        flashWriteCurrentKvWindowWithRope<T, KV, AccT>(
            currentKBase, currentVBase, Kbase, Vbase,
            currentStart, headDim, valueDim,
            currentKStride3, currentVStride3,
            kStride1, kStride3, vStride1, vStride3,
            rope, cosBatchBase, sinBatchBase);
      } else {
        flashWriteCurrentKvWindow<T, KV>(
            currentKBase, currentVBase, Kbase, Vbase,
            currentStart, currentSeq, headDim, valueDim,
            currentKStride1, currentKStride3, currentVStride1, currentVStride3,
            kStride1, kStride3, vStride1, vStride3);
      }
    } else {
      flashWriteCurrentKvWindow<T, KV>(
          currentKBase, currentVBase, Kbase, Vbase,
          currentStart, currentSeq, headDim, valueDim,
          currentKStride1, currentKStride3, currentVStride1, currentVStride3,
          kStride1, kStride3, vStride1, vStride3);
    }
  }

  const FlashSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType queryPosition = cacheWindow.queryPosition(0);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = queryPosition + 1 < rawMaxKV ? queryPosition + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = queryPosition + static_cast<LongType>(windowSize) < rawMaxKV
                   ? queryPosition + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? queryPosition - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = 16;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;

  if (splitStart >= splitEnd) {
    if (static_cast<int>(threadIdx.x) < G) {
      const LongType g = static_cast<LongType>(threadIdx.x);
      const LongType outIdx =
          (batchIdx * numQHeads + (h0 + g)) * static_cast<LongType>(numSplits) + static_cast<LongType>(splitIdx);
      partialMax[outIdx] = masked;
      partialSum[outIdx] = static_cast<AccT>(0);
    }
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warpId = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const bool singleTile = (splitEnd - splitStart) <= GQA_SPLITK_TILE_KV;

  const int qCols = (kDimCols > 0) ? kDimCols : static_cast<int>((headDim + WARP_SIZE - 1) / WARP_SIZE);
  const int vCols = (kDimCols > 0) ? kDimCols : static_cast<int>((valueDim + WARP_SIZE - 1) / WARP_SIZE);

  extern __shared__ char gqaSplitSharedMem[];
  AccT* qSmem = reinterpret_cast<AccT*>(gqaSplitSharedMem);
  AccT* sharedScores = qSmem + (kRegQ ? static_cast<LongType>(0) : static_cast<LongType>(G) * headDim);
  AccT* warpMax = sharedScores + static_cast<LongType>(G) * GQA_SPLITK_TILE_KV;
  AccT* warpSum = warpMax + static_cast<LongType>(G) * GQA_SPLITK_WARPS;
  AccT* warpBuf = warpSum + static_cast<LongType>(G) * GQA_SPLITK_WARPS;
  AccT* runOutSmem = warpBuf + static_cast<LongType>(G) * GQA_SPLITK_WARPS * valueDim;

  // Specialized path keeps each lane's Q slice in registers (matched to contiguous
  // vectorized lane*kDimCols + c K/V loads), eliminating all qSmem reads in the KV loop.
  AccT qReg[kRegQ ? kMaxG : 1][kRegQ ? kMaxCols : 1];
  if constexpr (kRegQ) {
    const T* qBatchBase = query + batchIdx * qStride0 + h0 * qStride2;
    if (qStride3 == 1) {
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        flashLoadContigLaneCols<T, AccT, kMaxCols>(qBatchBase + static_cast<LongType>(g) * qStride2, lane, qReg[g]);
      }
    } else {
      const LongType dBase = static_cast<LongType>(lane) * kMaxCols;
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        const T* Qg = qBatchBase + static_cast<LongType>(g) * qStride2;
#pragma unroll
        for (int c = 0; c < kMaxCols; ++c) {
          qReg[g][c] = static_cast<AccT>(Qg[(dBase + c) * qStride3]);
        }
      }
    }
    if constexpr (kFusedRope) {
      AccT cosVals[kMaxCols];
      AccT sinVals[kMaxCols];
      flashLoadRopeLaneCosSin<T, AccT, kMaxCols>(cosVals, sinVals, lane, rope, cosBatchBase, sinBatchBase);
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        flashApplyRopeLaneColsWithCosSin<T, AccT, kMaxCols>(qReg[g], cosVals, sinVals, lane);
      }
    }
  } else {
    if constexpr (kFusedRope) {
      const LongType halfDim = headDim >> 1;
      const LongType totalPairs = static_cast<LongType>(G) * halfDim;
      for (LongType idx = tid; idx < totalPairs; idx += GQA_SPLITK_THREADS) {
        const LongType g = idx / halfDim;
        const LongType pair = idx - g * halfDim;
        const T* Qg = query + batchIdx * qStride0 + (h0 + g) * qStride2;
        const AccT cVal = flashLoadRopeScalar<AccT>(rope.cosPtr, cosBatchBase + pair * rope.cosStride2, rope.cosDtype);
        const AccT sVal = flashLoadRopeScalar<AccT>(rope.sinPtr, sinBatchBase + pair * rope.sinStride2, rope.sinDtype);
        AccT first, second;
        sd::ops::helpers::ropeRotatePair<AccT>(static_cast<AccT>(Qg[pair * qStride3]),
                             static_cast<AccT>(Qg[(pair + halfDim) * qStride3]),
                             cVal, sVal, first, second);
        qSmem[g * headDim + pair] = static_cast<AccT>(static_cast<T>(first));
        qSmem[g * headDim + pair + halfDim] = static_cast<AccT>(static_cast<T>(second));
      }
    } else {
      const LongType totalQElems = static_cast<LongType>(G) * headDim;
      for (LongType idx = tid; idx < totalQElems; idx += GQA_SPLITK_THREADS) {
        const LongType g = idx / headDim;
        const LongType d = idx - g * headDim;
        const T* Qg = query + batchIdx * qStride0 + (h0 + g) * qStride2;
        qSmem[idx] = static_cast<AccT>(Qg[d * qStride3]);
      }
    }
  }
  if (!singleTile) {
    const LongType totalOutElems = static_cast<LongType>(G) * valueDim;
    for (LongType idx = tid; idx < totalOutElems; idx += GQA_SPLITK_THREADS) {
      runOutSmem[idx] = static_cast<AccT>(0);
    }
  }
  if (!kRegQ || !singleTile) {
    __syncthreads();
  }

  AccT runMax[kMaxG];
  AccT runSum[kMaxG];
#pragma unroll
  for (int g = 0; g < kMaxG; ++g) {
    if (g < G) {
      runMax[g] = masked;
      runSum[g] = static_cast<AccT>(0);
    }
  }

  for (LongType kvStart = splitStart; kvStart < splitEnd; kvStart += GQA_SPLITK_TILE_KV) {
    const LongType remaining = splitEnd - kvStart;
    const int tileSize = remaining < GQA_SPLITK_TILE_KV ? static_cast<int>(remaining) : GQA_SPLITK_TILE_KV;
    const bool tilePureCache = !validCurrentWindow ||
                               (kvStart + tileSize <= currentStart) ||
                               (kvStart >= currentStart + currentSeq);

    // Step 1: Warp-cooperative Q @ K^T — load each K row ONCE for all G query heads.
    // Every kvIdx in [splitStart, splitEnd) is already clamped to [minKV, maxKV), so
    // sliding-window attention (windowSize > 0) satisfies flashWindowKeyExcluded == false
    // identically and takes the vectorized kRegQ fast path without per-row bounds checks.
    if constexpr (kRegQ) {
      if (tilePureCache && kStride3 == 1 && attnBias == nullptr) {
        const KV* tileKBase = Kbase + kvStart * kStride1;
        const AccT scaleAcc = static_cast<AccT>(scale);
        int r = warpId;
        // Round 168: 4-row raw uint2 (LDG.64) burst prefetch for headDim=128 FP16/BF16 KV (2x DRAM MLP,
        // zero per-row alignment branch, +4 regs only, keeping 3 CTAs/SM and STACK:0).
        constexpr bool kBurst4HalfCols4 =
            (kMaxCols == 4) && (kMaxG <= 5) &&
            (std::is_same<KV, float16>::value || std::is_same<KV, bfloat16>::value);
        if constexpr (kBurst4HalfCols4) {
          const bool kRowAligned8 =
              ((reinterpret_cast<uintptr_t>(tileKBase) & 7u) == 0u) &&
              (((static_cast<size_t>(kStride1) * sizeof(KV)) & 7u) == 0u);
          if (kRowAligned8) {
            for (; r + 3 * GQA_SPLITK_WARPS < tileSize; r += 4 * GQA_SPLITK_WARPS) {
              const uint2 raw0 = __ldg(reinterpret_cast<const uint2*>(tileKBase + static_cast<LongType>(r) * kStride1) + lane);
              const uint2 raw1 = __ldg(reinterpret_cast<const uint2*>(tileKBase + static_cast<LongType>(r + GQA_SPLITK_WARPS) * kStride1) + lane);
              const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(tileKBase + static_cast<LongType>(r + 2 * GQA_SPLITK_WARPS) * kStride1) + lane);
              const uint2 raw3 = __ldg(reinterpret_cast<const uint2*>(tileKBase + static_cast<LongType>(r + 3 * GQA_SPLITK_WARPS) * kStride1) + lane);
              const uint2 raws[4] = {raw0, raw1, raw2, raw3};
#pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                AccT kReg[4];
                flashUnpackHalfPair<KV, AccT>(raws[bi].x, kReg[0], kReg[1]);
                flashUnpackHalfPair<KV, AccT>(raws[bi].y, kReg[2], kReg[3]);
#pragma unroll
                for (int g = 0; g < kMaxG; ++g) {
                  AccT dot = qReg[g][0] * kReg[0] + qReg[g][1] * kReg[1] + qReg[g][2] * kReg[2] + qReg[g][3] * kReg[3];
                  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                    dot += __shfl_down_sync(0xffffffff, dot, offset);
                  }
                  if (lane == 0) {
                    sharedScores[g * GQA_SPLITK_TILE_KV + r + bi * GQA_SPLITK_WARPS] = dot * scaleAcc;
                  }
                }
              }
            }
          }
        }
        if constexpr (kMaxCols <= 4 || (kMaxCols == 8 && kMaxG <= 2)) {
          for (; r + GQA_SPLITK_WARPS < tileSize; r += 2 * GQA_SPLITK_WARPS) {
            AccT kReg0[kMaxCols];
            AccT kReg1[kMaxCols];
            flashLoadContigLaneCols<KV, AccT, kMaxCols>(tileKBase + static_cast<LongType>(r) * kStride1, lane, kReg0);
            flashLoadContigLaneCols<KV, AccT, kMaxCols>(
                tileKBase + static_cast<LongType>(r + GQA_SPLITK_WARPS) * kStride1, lane, kReg1);
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
              AccT dot0 = static_cast<AccT>(0);
              AccT dot1 = static_cast<AccT>(0);
#pragma unroll
              for (int c = 0; c < kMaxCols; ++c) {
                dot0 += qReg[g][c] * kReg0[c];
                dot1 += qReg[g][c] * kReg1[c];
              }
              for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
                dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
              }
              if (lane == 0) {
                sharedScores[g * GQA_SPLITK_TILE_KV + r] = dot0 * scaleAcc;
                sharedScores[g * GQA_SPLITK_TILE_KV + r + GQA_SPLITK_WARPS] = dot1 * scaleAcc;
              }
            }
          }
        }
        for (; r < tileSize; r += GQA_SPLITK_WARPS) {
          AccT kReg[kMaxCols];
          flashLoadContigLaneCols<KV, AccT, kMaxCols>(tileKBase + static_cast<LongType>(r) * kStride1, lane, kReg);
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            AccT dot = static_cast<AccT>(0);
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              dot += qReg[g][c] * kReg[c];
            }
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
              dot += __shfl_down_sync(0xffffffff, dot, offset);
            }
            if (lane == 0) {
              sharedScores[g * GQA_SPLITK_TILE_KV + r] = dot * scaleAcc;
            }
          }
        }
      } else {
        for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
          const LongType kvIdx = kvStart + r;
          if (flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
            if (lane == 0) {
#pragma unroll
              for (int g = 0; g < kMaxG; ++g) {
                sharedScores[g * GQA_SPLITK_TILE_KV + r] = masked;
              }
            }
            continue;
          }

          const LongType windowIndex = kvIdx - currentStart;
          const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
          AccT kReg[kMaxCols];
          if (fromWindow) {
            const T* Krow = currentKBase + windowIndex * currentKStride1;
            if (currentKStride3 == 1) {
              flashLoadContigLaneCols<T, AccT, kMaxCols>(Krow, lane, kReg);
            } else {
              const LongType dBase = static_cast<LongType>(lane) * kMaxCols;
#pragma unroll
              for (int c = 0; c < kMaxCols; ++c) {
                kReg[c] = static_cast<AccT>(Krow[(dBase + c) * currentKStride3]);
              }
            }
            if constexpr (kFusedRope) {
              flashApplyRopeLaneCols<T, AccT, kMaxCols>(kReg, lane, rope, cosBatchBase, sinBatchBase);
            }
          } else {
            const KV* Krow = Kbase + kvIdx * kStride1;
            if (kStride3 == 1) {
              flashLoadContigLaneCols<KV, AccT, kMaxCols>(Krow, lane, kReg);
            } else {
              const LongType dBase = static_cast<LongType>(lane) * kMaxCols;
#pragma unroll
              for (int c = 0; c < kMaxCols; ++c) {
                kReg[c] = static_cast<AccT>(Krow[(dBase + c) * kStride3]);
              }
            }
          }
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            AccT dot = static_cast<AccT>(0);
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              dot += qReg[g][c] * kReg[c];
            }
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
              dot += __shfl_down_sync(0xffffffff, dot, offset);
            }
            if (lane == 0) {
              AccT score = dot * static_cast<AccT>(scale);
              if (attnBias != nullptr) {
                const B* biasRow = attnBias + batchIdx * biasStride0 + (h0 + g) * biasStride1;
                score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
              }
              sharedScores[g * GQA_SPLITK_TILE_KV + r] = score;
            }
          }
        }
      }
    } else {
      for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
        const LongType kvIdx = kvStart + r;
        if (flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
          if (lane == 0) {
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
              if (g < G) sharedScores[g * GQA_SPLITK_TILE_KV + r] = masked;
            }
          }
          continue;
        }

        const LongType windowIndex = kvIdx - currentStart;
        const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
        AccT kReg[kMaxCols];
        if (fromWindow) {
          const T* Krow = currentKBase + windowIndex * currentKStride1;
          if constexpr (kFusedRope) {
            const LongType halfDim = headDim >> 1;
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < qCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                if (kDimCols > 0 || d < headDim) {
                  const bool firstHalf = (d < halfDim);
                  const LongType pair = firstHalf ? d : (d - halfDim);
                  const AccT cVal = flashLoadRopeScalar<AccT>(rope.cosPtr, cosBatchBase + pair * rope.cosStride2, rope.cosDtype);
                  const AccT sVal = flashLoadRopeScalar<AccT>(rope.sinPtr, sinBatchBase + pair * rope.sinStride2, rope.sinDtype);
                  AccT first, second;
                  sd::ops::helpers::ropeRotatePair<AccT>(static_cast<AccT>(Krow[pair * currentKStride3]),
                                       static_cast<AccT>(Krow[(pair + halfDim) * currentKStride3]),
                                       cVal, sVal, first, second);
                  kReg[c] = static_cast<AccT>(static_cast<T>(firstHalf ? first : second));
                } else {
                  kReg[c] = static_cast<AccT>(0);
                }
              }
            }
          } else if (currentKStride3 == 1) {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < qCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                kReg[c] = (kDimCols > 0 || d < headDim) ? static_cast<AccT>(Krow[d]) : static_cast<AccT>(0);
              }
            }
          } else {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < qCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                kReg[c] = (kDimCols > 0 || d < headDim) ? static_cast<AccT>(Krow[d * currentKStride3]) : static_cast<AccT>(0);
              }
            }
          }
        } else {
          const KV* Krow = Kbase + kvIdx * kStride1;
          if (kStride3 == 1) {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < qCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                kReg[c] = (kDimCols > 0 || d < headDim) ? static_cast<AccT>(Krow[d]) : static_cast<AccT>(0);
              }
            }
          } else {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < qCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                kReg[c] = (kDimCols > 0 || d < headDim) ? static_cast<AccT>(Krow[d * kStride3]) : static_cast<AccT>(0);
              }
            }
          }
        }

#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          const AccT* qg = qSmem + static_cast<LongType>(g) * headDim;
          AccT dot = static_cast<AccT>(0);
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            if (c < qCols) {
              const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
              if (kDimCols > 0 || d < headDim) dot += qg[d] * kReg[c];
            }
          }
          for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
          }
          if (lane == 0) {
            AccT score = dot * static_cast<AccT>(scale);
            if (attnBias != nullptr) {
              const B* biasRow = attnBias + batchIdx * biasStride0 + (h0 + g) * biasStride1;
              score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
            }
            sharedScores[g * GQA_SPLITK_TILE_KV + r] = score;
          }
        }
      }
    }
    __syncthreads();

    AccT accWeight[kMaxG];
    AccT wScale[kMaxG];
    if (tileSize <= WARP_SIZE) {
      // Single-row-per-lane warp-parallel softmax fast path: covers tileSize <= 32
      // (typical 1-wave split-K decode with perSplit <= 32), avoiding the second
      // row's smem load/store, softmaxWeight exp, and branch completely.
      static_assert(GQA_SPLITK_WARPS >= 4, "single-warp softmax packs 4 scalars per head into warpMax");
      const bool has0 = lane < tileSize;
      for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
        AccT* scoresG = sharedScores + g * GQA_SPLITK_TILE_KV;
        const AccT scoreVal0 = has0 ? scoresG[lane] : masked;
        AccT localMax = scoreVal0;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
        }
        decltype(kernelspec::onlineSoftmaxFrame(softmax, runMax[0], runSum[0], runMax[0])) frame{};
        AccT frameMax = masked;
        if (lane == 0) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, masked);
          const AccT prevMax = flashSelectReg<kMaxG>(runMax, g);
          const AccT prevSum = flashSelectReg<kMaxG>(runSum, g);
          frame = kernelspec::onlineSoftmaxFrame(softmax, prevMax, prevSum, localMax);
          frameMax = frame.max;
        }
        frameMax = __shfl_sync(0xffffffff, frameMax, 0);
        const AccT expScore0 = has0 ? kernelspec::softmaxWeight(softmax, scoreVal0, frameMax) : static_cast<AccT>(0);
        if (has0) scoresG[lane] = expScore0;
        AccT localSum = expScore0;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localSum += __shfl_down_sync(0xffffffff, localSum, offset);
        }
        if (lane == 0) {
          const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, localSum, /*normalizeBeforePv=*/true);
          warpMax[g * GQA_SPLITK_WARPS + 0] = blend.accumulatorWeight;
          warpMax[g * GQA_SPLITK_WARPS + 1] = blend.weightScale;
          warpMax[g * GQA_SPLITK_WARPS + 2] = frame.max;
          warpMax[g * GQA_SPLITK_WARPS + 3] = blend.mass;
        }
      }
      __syncthreads();
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        if (g >= G) break;
        accWeight[g] = warpMax[g * GQA_SPLITK_WARPS + 0];
        wScale[g] = warpMax[g * GQA_SPLITK_WARPS + 1];
        runMax[g] = warpMax[g * GQA_SPLITK_WARPS + 2];
        runSum[g] = warpMax[g * GQA_SPLITK_WARPS + 3];
      }
    } else if (tileSize <= 2 * WARP_SIZE) {
      // Warp-parallel single-warp softmax fast path: covers tileSize <= 64 (2 rows/lane).
      // Each warp processes heads g = warpId, warpId + GQA_SPLITK_WARPS, ... in parallel
      // (3x faster for G=3, 4x faster for G=4/8), computing the exact tile max, exp weights,
      // tile sum, and online blend in registers and publishing {accWeight, wScale, runMax, runSum}
      // into warpMax[g*4+0..3], collapsing Steps 2 and 3 into a single __syncthreads().
      static_assert(GQA_SPLITK_WARPS >= 4, "single-warp softmax packs 4 scalars per head into warpMax");
      const int lane1 = lane + WARP_SIZE;
      const bool has0 = lane < tileSize;
      const bool has1 = lane1 < tileSize;
      for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
        AccT* scoresG = sharedScores + g * GQA_SPLITK_TILE_KV;
        const AccT scoreVal0 = has0 ? scoresG[lane] : masked;
        const AccT scoreVal1 = has1 ? scoresG[lane1] : masked;
        AccT localMax = kernelspec::softmaxRowMax(softmax, scoreVal0, scoreVal1);
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
        }
        decltype(kernelspec::onlineSoftmaxFrame(softmax, runMax[0], runSum[0], runMax[0])) frame{};
        AccT frameMax = masked;
        if (lane == 0) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, masked);
          const AccT prevMax = flashSelectReg<kMaxG>(runMax, g);
          const AccT prevSum = flashSelectReg<kMaxG>(runSum, g);
          frame = kernelspec::onlineSoftmaxFrame(softmax, prevMax, prevSum, localMax);
          frameMax = frame.max;
        }
        frameMax = __shfl_sync(0xffffffff, frameMax, 0);
        const AccT expScore0 = has0 ? kernelspec::softmaxWeight(softmax, scoreVal0, frameMax) : static_cast<AccT>(0);
        const AccT expScore1 = has1 ? kernelspec::softmaxWeight(softmax, scoreVal1, frameMax) : static_cast<AccT>(0);
        if (has0) scoresG[lane] = expScore0;
        if (has1) scoresG[lane1] = expScore1;
        AccT localSum = expScore0 + expScore1;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localSum += __shfl_down_sync(0xffffffff, localSum, offset);
        }
        if (lane == 0) {
          const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, localSum, /*normalizeBeforePv=*/true);
          warpMax[g * GQA_SPLITK_WARPS + 0] = blend.accumulatorWeight;
          warpMax[g * GQA_SPLITK_WARPS + 1] = blend.weightScale;
          warpMax[g * GQA_SPLITK_WARPS + 2] = frame.max;
          warpMax[g * GQA_SPLITK_WARPS + 3] = blend.mass;
        }
      }
      __syncthreads();
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        if (g >= G) break;
        accWeight[g] = warpMax[g * GQA_SPLITK_WARPS + 0];
        wScale[g] = warpMax[g * GQA_SPLITK_WARPS + 1];
        runMax[g] = warpMax[g * GQA_SPLITK_WARPS + 2];
        runSum[g] = warpMax[g * GQA_SPLITK_WARPS + 3];
      }
    } else {
      // Step 2: Tile max across all 128 threads for all G heads (single barrier).
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        if (g >= G) break;
        AccT localMax = (tid < tileSize) ? sharedScores[g * GQA_SPLITK_TILE_KV + tid] : masked;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
        }
        if (lane == 0) warpMax[g * GQA_SPLITK_WARPS + warpId] = localMax;
      }
      __syncthreads();

      // Step 3: Exp weights + tile sum across all 128 threads for all G heads (single barrier).
      decltype(kernelspec::onlineSoftmaxFrame(softmax, runMax[0], runSum[0], runMax[0])) frames[kMaxG];
#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        if (g >= G) break;
        AccT tileMax = warpMax[g * GQA_SPLITK_WARPS];
        for (int w = 1; w < GQA_SPLITK_WARPS; ++w) {
          tileMax = kernelspec::softmaxRowMax(softmax, tileMax, warpMax[g * GQA_SPLITK_WARPS + w]);
        }
        frames[g] = kernelspec::onlineSoftmaxFrame(softmax, runMax[g], runSum[g], tileMax);
        AccT expScore = (tid < tileSize)
            ? kernelspec::softmaxWeight(softmax, sharedScores[g * GQA_SPLITK_TILE_KV + tid], frames[g].max)
            : static_cast<AccT>(0);
        if (tid < tileSize) sharedScores[g * GQA_SPLITK_TILE_KV + tid] = expScore;
        AccT localSum = expScore;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          localSum += __shfl_down_sync(0xffffffff, localSum, offset);
        }
        if (lane == 0) warpSum[g * GQA_SPLITK_WARPS + warpId] = localSum;
      }
      __syncthreads();

#pragma unroll
      for (int g = 0; g < kMaxG; ++g) {
        if (g >= G) break;
        const AccT tileSum = warpSum[g * GQA_SPLITK_WARPS + 0] + warpSum[g * GQA_SPLITK_WARPS + 1] +
                             warpSum[g * GQA_SPLITK_WARPS + 2] + warpSum[g * GQA_SPLITK_WARPS + 3];
        const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frames[g], tileSum, /*normalizeBeforePv=*/true);
        accWeight[g] = blend.accumulatorWeight;
        wScale[g] = blend.weightScale;
        runMax[g] = frames[g].max;
        runSum[g] = blend.mass;
      }
    }

    // Step 4: Warp-cooperative P @ V — load each V row ONCE for all G query heads.
    AccT warpV[kMaxGroupVCols];
    const int totalWarpV = G * vCols;
#pragma unroll
    for (int i = 0; i < kMaxGroupVCols; ++i) {
      if (i < totalWarpV) warpV[i] = static_cast<AccT>(0);
    }

    if constexpr (kRegQ) {
      if (tilePureCache && vStride3 == 1) {
        const KV* tileVBase = Vbase + kvStart * vStride1;
        int r = warpId;
        // Round 168: 4-row raw uint2 (LDG.64) burst prefetch for headDim=128 FP16/BF16 V rows (2x DRAM MLP,
        // zero extra weight registers — reads sharedScores directly from SMEM per row after issuing all 4 loads).
        constexpr bool kBurst4HalfCols4 =
            (kMaxCols == 4) && (kMaxG <= 5) &&
            (std::is_same<KV, float16>::value || std::is_same<KV, bfloat16>::value);
        if constexpr (kBurst4HalfCols4) {
          const bool vRowAligned8 =
              ((reinterpret_cast<uintptr_t>(tileVBase) & 7u) == 0u) &&
              (((static_cast<size_t>(vStride1) * sizeof(KV)) & 7u) == 0u);
          if (vRowAligned8) {
            for (; r + 3 * GQA_SPLITK_WARPS < tileSize; r += 4 * GQA_SPLITK_WARPS) {
              bool any0 = false, any1 = false, any2 = false, any3 = false;
#pragma unroll
              for (int g = 0; g < kMaxG; ++g) {
                const int sBase = g * GQA_SPLITK_TILE_KV + r;
                if (sharedScores[sBase + 0 * GQA_SPLITK_WARPS] != static_cast<AccT>(0)) any0 = true;
                if (sharedScores[sBase + 1 * GQA_SPLITK_WARPS] != static_cast<AccT>(0)) any1 = true;
                if (sharedScores[sBase + 2 * GQA_SPLITK_WARPS] != static_cast<AccT>(0)) any2 = true;
                if (sharedScores[sBase + 3 * GQA_SPLITK_WARPS] != static_cast<AccT>(0)) any3 = true;
              }
              if (!any0 && !any1 && !any2 && !any3) continue;
              const uint2 raw0 = any0 ? __ldg(reinterpret_cast<const uint2*>(tileVBase + static_cast<LongType>(r + 0 * GQA_SPLITK_WARPS) * vStride1) + lane) : make_uint2(0u, 0u);
              const uint2 raw1 = any1 ? __ldg(reinterpret_cast<const uint2*>(tileVBase + static_cast<LongType>(r + 1 * GQA_SPLITK_WARPS) * vStride1) + lane) : make_uint2(0u, 0u);
              const uint2 raw2 = any2 ? __ldg(reinterpret_cast<const uint2*>(tileVBase + static_cast<LongType>(r + 2 * GQA_SPLITK_WARPS) * vStride1) + lane) : make_uint2(0u, 0u);
              const uint2 raw3 = any3 ? __ldg(reinterpret_cast<const uint2*>(tileVBase + static_cast<LongType>(r + 3 * GQA_SPLITK_WARPS) * vStride1) + lane) : make_uint2(0u, 0u);
              const bool anys[4] = {any0, any1, any2, any3};
              const uint2 raws[4] = {raw0, raw1, raw2, raw3};
#pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                if (anys[bi]) {
                  AccT vReg[4];
                  flashUnpackHalfPair<KV, AccT>(raws[bi].x, vReg[0], vReg[1]);
                  flashUnpackHalfPair<KV, AccT>(raws[bi].y, vReg[2], vReg[3]);
                  const int rb = r + bi * GQA_SPLITK_WARPS;
#pragma unroll
                  for (int g = 0; g < kMaxG; ++g) {
                    const AccT wg = sharedScores[g * GQA_SPLITK_TILE_KV + rb] * wScale[g];
                    warpV[g * 4 + 0] += wg * vReg[0];
                    warpV[g * 4 + 1] += wg * vReg[1];
                    warpV[g * 4 + 2] += wg * vReg[2];
                    warpV[g * 4 + 3] += wg * vReg[3];
                  }
                }
              }
            }
          }
        }
        if constexpr (kMaxCols <= 4 || (kMaxCols == 8 && kMaxG <= 2)) {
          for (; r + GQA_SPLITK_WARPS < tileSize; r += 2 * GQA_SPLITK_WARPS) {
            AccT w0[kMaxG];
            AccT w1[kMaxG];
            bool any0 = false;
            bool any1 = false;
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
              w0[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
              w1[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r + GQA_SPLITK_WARPS] * wScale[g];
              if (w0[g] != static_cast<AccT>(0)) any0 = true;
              if (w1[g] != static_cast<AccT>(0)) any1 = true;
            }
            if (!any0 && !any1) continue;
            AccT vReg0[kMaxCols];
            AccT vReg1[kMaxCols];
            if (any0) {
              flashLoadContigLaneCols<KV, AccT, kMaxCols>(
                  tileVBase + static_cast<LongType>(r) * vStride1, lane, vReg0);
            }
            if (any1) {
              flashLoadContigLaneCols<KV, AccT, kMaxCols>(
                  tileVBase + static_cast<LongType>(r + GQA_SPLITK_WARPS) * vStride1, lane, vReg1);
            }
            if (any0) {
#pragma unroll
              for (int g = 0; g < kMaxG; ++g) {
                const AccT wg = w0[g];
#pragma unroll
                for (int c = 0; c < kMaxCols; ++c) {
                  warpV[g * kMaxCols + c] += wg * vReg0[c];
                }
              }
            }
            if (any1) {
#pragma unroll
              for (int g = 0; g < kMaxG; ++g) {
                const AccT wg = w1[g];
#pragma unroll
                for (int c = 0; c < kMaxCols; ++c) {
                  warpV[g * kMaxCols + c] += wg * vReg1[c];
                }
              }
            }
          }
        }
        for (; r < tileSize; r += GQA_SPLITK_WARPS) {
          AccT w[kMaxG];
          bool anyNonZero = false;
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            w[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
            if (w[g] != static_cast<AccT>(0)) anyNonZero = true;
          }
          if (!anyNonZero) continue;
          AccT vReg[kMaxCols];
          flashLoadContigLaneCols<KV, AccT, kMaxCols>(
              tileVBase + static_cast<LongType>(r) * vStride1, lane, vReg);
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            const AccT wg = w[g];
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              warpV[g * kMaxCols + c] += wg * vReg[c];
            }
          }
        }
      } else {
        for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
          AccT w[kMaxG];
          bool anyNonZero = false;
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            w[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
            if (w[g] != static_cast<AccT>(0)) anyNonZero = true;
          }
          if (!anyNonZero) continue;

          const LongType kvIdx = kvStart + r;
          const LongType windowIndex = kvIdx - currentStart;
          const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
          AccT vReg[kMaxCols];
          if (fromWindow) {
            const T* Vrow = currentVBase + windowIndex * currentVStride1;
            if (currentVStride3 == 1) {
              flashLoadContigLaneCols<T, AccT, kMaxCols>(Vrow, lane, vReg);
            } else {
              const LongType dBase = static_cast<LongType>(lane) * kMaxCols;
#pragma unroll
              for (int c = 0; c < kMaxCols; ++c) {
                vReg[c] = static_cast<AccT>(Vrow[(dBase + c) * currentVStride3]);
              }
            }
          } else {
            const KV* Vrow = Vbase + kvIdx * vStride1;
            if (vStride3 == 1) {
              flashLoadContigLaneCols<KV, AccT, kMaxCols>(Vrow, lane, vReg);
            } else {
              const LongType dBase = static_cast<LongType>(lane) * kMaxCols;
#pragma unroll
              for (int c = 0; c < kMaxCols; ++c) {
                vReg[c] = static_cast<AccT>(Vrow[(dBase + c) * vStride3]);
              }
            }
          }
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            const AccT wg = w[g];
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              warpV[g * kMaxCols + c] += wg * vReg[c];
            }
          }
        }
      }
    } else {
      for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
        AccT w[kMaxG];
        bool anyNonZero = false;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          w[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
          if (w[g] != static_cast<AccT>(0)) anyNonZero = true;
        }
        if (!anyNonZero) continue;

        const LongType kvIdx = kvStart + r;
        const LongType windowIndex = kvIdx - currentStart;
        const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
        AccT vReg[kMaxCols];
        if (fromWindow) {
          const T* Vrow = currentVBase + windowIndex * currentVStride1;
          if (currentVStride3 == 1) {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < vCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                vReg[c] = (kDimCols > 0 || d < valueDim) ? static_cast<AccT>(Vrow[d]) : static_cast<AccT>(0);
              }
            }
          } else {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < vCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                vReg[c] = (kDimCols > 0 || d < valueDim) ? static_cast<AccT>(Vrow[d * currentVStride3]) : static_cast<AccT>(0);
              }
            }
          }
        } else {
          const KV* Vrow = Vbase + kvIdx * vStride1;
          if (vStride3 == 1) {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < vCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                vReg[c] = (kDimCols > 0 || d < valueDim) ? static_cast<AccT>(Vrow[d]) : static_cast<AccT>(0);
              }
            }
          } else {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              if (c < vCols) {
                const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
                vReg[c] = (kDimCols > 0 || d < valueDim) ? static_cast<AccT>(Vrow[d * vStride3]) : static_cast<AccT>(0);
              }
            }
          }
        }

#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          const AccT wg = w[g];
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            if (c < vCols) {
              warpV[g * (kDimCols > 0 ? kDimCols : vCols) + c] += wg * vReg[c];
            }
          }
        }
      }
    }

#pragma unroll
    for (int g = 0; g < kMaxG; ++g) {
      if (g >= G) break;
      AccT* dstWarp = warpBuf + (static_cast<LongType>(g) * GQA_SPLITK_WARPS + warpId) * valueDim;
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        if (c < vCols) {
          const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
          if (kDimCols > 0 || smemIdx < valueDim) {
            dstWarp[smemIdx] = warpV[g * (kDimCols > 0 ? kDimCols : vCols) + c];
          }
        }
      }
    }
    __syncthreads();

    // Single-tile fast path: reduce the 4 warps directly into partialOut (skip runOutSmem).
    if (singleTile) {
      for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
        const AccT* headWarpBase = warpBuf + static_cast<LongType>(g) * GQA_SPLITK_WARPS * valueDim;
        const LongType outIdx =
            (batchIdx * numQHeads + (h0 + g)) * static_cast<LongType>(numSplits) + static_cast<LongType>(splitIdx);
        AccT* pOut = partialOut + outIdx * valueDim;
        if constexpr (kRegQ) {
          AccT outVals[kMaxCols];
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
            outVals[c] = headWarpBase[smemIdx] + headWarpBase[valueDim + smemIdx] +
                         headWarpBase[2 * valueDim + smemIdx] + headWarpBase[3 * valueDim + smemIdx];
          }
          flashStoreContigLaneCols<AccT, kMaxCols>(pOut, lane, outVals);
        } else {
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            if (c < vCols) {
              const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
              if (kDimCols > 0 || smemIdx < valueDim) {
                const AccT tileD = headWarpBase[smemIdx] + headWarpBase[valueDim + smemIdx] +
                                   headWarpBase[2 * valueDim + smemIdx] + headWarpBase[3 * valueDim + smemIdx];
                pOut[smemIdx] = tileD;
              }
            }
          }
        }
        if (lane == 0) {
          partialMax[outIdx] = flashSelectReg<kMaxG>(runMax, g);
          partialSum[outIdx] = flashSelectReg<kMaxG>(runSum, g);
        }
      }
      return;
    }

    // Multi-tile path: blend warp reduction into runOutSmem.
    for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
      const AccT* headWarpBase = warpBuf + static_cast<LongType>(g) * GQA_SPLITK_WARPS * valueDim;
      AccT* headRunOut = runOutSmem + static_cast<LongType>(g) * valueDim;
      const AccT aw = flashSelectReg<kMaxG>(accWeight, g);
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        if (c < vCols) {
          const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
          if (kDimCols > 0 || smemIdx < valueDim) {
            const AccT tileD = headWarpBase[smemIdx] + headWarpBase[valueDim + smemIdx] +
                               headWarpBase[2 * valueDim + smemIdx] + headWarpBase[3 * valueDim + smemIdx];
            headRunOut[smemIdx] = headRunOut[smemIdx] * aw + tileD;
          }
        }
      }
    }
    if (kvStart + GQA_SPLITK_TILE_KV < splitEnd) __syncthreads();
  }

  for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
    const LongType outIdx =
        (batchIdx * numQHeads + (h0 + g)) * static_cast<LongType>(numSplits) + static_cast<LongType>(splitIdx);
    AccT* pOut = partialOut + outIdx * valueDim;
    const AccT* headRunOut = runOutSmem + static_cast<LongType>(g) * valueDim;
    if constexpr (kRegQ) {
      AccT outVals[kMaxCols];
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
        outVals[c] = headRunOut[smemIdx];
      }
      flashStoreContigLaneCols<AccT, kMaxCols>(pOut, lane, outVals);
    } else {
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        if (c < vCols) {
          const LongType smemIdx = static_cast<LongType>(c * WARP_SIZE + lane);
          if (kDimCols > 0 || smemIdx < valueDim) {
            pOut[smemIdx] = headRunOut[smemIdx];
          }
        }
      }
    }
    if (lane == 0) {
      partialMax[outIdx] = flashSelectReg<kMaxG>(runMax, g);
      partialSum[outIdx] = flashSelectReg<kMaxG>(runSum, g);
    }
  }
}

template <typename T, typename KV, typename B, int kMaxDimPerLane = GQA_SPLITK_MAX_DIM_PER_LANE, int kMinBlocksPerSm = 4>
SD_KERNEL __launch_bounds__(GQA_SPLITK_THREADS, kMinBlocksPerSm) void fusedGQADecodeSplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    typename FlashAccType<T>::type* __restrict__ partialOut,
    typename FlashAccType<T>::type* __restrict__ partialMax,
    typename FlashAccType<T>::type* __restrict__ partialSum,
    const LongType batch,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1, const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1, const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    int32_t* __restrict__ status) {
  using AccT = typename FlashAccType<T>::type;

  const int splitIdx = static_cast<int>(blockIdx.x);
  const LongType qHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || qHead >= numQHeads || batchIdx >= batch) return;

  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, 1);
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status,
                       writeCurrentToCacheCode != 0 ? writeCurrentToCacheCode : KERNEL_STATUS_ATTENTION_WINDOW,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const T* currentKBase = validCurrentWindow
      ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
      : nullptr;
  if (writeCurrentToCacheCode != 0 && validCurrentWindow &&
      splitIdx == 0 && (qHead % headsPerKvHead) == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, headDim, valueDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
  }

  const FlashSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType queryPosition = cacheWindow.queryPosition(0);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = queryPosition + 1 < rawMaxKV ? queryPosition + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = queryPosition + static_cast<LongType>(windowSize) < rawMaxKV
                   ? queryPosition + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? queryPosition - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = 16;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;
  const LongType outIdx = (batchIdx * numQHeads + qHead) * static_cast<LongType>(numSplits) + static_cast<LongType>(splitIdx);

  if (splitStart >= splitEnd) {
    if (threadIdx.x == 0) {
      partialMax[outIdx] = masked;
      partialSum[outIdx] = static_cast<AccT>(0);
    }
    return;
  }

  const int warpId = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;

  const T* Q = query + batchIdx * qStride0 + qHead * qStride2;
  const B* biasRow = attnBias != nullptr
      ? attnBias + batchIdx * biasStride0 + qHead * biasStride1
      : nullptr;

  // Stage Q row into registers once per warp lane.
  const int qCols = static_cast<int>((headDim + WARP_SIZE - 1) / WARP_SIZE);
  const int vCols = static_cast<int>((valueDim + WARP_SIZE - 1) / WARP_SIZE);
  AccT qReg[kMaxDimPerLane];
  for (int c = 0; c < qCols; ++c) {
    const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
    qReg[c] = (d < headDim) ? static_cast<AccT>(Q[d * qStride3]) : static_cast<AccT>(0);
  }

  AccT runOut[kMaxDimPerLane];
  if (warpId == 0) {
    for (int c = 0; c < vCols; ++c) runOut[c] = static_cast<AccT>(0);
  }
  AccT runMax = masked;
  AccT runSum = static_cast<AccT>(0);

  extern __shared__ char splitSharedMem[];
  AccT* sharedScores = reinterpret_cast<AccT*>(splitSharedMem);
  AccT* warpMax = sharedScores + GQA_SPLITK_TILE_KV;
  AccT* warpSum = warpMax + GQA_SPLITK_WARPS;
  AccT* warpBuf = warpSum + GQA_SPLITK_WARPS;

  for (LongType kvStart = splitStart; kvStart < splitEnd; kvStart += GQA_SPLITK_TILE_KV) {
    const LongType remaining = splitEnd - kvStart;
    const int tileSize = remaining < GQA_SPLITK_TILE_KV ? static_cast<int>(remaining) : GQA_SPLITK_TILE_KV;

    // Step 1: Warp-cooperative coalesced Q @ K^T (all 128 threads active, 0 K smem staging).
    for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
      const LongType kvIdx = kvStart + r;
      AccT score = masked;
      if (!flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize)) {
        const LongType windowIndex = kvIdx - currentStart;
        const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
        AccT dot = static_cast<AccT>(0);
        if (fromWindow) {
          const T* Krow = currentKBase + windowIndex * currentKStride1;
          if (currentKStride3 == 1) {
            for (int c = 0; c < qCols; ++c) {
              const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
              if (d < headDim) dot += qReg[c] * static_cast<AccT>(Krow[d]);
            }
          } else {
            for (int c = 0; c < qCols; ++c) {
              const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
              if (d < headDim) dot += qReg[c] * static_cast<AccT>(Krow[d * currentKStride3]);
            }
          }
        } else {
          const KV* Krow = Kbase + kvIdx * kStride1;
          if (kStride3 == 1) {
            for (int c = 0; c < qCols; ++c) {
              const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
              if (d < headDim) dot += qReg[c] * static_cast<AccT>(Krow[d]);
            }
          } else {
            for (int c = 0; c < qCols; ++c) {
              const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
              if (d < headDim) dot += qReg[c] * static_cast<AccT>(Krow[d * kStride3]);
            }
          }
        }
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) {
          score = dot * static_cast<AccT>(scale);
          if (biasRow != nullptr) {
            score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
          }
        }
      }
      if (lane == 0) sharedScores[r] = score;
    }
    __syncthreads();

    // Step 2: Tile max across all 128 threads.
    AccT localMax = (static_cast<int>(threadIdx.x) < tileSize) ? sharedScores[threadIdx.x] : masked;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
      localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffff, localMax, offset));
    }
    if (lane == 0) warpMax[warpId] = localMax;
    __syncthreads();

    AccT tileMax = warpMax[0];
    for (int w = 1; w < GQA_SPLITK_WARPS; ++w) {
      tileMax = kernelspec::softmaxRowMax(softmax, tileMax, warpMax[w]);
    }

    const auto frame = kernelspec::onlineSoftmaxFrame(softmax, runMax, runSum, tileMax);

    // Step 3: Exp weights + tile sum across all 128 threads.
    AccT expScore = (static_cast<int>(threadIdx.x) < tileSize)
        ? kernelspec::softmaxWeight(softmax, sharedScores[threadIdx.x], frame.max)
        : static_cast<AccT>(0);
    if (static_cast<int>(threadIdx.x) < tileSize) sharedScores[threadIdx.x] = expScore;
    AccT localSum = expScore;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
      localSum += __shfl_down_sync(0xffffffff, localSum, offset);
    }
    if (lane == 0) warpSum[warpId] = localSum;
    __syncthreads();

    AccT tileSum = warpSum[0] + warpSum[1] + warpSum[2] + warpSum[3];
    const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, /*normalizeBeforePv=*/true);

    // Step 4: Warp-cooperative coalesced P @ V (all 128 threads active, 0 V smem staging).
    AccT warpV[kMaxDimPerLane];
    for (int c = 0; c < vCols; ++c) warpV[c] = static_cast<AccT>(0);
    for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
      const AccT w = sharedScores[r] * blend.weightScale;
      if (w == static_cast<AccT>(0)) continue;
      const LongType kvIdx = kvStart + r;
      const LongType windowIndex = kvIdx - currentStart;
      const bool fromWindow = validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq;
      if (fromWindow) {
        const T* Vrow = currentVBase + windowIndex * currentVStride1;
        if (currentVStride3 == 1) {
          for (int c = 0; c < vCols; ++c) {
            const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
            if (d < valueDim) warpV[c] += w * static_cast<AccT>(Vrow[d]);
          }
        } else {
          for (int c = 0; c < vCols; ++c) {
            const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
            if (d < valueDim) warpV[c] += w * static_cast<AccT>(Vrow[d * currentVStride3]);
          }
        }
      } else {
        const KV* Vrow = Vbase + kvIdx * vStride1;
        if (vStride3 == 1) {
          for (int c = 0; c < vCols; ++c) {
            const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
            if (d < valueDim) warpV[c] += w * static_cast<AccT>(Vrow[d]);
          }
        } else {
          for (int c = 0; c < vCols; ++c) {
            const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
            if (d < valueDim) warpV[c] += w * static_cast<AccT>(Vrow[d * vStride3]);
          }
        }
      }
    }
    for (int c = 0; c < vCols; ++c) {
      const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
      if (d < valueDim) warpBuf[static_cast<LongType>(warpId) * valueDim + d] = warpV[c];
    }
    __syncthreads();

    if (warpId == 0) {
      for (int c = 0; c < vCols; ++c) {
        const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
        if (d < valueDim) {
          AccT tileD = warpBuf[d] + warpBuf[valueDim + d] + warpBuf[2 * valueDim + d] + warpBuf[3 * valueDim + d];
          runOut[c] = runOut[c] * blend.accumulatorWeight + tileD;
        }
      }
    }
    runMax = frame.max;
    runSum = blend.mass;
    if (kvStart + GQA_SPLITK_TILE_KV < splitEnd) __syncthreads();
  }

  if (warpId == 0) {
    AccT* pOut = partialOut + outIdx * valueDim;
    for (int c = 0; c < vCols; ++c) {
      const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
      if (d < valueDim) pOut[d] = runOut[c];
    }
    if (lane == 0) {
      partialMax[outIdx] = runMax;
      partialSum[outIdx] = runSum;
    }
  }
}

template <typename T>
SD_KERNEL void fusedGQADecodeSplitCombineKernel(
    const typename FlashAccType<T>::type* __restrict__ partialOut,
    const typename FlashAccType<T>::type* __restrict__ partialMax,
    const typename FlashAccType<T>::type* __restrict__ partialSum,
    T* __restrict__ output,
    const LongType batch,
    const LongType numQHeads,
    const LongType valueDim,
    const int numSplits,
    const LongType oStride0,
    const LongType oStride2,
    const LongType oStride3,
    const GqaOutputGateParams outputGate) {
  using AccT = typename FlashAccType<T>::type;
  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType batchIdx = static_cast<LongType>(blockIdx.y);
  const LongType d = static_cast<LongType>(threadIdx.x);
  const int slice = static_cast<int>(threadIdx.y);
  const int slices = static_cast<int>(blockDim.y);
  const int dimThreads = static_cast<int>(blockDim.x);
  if (qHead >= numQHeads || batchIdx >= batch) return;

  const FlashSoftmaxLane<AccT> softmax{};
  const LongType headBase = (batchIdx * numQHeads + qHead) * static_cast<LongType>(numSplits);

  if (numSplits <= 128 && blockDim.x >= 32) {
    __shared__ AccT sWeights[128];
    __shared__ int sSplitIdx[128];
    __shared__ AccT sSliceOut[448];
    __shared__ AccT sGlobalSum;
    __shared__ int sActiveSplits;
    if (slice == 0 && threadIdx.x < 32) {
      const int lane = static_cast<int>(threadIdx.x);
      const AccT masked = kernelspec::softmaxMaskedScore(softmax);
      bool active[4];
      AccT m[4];
      AccT l[4];
      AccT laneMax = masked;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int sIdx = lane + p * 32;
        active[p] = false;
        m[p] = masked;
        l[p] = static_cast<AccT>(0);
        if (sIdx < numSplits) {
          const LongType idx = headBase + static_cast<LongType>(sIdx);
          m[p] = flashLoadScalarLdg(&partialMax[idx]);
          l[p] = flashLoadScalarLdg(&partialSum[idx]);
          active[p] = !(l[p] == static_cast<AccT>(0) && !sd::math::sd_isnan(m[p]) && !sd::math::sd_isnan(l[p]));
          if (active[p]) {
            if (sd::math::sd_isnan(m[p]) || (!sd::math::sd_isnan(laneMax) && m[p] > laneMax)) {
              laneMax = m[p];
            }
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const AccT other = __shfl_xor_sync(0xffffffffu, laneMax, off);
        if (sd::math::sd_isnan(other) || (!sd::math::sd_isnan(laneMax) && other > laneMax)) {
          laneMax = other;
        }
      }
      AccT w[4];
      AccT gSum = static_cast<AccT>(0);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        w[p] = active[p] ? (l[p] * kernelspec::softmaxWeight(softmax, m[p], laneMax)) : static_cast<AccT>(0);
        gSum += w[p];
      }
      for (int off = 16; off > 0; off >>= 1) {
        gSum += __shfl_xor_sync(0xffffffffu, gSum, off);
      }
      const unsigned laneLtMask = (1u << static_cast<unsigned>(lane)) - 1u;
      int baseOff = 0;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int sIdx = lane + p * 32;
        const AccT sw = (sIdx < numSplits && gSum > static_cast<AccT>(0)) ? (w[p] / gSum) : static_cast<AccT>(0);
        const bool nz = (sIdx < numSplits) && (sw != static_cast<AccT>(0));
        const unsigned nzMask = __ballot_sync(0xffffffffu, nz);
        if (nz) {
          const int dst = baseOff + __popc(nzMask & laneLtMask);
          sWeights[dst] = sw;
          sSplitIdx[dst] = sIdx;
        }
        baseOff += __popc(nzMask);
      }
      if (lane == 0) {
        sGlobalSum = gSum;
        sActiveSplits = baseOff;
      }
    }
    __syncthreads();

    const AccT gSum = sGlobalSum;
    const int activeSplits = sActiveSplits;
    T* O = output + batchIdx * oStride0 + qHead * oStride2;
    const bool valid = gSum > static_cast<AccT>(0) || sd::math::sd_isnan(gSum);
    const LongType gateRowBase = outputGate.gateDtype != 0
        ? (batchIdx * outputGate.stride0 + qHead * outputGate.stride2) : 0;

    if (slices == 1) {
      for (LongType dCur = d; dCur < valueDim; dCur += static_cast<LongType>(dimThreads)) {
        AccT acc = static_cast<AccT>(0);
        if (gSum > static_cast<AccT>(0) && activeSplits > 0) {
          const AccT* pOutBase = partialOut + headBase * valueDim + dCur;
          int s = 0;
          for (; s + 7 < activeSplits; s += 8) {
            const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
            const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
            const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
            const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
            const AccT v4 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 4]) * valueDim);
            const AccT v5 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 5]) * valueDim);
            const AccT v6 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 6]) * valueDim);
            const AccT v7 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 7]) * valueDim);
            acc += v0 * sWeights[s + 0];
            acc += v1 * sWeights[s + 1];
            acc += v2 * sWeights[s + 2];
            acc += v3 * sWeights[s + 3];
            acc += v4 * sWeights[s + 4];
            acc += v5 * sWeights[s + 5];
            acc += v6 * sWeights[s + 6];
            acc += v7 * sWeights[s + 7];
          }
          if (s + 3 < activeSplits) {
            const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
            const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
            const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
            const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
            acc += v0 * sWeights[s + 0];
            acc += v1 * sWeights[s + 1];
            acc += v2 * sWeights[s + 2];
            acc += v3 * sWeights[s + 3];
            s += 4;
          }
          if (s + 1 < activeSplits) {
            const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
            const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
            acc += v0 * sWeights[s + 0];
            acc += v1 * sWeights[s + 1];
            s += 2;
          }
          if (s < activeSplits) {
            acc += flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s]) * valueDim) * sWeights[s];
          }
        } else if (sd::math::sd_isnan(gSum)) {
          acc = gSum;
        }
        O[dCur * oStride3] = flashApplyOutputGate<T, AccT>(valid ? acc : static_cast<AccT>(0), outputGate, gateRowBase, dCur);
      }
      return;
    }

    AccT acc = static_cast<AccT>(0);
    if (d < valueDim && gSum > static_cast<AccT>(0) && activeSplits > 0) {
      const AccT* pOutBase = partialOut + headBase * valueDim + d;
      const int perSlice = (activeSplits + slices - 1) / slices;
      const int sStart = slice * perSlice;
      const int sEnd = (sStart + perSlice < activeSplits) ? (sStart + perSlice) : activeSplits;
      int s = sStart;
      for (; s + 7 < sEnd; s += 8) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
        const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
        const AccT v4 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 4]) * valueDim);
        const AccT v5 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 5]) * valueDim);
        const AccT v6 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 6]) * valueDim);
        const AccT v7 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 7]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        acc += v2 * sWeights[s + 2];
        acc += v3 * sWeights[s + 3];
        acc += v4 * sWeights[s + 4];
        acc += v5 * sWeights[s + 5];
        acc += v6 * sWeights[s + 6];
        acc += v7 * sWeights[s + 7];
      }
      if (s + 3 < sEnd) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
        const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        acc += v2 * sWeights[s + 2];
        acc += v3 * sWeights[s + 3];
        s += 4;
      }
      if (s + 1 < sEnd) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        s += 2;
      }
      if (s < sEnd) {
        acc += flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s]) * valueDim) * sWeights[s];
      }
    }
    if (slice > 0 && d < valueDim) {
      sSliceOut[(slice - 1) * dimThreads + static_cast<int>(d)] = acc;
    }
    __syncthreads();
    if (slice != 0 || d >= valueDim) return;
    if (gSum > static_cast<AccT>(0) && activeSplits > 0) {
      for (int sl = 1; sl < slices; ++sl) {
        acc += sSliceOut[(sl - 1) * dimThreads + static_cast<int>(d)];
      }
    }
    if (!(gSum > static_cast<AccT>(0) && activeSplits > 0) && sd::math::sd_isnan(gSum)) {
      acc = gSum;
    }

    O[d * oStride3] = flashApplyOutputGate<T, AccT>(valid ? acc : static_cast<AccT>(0), outputGate, gateRowBase, d);
    return;
  }

  if (slice != 0) return;

  T* O = output + batchIdx * oStride0 + qHead * oStride2;
  const LongType gateRowBase = outputGate.gateDtype != 0
      ? (batchIdx * outputGate.stride0 + qHead * outputGate.stride2) : 0;
  for (LongType dCur = d; dCur < valueDim; dCur += static_cast<LongType>(dimThreads)) {
    AccT gMax = kernelspec::softmaxMaskedScore(softmax);
    AccT gSum = static_cast<AccT>(0);
    AccT acc = static_cast<AccT>(0);

    for (int s = 0; s < numSplits; ++s) {
      const LongType idx = headBase + static_cast<LongType>(s);
      const AccT m_s = partialMax[idx];
      const AccT l_s = partialSum[idx];
      if (l_s == static_cast<AccT>(0) && !sd::math::sd_isnan(m_s) && !sd::math::sd_isnan(l_s)) continue;
      const auto frame = kernelspec::onlineSoftmaxFrame(softmax, gMax, gSum, m_s);
      const AccT beta = kernelspec::softmaxWeight(softmax, m_s, frame.max);
      const AccT scaledNew = l_s * beta;
      const AccT newSum = frame.mass + scaledNew;
      if (newSum > static_cast<AccT>(0)) {
        const AccT wOld = frame.mass / newSum;
        const AccT wNew = scaledNew / newSum;
        acc = acc * wOld + partialOut[idx * valueDim + dCur] * wNew;
      } else if (sd::math::sd_isnan(newSum)) {
        acc = newSum;
      }
      gMax = frame.max;
      gSum = newSum;
    }

    const bool valid = gSum > static_cast<AccT>(0) || sd::math::sd_isnan(gSum);
    O[dCur * oStride3] = flashApplyOutputGate<T, AccT>(valid ? acc : static_cast<AccT>(0), outputGate, gateRowBase, dCur);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Multi-row GQA-grouped Split-KV Decode / Speculative Verify Kernel.
//
// For speculative verification (seqQ in [2, 8], e.g. MTP K=4 => seqQ=5),
// fusedGQADecodeWarpRegKernel launches (numQHeads * seqQ) independent blocks
// and reads the entire KV cache (headsPerKvHead * seqQ) times (20x on Qwen3.8).
//
// This kernel maps one block to (kvHead, splitIdx, batchIdx) with 16 warps
// (512 threads). Putting kvHead on blockIdx.x ensures adjacent SMs in each
// wave stream all KV heads of the same BSHD token range contiguously instead
// of striding 1/numKvHeads of every 2KB DRAM page per wave. All threads
// cooperatively load each 32-row K/V tile ONCE in native KV dtype into shared
// memory (16 KB for BF16/FP16 headDim=256 via bank-conflict-free uint4 stores),
// while each warp owns up to kMaxSlots (1..4) of the (headsPerKvHead * seqQ)
// query vectors in registers (zero cross-warp reduction, zero per-query SMEM
// output buffers) and uses all 32 warp lanes for parallel online softmax.
//////////////////////////////////////////////////////////////////////////////
constexpr int GQA_MULTIQ_THREADS = 512;
constexpr int GQA_MULTIQ_WARPS = GQA_MULTIQ_THREADS / WARP_SIZE;
constexpr int GQA_MULTIQ_TILE_KV = 32;
constexpr int GQA_MULTIQ_MAX_TOTAL_Q = GQA_MULTIQ_WARPS * 4;  // max headsPerKvHead * seqQ (64)

template <typename KV>
static SD_DEVICE inline void flashLoadKvTileContiguous(
    const KV* __restrict__ tileBase,
    KV* __restrict__ kvTile,
    const int tileSize,
    const LongType dim,
    const LongType rowStride,
    const int tid) {
  if (sizeof(KV) == 2 && (dim & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(tileBase) & 15u) == 0u) &&
      (((rowStride * static_cast<LongType>(sizeof(KV))) & 15) == 0)) {
    const LongType vecsPerRow = dim >> 3;
    const LongType totalVecs = static_cast<LongType>(tileSize) * vecsPerRow;
    for (LongType v = tid; v < totalVecs; v += GQA_MULTIQ_THREADS) {
      const LongType r = v / vecsPerRow;
      const LongType c8 = (v - r * vecsPerRow) << 3;
      *reinterpret_cast<uint4*>(kvTile + r * dim + c8) =
          *reinterpret_cast<const uint4*>(tileBase + r * rowStride + c8);
    }
  } else if (sizeof(KV) == 4 && (dim & 3) == 0 &&
             ((reinterpret_cast<uintptr_t>(tileBase) & 15u) == 0u) &&
             (((rowStride * static_cast<LongType>(sizeof(KV))) & 15) == 0)) {
    const LongType vecsPerRow = dim >> 2;
    const LongType totalVecs = static_cast<LongType>(tileSize) * vecsPerRow;
    for (LongType v = tid; v < totalVecs; v += GQA_MULTIQ_THREADS) {
      const LongType r = v / vecsPerRow;
      const LongType c4 = (v - r * vecsPerRow) << 2;
      *reinterpret_cast<uint4*>(kvTile + r * dim + c4) =
          *reinterpret_cast<const uint4*>(tileBase + r * rowStride + c4);
    }
  } else {
    const LongType totalElems = static_cast<LongType>(tileSize) * dim;
    for (LongType idx = tid; idx < totalElems; idx += GQA_MULTIQ_THREADS) {
      const LongType r = idx / dim;
      const LongType d = idx - r * dim;
      kvTile[idx] = tileBase[r * rowStride + d];
    }
  }
}

template <typename T, typename KV, typename B, int kDimCols, int kMaxSlots>
SD_KERNEL __launch_bounds__(GQA_MULTIQ_THREADS, 1) void fusedGQADecodeMultiQSplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    typename FlashAccType<T>::type* __restrict__ partialOut,
    typename FlashAccType<T>::type* __restrict__ partialMax,
    typename FlashAccType<T>::type* __restrict__ partialSum,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1, const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1, const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride2, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    int32_t* __restrict__ status) {
  using AccT = typename FlashAccType<T>::type;

  const LongType kvHead = static_cast<LongType>(blockIdx.x);
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int G = static_cast<int>(headsPerKvHead);
  const int Q = static_cast<int>(seqQ);
  const int totalQ = G * Q;
  const LongType h0 = kvHead * static_cast<LongType>(G);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status,
                       writeCurrentToCacheCode != 0 ? writeCurrentToCacheCode : KERNEL_STATUS_ATTENTION_WINDOW,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const T* currentKBase = validCurrentWindow
      ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
      : nullptr;

  if (writeCurrentToCacheCode != 0 && validCurrentWindow && splitIdx == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, headDim, valueDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
  }

  const FlashSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType firstQueryPos = cacheWindow.queryPosition(0);
  const LongType lastQueryPos = cacheWindow.queryPosition(seqQ - 1);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = lastQueryPos + 1 < rawMaxKV ? lastQueryPos + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = lastQueryPos + static_cast<LongType>(windowSize) < rawMaxKV
                   ? lastQueryPos + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? firstQueryPos - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = GQA_MULTIQ_TILE_KV;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;

  const int tid = static_cast<int>(threadIdx.x);
  if (splitStart >= splitEnd) {
    if (tid < totalQ) {
      const int qRow = tid / G;
      const int g = tid - qRow * G;
      const LongType outIdx =
          ((batchIdx * seqQ + static_cast<LongType>(qRow)) * numQHeads + (h0 + static_cast<LongType>(g))) *
              static_cast<LongType>(numSplits) +
          static_cast<LongType>(splitIdx);
      partialMax[outIdx] = masked;
      partialSum[outIdx] = static_cast<AccT>(0);
    }
    return;
  }

  const int warpId = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const AccT scaleAcc = static_cast<AccT>(scale);

  extern __shared__ char multiQSharedMem[];
  const LongType kvDim = headDim >= valueDim ? headDim : valueDim;
  KV* kvTile = reinterpret_cast<KV*>(multiQSharedMem);
  AccT* pSmem = reinterpret_cast<AccT*>(
      multiQSharedMem + static_cast<size_t>(GQA_MULTIQ_TILE_KV) * static_cast<size_t>(kvDim) * sizeof(KV));
  AccT* biasTile = pSmem + static_cast<LongType>(totalQ) * GQA_MULTIQ_TILE_KV;
  const bool sharedHeadBias = (attnBias != nullptr && biasStride1 == 0);

  // Load each warp's assigned query vectors into registers once (strided by WARP_SIZE so
  // lane accesses into kvTile[r * dim + c * 32 + lane] are bank-conflict free).
  AccT qReg[kMaxSlots][kDimCols];
  AccT oReg[kMaxSlots][kDimCols];
  AccT runMax[kMaxSlots];
  AccT runSum[kMaxSlots];
  int slotQRow[kMaxSlots];
  int slotG[kMaxSlots];
  int activeSlots = 0;
  const LongType queryOffset = cacheWindow.queryOffset;
  AccT* const pSmemWarp = pSmem + static_cast<LongType>(warpId) * GQA_MULTIQ_TILE_KV;
  constexpr LongType kPSmemSlotStride = static_cast<LongType>(GQA_MULTIQ_WARPS) * GQA_MULTIQ_TILE_KV;

#pragma unroll
  for (int slot = 0; slot < kMaxSlots; ++slot) {
    const int qIdx = warpId + slot * GQA_MULTIQ_WARPS;
    runMax[slot] = masked;
    runSum[slot] = static_cast<AccT>(0);
    if (qIdx < totalQ) {
      const int qRow = qIdx / G;
      const int g = qIdx - qRow * G;
      slotQRow[slot] = qRow;
      slotG[slot] = g;
      activeSlots = slot + 1;
      const T* Qg = query + batchIdx * qStride0 + static_cast<LongType>(qRow) * qStride1 +
                    (h0 + static_cast<LongType>(g)) * qStride2;
#pragma unroll
      for (int c = 0; c < kDimCols; ++c) {
        const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
        qReg[slot][c] = (d < headDim) ? static_cast<AccT>(Qg[d * qStride3]) : static_cast<AccT>(0);
        oReg[slot][c] = static_cast<AccT>(0);
      }
    } else {
      slotQRow[slot] = -1;
      slotG[slot] = 0;
#pragma unroll
      for (int c = 0; c < kDimCols; ++c) {
        qReg[slot][c] = static_cast<AccT>(0);
        oReg[slot][c] = static_cast<AccT>(0);
      }
    }
  }

  const bool sameKV =
      (reinterpret_cast<uintptr_t>(Kbase) == reinterpret_cast<uintptr_t>(Vbase)) &&
      (headDim == valueDim) && (kStride1 == vStride1) && (kStride3 == vStride3) &&
      (!validCurrentWindow ||
       (reinterpret_cast<uintptr_t>(currentKBase) == reinterpret_cast<uintptr_t>(currentVBase) &&
        currentKStride1 == currentVStride1 && currentKStride3 == currentVStride3));

  for (LongType kvStart = splitStart; kvStart < splitEnd; kvStart += GQA_MULTIQ_TILE_KV) {
    const LongType remaining = splitEnd - kvStart;
    const int tileSize = remaining < GQA_MULTIQ_TILE_KV ? static_cast<int>(remaining) : GQA_MULTIQ_TILE_KV;
    const bool tilePureCache = !validCurrentWindow ||
                               (kvStart + tileSize <= currentStart) ||
                               (kvStart >= currentStart + currentSeq);

    // Phase 1: Cooperatively load K tile ONCE in native KV dtype into SMEM across all 512 threads (2x uint4/thread for BF16/FP16).
    if (tilePureCache && kStride3 == 1) {
      flashLoadKvTileContiguous(Kbase + kvStart * kStride1, kvTile, tileSize, headDim, kStride1, tid);
    } else {
      const LongType totalKElems = static_cast<LongType>(tileSize) * headDim;
      for (LongType idx = tid; idx < totalKElems; idx += GQA_MULTIQ_THREADS) {
        const LongType r = idx / headDim;
        const LongType d = idx - r * headDim;
        const LongType kvIdx = kvStart + r;
        const LongType windowIndex = kvIdx - currentStart;
        if (validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq) {
          kvTile[idx] = static_cast<KV>(currentKBase[windowIndex * currentKStride1 + d * currentKStride3]);
        } else {
          kvTile[idx] = Kbase[kvIdx * kStride1 + d * kStride3];
        }
      }
    }
    if (sharedHeadBias) {
      const int totalBias = Q * tileSize;
      const B* biasBatchBase = attnBias + batchIdx * biasStride0;
      for (int idx = tid; idx < totalBias; idx += GQA_MULTIQ_THREADS) {
        const int qr = idx / tileSize;
        const int r = idx - qr * tileSize;
        biasTile[qr * GQA_MULTIQ_TILE_KV + r] =
            static_cast<AccT>(biasBatchBase[static_cast<LongType>(qr) * biasStride2 + (kvStart + r) * biasStride3]);
      }
    }
    __syncthreads();

    // Phase 2: Each warp scores all of its assigned query slots against the shared K tile in a
    // single pass over kRow (1 SMEM read per K element across all kMaxSlots) using warp-private
    // pSmem and parallel 16-lane online softmax. activeSlots is warp-uniform (depends only on
    // warpId and totalQ), so all warp shuffles execute with a full 0xffffffff mask.
    if (activeSlots > 0) {
      AccT tileMax[kMaxSlots];
#pragma unroll
      for (int slot = 0; slot < kMaxSlots; ++slot) {
        tileMax[slot] = masked;
      }
      for (int r = 0; r < tileSize; ++r) {
        const LongType kvIdx = kvStart + r;
        bool ex[kMaxSlots];
        bool anyUnmasked = false;
#pragma unroll
        for (int slot = 0; slot < kMaxSlots; ++slot) {
          const bool slotExcluded =
              (slot >= activeSlots) ||
              flashWindowKeyExcluded(queryOffset + static_cast<LongType>(slotQRow[slot]), kvIdx, isCausal, windowSize);
          ex[slot] = slotExcluded;
          if (!slotExcluded) anyUnmasked = true;
        }
        if (!anyUnmasked) {
          if (lane == 0) {
#pragma unroll
            for (int slot = 0; slot < kMaxSlots; ++slot) {
              if (slot < activeSlots) {
                pSmemWarp[slot * kPSmemSlotStride + r] = masked;
              }
            }
          }
          continue;
        }
        const KV* kRow = kvTile + static_cast<LongType>(r) * headDim;
        AccT dot[kMaxSlots];
#pragma unroll
        for (int slot = 0; slot < kMaxSlots; ++slot) {
          dot[slot] = static_cast<AccT>(0);
        }
#pragma unroll
        for (int c = 0; c < kDimCols; ++c) {
          const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
          if (d < headDim) {
            const AccT kv = static_cast<AccT>(kRow[d]);
#pragma unroll
            for (int slot = 0; slot < kMaxSlots; ++slot) {
              dot[slot] += qReg[slot][c] * kv;
            }
          }
        }
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
#pragma unroll
          for (int slot = 0; slot < kMaxSlots; ++slot) {
            dot[slot] += __shfl_xor_sync(0xffffffffu, dot[slot], offset);
          }
        }
        if (lane == 0) {
#pragma unroll
          for (int slot = 0; slot < kMaxSlots; ++slot) {
            if (slot < activeSlots) {
              AccT* const pRow = pSmemWarp + slot * kPSmemSlotStride;
              if (ex[slot]) {
                pRow[r] = masked;
              } else {
                AccT score = dot[slot] * scaleAcc;
                if (sharedHeadBias) {
                  score += biasTile[slotQRow[slot] * GQA_MULTIQ_TILE_KV + r];
                } else if (attnBias != nullptr) {
                  score += static_cast<AccT>(attnBias[
                      batchIdx * biasStride0 +
                      (h0 + static_cast<LongType>(slotG[slot])) * biasStride1 +
                      static_cast<LongType>(slotQRow[slot]) * biasStride2 +
                      kvIdx * biasStride3]);
                }
                pRow[r] = score;
                tileMax[slot] = kernelspec::softmaxRowMax(softmax, tileMax[slot], score);
              }
            }
          }
        }
      }
#pragma unroll
      for (int slot = 0; slot < kMaxSlots; ++slot) {
        if (slot < activeSlots) {
          tileMax[slot] = __shfl_sync(0xffffffffu, tileMax[slot], 0);
        }
      }
      __syncwarp();
#pragma unroll
      for (int slot = 0; slot < kMaxSlots; ++slot) {
        if (slot < activeSlots) {
          AccT* const pRow = pSmemWarp + slot * kPSmemSlotStride;
          const auto frame = kernelspec::onlineSoftmaxFrame(softmax, runMax[slot], runSum[slot], tileMax[slot]);
          const AccT wLane = (lane < tileSize)
              ? kernelspec::softmaxWeight(softmax, pRow[lane], frame.max)
              : static_cast<AccT>(0);
          AccT tileSum = wLane;
          for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            tileSum += __shfl_xor_sync(0xffffffffu, tileSum, offset);
          }
          const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, /*normalizeBeforePv=*/true);
          const AccT aW = blend.accumulatorWeight;
          const AccT wS = blend.weightScale;
#pragma unroll
          for (int c = 0; c < kDimCols; ++c) {
            oReg[slot][c] *= aW;
          }
          runMax[slot] = frame.max;
          runSum[slot] = blend.mass;
          if (lane < tileSize) {
            pRow[lane] = wLane * wS;
          }
        }
      }
    }
    if (!sameKV) {
      __syncthreads();

      // Phase 3: Cooperatively load V tile ONCE in native KV dtype into the same kvTile SMEM buffer.
      if (tilePureCache && vStride3 == 1) {
        flashLoadKvTileContiguous(Vbase + kvStart * vStride1, kvTile, tileSize, valueDim, vStride1, tid);
      } else {
        const LongType totalVElems = static_cast<LongType>(tileSize) * valueDim;
        for (LongType idx = tid; idx < totalVElems; idx += GQA_MULTIQ_THREADS) {
          const LongType r = idx / valueDim;
          const LongType d = idx - r * valueDim;
          const LongType kvIdx = kvStart + r;
          const LongType windowIndex = kvIdx - currentStart;
          if (validCurrentWindow && windowIndex >= 0 && windowIndex < currentSeq) {
            kvTile[idx] = static_cast<KV>(currentVBase[windowIndex * currentVStride1 + d * currentVStride3]);
          } else {
            kvTile[idx] = Vbase[kvIdx * vStride1 + d * vStride3];
          }
        }
      }
      __syncthreads();
    }

    // Phase 4: Accumulate O += P @ V directly in registers from shared V tile (1 SMEM read per V
    // element across all kMaxSlots).
    if (activeSlots > 0) {
      for (int r = 0; r < tileSize; ++r) {
        AccT w[kMaxSlots];
        bool anyNonZero = false;
#pragma unroll
        for (int slot = 0; slot < kMaxSlots; ++slot) {
          const AccT ws = (slot < activeSlots) ? pSmemWarp[slot * kPSmemSlotStride + r] : static_cast<AccT>(0);
          w[slot] = ws;
          if (ws != static_cast<AccT>(0)) anyNonZero = true;
        }
        if (!anyNonZero) continue;
        const KV* vRow = kvTile + static_cast<LongType>(r) * valueDim;
#pragma unroll
        for (int c = 0; c < kDimCols; ++c) {
          const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
          if (d < valueDim) {
            const AccT vv = static_cast<AccT>(vRow[d]);
#pragma unroll
            for (int slot = 0; slot < kMaxSlots; ++slot) {
              oReg[slot][c] += w[slot] * vv;
            }
          }
        }
      }
    }
    if (kvStart + GQA_MULTIQ_TILE_KV < splitEnd) __syncthreads();
  }

  // Write per-split partial outputs, max, and sum directly from registers.
#pragma unroll
  for (int slot = 0; slot < kMaxSlots; ++slot) {
    const int qRow = slotQRow[slot];
    if (qRow < 0) break;
    const int g = slotG[slot];
    const LongType outIdx =
        ((batchIdx * seqQ + static_cast<LongType>(qRow)) * numQHeads + (h0 + static_cast<LongType>(g))) *
            static_cast<LongType>(numSplits) +
        static_cast<LongType>(splitIdx);
    AccT* dstOut = partialOut + outIdx * valueDim;
#pragma unroll
    for (int c = 0; c < kDimCols; ++c) {
      const LongType d = static_cast<LongType>(c * WARP_SIZE + lane);
      if (d < valueDim) dstOut[d] = oReg[slot][c];
    }
    if (lane == 0) {
      partialMax[outIdx] = runMax[slot];
      partialSum[outIdx] = runSum[slot];
    }
  }
}

template <typename T>
SD_KERNEL void fusedGQADecodeMultiQSplitCombineKernel(
    const typename FlashAccType<T>::type* __restrict__ partialOut,
    const typename FlashAccType<T>::type* __restrict__ partialMax,
    const typename FlashAccType<T>::type* __restrict__ partialSum,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType numQHeads,
    const LongType valueDim,
    const int numSplits,
    const LongType oStride0,
    const LongType oStride1,
    const LongType oStride2,
    const LongType oStride3,
    const GqaOutputGateParams outputGate) {
  using AccT = typename FlashAccType<T>::type;
  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType qRow = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  const LongType d = static_cast<LongType>(threadIdx.x);
  if (qHead >= numQHeads || qRow >= seqQ || batchIdx >= batch) return;

  const FlashSoftmaxLane<AccT> softmax{};
  const LongType headBase = ((batchIdx * seqQ + qRow) * numQHeads + qHead) * static_cast<LongType>(numSplits);

  if (numSplits <= 128 && blockDim.x >= 32) {
    __shared__ AccT sWeights[128];
    __shared__ int sSplitIdx[128];
    __shared__ AccT sGlobalSum;
    __shared__ int sActiveSplits;
    if (threadIdx.x < 32) {
      const int lane = static_cast<int>(threadIdx.x);
      const AccT masked = kernelspec::softmaxMaskedScore(softmax);
      bool active[4];
      AccT m[4];
      AccT l[4];
      AccT laneMax = masked;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int sIdx = lane + p * 32;
        active[p] = false;
        m[p] = masked;
        l[p] = static_cast<AccT>(0);
        if (sIdx < numSplits) {
          const LongType idx = headBase + static_cast<LongType>(sIdx);
          m[p] = flashLoadScalarLdg(&partialMax[idx]);
          l[p] = flashLoadScalarLdg(&partialSum[idx]);
          active[p] = !(l[p] == static_cast<AccT>(0) && !sd::math::sd_isnan(m[p]) && !sd::math::sd_isnan(l[p]));
          if (active[p]) {
            if (sd::math::sd_isnan(m[p]) || (!sd::math::sd_isnan(laneMax) && m[p] > laneMax)) {
              laneMax = m[p];
            }
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const AccT other = __shfl_xor_sync(0xffffffffu, laneMax, off);
        if (sd::math::sd_isnan(other) || (!sd::math::sd_isnan(laneMax) && other > laneMax)) {
          laneMax = other;
        }
      }
      AccT w[4];
      AccT gSum = static_cast<AccT>(0);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        w[p] = active[p] ? (l[p] * kernelspec::softmaxWeight(softmax, m[p], laneMax)) : static_cast<AccT>(0);
        gSum += w[p];
      }
      for (int off = 16; off > 0; off >>= 1) {
        gSum += __shfl_xor_sync(0xffffffffu, gSum, off);
      }
      const unsigned laneLtMask = (1u << static_cast<unsigned>(lane)) - 1u;
      int baseOff = 0;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int sIdx = lane + p * 32;
        const AccT sw = (sIdx < numSplits && gSum > static_cast<AccT>(0)) ? (w[p] / gSum) : static_cast<AccT>(0);
        const bool nz = (sIdx < numSplits) && (sw != static_cast<AccT>(0));
        const unsigned nzMask = __ballot_sync(0xffffffffu, nz);
        if (nz) {
          const int dst = baseOff + __popc(nzMask & laneLtMask);
          sWeights[dst] = sw;
          sSplitIdx[dst] = sIdx;
        }
        baseOff += __popc(nzMask);
      }
      if (lane == 0) {
        sGlobalSum = gSum;
        sActiveSplits = baseOff;
      }
    }
    __syncthreads();
    if (d >= valueDim) return;

    const AccT gSum = sGlobalSum;
    const int activeSplits = sActiveSplits;
    AccT acc = static_cast<AccT>(0);
    if (gSum > static_cast<AccT>(0) && activeSplits > 0) {
      const AccT* pOutBase = partialOut + headBase * valueDim + d;
      int s = 0;
      for (; s + 7 < activeSplits; s += 8) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
        const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
        const AccT v4 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 4]) * valueDim);
        const AccT v5 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 5]) * valueDim);
        const AccT v6 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 6]) * valueDim);
        const AccT v7 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 7]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        acc += v2 * sWeights[s + 2];
        acc += v3 * sWeights[s + 3];
        acc += v4 * sWeights[s + 4];
        acc += v5 * sWeights[s + 5];
        acc += v6 * sWeights[s + 6];
        acc += v7 * sWeights[s + 7];
      }
      if (s + 3 < activeSplits) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        const AccT v2 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 2]) * valueDim);
        const AccT v3 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 3]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        acc += v2 * sWeights[s + 2];
        acc += v3 * sWeights[s + 3];
        s += 4;
      }
      if (s + 1 < activeSplits) {
        const AccT v0 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 0]) * valueDim);
        const AccT v1 = flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s + 1]) * valueDim);
        acc += v0 * sWeights[s + 0];
        acc += v1 * sWeights[s + 1];
        s += 2;
      }
      if (s < activeSplits) {
        acc += flashLoadScalarLdg(pOutBase + static_cast<LongType>(sSplitIdx[s]) * valueDim) * sWeights[s];
      }
    } else if (sd::math::sd_isnan(gSum)) {
      acc = gSum;
    }

    T* O = output + batchIdx * oStride0 + qRow * oStride1 + qHead * oStride2;
    const bool valid = gSum > static_cast<AccT>(0) || sd::math::sd_isnan(gSum);
    const LongType gateRowBase = outputGate.gateDtype != 0
        ? (batchIdx * outputGate.stride0 + qRow * outputGate.stride1 + qHead * outputGate.stride2) : 0;
    O[d * oStride3] = flashApplyOutputGate<T, AccT>(valid ? acc : static_cast<AccT>(0), outputGate, gateRowBase, d);
    return;
  }

  if (d >= valueDim) return;

  AccT gMax = kernelspec::softmaxMaskedScore(softmax);
  AccT gSum = static_cast<AccT>(0);
  AccT acc = static_cast<AccT>(0);

  for (int s = 0; s < numSplits; ++s) {
    const LongType idx = headBase + static_cast<LongType>(s);
    const AccT m_s = partialMax[idx];
    const AccT l_s = partialSum[idx];
    if (l_s == static_cast<AccT>(0) && !sd::math::sd_isnan(m_s) && !sd::math::sd_isnan(l_s)) continue;
    const auto frame = kernelspec::onlineSoftmaxFrame(softmax, gMax, gSum, m_s);
    const AccT beta = kernelspec::softmaxWeight(softmax, m_s, frame.max);
    const AccT scaledNew = l_s * beta;
    const AccT newSum = frame.mass + scaledNew;
    if (newSum > static_cast<AccT>(0)) {
      const AccT wOld = frame.mass / newSum;
      const AccT wNew = scaledNew / newSum;
      acc = acc * wOld + partialOut[idx * valueDim + d] * wNew;
    } else if (sd::math::sd_isnan(newSum)) {
      acc = newSum;
    }
    gMax = frame.max;
    gSum = newSum;
  }

  T* O = output + batchIdx * oStride0 + qRow * oStride1 + qHead * oStride2;
  const bool valid = gSum > static_cast<AccT>(0) || sd::math::sd_isnan(gSum);
  const LongType gateRowBase = outputGate.gateDtype != 0
      ? (batchIdx * outputGate.stride0 + qRow * outputGate.stride1 + qHead * outputGate.stride2) : 0;
  O[d * oStride3] = flashApplyOutputGate<T, AccT>(valid ? acc : static_cast<AccT>(0), outputGate, gateRowBase, d);
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

#ifndef SD_FLASH_ATTENTION_GQA_TU

struct GqaSplitScratchSlot {
  void* ptr = nullptr;
  size_t bytes = 0;
};

int gqaDecodeDeviceSmCount(int device) {
  static int cachedSmCount[16] = {};
  if (device < 0 || device >= 16) return 64;
  int sm = cachedSmCount[device];
  if (sm <= 0) {
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "gqaDecodeDeviceSmCount");
      sm = 64;
    }
    cachedSmCount[device] = sm;
  }
  return sm;
}

int gqaDecodeDeviceSmMajor(int device) {
  static int cachedMajor[16] = {};
  if (device < 0 || device >= 16) return 0;
  int major = cachedMajor[device];
  if (major <= 0) {
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major <= 0) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "gqaDecodeDeviceSmMajor");
      major = 0;
    }
    cachedMajor[device] = major;
  }
  return major;
}

int gqaDecodeDeviceMaxOptinSmem(int device) {
  static int cachedOptinSmem[16] = {};
  if (device < 0 || device >= 16) return 49152;
  int smem = cachedOptinSmem[device];
  if (smem <= 0) {
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess || smem <= 0) {
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "gqaDecodeDeviceMaxOptinSmem");
      smem = 49152;
    }
    cachedOptinSmem[device] = smem;
  }
  return smem;
}

size_t gqaSplitMaxScratchBytes() {
  const char* env = std::getenv("SD_SPLITKV_MAX_SCRATCH_BYTES");
  if (env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0' && parsed > 0) {
      return static_cast<size_t>(parsed);
    }
  }
  return kDefaultMaxSplitKvScratchBytes;
}

int capSplitKvSplitsForScratch(int numSplits, LongType totalQueries, LongType valueDim, size_t accBytes) {
  if (numSplits <= 1 || totalQueries <= 0 || valueDim <= 0 || accBytes == 0) return numSplits;
  const size_t maxBytes = gqaSplitMaxScratchBytes();
  const size_t elemsPerSplit = static_cast<size_t>(valueDim) + 2u;
  if (static_cast<size_t>(totalQueries) > maxBytes / accBytes) return 0;
  const size_t bytesPerQueryPerSplit = elemsPerSplit * accBytes;
  if (bytesPerQueryPerSplit == 0 || static_cast<size_t>(totalQueries) > maxBytes / bytesPerQueryPerSplit) return 0;
  const size_t perSplitBytes = static_cast<size_t>(totalQueries) * bytesPerQueryPerSplit;
  const size_t maxAllowedSplits = maxBytes / perSplitBytes;
  return static_cast<size_t>(numSplits) > maxAllowedSplits ? static_cast<int>(maxAllowedSplits) : numSplits;
}

void* ensureGqaSplitScratch(int device, size_t neededBytes, cudaStream_t* stream) {
  static thread_local GqaSplitScratchSlot tl_scratch[16] = {};
  if (device < 0 || device >= 16) return nullptr;
  if (neededBytes > gqaSplitMaxScratchBytes()) return nullptr;
  if (tl_scratch[device].ptr != nullptr && tl_scratch[device].bytes >= neededBytes) {
    sd::cuda::retainCapturedDeviceScratch(tl_scratch[device].ptr, stream);
    return tl_scratch[device].ptr;
  }
  if (DebugHelper::streamIsBeingCaptured(stream)) return nullptr;
  if (tl_scratch[device].ptr != nullptr) {
    sd::cuda::retireCapturedDeviceScratch(tl_scratch[device].ptr, stream);
    tl_scratch[device].ptr = nullptr;
    tl_scratch[device].bytes = 0;
  }
  const size_t allocBytes = neededBytes > (2 * 1024 * 1024) ? neededBytes : (2 * 1024 * 1024);
  void* p = nullptr;
  if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureGqaSplitScratch");
    return nullptr;
  }
  tl_scratch[device].ptr = p;
  tl_scratch[device].bytes = allocBytes;
  return p;
}

#else

int gqaDecodeDeviceSmCount(int device);
int gqaDecodeDeviceSmMajor(int device);
int gqaDecodeDeviceMaxOptinSmem(int device);
size_t gqaSplitMaxScratchBytes();
int capSplitKvSplitsForScratch(int numSplits, LongType totalQueries, LongType valueDim, size_t accBytes);
void* ensureGqaSplitScratch(int device, size_t neededBytes, cudaStream_t* stream);

#endif

#ifdef SD_FLASH_ATTENTION_GQA_TU

//////////////////////////////////////////////////////////////////////////////
// FlashAttention-2 Q-Tiled GQA Prefill Kernel
// For multi-row prefill (seqQ >= 32), fusedGQADecodeKernel launches one block
// per query row, causing every query row to independently re-read the entire
// KV cache from global memory (64x-2048x redundant global memory traffic).
// This kernel tiles GQA_PREFILL_BQ = 64 query rows per block against shared
// GQA_PREFILL_BKV = 32 KV tiles (64x less K/V global-memory traffic).
//
// Thread mapping: 256 threads = 8 warps = 64 query rows * 4 threads/query row.
// Each 4-thread sub-warp holds its Q row and running output accumulator in
// registers (compile-time unrolled via MAX_DIM_PER_LANE) and reduces Q@K^T
// dot products and online-softmax sums with warp-only shuffles.
// All cache-window bounds, sliding-window exclusions, online-softmax math,
// and kernel-status recording match fusedGQADecodeKernel.
//////////////////////////////////////////////////////////////////////////////
constexpr int GQA_PREFILL_BQ = 64;
constexpr int GQA_PREFILL_BKV = 32;
constexpr int GQA_PREFILL_THREADS_PER_Q = 4;
constexpr int GQA_PREFILL_THREADS = GQA_PREFILL_BQ * GQA_PREFILL_THREADS_PER_Q;
constexpr int GQA_PREFILL_WARPS = GQA_PREFILL_THREADS / WARP_SIZE;

// Division-free warp-coalesced K/V staging into shared memory [rows, PADDED_DIM].
// Zero-pads [dim, PADDED_DIM) so inner Q@K^T and P@V loops use unguarded 16-byte
// float4 (LDS.128) loads even for odd headDim/valueDim values.
template <typename T, typename KV, int PADDED_DIM>
static SD_DEVICE SD_INLINE void stageGqaPrefillRows(
    float* __restrict__ sKV, const int rows, const LongType firstKv, const int dim,
    const KV* __restrict__ cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* __restrict__ windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  for (int r = warpId; r < rows; r += GQA_PREFILL_WARPS) {
    const LongType kvIdx = firstKv + r;
    const LongType windowIndex = kvIdx - windowStart;
    const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
    float* dst = sKV + r * PADDED_DIM;
    if (fromWindow) {
      const T* rowSrc = windowBase + windowIndex * windowRowStride;
      if (windowDimStride == 1) {
#pragma unroll
        for (int d = laneId; d < PADDED_DIM; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[d]) : 0.0f;
        }
      } else {
#pragma unroll
        for (int d = laneId; d < PADDED_DIM; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[static_cast<LongType>(d) * windowDimStride]) : 0.0f;
        }
      }
    } else {
      const KV* rowSrc = cacheBase + kvIdx * cacheRowStride;
      if (cacheDimStride == 1) {
#pragma unroll
        for (int d = laneId; d < PADDED_DIM; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[d]) : 0.0f;
        }
      } else {
#pragma unroll
        for (int d = laneId; d < PADDED_DIM; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[static_cast<LongType>(d) * cacheDimStride]) : 0.0f;
        }
      }
    }
  }
}

template <typename T, typename KV, typename B, int MAX_DIM_PER_LANE>
SD_KERNEL __launch_bounds__(GQA_PREFILL_THREADS, 1) void fusedGQAPrefillKernel(
    const T* __restrict__ query,
    const KV* __restrict__ key,
    const KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1,
    const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const GqaOutputGateParams outputGate,
    int32_t* __restrict__ status) {
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int PADDED_DIM = MAX_DIM_PER_LANE * GQA_PREFILL_THREADS_PER_Q;
  constexpr int VECS_PER_LANE = MAX_DIM_PER_LANE / 4;
  constexpr int sPPitch = GQA_PREFILL_BKV + 1;

  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType batchIdx = static_cast<LongType>(blockIdx.y);
  const LongType qTileStart = static_cast<LongType>(blockIdx.z) * GQA_PREFILL_BQ;
  if (batchIdx >= batch || qHead >= numQHeads || qTileStart >= seqQ) return;

  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const int qi = static_cast<int>(threadIdx.x) / GQA_PREFILL_THREADS_PER_Q;
  const int lane4 = static_cast<int>(threadIdx.x) & (GQA_PREFILL_THREADS_PER_Q - 1);
  const int subwarpBase = (static_cast<int>(threadIdx.x) & (WARP_SIZE - 1)) & ~(GQA_PREFILL_THREADS_PER_Q - 1);
  const LongType queryIdx = qTileStart + qi;
  const bool validQ = queryIdx < seqQ;
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const T* Q = validQ ? (query + batchIdx * qStride0 + queryIdx * qStride1 + qHead * qStride2) : nullptr;
  T* O = validQ ? (output + batchIdx * oStride0 + queryIdx * oStride1 + qHead * oStride2) : nullptr;
  const B* biasRow = (validQ && attnBias != nullptr)
      ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + queryIdx * biasStride2)
      : nullptr;

  const KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  const KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType queryPosition = validQ ? cacheWindow.queryPosition(queryIdx) : 0;
  const LongType firstValidQ = qTileStart;
  const LongType lastValidQ = min(qTileStart + static_cast<LongType>(GQA_PREFILL_BQ), seqQ) - 1;

  LongType blockMinKV = 0;
  LongType blockMaxKV = writtenKV;
  if (isCausal) {
    const LongType causalEnd = cacheWindow.queryPosition(lastValidQ) + 1;
    if (causalEnd < blockMaxKV) blockMaxKV = causalEnd;
  } else if (windowSize > 0) {
    const LongType bandEnd = cacheWindow.queryPosition(lastValidQ) + windowSize;
    if (bandEnd < blockMaxKV) blockMaxKV = bandEnd;
  }
  if (windowSize > 0) {
    const LongType bandStart = cacheWindow.queryPosition(firstValidQ) - windowSize + 1;
    if (bandStart > blockMinKV) blockMinKV = bandStart;
  }
  if (blockMaxKV < 0) blockMaxKV = 0;

  extern __shared__ char sharedMem[];
  float* sKV = reinterpret_cast<float*>(sharedMem);
  float* sP = sKV + GQA_PREFILL_BKV * PADDED_DIM;

  float4 qReg[VECS_PER_LANE];
  float4 oReg[VECS_PER_LANE];
#pragma unroll
  for (int v = 0; v < VECS_PER_LANE; v++) {
    const int d0 = (v * GQA_PREFILL_THREADS_PER_Q + lane4) * 4;
    qReg[v] = make_float4(
        (validQ && d0 + 0 < hDim) ? static_cast<float>(Q[(d0 + 0) * qStride3]) : 0.0f,
        (validQ && d0 + 1 < hDim) ? static_cast<float>(Q[(d0 + 1) * qStride3]) : 0.0f,
        (validQ && d0 + 2 < hDim) ? static_cast<float>(Q[(d0 + 2) * qStride3]) : 0.0f,
        (validQ && d0 + 3 < hDim) ? static_cast<float>(Q[(d0 + 3) * qStride3]) : 0.0f);
    oReg[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const float scaleF = static_cast<float>(scale);
  float rowMax = masked;
  float rowSum = 0.0f;

  const LongType firstQPos = cacheWindow.queryPosition(firstValidQ);
  const bool fullBlockQ = (qTileStart + GQA_PREFILL_BQ <= seqQ);

  for (LongType kvStart = blockMinKV; kvStart < blockMaxKV; kvStart += GQA_PREFILL_BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(GQA_PREFILL_BKV), blockMaxKV - kvStart));

    // Step 1: Cooperatively stage tileSize K rows into shared memory [tileSize, PADDED_DIM].
    stageGqaPrefillRows<T, KV, PADDED_DIM>(sKV, tileSize, kvStart, hDim,
                                           Kbase, kStride1, kStride3,
                                           currentKBase, currentKStride1, currentKStride3,
                                           validCurrentWindow, currentStart, currentSeq);
    __syncthreads();

    // Step 2: Compute Q @ K^T scores for all 64 query rows against this KV tile.
    // Uniform block-level check: when all 64 Q rows in the block attend all 32 keys
    // (true for >95% of tiles in long-context causal prefill), unroll 4 K rows at a time
    // with zero per-key mask branches and 16-byte LDS.128 loads.
    const bool blockTileFullyUnmasked =
        fullBlockQ && (tileSize == GQA_PREFILL_BKV) && (kvStart + GQA_PREFILL_BKV <= writtenKV) &&
        (!isCausal || kvStart + GQA_PREFILL_BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize);

    float tileMax = masked;
    if (blockTileFullyUnmasked) {
      for (int r = 0; r < GQA_PREFILL_BKV; r += 4) {
        const float4* k0 = reinterpret_cast<const float4*>(sKV + (r + 0) * PADDED_DIM);
        const float4* k1 = reinterpret_cast<const float4*>(sKV + (r + 1) * PADDED_DIM);
        const float4* k2 = reinterpret_cast<const float4*>(sKV + (r + 2) * PADDED_DIM);
        const float4* k3 = reinterpret_cast<const float4*>(sKV + (r + 3) * PADDED_DIM);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int v = 0; v < VECS_PER_LANE; v++) {
          const int idx = v * GQA_PREFILL_THREADS_PER_Q + lane4;
          const float4 qv = qReg[v];
          const float4 kv0 = k0[idx];
          const float4 kv1 = k1[idx];
          const float4 kv2 = k2[idx];
          const float4 kv3 = k3[idx];
          d0 += qv.x * kv0.x + qv.y * kv0.y + qv.z * kv0.z + qv.w * kv0.w;
          d1 += qv.x * kv1.x + qv.y * kv1.y + qv.z * kv1.z + qv.w * kv1.w;
          d2 += qv.x * kv2.x + qv.y * kv2.y + qv.z * kv2.z + qv.w * kv2.w;
          d3 += qv.x * kv3.x + qv.y * kv3.y + qv.z * kv3.z + qv.w * kv3.w;
        }
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 2);

        if (lane4 == 0) {
          float s0 = d0 * scaleF;
          float s1 = d1 * scaleF;
          float s2 = d2 * scaleF;
          float s3 = d3 * scaleF;
          if (biasRow != nullptr) {
            const LongType kvIdx = kvStart + r;
            s0 += static_cast<float>(biasRow[(kvIdx + 0) * biasStride3]);
            s1 += static_cast<float>(biasRow[(kvIdx + 1) * biasStride3]);
            s2 += static_cast<float>(biasRow[(kvIdx + 2) * biasStride3]);
            s3 += static_cast<float>(biasRow[(kvIdx + 3) * biasStride3]);
          }
          tileMax = kernelspec::softmaxRowMax(softmax, tileMax, s0);
          tileMax = kernelspec::softmaxRowMax(softmax, tileMax, s1);
          tileMax = kernelspec::softmaxRowMax(softmax, tileMax, s2);
          tileMax = kernelspec::softmaxRowMax(softmax, tileMax, s3);
          float* pDst = sP + qi * sPPitch + r;
          pDst[0] = s0;
          pDst[1] = s1;
          pDst[2] = s2;
          pDst[3] = s3;
        }
      }
    } else {
      for (int r = 0; r < tileSize; r++) {
        const LongType kvIdx = kvStart + r;
        const bool activeKey =
            validQ && kvIdx < writtenKV && !flashWindowKeyExcluded(queryPosition, kvIdx, isCausal, windowSize);
        float dot = 0.0f;
        if (activeKey) {
          const float4* kRow = reinterpret_cast<const float4*>(sKV + r * PADDED_DIM);
#pragma unroll
          for (int v = 0; v < VECS_PER_LANE; v++) {
            const float4 qv = qReg[v];
            const float4 kv = kRow[v * GQA_PREFILL_THREADS_PER_Q + lane4];
            dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
          }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);

        if (lane4 == 0) {
          float score = masked;
          if (activeKey) {
            score = dot * scaleF;
            if (biasRow != nullptr) {
              score += static_cast<float>(biasRow[kvIdx * biasStride3]);
            }
            tileMax = kernelspec::softmaxRowMax(softmax, tileMax, score);
          }
          sP[qi * sPPitch + r] = score;
        }
      }
    }

    // Broadcast tileMax from lane4 == 0 to all 4 lanes of query row qi and publish sP within the warp.
    tileMax = __shfl_sync(0xffffffffu, tileMax, subwarpBase);
    __syncwarp(0xffffffffu);

    // Step 3: Online softmax frame update, exp(score - max), and sum reduction across the 4 lanes.
    const bool rowHasActiveKey = validQ && (tileMax != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame = rowHasActiveKey
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax, rowSum, tileMax)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax, rowSum, 1.0f};

    float tileSum = 0.0f;
    if (rowHasActiveKey) {
      for (int r = lane4; r < tileSize; r += GQA_PREFILL_THREADS_PER_Q) {
        const float expScore = kernelspec::softmaxWeight(softmax, sP[qi * sPPitch + r], frame.max);
        sP[qi * sPPitch + r] = expScore;
        tileSum += expScore;
      }
    }
    tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 1);
    tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 2);

    if (rowHasActiveKey) {
      const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, normalizeBeforePv);
      rowMax = frame.max;
      rowSum = blend.mass;
      if (normalizeBeforePv) {
        for (int r = lane4; r < tileSize; r += GQA_PREFILL_THREADS_PER_Q) {
          sP[qi * sPPitch + r] *= blend.weightScale;
        }
      }
      if (blend.accumulatorWeight != 1.0f) {
        const float aw = blend.accumulatorWeight;
#pragma unroll
        for (int v = 0; v < VECS_PER_LANE; v++) {
          oReg[v].x *= aw;
          oReg[v].y *= aw;
          oReg[v].z *= aw;
          oReg[v].w *= aw;
        }
      }
    }
    __syncthreads();

    // Step 4: Cooperatively stage tileSize V rows into sKV and accumulate P @ V into oReg via LDS.128.
    stageGqaPrefillRows<T, KV, PADDED_DIM>(sKV, tileSize, kvStart, vDim,
                                           Vbase, vStride1, vStride3,
                                           currentVBase, currentVStride1, currentVStride3,
                                           validCurrentWindow, currentStart, currentSeq);
    __syncthreads();

    if (rowHasActiveKey) {
      const float* pRow = sP + qi * sPPitch;
      int r = 0;
      for (; r + 3 < tileSize; r += 4) {
        const float p0 = pRow[r + 0];
        const float p1 = pRow[r + 1];
        const float p2 = pRow[r + 2];
        const float p3 = pRow[r + 3];
        if (p0 != 0.0f || p1 != 0.0f || p2 != 0.0f || p3 != 0.0f) {
          const float4* v0 = reinterpret_cast<const float4*>(sKV + (r + 0) * PADDED_DIM);
          const float4* v1 = reinterpret_cast<const float4*>(sKV + (r + 1) * PADDED_DIM);
          const float4* v2 = reinterpret_cast<const float4*>(sKV + (r + 2) * PADDED_DIM);
          const float4* v3 = reinterpret_cast<const float4*>(sKV + (r + 3) * PADDED_DIM);
#pragma unroll
          for (int v = 0; v < VECS_PER_LANE; v++) {
            const int idx = v * GQA_PREFILL_THREADS_PER_Q + lane4;
            const float4 vv0 = v0[idx];
            const float4 vv1 = v1[idx];
            const float4 vv2 = v2[idx];
            const float4 vv3 = v3[idx];
            oReg[v].x += p0 * vv0.x + p1 * vv1.x + p2 * vv2.x + p3 * vv3.x;
            oReg[v].y += p0 * vv0.y + p1 * vv1.y + p2 * vv2.y + p3 * vv3.y;
            oReg[v].z += p0 * vv0.z + p1 * vv1.z + p2 * vv2.z + p3 * vv3.z;
            oReg[v].w += p0 * vv0.w + p1 * vv1.w + p2 * vv2.w + p3 * vv3.w;
          }
        }
      }
      for (; r < tileSize; r++) {
        const float p = pRow[r];
        if (p != 0.0f) {
          const float4* vRow = reinterpret_cast<const float4*>(sKV + r * PADDED_DIM);
#pragma unroll
          for (int v = 0; v < VECS_PER_LANE; v++) {
            const float4 vv = vRow[v * GQA_PREFILL_THREADS_PER_Q + lane4];
            oReg[v].x += p * vv.x;
            oReg[v].y += p * vv.y;
            oReg[v].z += p * vv.z;
            oReg[v].w += p * vv.w;
          }
        }
      }
    }
    __syncthreads();
  }

  // Step 5: Finalize output scale and store to O.
  if (validQ) {
    const float outputScale = kernelspec::onlineSoftmaxOutputScale(softmax, rowSum, normalizeBeforePv);
    const LongType gateRowBase = outputGate.gateDtype != 0
        ? (batchIdx * outputGate.stride0 + queryIdx * outputGate.stride1 + qHead * outputGate.stride2) : 0;
#pragma unroll
    for (int v = 0; v < VECS_PER_LANE; v++) {
      const int d0 = (v * GQA_PREFILL_THREADS_PER_Q + lane4) * 4;
      if (d0 + 0 < vDim) O[(d0 + 0) * oStride3] = flashApplyOutputGate<T, float>(oReg[v].x * outputScale, outputGate, gateRowBase, d0 + 0);
      if (d0 + 1 < vDim) O[(d0 + 1) * oStride3] = flashApplyOutputGate<T, float>(oReg[v].y * outputScale, outputGate, gateRowBase, d0 + 1);
      if (d0 + 2 < vDim) O[(d0 + 2) * oStride3] = flashApplyOutputGate<T, float>(oReg[v].z * outputScale, outputGate, gateRowBase, d0 + 2);
      if (d0 + 3 < vDim) O[(d0 + 3) * oStride3] = flashApplyOutputGate<T, float>(oReg[v].w * outputScale, outputGate, gateRowBase, d0 + 3);
    }
  }
}

template <typename T, typename KV, typename B, int MAX_DIM_PER_LANE>
static void launchFusedGQAPrefill(
    const dim3 prefillGrid, const size_t prefillSmem, const cudaStream_t* stream,
    const T* query, const KV* key, const KV* value,
    const T* currentKeyWindow, const T* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq,
    const B* attnBias, T* output,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads,
    LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    GqaOutputGateParams outputGate,
    int32_t* status) {
  fusedGQAPrefillKernel<T, KV, B, MAX_DIM_PER_LANE><<<prefillGrid, GQA_PREFILL_THREADS, prefillSmem, *stream>>>(
      query, key, value,
      currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
      attnBias, output,
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      outputGate, status);
}

//////////////////////////////////////////////////////////////////////////////
// FlashAttention-2 2-Row-Per-Subwarp FP32 Prefill Kernel for headDim/valueDim <= 64
//
// Compared to fusedGQAPrefillKernel (BQ=64, BKV=32, 256 threads, 1 Q row/sub-warp):
//  - BQ=32 doubles CTA parallelism (e.g. 12 heads * 32 tiles = 384 CTAs = 3.0 CTAs/SM
//    on 128-SM GPUs instead of 192 CTAs = 1.5 CTAs/SM wave quantization).
//  - 128 threads arranged as an 8x16 2D register tile (ty=0..7 -> 4 Q rows/thread,
//    tx=0..15 -> 4 K cols/thread in Q@K^T and 4 V dims/thread in P@V):
//    each k/r step loads 1 float4 of Q/P + 1 float4 of K/V (XOR-swizzled, bank-conflict-free)
//    and issues 16 independent outer-product FFMAs with ZERO warp shuffles in Q@K^T
//    and ZERO SMEM round-trip for raw scores (online softmax runs in registers).
//  - BKV=64 keeps SMEM at 32.0 KB (sQ_T 8 KB + sKV 16 KB + sP_T 8 KB), fitting
//    3 CTAs/SM (96 KB <= 100 KB) on sm_89 and 5 CTAs/SM on sm_80 with MaxShared carveout.
//////////////////////////////////////////////////////////////////////////////
constexpr int GQA_PREFILL64_BQ = 32;
constexpr int GQA_PREFILL64_BKV = 64;
constexpr int GQA_PREFILL64_THREADS = 128;
constexpr int GQA_PREFILL64_WARPS = GQA_PREFILL64_THREADS / WARP_SIZE;

template <typename T>
static SD_DEVICE SD_INLINE void stageGqaPrefill64QTransposed(
    float* __restrict__ sQ_T, const LongType qTileStart, const LongType seqQ, const int hDim,
    const T* __restrict__ qHeadBase, const LongType qStride1, const LongType qStride3) {
  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  const int halfWarp = laneId >> 4;
  const int lane16 = laneId & 15;
  const int d0 = lane16 * 4;
  const bool fastFloat4 = std::is_same<T, float>::value && qStride3 == 1 && hDim == 64;

  for (int rBase = warpId * 2; rBase < GQA_PREFILL64_BQ; rBase += GQA_PREFILL64_WARPS * 2) {
    const int q = rBase + halfWarp;
    const LongType qIdx = qTileStart + q;
    const int col = (((q >> 2) ^ (lane16 & 7)) << 2) + (q & 3);
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qIdx < seqQ) {
      const T* rowSrc = qHeadBase + qIdx * qStride1;
      if (fastFloat4 && (reinterpret_cast<uintptr_t>(rowSrc) & 15u) == 0u) {
        val = reinterpret_cast<const float4*>(rowSrc)[lane16];
      } else {
        val = make_float4(
            (d0 + 0 < hDim) ? static_cast<float>(rowSrc[(d0 + 0) * qStride3]) : 0.0f,
            (d0 + 1 < hDim) ? static_cast<float>(rowSrc[(d0 + 1) * qStride3]) : 0.0f,
            (d0 + 2 < hDim) ? static_cast<float>(rowSrc[(d0 + 2) * qStride3]) : 0.0f,
            (d0 + 3 < hDim) ? static_cast<float>(rowSrc[(d0 + 3) * qStride3]) : 0.0f);
      }
    }
    sQ_T[(d0 + 0) * GQA_PREFILL64_BQ + col] = val.x;
    sQ_T[(d0 + 1) * GQA_PREFILL64_BQ + col] = val.y;
    sQ_T[(d0 + 2) * GQA_PREFILL64_BQ + col] = val.z;
    sQ_T[(d0 + 3) * GQA_PREFILL64_BQ + col] = val.w;
  }
}

template <typename T, typename KV>
static SD_DEVICE SD_INLINE void stageGqaPrefill64KTransposed(
    float* __restrict__ sK_T, const int rows, const LongType firstKv, const int dim,
    const KV* __restrict__ cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* __restrict__ windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  const int halfWarp = laneId >> 4;
  const int lane16 = laneId & 15;
  const int d0 = lane16 * 4;
  const bool fastCacheFloat4 = std::is_same<KV, float>::value && cacheDimStride == 1 && dim == 64;
  const bool fastWindowFloat4 = std::is_same<T, float>::value && windowDimStride == 1 && dim == 64;

  for (int rBase = warpId * 2; rBase < GQA_PREFILL64_BKV; rBase += GQA_PREFILL64_WARPS * 2) {
    const int r = rBase + halfWarp;
    const int col = (((r >> 2) ^ lane16) << 2) + (r & 3);
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r < rows) {
      const LongType kvIdx = firstKv + r;
      const LongType windowIndex = kvIdx - windowStart;
      const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
      if (fromWindow) {
        const T* rowSrc = windowBase + windowIndex * windowRowStride;
        if (fastWindowFloat4 && (reinterpret_cast<uintptr_t>(rowSrc) & 15u) == 0u) {
          val = reinterpret_cast<const float4*>(rowSrc)[lane16];
        } else {
          val = make_float4(
              (d0 + 0 < dim) ? static_cast<float>(rowSrc[(d0 + 0) * windowDimStride]) : 0.0f,
              (d0 + 1 < dim) ? static_cast<float>(rowSrc[(d0 + 1) * windowDimStride]) : 0.0f,
              (d0 + 2 < dim) ? static_cast<float>(rowSrc[(d0 + 2) * windowDimStride]) : 0.0f,
              (d0 + 3 < dim) ? static_cast<float>(rowSrc[(d0 + 3) * windowDimStride]) : 0.0f);
        }
      } else {
        const KV* rowSrc = cacheBase + kvIdx * cacheRowStride;
        if (fastCacheFloat4 && (reinterpret_cast<uintptr_t>(rowSrc) & 15u) == 0u) {
          val = reinterpret_cast<const float4*>(rowSrc)[lane16];
        } else {
          val = make_float4(
              (d0 + 0 < dim) ? static_cast<float>(rowSrc[(d0 + 0) * cacheDimStride]) : 0.0f,
              (d0 + 1 < dim) ? static_cast<float>(rowSrc[(d0 + 1) * cacheDimStride]) : 0.0f,
              (d0 + 2 < dim) ? static_cast<float>(rowSrc[(d0 + 2) * cacheDimStride]) : 0.0f,
              (d0 + 3 < dim) ? static_cast<float>(rowSrc[(d0 + 3) * cacheDimStride]) : 0.0f);
        }
      }
    }
    sK_T[(d0 + 0) * GQA_PREFILL64_BKV + col] = val.x;
    sK_T[(d0 + 1) * GQA_PREFILL64_BKV + col] = val.y;
    sK_T[(d0 + 2) * GQA_PREFILL64_BKV + col] = val.z;
    sK_T[(d0 + 3) * GQA_PREFILL64_BKV + col] = val.w;
  }
}

template <typename T, typename KV>
static SD_DEVICE SD_INLINE void stageGqaPrefill64Rows(
    float* __restrict__ sKV, const int rows, const LongType firstKv, const int dim,
    const KV* __restrict__ cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* __restrict__ windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int laneId = static_cast<int>(threadIdx.x) & 31;
  const int halfWarp = laneId >> 4;   // 0 or 1: two rows staged per warp iteration on LDG.128 fast path
  const int lane16 = laneId & 15;     // 0..15: 16 float4s = 64 floats = 1 full row

  const bool fastCacheFloat4 = std::is_same<KV, float>::value && cacheDimStride == 1 && dim == 64;
  const bool fastWindowFloat4 = std::is_same<T, float>::value && windowDimStride == 1 && dim == 64;

  if (fastCacheFloat4 && (!validWindow || fastWindowFloat4)) {
    for (int rBase = warpId * 2; rBase < rows; rBase += GQA_PREFILL64_WARPS * 2) {
      const int r = rBase + halfWarp;
      if (r < rows) {
        const LongType kvIdx = firstKv + r;
        const LongType windowIndex = kvIdx - windowStart;
        const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
        float* dst = sKV + r * 64;
        if (fromWindow) {
          const float* rowSrc = reinterpret_cast<const float*>(windowBase + windowIndex * windowRowStride);
          if ((reinterpret_cast<uintptr_t>(rowSrc) & 15u) == 0u) {
            reinterpret_cast<float4*>(dst)[lane16] = reinterpret_cast<const float4*>(rowSrc)[lane16];
          } else {
            const int d0 = lane16 * 4;
            dst[d0 + 0] = rowSrc[d0 + 0];
            dst[d0 + 1] = rowSrc[d0 + 1];
            dst[d0 + 2] = rowSrc[d0 + 2];
            dst[d0 + 3] = rowSrc[d0 + 3];
          }
        } else {
          const float* rowSrc = reinterpret_cast<const float*>(cacheBase + kvIdx * cacheRowStride);
          if ((reinterpret_cast<uintptr_t>(rowSrc) & 15u) == 0u) {
            reinterpret_cast<float4*>(dst)[lane16] = reinterpret_cast<const float4*>(rowSrc)[lane16];
          } else {
            const int d0 = lane16 * 4;
            dst[d0 + 0] = rowSrc[d0 + 0];
            dst[d0 + 1] = rowSrc[d0 + 1];
            dst[d0 + 2] = rowSrc[d0 + 2];
            dst[d0 + 3] = rowSrc[d0 + 3];
          }
        }
      }
    }
    return;
  }

  for (int r = warpId; r < rows; r += GQA_PREFILL64_WARPS) {
    const LongType kvIdx = firstKv + r;
    const LongType windowIndex = kvIdx - windowStart;
    const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
    float* dst = sKV + r * 64;
    if (fromWindow) {
      const T* rowSrc = windowBase + windowIndex * windowRowStride;
      if (windowDimStride == 1) {
#pragma unroll
        for (int d = laneId; d < 64; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[d]) : 0.0f;
        }
      } else {
#pragma unroll
        for (int d = laneId; d < 64; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[static_cast<LongType>(d) * windowDimStride]) : 0.0f;
        }
      }
    } else {
      const KV* rowSrc = cacheBase + kvIdx * cacheRowStride;
      if (cacheDimStride == 1) {
#pragma unroll
        for (int d = laneId; d < 64; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[d]) : 0.0f;
        }
      } else {
#pragma unroll
        for (int d = laneId; d < 64; d += WARP_SIZE) {
          dst[d] = (d < dim) ? static_cast<float>(rowSrc[static_cast<LongType>(d) * cacheDimStride]) : 0.0f;
        }
      }
    }
  }
}

template <typename T, typename KV, typename B>
SD_KERNEL __launch_bounds__(GQA_PREFILL64_THREADS, 3) void fusedGQAPrefillDim64Kernel(
    const T* __restrict__ query,
    const KV* __restrict__ key,
    const KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1,
    const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const GqaOutputGateParams outputGate,
    int32_t* __restrict__ status) {
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int PADDED_DIM = 64;

  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType batchIdx = static_cast<LongType>(blockIdx.y);
  const LongType qTileStart = static_cast<LongType>(blockIdx.z) * GQA_PREFILL64_BQ;
  if (batchIdx >= batch || qHead >= numQHeads || qTileStart >= seqQ) return;

  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const int ty = static_cast<int>(threadIdx.x) >> 4;     // 0..7 -> 4 Q rows/thread (32 total)
  const int tx = static_cast<int>(threadIdx.x) & 15;     // 0..15 -> 4 KV cols (Q@K^T) / 4 D cols (P@V)
  const int qi0 = ty * 4 + 0;
  const int qi1 = ty * 4 + 1;
  const int qi2 = ty * 4 + 2;
  const int qi3 = ty * 4 + 3;
  const LongType queryIdx0 = qTileStart + qi0;
  const LongType queryIdx1 = qTileStart + qi1;
  const LongType queryIdx2 = qTileStart + qi2;
  const LongType queryIdx3 = qTileStart + qi3;
  const bool validQ0 = queryIdx0 < seqQ;
  const bool validQ1 = queryIdx1 < seqQ;
  const bool validQ2 = queryIdx2 < seqQ;
  const bool validQ3 = queryIdx3 < seqQ;
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const B* biasHeadBase = (attnBias != nullptr)
      ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1)
      : nullptr;
  const B* biasRow0 = (validQ0 && biasHeadBase != nullptr) ? (biasHeadBase + queryIdx0 * biasStride2) : nullptr;
  const B* biasRow1 = (validQ1 && biasHeadBase != nullptr) ? (biasHeadBase + queryIdx1 * biasStride2) : nullptr;
  const B* biasRow2 = (validQ2 && biasHeadBase != nullptr) ? (biasHeadBase + queryIdx2 * biasStride2) : nullptr;
  const B* biasRow3 = (validQ3 && biasHeadBase != nullptr) ? (biasHeadBase + queryIdx3 * biasStride2) : nullptr;

  const KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  const KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType queryPosition0 = validQ0 ? cacheWindow.queryPosition(queryIdx0) : 0;
  const LongType queryPosition1 = validQ1 ? cacheWindow.queryPosition(queryIdx1) : 0;
  const LongType queryPosition2 = validQ2 ? cacheWindow.queryPosition(queryIdx2) : 0;
  const LongType queryPosition3 = validQ3 ? cacheWindow.queryPosition(queryIdx3) : 0;
  const LongType firstValidQ = qTileStart;
  const LongType lastValidQ = min(qTileStart + static_cast<LongType>(GQA_PREFILL64_BQ), seqQ) - 1;

  LongType blockMinKV = 0;
  LongType blockMaxKV = writtenKV;
  if (isCausal) {
    const LongType causalEnd = cacheWindow.queryPosition(lastValidQ) + 1;
    if (causalEnd < blockMaxKV) blockMaxKV = causalEnd;
  } else if (windowSize > 0) {
    const LongType bandEnd = cacheWindow.queryPosition(lastValidQ) + windowSize;
    if (bandEnd < blockMaxKV) blockMaxKV = bandEnd;
  }
  if (windowSize > 0) {
    const LongType bandStart = cacheWindow.queryPosition(firstValidQ) - windowSize + 1;
    if (bandStart > blockMinKV) blockMinKV = bandStart;
  }
  if (blockMaxKV < 0) blockMaxKV = 0;

  // Shared memory layout (32.0 KB exact):
  //   sQ_T [64, 32] :  8 KB (transposed Q tile, XOR-swizzled along Q)
  //   sKV  [64, 64] : 16 KB (reused: transposed K tile during Q@K^T, row-major V tile during P@V)
  //   sP_T [64, 32] :  8 KB (transposed softmax weights P[r, q], XOR-swizzled along Q)
  extern __shared__ char sharedMem[];
  float* sQ_T = reinterpret_cast<float*>(sharedMem);
  float* sKV = sQ_T + PADDED_DIM * GQA_PREFILL64_BQ;
  float* sP_T = sKV + GQA_PREFILL64_BKV * PADDED_DIM;

  const T* qHeadBase = query + batchIdx * qStride0 + qHead * qStride2;
  stageGqaPrefill64QTransposed<T>(sQ_T, qTileStart, seqQ, hDim, qHeadBase, qStride1, qStride3);

  float4 oReg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 oReg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 oReg2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 oReg3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked, rowSum0 = 0.0f;
  float rowMax1 = masked, rowSum1 = 0.0f;
  float rowMax2 = masked, rowSum2 = 0.0f;
  float rowMax3 = masked, rowSum3 = 0.0f;

  const LongType firstQPos = cacheWindow.queryPosition(firstValidQ);
  const bool fullBlockQ = (qTileStart + GQA_PREFILL64_BQ <= seqQ);
  const int pWriteCol = ty ^ (tx & 7);

  for (LongType kvStart = blockMinKV; kvStart < blockMaxKV; kvStart += GQA_PREFILL64_BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(GQA_PREFILL64_BKV), blockMaxKV - kvStart));

    // Step 1: Cooperatively stage transposed K tile [64, 64] into sKV (also syncs sQ_T on tile 0).
    stageGqaPrefill64KTransposed<T, KV>(sKV, tileSize, kvStart, hDim,
                                        Kbase, kStride1, kStride3,
                                        currentKBase, currentKStride1, currentKStride3,
                                        validCurrentWindow, currentStart, currentSeq);
    __syncthreads();

    // Step 2: 2D register-tiled outer-product Q @ K^T -> acc[4][4] (ZERO warp shuffles).
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
#pragma unroll 4
    for (int k = 0; k < PADDED_DIM; k++) {
      const int kGrp = k >> 2;
      const float4 qv = reinterpret_cast<const float4*>(sQ_T + k * GQA_PREFILL64_BQ)[ty ^ (kGrp & 7)];
      const float4 kv = reinterpret_cast<const float4*>(sKV + k * GQA_PREFILL64_BKV)[tx ^ kGrp];
      acc00 += qv.x * kv.x; acc01 += qv.x * kv.y; acc02 += qv.x * kv.z; acc03 += qv.x * kv.w;
      acc10 += qv.y * kv.x; acc11 += qv.y * kv.y; acc12 += qv.y * kv.z; acc13 += qv.y * kv.w;
      acc20 += qv.z * kv.x; acc21 += qv.z * kv.y; acc22 += qv.z * kv.z; acc23 += qv.z * kv.w;
      acc30 += qv.w * kv.x; acc31 += qv.w * kv.y; acc32 += qv.w * kv.z; acc33 += qv.w * kv.w;
    }

    // Step 3: Scale, optional bias, masking, and in-register online softmax across tx=0..15.
    const bool blockTileFullyUnmasked =
        fullBlockQ && (tileSize == GQA_PREFILL64_BKV) && (kvStart + GQA_PREFILL64_BKV <= writtenKV) &&
        (!isCausal || kvStart + GQA_PREFILL64_BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize);

    auto applyRowSoftmax = [&](bool validQ, LongType qPos, const B* biasRow,
                               float& s0, float& s1, float& s2, float& s3,
                               float& rowMax, float& rowSum, float4& oReg) {
      float localMax = masked;
      const int r0 = tx * 4;
      if (blockTileFullyUnmasked) {
        s0 *= scaleF; s1 *= scaleF; s2 *= scaleF; s3 *= scaleF;
        if (biasRow != nullptr) {
          const LongType k0 = kvStart + r0;
          s0 += static_cast<float>(biasRow[(k0 + 0) * biasStride3]);
          s1 += static_cast<float>(biasRow[(k0 + 1) * biasStride3]);
          s2 += static_cast<float>(biasRow[(k0 + 2) * biasStride3]);
          s3 += static_cast<float>(biasRow[(k0 + 3) * biasStride3]);
        }
        localMax = kernelspec::softmaxRowMax(softmax, s0, s1);
        localMax = kernelspec::softmaxRowMax(softmax, localMax, s2);
        localMax = kernelspec::softmaxRowMax(softmax, localMax, s3);
      } else {
        auto scoreElem = [&](int c, float& s) {
          const int r = r0 + c;
          const LongType kvIdx = kvStart + r;
          if (validQ && r < tileSize && kvIdx < writtenKV &&
              !flashWindowKeyExcluded(qPos, kvIdx, isCausal, windowSize)) {
            s *= scaleF;
            if (biasRow != nullptr) s += static_cast<float>(biasRow[kvIdx * biasStride3]);
            localMax = kernelspec::softmaxRowMax(softmax, localMax, s);
          } else {
            s = masked;
          }
        };
        scoreElem(0, s0); scoreElem(1, s1); scoreElem(2, s2); scoreElem(3, s3);
      }

      float tileMax = localMax;
      tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_xor_sync(0xffffffffu, tileMax, 8));
      tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_xor_sync(0xffffffffu, tileMax, 4));
      tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_xor_sync(0xffffffffu, tileMax, 2));
      tileMax = kernelspec::softmaxRowMax(softmax, tileMax, __shfl_xor_sync(0xffffffffu, tileMax, 1));

      const bool rowActive = validQ && (tileMax != masked);
      const kernelspec::OnlineSoftmaxFrame<float> frame = rowActive
          ? kernelspec::onlineSoftmaxFrame(softmax, rowMax, rowSum, tileMax)
          : kernelspec::OnlineSoftmaxFrame<float>{rowMax, rowSum, 1.0f};
      float tileSum = 0.0f;
      if (rowActive) {
        s0 = kernelspec::softmaxWeight(softmax, s0, frame.max);
        s1 = kernelspec::softmaxWeight(softmax, s1, frame.max);
        s2 = kernelspec::softmaxWeight(softmax, s2, frame.max);
        s3 = kernelspec::softmaxWeight(softmax, s3, frame.max);
        tileSum = (s0 + s1) + (s2 + s3);
      } else {
        s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
      }
      tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 8);
      tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 4);
      tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 2);
      tileSum += __shfl_xor_sync(0xffffffffu, tileSum, 1);

      if (rowActive) {
        const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, normalizeBeforePv);
        rowMax = frame.max;
        rowSum = blend.mass;
        if (normalizeBeforePv) {
          s0 *= blend.weightScale; s1 *= blend.weightScale;
          s2 *= blend.weightScale; s3 *= blend.weightScale;
        }
        if (blend.accumulatorWeight != 1.0f) {
          const float aw = blend.accumulatorWeight;
          oReg.x *= aw; oReg.y *= aw; oReg.z *= aw; oReg.w *= aw;
        }
      }
    };

    applyRowSoftmax(validQ0, queryPosition0, biasRow0, acc00, acc01, acc02, acc03, rowMax0, rowSum0, oReg0);
    applyRowSoftmax(validQ1, queryPosition1, biasRow1, acc10, acc11, acc12, acc13, rowMax1, rowSum1, oReg1);
    applyRowSoftmax(validQ2, queryPosition2, biasRow2, acc20, acc21, acc22, acc23, rowMax2, rowSum2, oReg2);
    applyRowSoftmax(validQ3, queryPosition3, biasRow3, acc30, acc31, acc32, acc33, rowMax3, rowSum3, oReg3);

    // Write transposed softmax weights P[r, q] into sP_T via 4 conflict-free STS.128.
    const int rBaseP = tx * 4;
    reinterpret_cast<float4*>(sP_T + (rBaseP + 0) * GQA_PREFILL64_BQ)[pWriteCol] = make_float4(acc00, acc10, acc20, acc30);
    reinterpret_cast<float4*>(sP_T + (rBaseP + 1) * GQA_PREFILL64_BQ)[pWriteCol] = make_float4(acc01, acc11, acc21, acc31);
    reinterpret_cast<float4*>(sP_T + (rBaseP + 2) * GQA_PREFILL64_BQ)[pWriteCol] = make_float4(acc02, acc12, acc22, acc32);
    reinterpret_cast<float4*>(sP_T + (rBaseP + 3) * GQA_PREFILL64_BQ)[pWriteCol] = make_float4(acc03, acc13, acc23, acc33);
    __syncthreads();

    // Step 4: Stage row-major V tile [tileSize, 64] into sKV and compute 2D outer-product P @ V.
    stageGqaPrefill64Rows<T, KV>(sKV, tileSize, kvStart, vDim,
                                 Vbase, vStride1, vStride3,
                                 currentVBase, currentVStride1, currentVStride3,
                                 validCurrentWindow, currentStart, currentSeq);
    __syncthreads();

    if (blockTileFullyUnmasked) {
#pragma unroll 4
      for (int r = 0; r < GQA_PREFILL64_BKV; r++) {
        const float4 pv = reinterpret_cast<const float4*>(sP_T + r * GQA_PREFILL64_BQ)[ty ^ ((r >> 2) & 7)];
        const float4 vv = reinterpret_cast<const float4*>(sKV + r * PADDED_DIM)[tx];
        oReg0.x += pv.x * vv.x; oReg0.y += pv.x * vv.y; oReg0.z += pv.x * vv.z; oReg0.w += pv.x * vv.w;
        oReg1.x += pv.y * vv.x; oReg1.y += pv.y * vv.y; oReg1.z += pv.y * vv.z; oReg1.w += pv.y * vv.w;
        oReg2.x += pv.z * vv.x; oReg2.y += pv.z * vv.y; oReg2.z += pv.z * vv.z; oReg2.w += pv.z * vv.w;
        oReg3.x += pv.w * vv.x; oReg3.y += pv.w * vv.y; oReg3.z += pv.w * vv.z; oReg3.w += pv.w * vv.w;
      }
    } else {
      for (int r = 0; r < tileSize; r++) {
        const float4 pv = reinterpret_cast<const float4*>(sP_T + r * GQA_PREFILL64_BQ)[ty ^ ((r >> 2) & 7)];
        if (pv.x != 0.0f || pv.y != 0.0f || pv.z != 0.0f || pv.w != 0.0f) {
          const float4 vv = reinterpret_cast<const float4*>(sKV + r * PADDED_DIM)[tx];
          if (pv.x != 0.0f) { oReg0.x += pv.x * vv.x; oReg0.y += pv.x * vv.y; oReg0.z += pv.x * vv.z; oReg0.w += pv.x * vv.w; }
          if (pv.y != 0.0f) { oReg1.x += pv.y * vv.x; oReg1.y += pv.y * vv.y; oReg1.z += pv.y * vv.z; oReg1.w += pv.y * vv.w; }
          if (pv.z != 0.0f) { oReg2.x += pv.z * vv.x; oReg2.y += pv.z * vv.y; oReg2.z += pv.z * vv.z; oReg2.w += pv.z * vv.w; }
          if (pv.w != 0.0f) { oReg3.x += pv.w * vv.x; oReg3.y += pv.w * vv.y; oReg3.z += pv.w * vv.z; oReg3.w += pv.w * vv.w; }
        }
      }
    }
    __syncthreads();
  }

  // Step 5: Finalize output scale and store to O0..O3.
  const int d0 = tx * 4;
  T* oHeadBase = output + batchIdx * oStride0 + qHead * oStride2;
  auto storeORow = [&](bool valid, LongType qIdx, float rowSum, const float4& oReg) {
    if (!valid) return;
    T* oPtr = oHeadBase + qIdx * oStride1;
    const float outputScale = kernelspec::onlineSoftmaxOutputScale(softmax, rowSum, normalizeBeforePv);
    const LongType gateRowBase = outputGate.gateDtype != 0
        ? (batchIdx * outputGate.stride0 + qIdx * outputGate.stride1 + qHead * outputGate.stride2) : 0;
    if (d0 + 0 < vDim) oPtr[(d0 + 0) * oStride3] = flashApplyOutputGate<T, float>(oReg.x * outputScale, outputGate, gateRowBase, d0 + 0);
    if (d0 + 1 < vDim) oPtr[(d0 + 1) * oStride3] = flashApplyOutputGate<T, float>(oReg.y * outputScale, outputGate, gateRowBase, d0 + 1);
    if (d0 + 2 < vDim) oPtr[(d0 + 2) * oStride3] = flashApplyOutputGate<T, float>(oReg.z * outputScale, outputGate, gateRowBase, d0 + 2);
    if (d0 + 3 < vDim) oPtr[(d0 + 3) * oStride3] = flashApplyOutputGate<T, float>(oReg.w * outputScale, outputGate, gateRowBase, d0 + 3);
  };
  storeORow(validQ0, queryIdx0, rowSum0, oReg0);
  storeORow(validQ1, queryIdx1, rowSum1, oReg1);
  storeORow(validQ2, queryIdx2, rowSum2, oReg2);
  storeORow(validQ3, queryIdx3, rowSum3, oReg3);
}

template <typename T, typename KV, typename B>
static void launchFusedGQAPrefillDim64(
    const dim3 prefillGrid, const size_t prefillSmem, const cudaStream_t* stream,
    const T* query, const KV* key, const KV* value,
    const T* currentKeyWindow, const T* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq,
    const B* attnBias, T* output,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads,
    LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    GqaOutputGateParams outputGate,
    int32_t* status) {
  static std::atomic<uint64_t> carveoutConfiguredMask{0};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    const uint64_t bit = uint64_t{1} << static_cast<unsigned int>(dev);
    if ((carveoutConfiguredMask.load(std::memory_order_relaxed) & bit) == 0u) {
      // 32.0 KB dynamic SMEM * 3 CTAs/SM = 96.0 KB, exceeding Ada/Ampere's default
      // 32-64 KB SMEM carveout and serializing 384-CTA prefill into multiple waves.
      // Requesting MaxShared (100 KB on sm_89, 164 KB on sm_80) unlocks full 3-5 CTAs/SM.
      const cudaError_t attrErr = cudaFuncSetAttribute(
          fusedGQAPrefillDim64Kernel<T, KV, B>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (attrErr != cudaSuccess &&
          !DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
        cudaGetLastError();
      }
      carveoutConfiguredMask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  fusedGQAPrefillDim64Kernel<T, KV, B><<<prefillGrid, GQA_PREFILL64_THREADS, prefillSmem, *stream>>>(
      query, key, value,
      currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
      attnBias, output,
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      outputGate, status);
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

//////////////////////////////////////////////////////////////////////////////
// FlashAttention-2 Tensor Core (sm_80+ mma.sync.aligned.m16n8k16) Prefill Kernel
// Uses FP16 or BF16 Tensor Core MMA with FP32 accumulation for both S = Q @ K^T
// and O += P @ V, keeping Q, S, online softmax, P, and O entirely in registers.
// Shared memory holds only the current K or V tile [64, PADDED_DIM + 8] (9 KB
// for D=64, 17 KB for D=128), enabling high SM occupancy (2-4 CTAs/SM).
//////////////////////////////////////////////////////////////////////////////
constexpr int GQA_MMA_BQ = 64;
constexpr int GQA_MMA_BKV = 64;
constexpr int GQA_MMA_WARPS = 4;
constexpr int GQA_MMA_THREADS = GQA_MMA_WARPS * WARP_SIZE;

template <bool UseBf16>
static SD_DEVICE SD_INLINE uint16_t mmaPackScalar(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  if constexpr (UseBf16) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
  } else {
    return __half_as_ushort(__float2half_rn(x));
  }
#else
  (void)x;
  return 0;
#endif
}

template <bool UseBf16>
static SD_DEVICE SD_INLINE uint32_t mmaPackPair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  if constexpr (UseBf16) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  } else {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  }
#else
  (void)lo;
  (void)hi;
  return 0;
#endif
}

template <bool UseBf16>
static SD_DEVICE SD_INLINE void mmaM16N8K16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  if constexpr (UseBf16) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
  }
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

static SD_DEVICE SD_INLINE int mmaSwizzleChunk(int row, int chunk) {
  return chunk ^ (row & 7);
}

static SD_DEVICE SD_INLINE void cpAsyncCg16(void* smemDst, const void* gmemSrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemDst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmemSrc));
#else
  (void)smemDst;
  (void)gmemSrc;
#endif
}

static SD_DEVICE SD_INLINE void cpAsyncCommitGroup() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static SD_DEVICE SD_INLINE void cpAsyncWaitGroup() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static SD_DEVICE SD_INLINE void ldmatrixX4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)smemPtr;
  r0 = r1 = r2 = r3 = 0;
#endif
}

static SD_DEVICE SD_INLINE void ldmatrixX4Trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)smemPtr;
  r0 = r1 = r2 = r3 = 0;
#endif
}

#ifdef SD_FLASH_ATTENTION_GQA_TU

template <typename T, typename KV, bool UseBf16, int PADDED_DIM, int BKV = GQA_MMA_BKV, int THREADS = GQA_MMA_THREADS>
static SD_DEVICE SD_INLINE void stageGqaMmaRowsSwizzled(
    uint16_t* __restrict__ sTile, const int tileSize, const LongType firstKv, const int dim,
    const KV* __restrict__ cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* __restrict__ windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  constexpr int CHUNKS_PER_ROW = PADDED_DIM / 8;  // 8 for D=64, 16 for D=128, 32 for D=256
  constexpr int TOTAL_CHUNKS = BKV * CHUNKS_PER_ROW;
  constexpr bool directKvCopy =
      (std::is_same<KV, float16>::value && !UseBf16) ||
      (std::is_same<KV, bfloat16>::value && UseBf16);
  constexpr bool directWindowCopy =
      (std::is_same<T, float16>::value && !UseBf16) ||
      (std::is_same<T, bfloat16>::value && UseBf16);
  const bool fastAlignedCache =
      directKvCopy && (cacheDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(cacheBase) & 15u) == 0) &&
      (((static_cast<size_t>(cacheRowStride) * sizeof(KV)) & 15u) == 0);
  const bool fastAlignedWindow =
      validWindow && directWindowCopy && (windowDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(windowBase) & 15u) == 0) &&
      (((static_cast<size_t>(windowRowStride) * sizeof(T)) & 15u) == 0);
  const bool fastAlignedFloatCache =
      std::is_same<KV, float>::value && (cacheDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(cacheBase) & 15u) == 0) &&
      (((static_cast<size_t>(cacheRowStride) * sizeof(KV)) & 15u) == 0);
  const bool fastAlignedFloatWindow =
      validWindow && std::is_same<T, float>::value && (windowDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(windowBase) & 15u) == 0) &&
      (((static_cast<size_t>(windowRowStride) * sizeof(T)) & 15u) == 0);

  if constexpr ((THREADS % CHUNKS_PER_ROW) == 0 && (BKV % (THREADS / CHUNKS_PER_ROW)) == 0) {
    if (tileSize == BKV) {
      constexpr int ROW_STEP = THREADS / CHUNKS_PER_ROW;
      const int c = static_cast<int>(threadIdx.x) & (CHUNKS_PER_ROW - 1);
      const int r0 = static_cast<int>(threadIdx.x) / CHUNKS_PER_ROW;
      if (fastAlignedCache &&
          (!validWindow || (firstKv + BKV <= windowStart) || (firstKv >= windowStart + windowSeq))) {
        const KV* srcRow = cacheBase + (firstKv + r0) * cacheRowStride + c * 8;
        const LongType srcStep = static_cast<LongType>(ROW_STEP) * cacheRowStride;
#pragma unroll
        for (int r = r0; r < BKV; r += ROW_STEP) {
          cpAsyncCg16(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8, srcRow);
          srcRow += srcStep;
        }
        return;
      }
      if (fastAlignedWindow &&
          (firstKv >= windowStart) && (firstKv + BKV <= windowStart + windowSeq)) {
        const T* srcRow = windowBase + (firstKv - windowStart + r0) * windowRowStride + c * 8;
        const LongType srcStep = static_cast<LongType>(ROW_STEP) * windowRowStride;
#pragma unroll
        for (int r = r0; r < BKV; r += ROW_STEP) {
          cpAsyncCg16(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8, srcRow);
          srcRow += srcStep;
        }
        return;
      }
      if constexpr (std::is_same<KV, float>::value) {
        if (fastAlignedFloatCache &&
            (!validWindow || (firstKv + BKV <= windowStart) || (firstKv >= windowStart + windowSeq))) {
          const float* srcRow = reinterpret_cast<const float*>(cacheBase + (firstKv + r0) * cacheRowStride + c * 8);
          const LongType srcStep = static_cast<LongType>(ROW_STEP) * cacheRowStride;
#pragma unroll
          for (int r = r0; r < BKV; r += ROW_STEP) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(srcRow));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(srcRow + 4));
            *reinterpret_cast<uint4*>(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8) = make_uint4(
                mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
            srcRow += srcStep;
          }
          return;
        }
      }
      if constexpr (std::is_same<T, float>::value) {
        if (fastAlignedFloatWindow &&
            (firstKv >= windowStart) && (firstKv + BKV <= windowStart + windowSeq)) {
          const float* srcRow = reinterpret_cast<const float*>(windowBase + (firstKv - windowStart + r0) * windowRowStride + c * 8);
          const LongType srcStep = static_cast<LongType>(ROW_STEP) * windowRowStride;
#pragma unroll
          for (int r = r0; r < BKV; r += ROW_STEP) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(srcRow));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(srcRow + 4));
            *reinterpret_cast<uint4*>(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8) = make_uint4(
                mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
            srcRow += srcStep;
          }
          return;
        }
      }
    }
  }

  for (int idx = static_cast<int>(threadIdx.x); idx < TOTAL_CHUNKS; idx += THREADS) {
    const int r = idx / CHUNKS_PER_ROW;
    const int c = idx - r * CHUNKS_PER_ROW;
    const int swizzledC = mmaSwizzleChunk(r, c);
    uint16_t* dstChunk = sTile + r * PADDED_DIM + swizzledC * 8;
    if (r >= tileSize) {
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const LongType kvIdx = firstKv + r;
    const LongType windowIndex = kvIdx - windowStart;
    const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
    if (!fromWindow && fastAlignedCache) {
      const KV* srcChunk = cacheBase + kvIdx * cacheRowStride + c * 8;
      cpAsyncCg16(dstChunk, srcChunk);
      continue;
    }
    if (fromWindow && fastAlignedWindow) {
      const T* srcChunk = windowBase + windowIndex * windowRowStride + c * 8;
      cpAsyncCg16(dstChunk, srcChunk);
      continue;
    }
    const int dBase = c * 8;
    if (fromWindow) {
      const T* rowSrc = windowBase + windowIndex * windowRowStride;
      if (windowDimStride == 1 && dBase + 8 <= dim) {
        if constexpr (std::is_same<T, float>::value) {
          if ((reinterpret_cast<uintptr_t>(rowSrc + dBase) & 15u) == 0) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase + 4));
            *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
                mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
            continue;
          }
        }
        const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
        const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
        const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
        const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
        *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = dBase + k;
          dstChunk[k] = (d < dim)
              ? mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * windowDimStride]))
              : 0;
        }
      }
    } else {
      const KV* rowSrc = cacheBase + kvIdx * cacheRowStride;
      if (cacheDimStride == 1 && dBase + 8 <= dim) {
        if constexpr (directKvCopy) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + dBase + k);
          }
        } else {
          if constexpr (std::is_same<KV, float>::value) {
            if ((reinterpret_cast<uintptr_t>(rowSrc + dBase) & 15u) == 0) {
              const float4 v0 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase));
              const float4 v1 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase + 4));
              *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
                  mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                  mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
              continue;
            }
          }
          const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
          const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
          const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
          const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
          *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = dBase + k;
          if (d < dim) {
            if constexpr (directKvCopy) {
              dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + static_cast<LongType>(d) * cacheDimStride);
            } else {
              dstChunk[k] = mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * cacheDimStride]));
            }
          } else {
            dstChunk[k] = 0;
          }
        }
      }
    }
  }
}

// Round 185b: Compact QSA sparse block helpers for MultiQ MMA split-KV decode kernels.
// Supports seqQ in [1..8], arbitrary topK/blockSize C, and mixed dense (-2) / sparse rows
// across block boundaries via a CTA-shared 1-thread k-way merge (zero local register arrays,
// ~256 B static SMEM, zero overhead when all rows have spRow[0] == -2).
template <int BKV>
struct GqaMultiQSparseState {
  int32_t tileKv[BKV];
  uint8_t tileMask[BKV];
  int32_t mergePos[8];
  int32_t curBlk;
  int32_t curInBlk;
  uint8_t curMask;
  int32_t tailCur;
  LongType selToks;
  LongType totalToks;
  LongType minTailStart;
  LongType splitStart;
  LongType splitEnd;
  int32_t active;  // 0 = dense fast path, 1 = sparse active, -1 = empty sparse split
};

SD_DEVICE SD_INLINE int32_t gqaMultiQSparsePeekBlk(
    const int32_t* __restrict__ spBatch, const LongType topK, const int C,
    const AttentionCacheWindow& cacheWindow, const int q, const int32_t p) {
  const int32_t* row = spBatch + static_cast<LongType>(q) * topK;
  const LongType qPos = cacheWindow.queryPosition(static_cast<LongType>(q));
  const LongType tailBlk = (qPos >= 0) ? ((qPos + 1) / static_cast<LongType>(C)) : static_cast<LongType>(0);
  if (row[0] == -2) {
    return (static_cast<LongType>(p) < tailBlk) ? p : 0x7FFFFFFF;
  }
  if (static_cast<LongType>(p) >= topK) return 0x7FFFFFFF;
  const int32_t b = row[p];
  return (b >= 0 && static_cast<LongType>(b) < tailBlk) ? b : 0x7FFFFFFF;
}

template <int BKV>
static SD_DEVICE SD_INLINE void gqaMultiQSparseInit(
    GqaMultiQSparseState<BKV>& st,
    const GqaSparseBlockParams& sparseParams,
    const LongType batchIdx, const int Q,
    const AttentionCacheWindow& cacheWindow,
    const LongType firstQueryPos, const LongType lastQueryPos,
    const int splitIdx, const int numSplits) {
  if (sparseParams.blocks == nullptr || sparseParams.topK <= 0 || sparseParams.blockSize <= 0 || Q > 8) {
    st.active = 0;
    return;
  }
  const LongType topK = sparseParams.topK;
  const int C = sparseParams.blockSize;
  const int32_t* spBatch = sparseParams.blocks + batchIdx * static_cast<LongType>(Q) * topK;
  bool anySparse = false;
  for (int q = 0; q < Q; ++q) {
    if (spBatch[static_cast<LongType>(q) * topK] != -2) {
      anySparse = true;
      break;
    }
  }
  if (!anySparse) {
    st.active = 0;
    return;
  }
  // Pass 1: count unique blocks U across all Q query rows
  for (int q = 0; q < Q; ++q) st.mergePos[q] = 0;
  LongType U = 0;
  while (true) {
    int32_t minBlk = 0x7FFFFFFF;
    for (int q = 0; q < Q; ++q) {
      const int32_t b = gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]);
      if (b < minBlk) minBlk = b;
    }
    if (minBlk == 0x7FFFFFFF) break;
    for (int q = 0; q < Q; ++q) {
      if (gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]) == minBlk) {
        st.mergePos[q]++;
      }
    }
    U++;
  }
  st.selToks = U * static_cast<LongType>(C);
  const LongType minTailStart = (firstQueryPos >= 0)
      ? (((firstQueryPos + 1) / static_cast<LongType>(C)) * static_cast<LongType>(C))
      : static_cast<LongType>(0);
  const LongType tailLen = (lastQueryPos >= minTailStart) ? (lastQueryPos - minTailStart + 1) : static_cast<LongType>(0);
  st.minTailStart = minTailStart;
  st.totalToks = st.selToks + tailLen;
  const LongType rawPer = (st.totalToks + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType per = rawPer < static_cast<LongType>(BKV) ? static_cast<LongType>(BKV) : rawPer;
  st.splitStart = static_cast<LongType>(splitIdx) * per;
  st.splitEnd = (st.splitStart + per < st.totalToks) ? (st.splitStart + per) : st.totalToks;
  if (st.splitStart >= st.splitEnd) {
    st.active = -1;
    return;
  }
  // Pass 2: fast-forward merge cursors to splitStart
  for (int q = 0; q < Q; ++q) st.mergePos[q] = 0;
  const LongType skipBlks = (st.splitStart < st.selToks)
      ? (st.splitStart / static_cast<LongType>(C))
      : U;
  for (LongType bi = 0; bi < skipBlks; ++bi) {
    int32_t minBlk = 0x7FFFFFFF;
    for (int q = 0; q < Q; ++q) {
      const int32_t b = gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]);
      if (b < minBlk) minBlk = b;
    }
    if (minBlk == 0x7FFFFFFF) break;
    for (int q = 0; q < Q; ++q) {
      if (gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]) == minBlk) {
        st.mergePos[q]++;
      }
    }
  }
  if (st.splitStart < st.selToks) {
    const int32_t rem = static_cast<int32_t>(st.splitStart % static_cast<LongType>(C));
    if (rem != 0) {
      int32_t minBlk = 0x7FFFFFFF;
      for (int q = 0; q < Q; ++q) {
        const int32_t b = gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]);
        if (b < minBlk) minBlk = b;
      }
      uint8_t m = 0u;
      if (minBlk != 0x7FFFFFFF) {
        for (int q = 0; q < Q; ++q) {
          if (gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]) == minBlk) {
            m |= static_cast<uint8_t>(1u << q);
            st.mergePos[q]++;
          }
        }
      }
      st.curBlk = (minBlk != 0x7FFFFFFF) ? minBlk : -1;
      st.curMask = m;
      st.curInBlk = rem;
    } else {
      st.curBlk = -1;
      st.curMask = 0u;
      st.curInBlk = 0;
    }
    st.tailCur = 0;
  } else {
    st.curBlk = -1;
    st.curMask = 0u;
    st.curInBlk = 0;
    st.tailCur = static_cast<int32_t>(st.splitStart - st.selToks);
  }
  st.active = 1;
}

template <int BKV>
static SD_DEVICE SD_INLINE void gqaMultiQSparseFillTile(
    GqaMultiQSparseState<BKV>& st,
    const GqaSparseBlockParams& sparseParams,
    const LongType batchIdx, const int Q,
    const AttentionCacheWindow& cacheWindow,
    const LongType writtenKV,
    const LongType spOff, const int tileSize) {
  const LongType topK = sparseParams.topK;
  const int C = sparseParams.blockSize;
  const int32_t* spBatch = sparseParams.blocks + batchIdx * static_cast<LongType>(Q) * topK;
  for (int t = 0; t < tileSize; ++t) {
    const LongType sIdx = spOff + static_cast<LongType>(t);
    if (sIdx < st.selToks) {
      if (st.curInBlk == 0 || st.curBlk < 0) {
        int32_t minBlk = 0x7FFFFFFF;
        for (int q = 0; q < Q; ++q) {
          const int32_t b = gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]);
          if (b < minBlk) minBlk = b;
        }
        uint8_t m = 0u;
        if (minBlk != 0x7FFFFFFF) {
          for (int q = 0; q < Q; ++q) {
            if (gqaMultiQSparsePeekBlk(spBatch, topK, C, cacheWindow, q, st.mergePos[q]) == minBlk) {
              m |= static_cast<uint8_t>(1u << q);
              st.mergePos[q]++;
            }
          }
          st.curBlk = minBlk;
          st.curMask = m;
          st.curInBlk = 0;
        } else {
          st.curBlk = -1;
          st.curMask = 0u;
        }
      }
      if (st.curBlk >= 0) {
        const LongType kvIdx = static_cast<LongType>(st.curBlk) * static_cast<LongType>(C) +
                               static_cast<LongType>(st.curInBlk);
        st.tileKv[t] = (kvIdx >= 0 && kvIdx < writtenKV) ? static_cast<int32_t>(kvIdx) : -1;
        st.tileMask[t] = (kvIdx >= 0 && kvIdx < writtenKV) ? st.curMask : 0u;
      } else {
        st.tileKv[t] = -1;
        st.tileMask[t] = 0u;
      }
      st.curInBlk++;
      if (st.curInBlk >= C) {
        st.curInBlk = 0;
        st.curBlk = -1;
      }
    } else {
      const LongType kvIdx = st.minTailStart + static_cast<LongType>(st.tailCur++);
      uint8_t m = 0u;
      if (kvIdx >= 0 && kvIdx < writtenKV) {
        for (int q = 0; q < Q; ++q) {
          const LongType qPos = cacheWindow.queryPosition(static_cast<LongType>(q));
          const LongType tStart = (qPos >= 0)
              ? (((qPos + 1) / static_cast<LongType>(C)) * static_cast<LongType>(C))
              : static_cast<LongType>(0);
          if (kvIdx >= tStart && kvIdx <= qPos) {
            m |= static_cast<uint8_t>(1u << q);
          }
        }
      }
      st.tileKv[t] = (kvIdx >= 0 && kvIdx < writtenKV) ? static_cast<int32_t>(kvIdx) : -1;
      st.tileMask[t] = m;
    }
  }
}

template <typename T, typename KV, bool UseBf16, int PADDED_DIM, int BKV = GQA_MMA_BKV, int THREADS = GQA_MMA_THREADS>
static SD_DEVICE SD_INLINE void stageGqaMmaSparseRowsSwizzled(
    uint16_t* __restrict__ sTile, const int tileSize, const int32_t* __restrict__ tileKv,
    const LongType writtenKV, const int dim,
    const KV* __restrict__ cacheBase, const LongType cacheRowStride, const LongType cacheDimStride,
    const T* __restrict__ windowBase, const LongType windowRowStride, const LongType windowDimStride,
    const bool validWindow, const LongType windowStart, const LongType windowSeq) {
  constexpr int CHUNKS_PER_ROW = PADDED_DIM / 8;
  constexpr int TOTAL_CHUNKS = BKV * CHUNKS_PER_ROW;
  constexpr bool directKvCopy =
      (std::is_same<KV, float16>::value && !UseBf16) ||
      (std::is_same<KV, bfloat16>::value && UseBf16);
  constexpr bool directWindowCopy =
      (std::is_same<T, float16>::value && !UseBf16) ||
      (std::is_same<T, bfloat16>::value && UseBf16);
  const bool fastAlignedCache =
      directKvCopy && (cacheDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(cacheBase) & 15u) == 0) &&
      (((static_cast<size_t>(cacheRowStride) * sizeof(KV)) & 15u) == 0);
  const bool fastAlignedWindow =
      validWindow && directWindowCopy && (windowDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(windowBase) & 15u) == 0) &&
      (((static_cast<size_t>(windowRowStride) * sizeof(T)) & 15u) == 0);
  for (int idx = static_cast<int>(threadIdx.x); idx < TOTAL_CHUNKS; idx += THREADS) {
    const int r = idx / CHUNKS_PER_ROW;
    const int c = idx - r * CHUNKS_PER_ROW;
    uint16_t* dstChunk = sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8;
    const LongType kvIdx = (r < tileSize) ? static_cast<LongType>(tileKv[r]) : static_cast<LongType>(-1);
    if (kvIdx < 0 || kvIdx >= writtenKV) {
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const LongType windowIndex = kvIdx - windowStart;
    const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
    if (!fromWindow && fastAlignedCache) {
      cpAsyncCg16(dstChunk, cacheBase + kvIdx * cacheRowStride + c * 8);
      continue;
    }
    if (fromWindow && fastAlignedWindow) {
      cpAsyncCg16(dstChunk, windowBase + windowIndex * windowRowStride + c * 8);
      continue;
    }
    const int dBase = c * 8;
    if (fromWindow) {
      const T* rowSrc = windowBase + windowIndex * windowRowStride;
      if (windowDimStride == 1 && dBase + 8 <= dim) {
        const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
        const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
        const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
        const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
        *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = dBase + k;
          dstChunk[k] = (d < dim)
              ? mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * windowDimStride]))
              : 0;
        }
      }
    } else {
      const KV* rowSrc = cacheBase + kvIdx * cacheRowStride;
      if (cacheDimStride == 1 && dBase + 8 <= dim) {
        if constexpr (directKvCopy) {
#pragma unroll
          for (int k = 0; k < 8; ++k) dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + dBase + k);
        } else {
          const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
          const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
          const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
          const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
          *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = dBase + k;
          dstChunk[k] = (d < dim)
              ? mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * cacheDimStride]))
              : 0;
        }
      }
    }
  }
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

template <typename T, bool UseBf16, int PADDED_DIM, int BQ = GQA_MMA_BQ, int THREADS = GQA_MMA_THREADS>
static SD_DEVICE SD_INLINE void stageGqaMmaQSwizzled(
    uint16_t* __restrict__ sQ, const int tileRows, const LongType firstQ, const int dim,
    const T* __restrict__ qBase, const LongType qRowStride, const LongType qDimStride) {
  constexpr int CHUNKS_PER_ROW = PADDED_DIM / 8;
  constexpr int TOTAL_CHUNKS = BQ * CHUNKS_PER_ROW;
  constexpr bool directQCopy =
      (std::is_same<T, float16>::value && !UseBf16) ||
      (std::is_same<T, bfloat16>::value && UseBf16);
  const bool fastAlignedQ =
      directQCopy && (qDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(qBase) & 15u) == 0) &&
      (((static_cast<size_t>(qRowStride) * sizeof(T)) & 15u) == 0);

  for (int idx = static_cast<int>(threadIdx.x); idx < TOTAL_CHUNKS; idx += THREADS) {
    const int r = idx / CHUNKS_PER_ROW;
    const int c = idx - r * CHUNKS_PER_ROW;
    const int swizzledC = mmaSwizzleChunk(r, c);
    uint16_t* dstChunk = sQ + r * PADDED_DIM + swizzledC * 8;
    if (r >= tileRows) {
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const LongType qRow = firstQ + r;
    if (fastAlignedQ) {
      const T* srcChunk = qBase + qRow * qRowStride + c * 8;
      cpAsyncCg16(dstChunk, srcChunk);
      continue;
    }
    const int dBase = c * 8;
    const T* rowSrc = qBase + qRow * qRowStride;
    if (qDimStride == 1 && dBase + 8 <= dim) {
      if constexpr (directQCopy) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + dBase + k);
        }
      } else {
        if constexpr (std::is_same<T, float>::value) {
          if ((reinterpret_cast<uintptr_t>(rowSrc + dBase) & 15u) == 0) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(rowSrc + dBase + 4));
            *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
                mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
            continue;
          }
        }
        const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
        const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
        const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
        const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
        *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = dBase + k;
        if (d < dim) {
          if constexpr (directQCopy) {
            dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + static_cast<LongType>(d) * qDimStride);
          } else {
            dstChunk[k] = mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * qDimStride]));
          }
        } else {
          dstChunk[k] = 0;
        }
      }
    }
  }
}

#ifdef SD_FLASH_ATTENTION_GQA_TU

template <typename T, typename KV, typename B, bool UseBf16, int D_TILES, int BKV = GQA_MMA_BKV, int MinBlocksPerSm = 2, int WARPS = GQA_MMA_WARPS>
SD_KERNEL __launch_bounds__(WARPS * WARP_SIZE, MinBlocksPerSm) void fusedGQAPrefillMmaKernel(
    const T* __restrict__ query,
    const KV* __restrict__ key,
    const KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1,
    const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const GqaOutputGateParams outputGate,
    const GqaSparseBlockParams sparseParams,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int THREADS = WARPS * WARP_SIZE;
  constexpr int BQ = WARPS * 16;
  constexpr int PADDED_DIM = D_TILES * 16;
  constexpr int O_NTILES = D_TILES * 2;
  constexpr int S_NTILES = BKV / 8;
  constexpr int P_KTILES = BKV / 16;
  static_assert((BKV % 16) == 0 && (S_NTILES % 2) == 0, "fusedGQAPrefillMmaKernel: BKV must be a multiple of 16");

  // Grid order: (qTile * headsPerKvHead + qHeadInGroup, kvHead, batch) so all CTAs
  // sharing a KV head execute consecutively and keep that KV head resident in L2.
  // Reverse Q-tile order for causal prefill so longest causal tiles launch first and
  // shortest tiles land in the tail wave (eliminates tail-wave bubble on 48-SM GPUs).
  const LongType kvHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  LongType qTileIdx = static_cast<LongType>(blockIdx.x) / headsPerKvHead;
  const LongType qHeadInGroup = static_cast<LongType>(blockIdx.x) - qTileIdx * headsPerKvHead;
  if (isCausal) {
    const LongType numQTiles = (seqQ + BQ - 1) / BQ;
    if (qTileIdx < numQTiles) qTileIdx = numQTiles - 1 - qTileIdx;
  }
  const LongType qHead = kvHead * headsPerKvHead + qHeadInGroup;
  const LongType qTileStart = qTileIdx * BQ;
  if (batchIdx >= batch || kvHead >= numKvHeads || qHead >= numQHeads || qTileStart >= seqQ) return;

  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;

  const LongType q0 = qTileStart + static_cast<LongType>(warpId * 16 + groupID);
  const LongType q1 = q0 + 8;
  const bool validQ0 = q0 < seqQ;
  const bool validQ1 = q1 < seqQ;
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  const KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType firstValidQ = qTileStart;
  const LongType lastValidQ = min(qTileStart + static_cast<LongType>(BQ), seqQ) - 1;

  LongType blockMinKV = 0;
  LongType blockMaxKV = writtenKV;
  if (isCausal) {
    const LongType causalEnd = cacheWindow.queryPosition(lastValidQ) + 1;
    if (causalEnd < blockMaxKV) blockMaxKV = causalEnd;
  } else if (windowSize > 0) {
    const LongType bandEnd = cacheWindow.queryPosition(lastValidQ) + windowSize;
    if (bandEnd < blockMaxKV) blockMaxKV = bandEnd;
  }
  if (windowSize > 0) {
    const LongType bandStart = cacheWindow.queryPosition(firstValidQ) - windowSize + 1;
    if (bandStart > blockMinKV) blockMinKV = bandStart;
  }
  if (blockMaxKV < 0) blockMaxKV = 0;

  // For D_TILES >= 16 (headDim=256), staging Q in SMEM drops the 64-register qReg[16][4] array
  // (zero local spills). For 8-warp BKV=32 (96 KB opt-in: 64 KB sQ + 16 KB sK + 16 KB sV),
  // keep sK and sV separate so K[next] overlaps P@V and V[curr] overlaps Q@K^T + softmax.
  constexpr bool kStageQInSmem = (D_TILES >= 16);
  constexpr bool kSeparateKv = !kStageQInSmem || (D_TILES == 16 && BKV == 32 && WARPS == 8);
  extern __shared__ char sharedMem[];
  uint16_t* sQ = kStageQInSmem ? reinterpret_cast<uint16_t*>(sharedMem) : nullptr;
  uint16_t* sK = kStageQInSmem ? (sQ + BQ * PADDED_DIM) : reinterpret_cast<uint16_t*>(sharedMem);
  uint16_t* sV = kSeparateKv ? (sK + BKV * PADDED_DIM) : sK;
  uint32_t* sTileBitmap = reinterpret_cast<uint32_t*>(sV + BKV * PADDED_DIM);
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  // Preload Q rows for this tile: into SMEM (for D=256) or directly into MMA A-fragment registers.
  uint32_t qReg[kStageQInSmem ? 1 : D_TILES][4];
  if constexpr (kStageQInSmem) {
    const int tileQRows = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
    const T* Qbase = query + batchIdx * qStride0 + qHead * qStride2;
    stageGqaMmaQSwizzled<T, UseBf16, PADDED_DIM, BQ, THREADS>(
        sQ, tileQRows, qTileStart, hDim, Qbase, qStride1, qStride3);
    cpAsyncCommitGroup();
    cpAsyncWaitGroup<0>();
    __syncthreads();
  } else {
    const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + q0 * qStride1 + qHead * qStride2) : nullptr;
    const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + q1 * qStride1 + qHead * qStride2) : nullptr;
#pragma unroll
    for (int kt = 0; kt < D_TILES; ++kt) {
      const int cLo = kt * 16 + tid * 2;
      const int cHi = cLo + 8;
      const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
      const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
      const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
      const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
      const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
      const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
      const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
      const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
      qReg[kt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
      qReg[kt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
      qReg[kt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
      qReg[kt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
    }
  }

  float oAcc[O_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < O_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;

  const bool fullBlockQ = (qTileStart + BQ) <= seqQ;
  const LongType firstQPos = cacheWindow.queryPosition(firstValidQ);

  // Round 185: Compact QSA sparse block iteration via 1 KB CTA tile bitmap + __shared__ cursor state
  // (keeps ALL sparse loop metadata out of live registers so D=256 WARPS=8 stays 100% STACK:0!).
  // Thread 0 exclusively owns cursor state (sSpNextWin/sSpWordIdx/sSpWordBits) and publishes
  // immutable-between-barriers sSpAction (0=DONE, 1=FILL_WINDOW, 2=HAVE_TILE) + broadcast fields
  // before __syncthreads() so every CTA barrier is 100% race-free and uniform across all warps.
  const bool hasSparseInput = (sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0);
  const int tileQRowsAll = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
  __shared__ int sAnySparseRow;
  __shared__ LongType sSpNextWin;
  __shared__ LongType sSpCurWin;
  __shared__ LongType sSpWinEnd;
  __shared__ LongType sSpKvStart;
  __shared__ int sSpWinWords;
  __shared__ int sSpWordIdx;
  __shared__ uint32_t sSpWordBits;
  __shared__ int sSpAction;
  __shared__ int32_t sSpPtr[BQ];
  if (hasSparseInput) {
    if (threadIdx.x == 0) {
      sAnySparseRow = 0;
      sSpNextWin = 0;
      sSpCurWin = 0;
      sSpWinEnd = 0;
      sSpWinWords = 0;
      sSpWordIdx = 0;
      sSpWordBits = 0u;
      sSpAction = 0;
    }
    for (int qr = static_cast<int>(threadIdx.x); qr < BQ; qr += THREADS) {
      sSpPtr[qr] = 0;
    }
    __syncthreads();
    for (int qr = static_cast<int>(threadIdx.x); qr < tileQRowsAll; qr += THREADS) {
      const LongType qIdx = qTileStart + qr;
      if (sparseParams.blocks[(batchIdx * seqQ + qIdx) * sparseParams.topK] != -2) {
        sAnySparseRow = 1;
      }
    }
    __syncthreads();
  }
  const bool activeSparse = hasSparseInput && (sAnySparseRow != 0);

  const bool usePrefetchK = kSeparateKv && (attnBias == nullptr) && !activeSparse;
  if constexpr (kSeparateKv) {
    if (usePrefetchK && blockMinKV < blockMaxKV) {
      const int firstTileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - blockMinKV));
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sK, firstTileSize, blockMinKV, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }
  }

  LongType kvStart = blockMinKV;
  while (true) {
    if (activeSparse) {
      const LongType totalKvTiles = (blockMaxKV > blockMinKV) ? ((blockMaxKV - blockMinKV + BKV - 1) / BKV) : 0;
      while (true) {
        if (threadIdx.x == 0) {
          uint32_t wb = sSpWordBits;
          while (wb == 0u && sSpWordIdx < sSpWinWords) {
            wb = sTileBitmap[sSpWordIdx++];
          }
          if (wb != 0u) {
            const int bit = __ffs(wb) - 1;
            sSpWordBits = wb & (wb - 1u);
            const LongType relTile = sSpCurWin + static_cast<LongType>(sSpWordIdx - 1) * 32LL + bit;
            sSpKvStart = blockMinKV + relTile * BKV;
            sSpAction = 2;
          } else if (sSpNextWin < totalKvTiles) {
            sSpCurWin = sSpNextWin;
            const LongType winCand = sSpCurWin + static_cast<LongType>(GQA_SPARSE_BITMAP_WORDS) * static_cast<LongType>(32);
            const LongType winEndTile = (winCand < totalKvTiles) ? winCand : totalKvTiles;
            sSpNextWin = winEndTile;
            sSpWinEnd = winEndTile;
            sSpWinWords = static_cast<int>((winEndTile - sSpCurWin + 31LL) / 32LL);
            sSpWordIdx = 0;
            sSpWordBits = 0u;
            sSpAction = 1;
          } else {
            sSpWordBits = 0u;
            sSpKvStart = -1;
            sSpAction = 0;
          }
        }
        __syncthreads();
        const int action = sSpAction;
        if (action == 2) {
          kvStart = sSpKvStart;
          break;
        }
        if (action == 0) {
          kvStart = -1;
          break;
        }
        const LongType curWin = sSpCurWin;
        const LongType winEndTile = sSpWinEnd;
        const int winWords = sSpWinWords;
        const LongType spTopK = sparseParams.topK;
        const int spBlockSize = sparseParams.blockSize;
        for (int w = static_cast<int>(threadIdx.x); w < winWords; w += THREADS) {
          sTileBitmap[w] = 0u;
        }
        __syncthreads();
        const LongType totalChecks = static_cast<LongType>(tileQRowsAll) * spTopK;
        for (LongType idx = static_cast<LongType>(threadIdx.x); idx < totalChecks; idx += THREADS) {
          const int qr = static_cast<int>(idx / spTopK);
          const LongType j = idx - static_cast<LongType>(qr) * spTopK;
          const LongType qIdx = qTileStart + qr;
          const int32_t* qSpRow = sparseParams.blocks + (batchIdx * seqQ + qIdx) * spTopK;
          if (qSpRow[0] == -2) continue;
          const int32_t blk = qSpRow[j];
          if (blk < 0) continue;
          const LongType kvLo = static_cast<LongType>(blk) * spBlockSize;
          const LongType kvHi = kvLo + spBlockSize - 1;
          if (kvHi < blockMinKV || kvLo >= blockMaxKV) continue;
          const LongType tLo = (max(kvLo, blockMinKV) - blockMinKV) / BKV;
          const LongType tHi = (min(kvHi, blockMaxKV - 1) - blockMinKV) / BKV;
          for (LongType t = tLo; t <= tHi; ++t) {
            if (t >= curWin && t < winEndTile) {
              const int rel = static_cast<int>(t - curWin);
              atomicOr(&sTileBitmap[rel >> 5], 1u << (rel & 31));
            }
          }
        }
        for (int qr = static_cast<int>(threadIdx.x); qr < tileQRowsAll; qr += THREADS) {
          const LongType qIdx = qTileStart + qr;
          const LongType qPos = cacheWindow.queryPosition(qIdx);
          if (qPos < blockMinKV) continue;
          const int32_t* qSpRow = sparseParams.blocks + (batchIdx * seqQ + qIdx) * spTopK;
          const LongType kvLo = (qSpRow[0] == -2)
              ? blockMinKV
              : max(blockMinKV, ((qPos + 1) / spBlockSize) * spBlockSize);
          const LongType kvHi = min(qPos, blockMaxKV - 1);
          if (kvLo <= kvHi) {
            const LongType tLo = max(curWin, (kvLo - blockMinKV) / BKV);
            const LongType tHi = min(winEndTile - 1, (kvHi - blockMinKV) / BKV);
            for (LongType t = tLo; t <= tHi; ++t) {
              const int rel = static_cast<int>(t - curWin);
              atomicOr(&sTileBitmap[rel >> 5], 1u << (rel & 31));
            }
          }
        }
        __syncthreads();
      }
      if (kvStart < 0 || kvStart >= blockMaxKV) break;
    } else {
      if (kvStart >= blockMaxKV) break;
    }
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - kvStart));
    const bool hasNext = (!activeSparse) && (kvStart + BKV < blockMaxKV);

    // Round 184: Skip all-masked KV tiles (e.g. Qwen4 QSA topK=2048 masks 94%-99% of KV tiles at 32K..1M)
    // BEFORE staging K/V or launching Q@K^T / P@V Tensor Core MMAs!
    if (attnBias != nullptr) {
      int anyActive = 0;
      const int tileQRows = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
      const int totalCheck = tileQRows * tileSize;
      const B* biasBase = attnBias + batchIdx * biasStride0 + qHead * biasStride1;
      for (int idx = static_cast<int>(threadIdx.x); idx < totalCheck && !anyActive; idx += THREADS) {
        const int qr = idx / tileSize;
        const int kc = idx - qr * tileSize;
        const LongType kvIdx = kvStart + kc;
        if (kvIdx < writtenKV) {
          const LongType qIdx = qTileStart + qr;
          const LongType qPos = cacheWindow.queryPosition(qIdx);
          if (!flashWindowKeyExcluded(qPos, kvIdx, isCausal, windowSize)) {
            const float bVal = static_cast<float>(biasBase[qIdx * biasStride2 + kvIdx * biasStride3]);
            if (bVal > -1e8f) anyActive = 1;
          }
        }
      }
      if (!__syncthreads_or(anyActive)) {
        if (!activeSparse) kvStart += BKV;
        continue;
      }
    }

    // Step 1: When usePrefetchK, curr sK is already in flight (prologue or prior iter); issue curr sV now so V
    // overlaps Q@K^T + softmax, then wait for curr sK. When kSeparateKv with attnBias!=nullptr, stage curr sK then
    // curr sV (still overlapping V with Q@K^T + softmax, with zero speculative prefetch into masked tiles).
    if constexpr (kSeparateKv) {
      if (!usePrefetchK) {
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
            sK, tileSize, kvStart, hDim,
            Kbase, kStride1, kStride3,
            currentKBase, currentKStride1, currentKStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
      }
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<1>();
    } else {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sK, tileSize, kvStart, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

    // Step 2: Tensor Core S = Q @ K^T (16 x BKV per warp -> ldmatrix.x4 + mma.m16n8k16).
    float sAcc[S_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] = 0.0f;
      sAcc[nt][1] = 0.0f;
      sAcc[nt][2] = 0.0f;
      sAcc[nt][3] = 0.0f;
    }

    if constexpr (kStageQInSmem) {
#pragma unroll 2
      for (int kt = 0; kt < D_TILES; ++kt) {
        uint32_t a0, a1, a2, a3;
        const int qRow = warpId * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
        const int qChunk = kt * 2 + (ldMatIdx >> 1);
        const uint16_t* qPtr = sQ + qRow * PADDED_DIM + mmaSwizzleChunk(qRow, qChunk) * 8;
        ldmatrixX4(a0, a1, a2, a3, qPtr);
        const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
        for (int nt = 0; nt < S_NTILES; nt += 2) {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
          mmaM16N8K16<UseBf16>(
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
        }
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < D_TILES; ++kt) {
        const uint32_t a0 = qReg[kt][0];
        const uint32_t a1 = qReg[kt][1];
        const uint32_t a2 = qReg[kt][2];
        const uint32_t a3 = qReg[kt][3];
        const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
        for (int nt = 0; nt < S_NTILES; nt += 2) {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
          mmaM16N8K16<UseBf16>(
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
        }
      }
    }

    if constexpr (kSeparateKv) {
      if (usePrefetchK && hasNext) {
        // Done reading curr sK: prefetch next sK so it overlaps BOTH softmax AND P @ V below.
        __syncthreads();
        const LongType nextKvStart = kvStart + BKV;
        const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - nextKvStart));
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
            sK, nextTileSize, nextKvStart, hDim,
            Kbase, kStride1, kStride3,
            currentKBase, currentKStride1, currentKStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
      }
    } else {
      // Done reading sK: reuse sKV for V and overlap the async V transfer with online softmax.
      __syncthreads();
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }

    // Step 3: Online softmax in FP32 registers + pack P into MMA A-fragment registers.
    const bool blockTileFullyUnmasked =
        fullBlockQ && (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
        (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
        attnBias == nullptr && !activeSparse;

    float tileMax0 = masked;
    float tileMax1 = masked;
    if (blockTileFullyUnmasked) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] *= scaleF;
        sAcc[nt][1] *= scaleF;
        sAcc[nt][2] *= scaleF;
        sAcc[nt][3] *= scaleF;
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
      }
    } else {
      const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(q0) : 0;
      const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(q1) : 0;
      const B* biasRow0 = (validQ0 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q0 * biasStride2)
          : nullptr;
      const B* biasRow1 = (validQ1 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q1 * biasStride2)
          : nullptr;
      const LongType spTopK = sparseParams.topK;
      const int spBlockSize = sparseParams.blockSize;
      const LongType spBlkStart = activeSparse ? (kvStart / spBlockSize) : 0;
      const LongType spBlkEnd = activeSparse ? ((kvStart + tileSize - 1) / spBlockSize) : 0;
      const int qr0 = warpId * 16 + groupID;
      const int qr1 = qr0 + 8;
      const LongType spTailStart0 = (activeSparse && validQ0 && qPos0 >= 0) ? (((qPos0 + 1) / spBlockSize) * spBlockSize) : 0;
      const LongType spTailStart1 = (activeSparse && validQ1 && qPos1 >= 0) ? (((qPos1 + 1) / spBlockSize) * spBlockSize) : 0;
      uint64_t spMask0 = ~0ULL;
      uint64_t spMask1 = ~0ULL;
      if (activeSparse) {
        uint32_t m0Lo = 0xFFFFFFFFu, m0Hi = 0xFFFFFFFFu;
        uint32_t m1Lo = 0xFFFFFFFFu, m1Hi = 0xFFFFFFFFu;
        if (tid == 0) {
          if (validQ0) {
            const int32_t* spRow0 = sparseParams.blocks + (batchIdx * seqQ + q0) * spTopK;
            if (spRow0[0] != -2) {
              int32_t ptr = sSpPtr[qr0];
              while (ptr < spTopK) {
                const int32_t b = spRow0[ptr];
                if (b < 0 || static_cast<LongType>(b) >= spBlkStart) break;
                ++ptr;
              }
              uint64_t m = 0ULL;
              int32_t nextPtr = ptr;
              for (int32_t p = ptr; p < spTopK; ++p) {
                const int32_t b = spRow0[p];
                if (b < 0 || static_cast<LongType>(b) > spBlkEnd) break;
                m |= (1ULL << static_cast<unsigned int>(static_cast<LongType>(b) - spBlkStart));
                if (static_cast<LongType>(b) < spBlkEnd) nextPtr = p + 1;
              }
              sSpPtr[qr0] = nextPtr;
              m0Lo = static_cast<uint32_t>(m & 0xFFFFFFFFu);
              m0Hi = static_cast<uint32_t>(m >> 32);
            }
          }
          if (validQ1) {
            const int32_t* spRow1 = sparseParams.blocks + (batchIdx * seqQ + q1) * spTopK;
            if (spRow1[0] != -2) {
              int32_t ptr = sSpPtr[qr1];
              while (ptr < spTopK) {
                const int32_t b = spRow1[ptr];
                if (b < 0 || static_cast<LongType>(b) >= spBlkStart) break;
                ++ptr;
              }
              uint64_t m = 0ULL;
              int32_t nextPtr = ptr;
              for (int32_t p = ptr; p < spTopK; ++p) {
                const int32_t b = spRow1[p];
                if (b < 0 || static_cast<LongType>(b) > spBlkEnd) break;
                m |= (1ULL << static_cast<unsigned int>(static_cast<LongType>(b) - spBlkStart));
                if (static_cast<LongType>(b) < spBlkEnd) nextPtr = p + 1;
              }
              sSpPtr[qr1] = nextPtr;
              m1Lo = static_cast<uint32_t>(m & 0xFFFFFFFFu);
              m1Hi = static_cast<uint32_t>(m >> 32);
            }
          }
        }
        const int srcLane = groupID * 4;
        m0Lo = __shfl_sync(0xffffffffu, m0Lo, srcLane);
        m0Hi = __shfl_sync(0xffffffffu, m0Hi, srcLane);
        m1Lo = __shfl_sync(0xffffffffu, m1Lo, srcLane);
        m1Hi = __shfl_sync(0xffffffffu, m1Hi, srcLane);
        spMask0 = (static_cast<uint64_t>(m0Hi) << 32) | static_cast<uint64_t>(m0Lo);
        spMask1 = (static_cast<uint64_t>(m1Hi) << 32) | static_cast<uint64_t>(m1Lo);
      }
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int col1 = col0 + 1;
        const LongType kv0 = kvStart + col0;
        const LongType kv1 = kvStart + col1;
        const bool inTile0 = (col0 < tileSize) && (kv0 < writtenKV);
        const bool inTile1 = (col1 < tileSize) && (kv1 < writtenKV);
        const unsigned int blkOff0 = activeSparse ? static_cast<unsigned int>(kv0 / spBlockSize - spBlkStart) : 0u;
        const unsigned int blkOff1 = activeSparse ? static_cast<unsigned int>(kv1 / spBlockSize - spBlkStart) : 0u;
        const bool spKeep00 = !activeSparse || (((spMask0 >> blkOff0) & 1ULL) != 0ULL) || (kv0 >= spTailStart0 && kv0 <= qPos0);
        const bool spKeep01 = !activeSparse || (((spMask0 >> blkOff1) & 1ULL) != 0ULL) || (kv1 >= spTailStart0 && kv1 <= qPos0);
        const bool spKeep10 = !activeSparse || (((spMask1 >> blkOff0) & 1ULL) != 0ULL) || (kv0 >= spTailStart1 && kv0 <= qPos1);
        const bool spKeep11 = !activeSparse || (((spMask1 >> blkOff1) & 1ULL) != 0ULL) || (kv1 >= spTailStart1 && kv1 <= qPos1);

        if (validQ0 && inTile0 && spKeep00 && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][0] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
          sAcc[nt][0] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][0] = masked;
        }
        if (validQ0 && inTile1 && spKeep01 && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][1] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
          sAcc[nt][1] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][1] = masked;
        }
        if (validQ1 && inTile0 && spKeep10 && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][2] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
          sAcc[nt][2] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][2] = masked;
        }
        if (validQ1 && inTile1 && spKeep11 && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][3] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
          sAcc[nt][3] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][3] = masked;
        }
      }
    }

    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

    const bool hasActive0 = validQ0 && (tileMax0 != masked);
    const bool hasActive1 = validQ1 && (tileMax1 != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
    const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

    float tileSum0 = 0.0f;
    float tileSum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      if (hasActive0) {
        const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
        const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
        sAcc[nt][0] = p0;
        sAcc[nt][1] = p1;
        tileSum0 += p0 + p1;
      } else {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
      }
      if (hasActive1) {
        const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
        const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
        sAcc[nt][2] = p2;
        sAcc[nt][3] = p3;
        tileSum1 += p2 + p3;
      } else {
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }
    }
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

    if (hasActive0) {
      const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
      rowMax0 = frame0.max;
      rowSum0 = blend0.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= blend0.weightScale;
          sAcc[nt][1] *= blend0.weightScale;
        }
      }
      if (blend0.accumulatorWeight != 1.0f) {
        const float aw = blend0.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_NTILES; ++nt) {
          oAcc[nt][0] *= aw;
          oAcc[nt][1] *= aw;
        }
      }
    }
    if (hasActive1) {
      const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
      rowMax1 = frame1.max;
      rowSum1 = blend1.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][2] *= blend1.weightScale;
          sAcc[nt][3] *= blend1.weightScale;
        }
      }
      if (blend1.accumulatorWeight != 1.0f) {
        const float aw = blend1.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_NTILES; ++nt) {
          oAcc[nt][2] *= aw;
          oAcc[nt][3] *= aw;
        }
      }
    }

    uint32_t pReg[P_KTILES][4];
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      pReg[kt][0] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][0], sAcc[kt * 2 + 0][1]);
      pReg[kt][1] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][2], sAcc[kt * 2 + 0][3]);
      pReg[kt][2] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][0], sAcc[kt * 2 + 1][1]);
      pReg[kt][3] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][2], sAcc[kt * 2 + 1][3]);
    }

    // Step 4: Wait for the V tile async copy (keep next sK in flight during P @ V when usePrefetchK).
    if constexpr (kSeparateKv) {
      if (usePrefetchK && hasNext) {
        cpAsyncWaitGroup<1>();
      } else {
        cpAsyncWaitGroup<0>();
      }
    } else {
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

    // Step 5: Tensor Core O += P @ V via hardware-transposed ldmatrix.x4.trans.
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      const uint32_t a0 = pReg[kt][0];
      const uint32_t a1 = pReg[kt][1];
      const uint32_t a2 = pReg[kt][2];
      const uint32_t a3 = pReg[kt][3];
      const int vRow = kt * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
#pragma unroll
      for (int nt = 0; nt < O_NTILES; nt += 2) {
        const int vChunk = nt + (ldMatIdx >> 1);
        const uint16_t* vPtr = sV + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
        mmaM16N8K16<UseBf16>(
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
      }
    }
    __syncthreads();
    if (!activeSparse) kvStart += BKV;
  }

  // Step 6: Finalize output scale and store to O directly from registers.
  T* O0 = validQ0 ? (output + batchIdx * oStride0 + q0 * oStride1 + qHead * oStride2) : nullptr;
  T* O1 = validQ1 ? (output + batchIdx * oStride0 + q1 * oStride1 + qHead * oStride2) : nullptr;
  const float outScale0 = validQ0 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv) : 0.0f;
  const float outScale1 = validQ1 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv) : 0.0f;
  constexpr bool kDirectHalfOut =
      (std::is_same<T, bfloat16>::value && UseBf16) || (std::is_same<T, float16>::value && !UseBf16);
  const bool fastVec2Out =
      kDirectHalfOut && (outputGate.gateDtype == 0) && (oStride3 == 1) && ((vDim & 1) == 0) &&
      (!validQ0 || ((reinterpret_cast<uintptr_t>(O0) & 3u) == 0u)) &&
      (!validQ1 || ((reinterpret_cast<uintptr_t>(O1) & 3u) == 0u));
  if constexpr (kDirectHalfOut) {
    if (fastVec2Out) {
#pragma unroll
      for (int nt = 0; nt < O_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        if (col0 + 1 < vDim) {
          if (validQ0) {
            *reinterpret_cast<uint32_t*>(O0 + col0) =
                mmaPackPair<UseBf16>(oAcc[nt][0] * outScale0, oAcc[nt][1] * outScale0);
          }
          if (validQ1) {
            *reinterpret_cast<uint32_t*>(O1 + col0) =
                mmaPackPair<UseBf16>(oAcc[nt][2] * outScale1, oAcc[nt][3] * outScale1);
          }
        }
      }
      return;
    }
  }
  const LongType gateRow0 = (outputGate.gateDtype != 0 && validQ0)
      ? (batchIdx * outputGate.stride0 + q0 * outputGate.stride1 + qHead * outputGate.stride2) : 0;
  const LongType gateRow1 = (outputGate.gateDtype != 0 && validQ1)
      ? (batchIdx * outputGate.stride0 + q1 * outputGate.stride1 + qHead * outputGate.stride2) : 0;
#pragma unroll
  for (int nt = 0; nt < O_NTILES; ++nt) {
    const int col0 = nt * 8 + tid * 2;
    const int col1 = col0 + 1;
    if (validQ0) {
      if (col0 < vDim) O0[col0 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][0] * outScale0, outputGate, gateRow0, col0);
      if (col1 < vDim) O0[col1 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][1] * outScale0, outputGate, gateRow0, col1);
    }
    if (validQ1) {
      if (col0 < vDim) O1[col0 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][2] * outScale1, outputGate, gateRow1, col0);
      if (col1 < vDim) O1[col1 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][3] * outScale1, outputGate, gateRow1, col1);
    }
  }
#else
  (void)query; (void)key; (void)value; (void)currentKeyWindow; (void)currentValueWindow;
  (void)currentKvPosition; (void)currentSeq; (void)attnBias; (void)output; (void)outputGate;
  (void)batch; (void)seqQ; (void)seqKV; (void)numQHeads; (void)numKvHeads;
  (void)headDim; (void)valueDim; (void)headsPerKvHead; (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2; (void)kStride3;
  (void)vStride0; (void)vStride1; (void)vStride2; (void)vStride3;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)oStride0; (void)oStride1; (void)oStride2; (void)oStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)sparseParams;
  (void)status;
#endif
}

template <typename T, typename KV, typename B, bool UseBf16, int D_TILES, int BKV = GQA_MMA_BKV, int MinBlocksPerSm = 2, int WARPS = GQA_MMA_WARPS>
static void launchFusedGQAPrefillMma(
    const dim3 prefillGrid, const size_t prefillSmem, const cudaStream_t* stream,
    const T* query, const KV* key, const KV* value,
    const T* currentKeyWindow, const T* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq,
    const B* attnBias, T* output,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads,
    LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    GqaOutputGateParams outputGate,
    GqaSparseBlockParams sparseParams,
    int32_t* status) {
  auto* kernelFn = fusedGQAPrefillMmaKernel<T, KV, B, UseBf16, D_TILES, BKV, MinBlocksPerSm, WARPS>;
  const size_t totalSmem = prefillSmem +
      ((sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0)
           ? (static_cast<size_t>(GQA_SPARSE_BITMAP_WORDS) * sizeof(uint32_t))
           : 0u);
  if (totalSmem > 45056) {
    static size_t configuredSmem[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && configuredSmem[dev] < totalSmem) {
      if (cudaFuncSetAttribute(kernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(totalSmem)) == cudaSuccess) {
        configuredSmem[dev] = totalSmem;
      }
    }
  } else if (totalSmem * static_cast<size_t>(MinBlocksPerSm) > 65536) {
    static bool configuredCarveout[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveout[dev]) {
      cudaFuncSetAttribute(kernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      configuredCarveout[dev] = true;
    }
  }
  kernelFn<<<prefillGrid, WARPS * WARP_SIZE, totalSmem, *stream>>>(
      query, key, value,
      currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
      attnBias, output,
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      outputGate, sparseParams, status);
}

// FlashAttention-2 Tensor Core (sm_80+ mma.sync.aligned.m16n8k16) Prefill Kernel for 256 < maxDim <= 512
// (e.g. Gemma-4 global attention with headDim=valueDim=512).
// Splits the 512 head dimension across 2 warps per 16-row Q-group (4 warps => BQ=32, BKV=16) so each
// warp holds only 256 dims in qReg[16][4] + oAcc[32][4] (zero register spill) and total shared memory
// stays at 36 KB (sK 16 KB + sV 16 KB + sPartialS 4 KB <= 48 KB static SMEM).
constexpr int GQA_MMA_512_BQ = 32;
constexpr int GQA_MMA_512_BKV = 16;

template <typename T, typename KV, typename B, bool UseBf16, bool SameKV = false, int BKV = GQA_MMA_512_BKV, int MinBlocksPerSm = 1, int WARPS = GQA_MMA_WARPS, int PADDED_DIM = 512>
SD_KERNEL __launch_bounds__(WARPS * WARP_SIZE, MinBlocksPerSm) void fusedGQAPrefillMmaDim512Kernel(
    const T* __restrict__ query,
    const KV* __restrict__ key,
    const KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1,
    const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const GqaOutputGateParams outputGate,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int THREADS = WARPS * WARP_SIZE;
  constexpr int BQ = (WARPS / 2) * 16;
  constexpr int HALF_DIM = PADDED_DIM / 2;
  constexpr int D_HALF_TILES = HALF_DIM / 16;   // 8 for D=256, 16 for D=512
  constexpr int O_HALF_NTILES = HALF_DIM / 8;   // 16 for D=256, 32 for D=512
  constexpr int S_NTILES = BKV / 8;  // 2 for BKV=16, 4 for BKV=32, 8 for BKV=64
  constexpr int P_KTILES = BKV / 16; // 1 for BKV=16, 2 for BKV=32, 4 for BKV=64
  constexpr int PARTIAL_STRIDE = S_NTILES * 4;
  static_assert((WARPS % 2) == 0 && (PADDED_DIM % 32) == 0 && (BKV % 16) == 0 && (S_NTILES % 2) == 0,
                "fusedGQAPrefillMmaDim512Kernel: invalid tile");

  const LongType kvHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  LongType qTileIdx = static_cast<LongType>(blockIdx.x) / headsPerKvHead;
  const LongType qHeadInGroup = static_cast<LongType>(blockIdx.x) - qTileIdx * headsPerKvHead;
  if (isCausal) {
    const LongType numQTiles = (seqQ + BQ - 1) / BQ;
    if (qTileIdx < numQTiles) qTileIdx = numQTiles - 1 - qTileIdx;
  }
  const LongType qHead = kvHead * headsPerKvHead + qHeadInGroup;
  const LongType qTileStart = qTileIdx * BQ;
  if (batchIdx >= batch || kvHead >= numKvHeads || qHead >= numQHeads || qTileStart >= seqQ) return;

  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int qGroup = warpId >> 1;  // 0..1 (16 Q rows each)
  const int dHalf = warpId & 1;    // 0: dims [0..255], 1: dims [256..511]
  const int dOffset = dHalf * HALF_DIM;
  const int dChunkOffset = dHalf * (HALF_DIM / 8);  // 0 or 32
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;

  const LongType q0 = qTileStart + static_cast<LongType>(qGroup * 16 + groupID);
  const LongType q1 = q0 + 8;
  const bool validQ0 = q0 < seqQ;
  const bool validQ1 = q1 < seqQ;
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  const KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType firstValidQ = qTileStart;
  const LongType lastValidQ = min(qTileStart + static_cast<LongType>(BQ), seqQ) - 1;

  LongType blockMinKV = 0;
  LongType blockMaxKV = writtenKV;
  if (isCausal) {
    const LongType causalEnd = cacheWindow.queryPosition(lastValidQ) + 1;
    if (causalEnd < blockMaxKV) blockMaxKV = causalEnd;
  } else if (windowSize > 0) {
    const LongType bandEnd = cacheWindow.queryPosition(lastValidQ) + windowSize;
    if (bandEnd < blockMaxKV) blockMaxKV = bandEnd;
  }
  if (windowSize > 0) {
    const LongType bandStart = cacheWindow.queryPosition(firstValidQ) - windowSize + 1;
    if (bandStart > blockMinKV) blockMinKV = bandStart;
  }
  if (blockMaxKV < 0) blockMaxKV = 0;

  // For PADDED_DIM > 256 with distinct K/V (e.g. Gemma-4 global attention headDim=512), staging Q
  // in SMEM and reusing a single sKV buffer for K -> sPartialS -> async-overlapped V eliminates
  // the 64-register qReg[16][4] array (zero local spills; verified 10.5ms faster on GB10 than kRegQDim512).
  // For PADDED_DIM <= 256 with distinct K/V (e.g. Gemma-4/Qwen3.6 headDim=256, BKV=64, 8 warps),
  // Q fits cleanly in registers (qReg[8][4] = 32 regs) with separate 32 KB sK + 32 KB sV (64 KB
  // total) while overlaying sPartialS inside sK, enabling full K[next]/V[curr] cp.async overlap.
  constexpr bool kStageQInSmem = (PADDED_DIM > 256) && !SameKV;
  constexpr bool kPipelineSeparateKv = (PADDED_DIM <= 256) && !SameKV;
  static_assert((!kStageQInSmem && !kPipelineSeparateKv) ||
      (sizeof(float) * WARPS * 32 * PARTIAL_STRIDE <= static_cast<size_t>(BKV * PADDED_DIM) * sizeof(uint16_t)),
      "fusedGQAPrefillMmaDim512Kernel: sPartialS must fit inside reused sK buffer");
  extern __shared__ char sharedMem[];
  uint16_t* sQ = kStageQInSmem ? reinterpret_cast<uint16_t*>(sharedMem) : nullptr;
  uint16_t* sK = kStageQInSmem ? (sQ + BQ * PADDED_DIM) : reinterpret_cast<uint16_t*>(sharedMem);
  uint16_t* sV = (SameKV || kStageQInSmem) ? sK : (sK + BKV * PADDED_DIM);
  float* sPartialS = (kStageQInSmem || kPipelineSeparateKv)
      ? reinterpret_cast<float*>(sK)
      : reinterpret_cast<float*>(SameKV ? (sK + BKV * PADDED_DIM) : (sV + BKV * PADDED_DIM));
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  // Preload Q rows for this tile: into SMEM (for SameKV==false) or into MMA A-fragment registers.
  uint32_t qReg[kStageQInSmem ? 1 : D_HALF_TILES][4];
  if constexpr (kStageQInSmem) {
    const int tileQRows = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
    const T* Qbase = query + batchIdx * qStride0 + qHead * qStride2;
    stageGqaMmaQSwizzled<T, UseBf16, PADDED_DIM, BQ, THREADS>(
        sQ, tileQRows, qTileStart, hDim, Qbase, qStride1, qStride3);
    cpAsyncCommitGroup();
    cpAsyncWaitGroup<0>();
    __syncthreads();
  } else {
    const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + q0 * qStride1 + qHead * qStride2) : nullptr;
    const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + q1 * qStride1 + qHead * qStride2) : nullptr;
#pragma unroll
    for (int kt = 0; kt < D_HALF_TILES; ++kt) {
      const int cLo = dOffset + kt * 16 + tid * 2;
      const int cHi = cLo + 8;
      const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
      const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
      const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
      const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
      const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
      const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
      const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
      const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
      qReg[kt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
      qReg[kt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
      qReg[kt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
      qReg[kt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
    }
  }

  float oAcc[O_HALF_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < O_HALF_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;

  const bool fullBlockQ = (qTileStart + BQ) <= seqQ;
  const LongType firstQPos = cacheWindow.queryPosition(firstValidQ);

  if constexpr (kPipelineSeparateKv) {
    if (blockMinKV < blockMaxKV) {
      const int firstTileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - blockMinKV));
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sK, firstTileSize, blockMinKV, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }
  }

  for (LongType kvStart = blockMinKV; kvStart < blockMaxKV; kvStart += BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - kvStart));
    const bool hasNext = (kvStart + BKV < blockMaxKV);

    // Step 1: Cooperatively stage full K (and V when separate) into SMEM via cp.async.cg.
    if constexpr (kPipelineSeparateKv) {
      // curr sK is already in flight (prologue or prior iter); issue curr sV now so V overlaps
      // Q@K^T + sPartialS + softmax, then wait for curr sK.
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<1>();
    } else {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sK, tileSize, kvStart, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();

      if constexpr (!SameKV && !kStageQInSmem) {
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
            sV, tileSize, kvStart, vDim,
            Vbase, vStride1, vStride3,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
        cpAsyncWaitGroup<1>();
      } else {
        cpAsyncWaitGroup<0>();
      }
    }
    __syncthreads();

    // Step 2a: Each warp computes its 256-dim partial dot product S_half = Q_half @ K_half^T (16 x BKV).
    float sAcc[S_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] = 0.0f;
      sAcc[nt][1] = 0.0f;
      sAcc[nt][2] = 0.0f;
      sAcc[nt][3] = 0.0f;
    }

    if constexpr (kStageQInSmem) {
#pragma unroll 2
      for (int kt = 0; kt < D_HALF_TILES; ++kt) {
        uint32_t a0, a1, a2, a3;
        const int qRow = qGroup * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
        const int qChunk = dChunkOffset + kt * 2 + (ldMatIdx >> 1);
        const uint16_t* qPtr = sQ + qRow * PADDED_DIM + mmaSwizzleChunk(qRow, qChunk) * 8;
        ldmatrixX4(a0, a1, a2, a3, qPtr);
        const int kChunk = dChunkOffset + kt * 2 + (ldMatIdx & 1);
#pragma unroll
        for (int nt = 0; nt < S_NTILES; nt += 2) {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
          mmaM16N8K16<UseBf16>(
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
        }
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < D_HALF_TILES; ++kt) {
        const uint32_t a0 = qReg[kt][0];
        const uint32_t a1 = qReg[kt][1];
        const uint32_t a2 = qReg[kt][2];
        const uint32_t a3 = qReg[kt][3];
        const int kChunk = dChunkOffset + kt * 2 + (ldMatIdx & 1);
#pragma unroll
        for (int nt = 0; nt < S_NTILES; nt += 2) {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
          mmaM16N8K16<UseBf16>(
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
        }
      }
    }

    // Step 2b: Exchange and sum the two D-halves per Q-group via SMEM.
    // SoA layout [warp][nt][4][32]: all 32 lanes access 32 consecutive banks (0 bank conflicts vs 16-way AoS).
    // Both halves perform the same floating-point addition (commutative), yielding identical S.
    if constexpr (kStageQInSmem || kPipelineSeparateKv) {
      // Wait for all warps to finish reading K from sK before overlaying sPartialS into sK.
      __syncthreads();
    }
    constexpr int PARTIAL_WARP_FLOATS = S_NTILES * 128;
    float* myPartial = sPartialS + (qGroup * 2 + dHalf) * PARTIAL_WARP_FLOATS + lane;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      myPartial[nt * 128 + 0]  = sAcc[nt][0];
      myPartial[nt * 128 + 32] = sAcc[nt][1];
      myPartial[nt * 128 + 64] = sAcc[nt][2];
      myPartial[nt * 128 + 96] = sAcc[nt][3];
    }
    __syncthreads();

    const float* otherPartial = sPartialS + (qGroup * 2 + (dHalf ^ 1)) * PARTIAL_WARP_FLOATS + lane;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] += otherPartial[nt * 128 + 0];
      sAcc[nt][1] += otherPartial[nt * 128 + 32];
      sAcc[nt][2] += otherPartial[nt * 128 + 64];
      sAcc[nt][3] += otherPartial[nt * 128 + 96];
    }

    if constexpr (kStageQInSmem) {
      // Finish reading sPartialS, then launch async V staging into the reused sKV buffer
      // so the global V fetch overlaps with online softmax expf + oAcc rescaling below.
      __syncthreads();
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    } else if constexpr (kPipelineSeparateKv) {
      if (hasNext) {
        // Done reading sPartialS (which overlaid sK): prefetch K[next] into sK so it overlaps
        // BOTH online softmax AND P @ V below.
        __syncthreads();
        const LongType nextKvStart = kvStart + BKV;
        const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - nextKvStart));
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV, THREADS>(
            sK, nextTileSize, nextKvStart, hDim,
            Kbase, kStride1, kStride3,
            currentKBase, currentKStride1, currentKStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
      }
    }

    // Step 3: Online softmax in FP32 registers + pack P into MMA A-fragment registers.
    const bool blockTileFullyUnmasked =
        fullBlockQ && (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
        (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
        attnBias == nullptr;

    float tileMax0 = masked;
    float tileMax1 = masked;
    if (blockTileFullyUnmasked) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] *= scaleF;
        sAcc[nt][1] *= scaleF;
        sAcc[nt][2] *= scaleF;
        sAcc[nt][3] *= scaleF;
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
      }
    } else {
      const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(q0) : 0;
      const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(q1) : 0;
      const B* biasRow0 = (validQ0 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q0 * biasStride2)
          : nullptr;
      const B* biasRow1 = (validQ1 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q1 * biasStride2)
          : nullptr;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int col1 = col0 + 1;
        const LongType kv0 = kvStart + col0;
        const LongType kv1 = kvStart + col1;
        const bool inTile0 = (col0 < tileSize) && (kv0 < writtenKV);
        const bool inTile1 = (col1 < tileSize) && (kv1 < writtenKV);

        if (validQ0 && inTile0 && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][0] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
          sAcc[nt][0] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][0] = masked;
        }
        if (validQ0 && inTile1 && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][1] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
          sAcc[nt][1] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][1] = masked;
        }
        if (validQ1 && inTile0 && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][2] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
          sAcc[nt][2] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][2] = masked;
        }
        if (validQ1 && inTile1 && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][3] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
          sAcc[nt][3] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][3] = masked;
        }
      }
    }

    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

    const bool hasActive0 = validQ0 && (tileMax0 != masked);
    const bool hasActive1 = validQ1 && (tileMax1 != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
    const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

    float tileSum0 = 0.0f;
    float tileSum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      if (hasActive0) {
        const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
        const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
        sAcc[nt][0] = p0;
        sAcc[nt][1] = p1;
        tileSum0 += p0 + p1;
      } else {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
      }
      if (hasActive1) {
        const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
        const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
        sAcc[nt][2] = p2;
        sAcc[nt][3] = p3;
        tileSum1 += p2 + p3;
      } else {
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }
    }
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

    if (hasActive0) {
      const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
      rowMax0 = frame0.max;
      rowSum0 = blend0.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= blend0.weightScale;
          sAcc[nt][1] *= blend0.weightScale;
        }
      }
      if (blend0.accumulatorWeight != 1.0f) {
        const float aw = blend0.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_HALF_NTILES; ++nt) {
          oAcc[nt][0] *= aw;
          oAcc[nt][1] *= aw;
        }
      }
    }
    if (hasActive1) {
      const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
      rowMax1 = frame1.max;
      rowSum1 = blend1.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][2] *= blend1.weightScale;
          sAcc[nt][3] *= blend1.weightScale;
        }
      }
      if (blend1.accumulatorWeight != 1.0f) {
        const float aw = blend1.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_HALF_NTILES; ++nt) {
          oAcc[nt][2] *= aw;
          oAcc[nt][3] *= aw;
        }
      }
    }

    uint32_t pReg[P_KTILES][4];
#pragma unroll
    for (int pk = 0; pk < P_KTILES; ++pk) {
      pReg[pk][0] = mmaPackPair<UseBf16>(sAcc[pk * 2][0], sAcc[pk * 2][1]);
      pReg[pk][1] = mmaPackPair<UseBf16>(sAcc[pk * 2][2], sAcc[pk * 2][3]);
      pReg[pk][2] = mmaPackPair<UseBf16>(sAcc[pk * 2 + 1][0], sAcc[pk * 2 + 1][1]);
      pReg[pk][3] = mmaPackPair<UseBf16>(sAcc[pk * 2 + 1][2], sAcc[pk * 2 + 1][3]);
    }

    // Step 4: Wait for V tile async copy (keep next sK in flight during P @ V when kPipelineSeparateKv).
    if constexpr (!SameKV) {
      if constexpr (kPipelineSeparateKv) {
        if (hasNext) {
          cpAsyncWaitGroup<1>();
        } else {
          cpAsyncWaitGroup<0>();
        }
      } else {
        cpAsyncWaitGroup<0>();
      }
      __syncthreads();
    }

    // Step 5: Each warp updates its 256-dim half of O += P @ V_half via ldmatrix.x4.trans.
#pragma unroll
    for (int pk = 0; pk < P_KTILES; ++pk) {
      const uint32_t a0 = pReg[pk][0];
      const uint32_t a1 = pReg[pk][1];
      const uint32_t a2 = pReg[pk][2];
      const uint32_t a3 = pReg[pk][3];
      const int vRow = pk * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
#pragma unroll
      for (int nt = 0; nt < O_HALF_NTILES; nt += 2) {
        const int vChunk = dChunkOffset + nt + (ldMatIdx >> 1);
        const uint16_t* vPtr = sV + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
        mmaM16N8K16<UseBf16>(
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
      }
    }
    __syncthreads();
  }

  // Step 6: Finalize output scale and write this warp's 256-dim half to O directly from registers.
  T* O0 = validQ0 ? (output + batchIdx * oStride0 + q0 * oStride1 + qHead * oStride2) : nullptr;
  T* O1 = validQ1 ? (output + batchIdx * oStride0 + q1 * oStride1 + qHead * oStride2) : nullptr;
  const float outScale0 = validQ0 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv) : 0.0f;
  const float outScale1 = validQ1 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv) : 0.0f;
  const LongType gateRow0 = (outputGate.gateDtype != 0 && validQ0)
      ? (batchIdx * outputGate.stride0 + q0 * outputGate.stride1 + qHead * outputGate.stride2) : 0;
  const LongType gateRow1 = (outputGate.gateDtype != 0 && validQ1)
      ? (batchIdx * outputGate.stride0 + q1 * outputGate.stride1 + qHead * outputGate.stride2) : 0;
#pragma unroll
  for (int nt = 0; nt < O_HALF_NTILES; ++nt) {
    const int col0 = dOffset + nt * 8 + tid * 2;
    const int col1 = col0 + 1;
    if (validQ0) {
      if (col0 < vDim) O0[col0 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][0] * outScale0, outputGate, gateRow0, col0);
      if (col1 < vDim) O0[col1 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][1] * outScale0, outputGate, gateRow0, col1);
    }
    if (validQ1) {
      if (col0 < vDim) O1[col0 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][2] * outScale1, outputGate, gateRow1, col0);
      if (col1 < vDim) O1[col1 * oStride3] = flashApplyOutputGate<T, float>(oAcc[nt][3] * outScale1, outputGate, gateRow1, col1);
    }
  }
#else
  (void)query; (void)key; (void)value; (void)currentKeyWindow; (void)currentValueWindow;
  (void)currentKvPosition; (void)currentSeq; (void)attnBias; (void)output; (void)outputGate;
  (void)batch; (void)seqQ; (void)seqKV; (void)numQHeads; (void)numKvHeads;
  (void)headDim; (void)valueDim; (void)headsPerKvHead; (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2; (void)kStride3;
  (void)vStride0; (void)vStride1; (void)vStride2; (void)vStride3;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)oStride0; (void)oStride1; (void)oStride2; (void)oStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)status;
#endif
}

template <typename T, typename KV, typename B, bool UseBf16, bool SameKV = false, int BKV = GQA_MMA_512_BKV, int MinBlocksPerSm = 1, int WARPS = GQA_MMA_WARPS, int PADDED_DIM = 512>
static void launchFusedGQAPrefillMmaDim512(
    const dim3 prefillGrid, const size_t prefillSmem, const cudaStream_t* stream,
    const T* query, const KV* key, const KV* value,
    const T* currentKeyWindow, const T* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq,
    const B* attnBias, T* output,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads,
    LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    GqaOutputGateParams outputGate,
    int32_t* status) {
  auto* kernelFn = fusedGQAPrefillMmaDim512Kernel<T, KV, B, UseBf16, SameKV, BKV, MinBlocksPerSm, WARPS, PADDED_DIM>;
  if (prefillSmem > 49152) {
    static size_t configuredSmem[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && configuredSmem[dev] < prefillSmem) {
      if (cudaFuncSetAttribute(kernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(prefillSmem)) == cudaSuccess) {
        configuredSmem[dev] = prefillSmem;
      }
    }
  } else if (prefillSmem * static_cast<size_t>(MinBlocksPerSm) > 65536) {
    static bool configuredCarveout[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveout[dev]) {
      cudaFuncSetAttribute(kernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      configuredCarveout[dev] = true;
    }
  }
  kernelFn<<<prefillGrid, WARPS * WARP_SIZE, prefillSmem, *stream>>>(
      query, key, value,
      currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
      attnBias, output,
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      outputGate, status);
}

//////////////////////////////////////////////////////////////////////////////
// Flash-Decoding Tensor Core (sm_80+ mma.sync.aligned.m16n8k16) Multi-Q Split-KV
// Decode Kernel.
// Serves seqQ in [1, 8], totalQ = headsPerKvHead * seqQ <= 64, headDim == valueDim
// in {64, 128, 256} for FP16/BF16 storage. Overlaps cp.async.cg K and V tile
// loads (16 KB sK + 16 KB sV = 32 KB smem for D=256, BKV=32) with Tensor Core
// S = Q @ K^T and O += P @ V, fitting 2 CTAs/SM on GB10/Ada/Ampere and eliminating
// the 4-barrier scalar warp-shuffle bottleneck of fusedGQADecodeMultiQSplitKernel.
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename KV, typename B, bool UseBf16, int D_TILES, int BKV = 32, int MinBlocksPerSm = 1>
SD_KERNEL __launch_bounds__(GQA_MMA_THREADS, MinBlocksPerSm) void fusedGQADecodeMultiQMmaSplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    float* __restrict__ partialOut,
    float* __restrict__ partialMax,
    float* __restrict__ partialSum,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    const GqaSparseBlockParams sparseParams,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int PADDED_DIM = D_TILES * 16;
  constexpr int O_NTILES = D_TILES * 2;
  constexpr int S_NTILES = BKV / 8;
  constexpr int P_KTILES = BKV / 16;
  static_assert((BKV % 16) == 0 && (S_NTILES % 2) == 0, "fusedGQADecodeMultiQMmaSplitKernel: BKV must be multiple of 16");

  const LongType kvHead = static_cast<LongType>(blockIdx.x);
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int G = static_cast<int>(headsPerKvHead);
  const int Q = static_cast<int>(seqQ);
  const int totalQ = G * Q;
  const LongType h0 = kvHead * headsPerKvHead;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  if (writeCurrentToCacheCode != 0 && validCurrentWindow && splitIdx == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, headDim, valueDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
    __syncthreads();
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType firstQueryPos = cacheWindow.queryPosition(0);
  const LongType lastQueryPos = cacheWindow.queryPosition(seqQ - 1);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = lastQueryPos + 1 < rawMaxKV ? lastQueryPos + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = lastQueryPos + static_cast<LongType>(windowSize) < rawMaxKV
                   ? lastQueryPos + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? firstQueryPos - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = BKV;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;

  const int threadId = static_cast<int>(threadIdx.x);
  __shared__ GqaMultiQSparseState<BKV> spSt;
  if (threadId == 0) {
    gqaMultiQSparseInit<BKV>(spSt, sparseParams, batchIdx, Q, cacheWindow,
                             firstQueryPos, lastQueryPos, splitIdx, numSplits);
  }
  __syncthreads();
  const bool useSparse = (spSt.active != 0);
  if ((useSparse && spSt.active < 0) || (!useSparse && splitStart >= splitEnd)) {
    if (threadId < totalQ) {
      const int qRow = threadId / G;
      const int g = threadId - qRow * G;
      const LongType outIdx =
          ((batchIdx * seqQ + static_cast<LongType>(qRow)) * numQHeads + (h0 + static_cast<LongType>(g))) *
              static_cast<LongType>(numSplits) +
          static_cast<LongType>(splitIdx);
      partialMax[outIdx] = masked;
      partialSum[outIdx] = 0.0f;
    }
    return;
  }
  const LongType loopStart = useSparse ? spSt.splitStart : splitStart;
  const LongType loopEnd = useSparse ? spSt.splitEnd : splitEnd;

  const int warpId = threadId >> 5;
  const int lane = threadId & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  const int qIdx0 = warpId * 16 + groupID;
  const int qIdx1 = qIdx0 + 8;
  const bool warpActive = (warpId * 16) < totalQ;
  const bool validQ0 = qIdx0 < totalQ;
  const bool validQ1 = qIdx1 < totalQ;
  const int qRow0 = validQ0 ? (qIdx0 / G) : 0;
  const int g0 = validQ0 ? (qIdx0 - qRow0 * G) : 0;
  const int qRow1 = validQ1 ? (qIdx1 / G) : 0;
  const int g1 = validQ1 ? (qIdx1 - qRow1 * G) : 0;
  const LongType qHead0 = h0 + static_cast<LongType>(g0);
  const LongType qHead1 = h0 + static_cast<LongType>(g1);
  const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(static_cast<LongType>(qRow0)) : 0;
  const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(static_cast<LongType>(qRow1)) : 0;
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow0) * qStride1 + qHead0 * qStride2) : nullptr;
  const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow1) * qStride1 + qHead1 * qStride2) : nullptr;
  const B* biasRow0 = (validQ0 && attnBias != nullptr)
      ? (attnBias + batchIdx * biasStride0 + qHead0 * biasStride1 + static_cast<LongType>(qRow0) * biasStride2)
      : nullptr;
  const B* biasRow1 = (validQ1 && attnBias != nullptr)
      ? (attnBias + batchIdx * biasStride0 + qHead1 * biasStride1 + static_cast<LongType>(qRow1) * biasStride2)
      : nullptr;

  // For D_TILES >= 16 (headDim=256, e.g. Qwen3.6 MTP decode), staging Q in SMEM eliminates
  // qReg[16][4] (64 regs) and keeps total SMEM at 48 KB (fitting 2 CTAs/SM). When totalQ <= 32
  // (e.g. Qwen3.6 MTP K=4 totalQ=24, scalar totalQ=6, Gemma-4 local totalQ<=8), sQ needs only
  // 16 KB (32 rows), leaving separate 16 KB sK + 16 KB sV buffers inside the exact same 48 KB
  // SMEM so BOTH K and V cp.async fetches fully overlap with Q@K^T, softmax, and P@V.
  constexpr bool kStageQInSmem = (D_TILES >= 16);
  const bool separateKv = !kStageQInSmem || (totalQ <= 32);
  const int qRowsStaged = (kStageQInSmem && totalQ <= 32) ? 32 : GQA_MMA_BQ;
  extern __shared__ char sharedMem[];
  uint16_t* sQ = kStageQInSmem ? reinterpret_cast<uint16_t*>(sharedMem) : nullptr;
  uint16_t* sK = kStageQInSmem ? (sQ + qRowsStaged * PADDED_DIM) : reinterpret_cast<uint16_t*>(sharedMem);
  uint16_t* sV = separateKv ? (sK + BKV * PADDED_DIM) : sK;

  uint32_t qReg[kStageQInSmem ? 1 : D_TILES][4];
  if constexpr (kStageQInSmem) {
    constexpr int CHUNKS_PER_ROW = PADDED_DIM / 8;
    const int totalQChunks = qRowsStaged * CHUNKS_PER_ROW;
    constexpr bool directQCopy =
        (std::is_same<T, float16>::value && !UseBf16) ||
        (std::is_same<T, bfloat16>::value && UseBf16);
    const T* qBatchBase = query + batchIdx * qStride0;
    const bool fastAlignedQ =
        directQCopy && (qStride3 == 1) && (hDim == PADDED_DIM) &&
        ((reinterpret_cast<uintptr_t>(qBatchBase) & 15u) == 0) &&
        (((static_cast<size_t>(qStride1) * sizeof(T)) & 15u) == 0) &&
        (((static_cast<size_t>(qStride2) * sizeof(T)) & 15u) == 0);
    for (int idx = threadId; idx < totalQChunks; idx += GQA_MMA_THREADS) {
      const int r = idx / CHUNKS_PER_ROW;
      const int c = idx - r * CHUNKS_PER_ROW;
      const int swizzledC = mmaSwizzleChunk(r, c);
      uint16_t* dstChunk = sQ + r * PADDED_DIM + swizzledC * 8;
      if (r >= totalQ) {
        *reinterpret_cast<uint4*>(dstChunk) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const int qRowR = r / G;
      const int gR = r - qRowR * G;
      const T* rowSrc = qBatchBase + static_cast<LongType>(qRowR) * qStride1 +
                        (h0 + static_cast<LongType>(gR)) * qStride2;
      if (fastAlignedQ) {
        cpAsyncCg16(dstChunk, rowSrc + c * 8);
        continue;
      }
      const int dBase = c * 8;
      if (qStride3 == 1 && dBase + 8 <= hDim) {
        if constexpr (directQCopy) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + dBase + k);
          }
        } else {
          const uint32_t p0 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 0]), static_cast<float>(rowSrc[dBase + 1]));
          const uint32_t p1 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 2]), static_cast<float>(rowSrc[dBase + 3]));
          const uint32_t p2 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 4]), static_cast<float>(rowSrc[dBase + 5]));
          const uint32_t p3 = mmaPackPair<UseBf16>(static_cast<float>(rowSrc[dBase + 6]), static_cast<float>(rowSrc[dBase + 7]));
          *reinterpret_cast<uint4*>(dstChunk) = make_uint4(p0, p1, p2, p3);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = dBase + k;
          if (d < hDim) {
            if constexpr (directQCopy) {
              dstChunk[k] = *reinterpret_cast<const uint16_t*>(rowSrc + static_cast<LongType>(d) * qStride3);
            } else {
              dstChunk[k] = mmaPackScalar<UseBf16>(static_cast<float>(rowSrc[static_cast<LongType>(d) * qStride3]));
            }
          } else {
            dstChunk[k] = 0u;
          }
        }
      }
    }
    cpAsyncCommitGroup();
    cpAsyncWaitGroup<0>();
    __syncthreads();
  } else if (warpActive) {
#pragma unroll
    for (int kt = 0; kt < D_TILES; ++kt) {
      const int cLo = kt * 16 + tid * 2;
      const int cHi = cLo + 8;
      const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
      const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
      const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
      const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
      const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
      const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
      const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
      const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
      qReg[kt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
      qReg[kt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
      qReg[kt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
      qReg[kt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
    }
  }

  float oAcc[O_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < O_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;
  const LongType firstQPos = cacheWindow.queryPosition(0);

  if (!useSparse && separateKv) {
    const int firstTileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - loopStart));
    stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
        sK, firstTileSize, loopStart, hDim,
        Kbase, kStride1, kStride3,
        currentKBase, currentKStride1, currentKStride3,
        validCurrentWindow, currentStart, currentSeq);
    cpAsyncCommitGroup();
  }

  for (LongType kvStart = loopStart; kvStart < loopEnd; kvStart += BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - kvStart));
    const bool hasNext = (kvStart + BKV < loopEnd);

    // Step 1: With separate sK/sV buffers, curr sK is already in flight (prologue or prior iter);
    // issue curr sV now so V overlaps Q @ K^T + softmax, then wait only for curr sK.
    if (useSparse) {
      if (threadId == 0) {
        gqaMultiQSparseFillTile<BKV>(spSt, sparseParams, batchIdx, Q, cacheWindow, writtenKV, kvStart, tileSize);
      }
      __syncthreads();
      stageGqaMmaSparseRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sK, tileSize, spSt.tileKv, writtenKV, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      if (separateKv) {
        stageGqaMmaSparseRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
            sV, tileSize, spSt.tileKv, writtenKV, vDim,
            Vbase, vStride1, vStride3,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
        cpAsyncWaitGroup<1>();
      } else {
        cpAsyncWaitGroup<0>();
      }
    } else if (separateKv) {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<1>();
    } else {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sK, tileSize, kvStart, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

    uint32_t pReg[P_KTILES][4];
    float sAcc[S_NTILES][4];
    if (warpActive) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }

#pragma unroll
      for (int kt = 0; kt < D_TILES; ++kt) {
        uint32_t a0, a1, a2, a3;
        if constexpr (kStageQInSmem) {
          const int qRow = warpId * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
          const int qChunk = kt * 2 + (ldMatIdx >> 1);
          const uint16_t* qPtr = sQ + qRow * PADDED_DIM + mmaSwizzleChunk(qRow, qChunk) * 8;
          ldmatrixX4(a0, a1, a2, a3, qPtr);
        } else {
          a0 = qReg[kt][0];
          a1 = qReg[kt][1];
          a2 = qReg[kt][2];
          a3 = qReg[kt][3];
        }
        const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
        for (int nt = 0; nt < S_NTILES; nt += 2) {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
          mmaM16N8K16<UseBf16>(
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
        }
      }
    }

    if (!useSparse && separateKv) {
      if (hasNext) {
        // All warps finished reading curr sK; prefetch next sK so it overlaps BOTH
        // online softmax + oAcc rescaling AND the P @ V Tensor Core loop below.
        __syncthreads();
        const LongType nextKvStart = kvStart + BKV;
        const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - nextKvStart));
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
            sK, nextTileSize, nextKvStart, hDim,
            Kbase, kStride1, kStride3,
            currentKBase, currentKStride1, currentKStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
      }
    } else if (!separateKv) {
      // All warps finished reading sK; launch async V staging into reused sKV
      // so the global V fetch overlaps with online softmax + oAcc rescaling below.
      __syncthreads();
      if (useSparse) {
        stageGqaMmaSparseRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
            sV, tileSize, spSt.tileKv, writtenKV, vDim,
            Vbase, vStride1, vStride3,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq);
      } else {
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
            sV, tileSize, kvStart, vDim,
            Vbase, vStride1, vStride3,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq);
      }
      cpAsyncCommitGroup();
    }

    if (warpActive) {

      const bool tileFullyUnmasked =
          !useSparse &&
          (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
          (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
          (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
          attnBias == nullptr;

      float tileMax0 = masked;
      float tileMax1 = masked;
      if (tileFullyUnmasked) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= scaleF;
          sAcc[nt][1] *= scaleF;
          sAcc[nt][2] *= scaleF;
          sAcc[nt][3] *= scaleF;
          if (validQ0) {
            tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
            tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
          }
          if (validQ1) {
            tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
            tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          const int col0 = nt * 8 + tid * 2;
          const int col1 = col0 + 1;
          const LongType kv0 = useSparse ? static_cast<LongType>(spSt.tileKv[col0]) : (kvStart + col0);
          const LongType kv1 = useSparse ? static_cast<LongType>(spSt.tileKv[col1]) : (kvStart + col1);
          const uint8_t sm0 = useSparse ? spSt.tileMask[col0] : 0xFFu;
          const uint8_t sm1 = useSparse ? spSt.tileMask[col1] : 0xFFu;
          const bool inTile0 = (col0 < tileSize) && (kv0 >= 0) && (kv0 < writtenKV);
          const bool inTile1 = (col1 < tileSize) && (kv1 >= 0) && (kv1 < writtenKV);

          if (validQ0 && inTile0 && ((sm0 >> qRow0) & 1u) != 0u && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
            float sc = sAcc[nt][0] * scaleF;
            if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
            sAcc[nt][0] = sc;
            tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
          } else {
            sAcc[nt][0] = masked;
          }
          if (validQ0 && inTile1 && ((sm1 >> qRow0) & 1u) != 0u && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
            float sc = sAcc[nt][1] * scaleF;
            if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
            sAcc[nt][1] = sc;
            tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
          } else {
            sAcc[nt][1] = masked;
          }
          if (validQ1 && inTile0 && ((sm0 >> qRow1) & 1u) != 0u && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
            float sc = sAcc[nt][2] * scaleF;
            if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
            sAcc[nt][2] = sc;
            tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
          } else {
            sAcc[nt][2] = masked;
          }
          if (validQ1 && inTile1 && ((sm1 >> qRow1) & 1u) != 0u && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
            float sc = sAcc[nt][3] * scaleF;
            if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
            sAcc[nt][3] = sc;
            tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
          } else {
            sAcc[nt][3] = masked;
          }
        }
      }

      tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
      tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
      tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
      tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

      const bool hasActive0 = validQ0 && (tileMax0 != masked);
      const bool hasActive1 = validQ1 && (tileMax1 != masked);
      const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
          ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
          : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
      const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
          ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
          : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

      float tileSum0 = 0.0f;
      float tileSum1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        if (hasActive0) {
          const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
          const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
          sAcc[nt][0] = p0;
          sAcc[nt][1] = p1;
          tileSum0 += p0 + p1;
        } else {
          sAcc[nt][0] = 0.0f;
          sAcc[nt][1] = 0.0f;
        }
        if (hasActive1) {
          const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
          const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
          sAcc[nt][2] = p2;
          sAcc[nt][3] = p3;
          tileSum1 += p2 + p3;
        } else {
          sAcc[nt][2] = 0.0f;
          sAcc[nt][3] = 0.0f;
        }
      }
      tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
      tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
      tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
      tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

      if (hasActive0) {
        const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
        rowMax0 = frame0.max;
        rowSum0 = blend0.mass;
        if (normalizeBeforePv) {
#pragma unroll
          for (int nt = 0; nt < S_NTILES; ++nt) {
            sAcc[nt][0] *= blend0.weightScale;
            sAcc[nt][1] *= blend0.weightScale;
          }
        }
        if (blend0.accumulatorWeight != 1.0f) {
          const float aw = blend0.accumulatorWeight;
#pragma unroll
          for (int nt = 0; nt < O_NTILES; ++nt) {
            oAcc[nt][0] *= aw;
            oAcc[nt][1] *= aw;
          }
        }
      }
      if (hasActive1) {
        const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
        rowMax1 = frame1.max;
        rowSum1 = blend1.mass;
        if (normalizeBeforePv) {
#pragma unroll
          for (int nt = 0; nt < S_NTILES; ++nt) {
            sAcc[nt][2] *= blend1.weightScale;
            sAcc[nt][3] *= blend1.weightScale;
          }
        }
        if (blend1.accumulatorWeight != 1.0f) {
          const float aw = blend1.accumulatorWeight;
#pragma unroll
          for (int nt = 0; nt < O_NTILES; ++nt) {
            oAcc[nt][2] *= aw;
            oAcc[nt][3] *= aw;
          }
        }
      }

#pragma unroll
      for (int kt = 0; kt < P_KTILES; ++kt) {
        pReg[kt][0] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][0], sAcc[kt * 2 + 0][1]);
        pReg[kt][1] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][2], sAcc[kt * 2 + 0][3]);
        pReg[kt][2] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][0], sAcc[kt * 2 + 1][1]);
        pReg[kt][3] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][2], sAcc[kt * 2 + 1][3]);
      }
    }

    if (!useSparse && separateKv && hasNext) {
      cpAsyncWaitGroup<1>();
    } else {
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

    if (warpActive) {
#pragma unroll
      for (int kt = 0; kt < P_KTILES; ++kt) {
        const uint32_t a0 = pReg[kt][0];
        const uint32_t a1 = pReg[kt][1];
        const uint32_t a2 = pReg[kt][2];
        const uint32_t a3 = pReg[kt][3];
        const int vRow = kt * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
#pragma unroll
        for (int nt = 0; nt < O_NTILES; nt += 2) {
          const int vChunk = nt + (ldMatIdx >> 1);
          const uint16_t* vPtr = sV + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
          mmaM16N8K16<UseBf16>(
              oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
              a0, a1, a2, a3, b0_0, b1_0,
              oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
          mmaM16N8K16<UseBf16>(
              oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
              a0, a1, a2, a3, b0_1, b1_1,
              oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
        }
      }
    }
    if (hasNext) __syncthreads();
  }

  if (warpActive) {
    const float outScale0 = (validQ0 && rowSum0 > 0.0f)
        ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv)
        : 0.0f;
    const float outScale1 = (validQ1 && rowSum1 > 0.0f)
        ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv)
        : 0.0f;
    const LongType outIdx0 = validQ0
        ? (((batchIdx * seqQ + static_cast<LongType>(qRow0)) * numQHeads + qHead0) *
               static_cast<LongType>(numSplits) +
           static_cast<LongType>(splitIdx))
        : 0;
    const LongType outIdx1 = validQ1
        ? (((batchIdx * seqQ + static_cast<LongType>(qRow1)) * numQHeads + qHead1) *
               static_cast<LongType>(numSplits) +
           static_cast<LongType>(splitIdx))
        : 0;
    float* dstOut0 = validQ0 ? (partialOut + outIdx0 * valueDim) : nullptr;
    float* dstOut1 = validQ1 ? (partialOut + outIdx1 * valueDim) : nullptr;
#pragma unroll
    for (int nt = 0; nt < O_NTILES; ++nt) {
      const int col0 = nt * 8 + tid * 2;
      const int col1 = col0 + 1;
      if (validQ0) {
        if (col0 < vDim) dstOut0[col0] = oAcc[nt][0] * outScale0;
        if (col1 < vDim) dstOut0[col1] = oAcc[nt][1] * outScale0;
      }
      if (validQ1) {
        if (col0 < vDim) dstOut1[col0] = oAcc[nt][2] * outScale1;
        if (col1 < vDim) dstOut1[col1] = oAcc[nt][3] * outScale1;
      }
    }
    if (tid == 0) {
      if (validQ0) {
        partialMax[outIdx0] = rowMax0;
        partialSum[outIdx0] = rowSum0;
      }
      if (validQ1) {
        partialMax[outIdx1] = rowMax1;
        partialSum[outIdx1] = rowSum1;
      }
    }
  }
#else
  (void)query; (void)key; (void)value; (void)currentKeyWindow; (void)currentValueWindow;
  (void)currentKvPosition; (void)currentSeq; (void)attnBias;
  (void)partialOut; (void)partialMax; (void)partialSum;
  (void)batch; (void)seqQ; (void)seqKV; (void)numQHeads; (void)numKvHeads;
  (void)headDim; (void)valueDim; (void)headsPerKvHead; (void)numSplits;
  (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2; (void)kStride3;
  (void)vStride0; (void)vStride1; (void)vStride2; (void)vStride3;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)writeCurrentToCacheCode; (void)sparseParams; (void)status;
#endif
}

//////////////////////////////////////////////////////////////////////////////
// Split-D Flash-Decoding Tensor Core (sm_80+ mma.sync.aligned.m16n8k16)
// Multi-Q Split-KV Decode Kernel for D in {128, 256} and totalQ <= 32.
// Distributes D across D_WARPS warps per Q-tile (Q_WARPS * D_WARPS == 4):
//   - D=256, totalQ in (16, 32] (e.g., Qwen3.6 MTP K=4): Q_WARPS=2, D_WARPS=2,
//     BKV=16 -> 32 qReg + 64 oAcc regs (REG <= 128), 22 KB SMEM (4 CTAs/SM),
//     all 4 warps active, zero sQ SMEM, full cp.async.cg K/V overlap.
//   - D=256, totalQ <= 16 (e.g., Gemma-4 sliding): Q_WARPS=1, D_WARPS=4,
//     BKV=16 -> 16 qReg + 32 oAcc regs, 22 KB SMEM (4 CTAs/SM), all 4 warps active.
//   - D=128, totalQ <= 16 (e.g., Muse-30B): Q_WARPS=1, D_WARPS=4,
//     BKV=32 -> 8 qReg + 16 oAcc regs, 26 KB SMEM (3 CTAs/SM), all 4 warps active.
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename KV, typename B, bool UseBf16,
          int D_TILES, int Q_WARPS, int D_WARPS, int BKV = 16, int MinBlocksPerSm = 3>
SD_KERNEL __launch_bounds__(GQA_MMA_THREADS, MinBlocksPerSm) void fusedGQADecodeMultiQMmaSplitDSplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    float* __restrict__ partialOut,
    float* __restrict__ partialMax,
    float* __restrict__ partialSum,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    const GqaSparseBlockParams sparseParams,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  static_assert(Q_WARPS * D_WARPS == GQA_MMA_WARPS, "SplitD: Q_WARPS * D_WARPS must equal 4");
  static_assert((D_TILES % D_WARPS) == 0, "SplitD: D_TILES must be divisible by D_WARPS");
  static_assert((BKV % 16) == 0, "SplitD: BKV must be multiple of 16");
  constexpr int PADDED_DIM = D_TILES * 16;
  constexpr int WARP_D_TILES = D_TILES / D_WARPS;
  constexpr int WARP_O_NTILES = WARP_D_TILES * 2;
  constexpr int S_NTILES = BKV / 8;
  constexpr int P_KTILES = BKV / 16;
  constexpr int PARTIAL_S_ROW_STRIDE = BKV + 8;  // float2-aligned, zero SMEM bank conflicts
  constexpr int PARTIAL_S_WARP_STRIDE = 16 * PARTIAL_S_ROW_STRIDE;

  const LongType kvHead = static_cast<LongType>(blockIdx.x);
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int G = static_cast<int>(headsPerKvHead);
  const int Q = static_cast<int>(seqQ);
  const int totalQ = G * Q;
  const LongType h0 = kvHead * headsPerKvHead;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  if (writeCurrentToCacheCode != 0 && validCurrentWindow && splitIdx == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, headDim, valueDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
    __syncthreads();
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType firstQueryPos = cacheWindow.queryPosition(0);
  const LongType lastQueryPos = cacheWindow.queryPosition(seqQ - 1);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = lastQueryPos + 1 < rawMaxKV ? lastQueryPos + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = lastQueryPos + static_cast<LongType>(windowSize) < rawMaxKV
                   ? lastQueryPos + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? firstQueryPos - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = BKV;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;

  const int threadId = static_cast<int>(threadIdx.x);
  __shared__ GqaMultiQSparseState<BKV> spSt;
  if (threadId == 0) {
    gqaMultiQSparseInit<BKV>(spSt, sparseParams, batchIdx, Q, cacheWindow,
                             firstQueryPos, lastQueryPos, splitIdx, numSplits);
  }
  __syncthreads();
  const bool useSparse = (spSt.active != 0);
  if ((useSparse && spSt.active < 0) || (!useSparse && splitStart >= splitEnd)) {
    if (threadId < totalQ) {
      const int qRow = threadId / G;
      const int g = threadId - qRow * G;
      const LongType outIdx =
          ((batchIdx * seqQ + static_cast<LongType>(qRow)) * numQHeads + (h0 + static_cast<LongType>(g))) *
              static_cast<LongType>(numSplits) +
          static_cast<LongType>(splitIdx);
      partialMax[outIdx] = masked;
      partialSum[outIdx] = 0.0f;
    }
    return;
  }
  const LongType loopStart = useSparse ? spSt.splitStart : splitStart;
  const LongType loopEnd = useSparse ? spSt.splitEnd : splitEnd;

  const int warpId = threadId >> 5;
  const int lane = threadId & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  const int warpQ = (Q_WARPS == 1) ? 0 : (warpId / D_WARPS);
  const int warpD = (D_WARPS == 1) ? 0 : (warpId % D_WARPS);
  const int dWarpTileBase = warpD * WARP_D_TILES;
  const int oWarpNTileBase = warpD * WARP_O_NTILES;

  const int qIdx0 = warpQ * 16 + groupID;
  const int qIdx1 = qIdx0 + 8;
  const bool validQ0 = qIdx0 < totalQ;
  const bool validQ1 = qIdx1 < totalQ;
  const int qRow0 = validQ0 ? (qIdx0 / G) : 0;
  const int g0 = validQ0 ? (qIdx0 - qRow0 * G) : 0;
  const int qRow1 = validQ1 ? (qIdx1 / G) : 0;
  const int g1 = validQ1 ? (qIdx1 - qRow1 * G) : 0;
  const LongType qHead0 = h0 + static_cast<LongType>(g0);
  const LongType qHead1 = h0 + static_cast<LongType>(g1);
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow0) * qStride1 + qHead0 * qStride2) : nullptr;
  const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow1) * qStride1 + qHead1 * qStride2) : nullptr;

  extern __shared__ char sharedMem[];
  uint16_t* sK = reinterpret_cast<uint16_t*>(sharedMem);
  uint16_t* sV = sK + BKV * PADDED_DIM;
  float* sPartialS = reinterpret_cast<float*>(sV + BKV * PADDED_DIM);

  // Each warp holds only its disjoint D/D_WARPS slice of Q in registers (zero sQ SMEM).
  uint32_t qReg[WARP_D_TILES][4];
#pragma unroll
  for (int lkt = 0; lkt < WARP_D_TILES; ++lkt) {
    const int kt = dWarpTileBase + lkt;
    const int cLo = kt * 16 + tid * 2;
    const int cHi = cLo + 8;
    const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
    const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
    const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
    const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
    const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
    const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
    const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
    const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
    qReg[lkt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
    qReg[lkt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
    qReg[lkt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
    qReg[lkt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
  }

  float oAcc[WARP_O_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;
  const LongType firstQPos = cacheWindow.queryPosition(0);

  // Prologue: start async cp.async.cg fetch of first K tile into sK.
  if (!useSparse) {
    const int firstTileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - loopStart));
    stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
        sK, firstTileSize, loopStart, hDim,
        Kbase, kStride1, kStride3,
        currentKBase, currentKStride1, currentKStride3,
        validCurrentWindow, currentStart, currentSeq);
    cpAsyncCommitGroup();
  }

  for (LongType kvStart = loopStart; kvStart < loopEnd; kvStart += BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - kvStart));
    const bool hasNext = (kvStart + BKV < loopEnd);

    // Issue curr sV async fetch overlapped with Q_w @ K_w^T + score reduction + softmax.
    if (useSparse) {
      if (threadId == 0) {
        gqaMultiQSparseFillTile<BKV>(spSt, sparseParams, batchIdx, Q, cacheWindow, writtenKV, kvStart, tileSize);
      }
      __syncthreads();
      stageGqaMmaSparseRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sK, tileSize, spSt.tileKv, writtenKV, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      stageGqaMmaSparseRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sV, tileSize, spSt.tileKv, writtenKV, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    } else {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sV, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }
    cpAsyncWaitGroup<1>();
    __syncthreads();

    float sAcc[S_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] = 0.0f;
      sAcc[nt][1] = 0.0f;
      sAcc[nt][2] = 0.0f;
      sAcc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int lkt = 0; lkt < WARP_D_TILES; ++lkt) {
      const int kt = dWarpTileBase + lkt;
      const uint32_t a0 = qReg[lkt][0];
      const uint32_t a1 = qReg[lkt][1];
      const uint32_t a2 = qReg[lkt][2];
      const uint32_t a3 = qReg[lkt][3];
      const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
      for (int nt = 0; nt < S_NTILES; nt += 2) {
        const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
        const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
        mmaM16N8K16<UseBf16>(
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
      }
    }

    // Publish partial scores to bank-conflict-free float2 SMEM before the existing sK reuse barrier.
    float* myPartialS = sPartialS + warpId * PARTIAL_S_WARP_STRIDE;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      const int col0 = nt * 8 + tid * 2;
      const int off0 = groupID * PARTIAL_S_ROW_STRIDE + col0;
      const int off1 = (groupID + 8) * PARTIAL_S_ROW_STRIDE + col0;
      *reinterpret_cast<float2*>(myPartialS + off0) = make_float2(sAcc[nt][0], sAcc[nt][1]);
      *reinterpret_cast<float2*>(myPartialS + off1) = make_float2(sAcc[nt][2], sAcc[nt][3]);
    }
    __syncthreads();

    // All warps finished reading sK AND published sPartialS: prefetch next sK overlapped with softmax + P@V.
    if (!useSparse && hasNext) {
      const LongType nextKvStart = kvStart + BKV;
      const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), loopEnd - nextKvStart));
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sK, nextTileSize, nextKvStart, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }

    // Reduce partial scores across D_WARPS for this warp's Q-tile.
    if constexpr (D_WARPS == 2) {
      const int peerWarp = warpQ * 2 + (warpD ^ 1);
      const float* peerPartialS = sPartialS + peerWarp * PARTIAL_S_WARP_STRIDE;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int off0 = groupID * PARTIAL_S_ROW_STRIDE + col0;
        const int off1 = (groupID + 8) * PARTIAL_S_ROW_STRIDE + col0;
        const float2 p0 = *reinterpret_cast<const float2*>(peerPartialS + off0);
        const float2 p1 = *reinterpret_cast<const float2*>(peerPartialS + off1);
        sAcc[nt][0] += p0.x;
        sAcc[nt][1] += p0.y;
        sAcc[nt][2] += p1.x;
        sAcc[nt][3] += p1.y;
      }
    } else {
      const float* qBasePartial = sPartialS + (warpQ * D_WARPS) * PARTIAL_S_WARP_STRIDE;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int off0 = groupID * PARTIAL_S_ROW_STRIDE + col0;
        const int off1 = (groupID + 8) * PARTIAL_S_ROW_STRIDE + col0;
        const float2 a0 = *reinterpret_cast<const float2*>(qBasePartial + off0);
        const float2 b0 = *reinterpret_cast<const float2*>(qBasePartial + PARTIAL_S_WARP_STRIDE + off0);
        const float2 c0 = *reinterpret_cast<const float2*>(qBasePartial + 2 * PARTIAL_S_WARP_STRIDE + off0);
        const float2 d0 = *reinterpret_cast<const float2*>(qBasePartial + 3 * PARTIAL_S_WARP_STRIDE + off0);
        const float2 a1 = *reinterpret_cast<const float2*>(qBasePartial + off1);
        const float2 b1 = *reinterpret_cast<const float2*>(qBasePartial + PARTIAL_S_WARP_STRIDE + off1);
        const float2 c1 = *reinterpret_cast<const float2*>(qBasePartial + 2 * PARTIAL_S_WARP_STRIDE + off1);
        const float2 d1 = *reinterpret_cast<const float2*>(qBasePartial + 3 * PARTIAL_S_WARP_STRIDE + off1);
        sAcc[nt][0] = a0.x + b0.x + c0.x + d0.x;
        sAcc[nt][1] = a0.y + b0.y + c0.y + d0.y;
        sAcc[nt][2] = a1.x + b1.x + c1.x + d1.x;
        sAcc[nt][3] = a1.y + b1.y + c1.y + d1.y;
      }
    }

    const bool tileFullyUnmasked =
        !useSparse &&
        (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
        (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
        attnBias == nullptr;

    float tileMax0 = masked;
    float tileMax1 = masked;
    if (tileFullyUnmasked) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] *= scaleF;
        sAcc[nt][1] *= scaleF;
        sAcc[nt][2] *= scaleF;
        sAcc[nt][3] *= scaleF;
        if (validQ0) {
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
        }
        if (validQ1) {
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
        }
      }
    } else {
      const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(static_cast<LongType>(qRow0)) : 0;
      const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(static_cast<LongType>(qRow1)) : 0;
      const B* biasRow0 = (validQ0 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead0 * biasStride1 + static_cast<LongType>(qRow0) * biasStride2)
          : nullptr;
      const B* biasRow1 = (validQ1 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead1 * biasStride1 + static_cast<LongType>(qRow1) * biasStride2)
          : nullptr;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int col1 = col0 + 1;
        const LongType kv0 = useSparse ? static_cast<LongType>(spSt.tileKv[col0]) : (kvStart + col0);
        const LongType kv1 = useSparse ? static_cast<LongType>(spSt.tileKv[col1]) : (kvStart + col1);
        const uint8_t sm0 = useSparse ? spSt.tileMask[col0] : 0xFFu;
        const uint8_t sm1 = useSparse ? spSt.tileMask[col1] : 0xFFu;
        const bool inTile0 = (col0 < tileSize) && (kv0 >= 0) && (kv0 < writtenKV);
        const bool inTile1 = (col1 < tileSize) && (kv1 >= 0) && (kv1 < writtenKV);

        if (validQ0 && inTile0 && ((sm0 >> qRow0) & 1u) != 0u && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][0] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
          sAcc[nt][0] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][0] = masked;
        }
        if (validQ0 && inTile1 && ((sm1 >> qRow0) & 1u) != 0u && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][1] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
          sAcc[nt][1] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][1] = masked;
        }
        if (validQ1 && inTile0 && ((sm0 >> qRow1) & 1u) != 0u && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][2] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
          sAcc[nt][2] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][2] = masked;
        }
        if (validQ1 && inTile1 && ((sm1 >> qRow1) & 1u) != 0u && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][3] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
          sAcc[nt][3] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][3] = masked;
        }
      }
    }

    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

    const bool hasActive0 = validQ0 && (tileMax0 != masked);
    const bool hasActive1 = validQ1 && (tileMax1 != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
    const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

    float tileSum0 = 0.0f;
    float tileSum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      if (hasActive0) {
        const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
        const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
        sAcc[nt][0] = p0;
        sAcc[nt][1] = p1;
        tileSum0 += p0 + p1;
      } else {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
      }
      if (hasActive1) {
        const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
        const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
        sAcc[nt][2] = p2;
        sAcc[nt][3] = p3;
        tileSum1 += p2 + p3;
      } else {
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }
    }
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

    if (hasActive0) {
      const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
      rowMax0 = frame0.max;
      rowSum0 = blend0.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= blend0.weightScale;
          sAcc[nt][1] *= blend0.weightScale;
        }
      }
      if (blend0.accumulatorWeight != 1.0f) {
        const float aw = blend0.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
          oAcc[nt][0] *= aw;
          oAcc[nt][1] *= aw;
        }
      }
    }
    if (hasActive1) {
      const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
      rowMax1 = frame1.max;
      rowSum1 = blend1.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][2] *= blend1.weightScale;
          sAcc[nt][3] *= blend1.weightScale;
        }
      }
      if (blend1.accumulatorWeight != 1.0f) {
        const float aw = blend1.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
          oAcc[nt][2] *= aw;
          oAcc[nt][3] *= aw;
        }
      }
    }

    uint32_t pReg[P_KTILES][4];
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      pReg[kt][0] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][0], sAcc[kt * 2 + 0][1]);
      pReg[kt][1] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][2], sAcc[kt * 2 + 0][3]);
      pReg[kt][2] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][0], sAcc[kt * 2 + 1][1]);
      pReg[kt][3] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][2], sAcc[kt * 2 + 1][3]);
    }

    if (!useSparse && hasNext) {
      cpAsyncWaitGroup<1>();
    } else {
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      const uint32_t a0 = pReg[kt][0];
      const uint32_t a1 = pReg[kt][1];
      const uint32_t a2 = pReg[kt][2];
      const uint32_t a3 = pReg[kt][3];
      const int vRow = kt * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
#pragma unroll
      for (int nt = 0; nt < WARP_O_NTILES; nt += 2) {
        const int globalNt = oWarpNTileBase + nt;
        const int vChunk = globalNt + (ldMatIdx >> 1);
        const uint16_t* vPtr = sV + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
        mmaM16N8K16<UseBf16>(
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
      }
    }
    if (hasNext) __syncthreads();
  }

  const float outScale0 = (validQ0 && rowSum0 > 0.0f)
      ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv)
      : 0.0f;
  const float outScale1 = (validQ1 && rowSum1 > 0.0f)
      ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv)
      : 0.0f;
  const LongType outIdx0 = validQ0
      ? (((batchIdx * seqQ + static_cast<LongType>(qRow0)) * numQHeads + qHead0) *
             static_cast<LongType>(numSplits) +
         static_cast<LongType>(splitIdx))
      : 0;
  const LongType outIdx1 = validQ1
      ? (((batchIdx * seqQ + static_cast<LongType>(qRow1)) * numQHeads + qHead1) *
             static_cast<LongType>(numSplits) +
         static_cast<LongType>(splitIdx))
      : 0;
  float* dstOut0 = validQ0 ? (partialOut + outIdx0 * valueDim) : nullptr;
  float* dstOut1 = validQ1 ? (partialOut + outIdx1 * valueDim) : nullptr;
#pragma unroll
  for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
    const int globalNt = oWarpNTileBase + nt;
    const int col0 = globalNt * 8 + tid * 2;
    const int col1 = col0 + 1;
    if (validQ0) {
      if (col0 < vDim) dstOut0[col0] = oAcc[nt][0] * outScale0;
      if (col1 < vDim) dstOut0[col1] = oAcc[nt][1] * outScale0;
    }
    if (validQ1) {
      if (col0 < vDim) dstOut1[col0] = oAcc[nt][2] * outScale1;
      if (col1 < vDim) dstOut1[col1] = oAcc[nt][3] * outScale1;
    }
  }
  if (warpD == 0 && tid == 0) {
    if (validQ0) {
      partialMax[outIdx0] = rowMax0;
      partialSum[outIdx0] = rowSum0;
    }
    if (validQ1) {
      partialMax[outIdx1] = rowMax1;
      partialSum[outIdx1] = rowSum1;
    }
  }
#else
  (void)query; (void)key; (void)value; (void)currentKeyWindow; (void)currentValueWindow;
  (void)currentKvPosition; (void)currentSeq; (void)attnBias;
  (void)partialOut; (void)partialMax; (void)partialSum;
  (void)batch; (void)seqQ; (void)seqKV; (void)numQHeads; (void)numKvHeads;
  (void)headDim; (void)valueDim; (void)headsPerKvHead; (void)numSplits;
  (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2; (void)kStride3;
  (void)vStride0; (void)vStride1; (void)vStride2; (void)vStride3;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)writeCurrentToCacheCode; (void)sparseParams; (void)status;
#endif
}

//////////////////////////////////////////////////////////////////////////////
// 4-warp split-D Tensor Core (mma.sync.aligned.m16n8k16) split-KV decode kernel
// for headDim in (256, 512] and totalQ <= 16 (e.g., Gemma-4 global attention
// D=512, G=8, K==V).
// All 4 warps share the <= 16 queries and split D=512 into four disjoint 128-col
// slices: each warp holds only 8 K-tiles of Q (32 regs) and 16 N-tiles of O
// (64 regs), fitting 2 CTAs/SM in 40.25 KB SMEM (32 KB sKV + 8.25 KB sPartialS)
// with zero idle warps and zero V reload when K == V (sameKV).
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename KV, typename B, bool UseBf16, int BKV = 32, int MinBlocksPerSm = 2>
SD_KERNEL __launch_bounds__(GQA_MMA_THREADS, MinBlocksPerSm) void fusedGQADecodeMultiQMmaDim512SplitKernel(
    const T* __restrict__ query,
    KV* __restrict__ key,
    KV* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    float* __restrict__ partialOut,
    float* __restrict__ partialMax,
    float* __restrict__ partialSum,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType valueDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1,
    const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1,
    const LongType vStride2, const LongType vStride3,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const int32_t writeCurrentToCacheCode,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int PADDED_DIM = 512;
  constexpr int WARP_D_TILES = 8;   // 8 * 16 = 128 cols per warp
  constexpr int WARP_O_NTILES = 16; // 16 * 8 = 128 cols per warp
  constexpr int S_NTILES = BKV / 8;
  constexpr int P_KTILES = BKV / 16;
  constexpr int PARTIAL_S_WARP_FLOATS = S_NTILES * 128; // SoA [warp][nt][4][32]: 0 bank conflicts
  static_assert((BKV % 16) == 0 && (S_NTILES % 2) == 0, "fusedGQADecodeMultiQMmaDim512SplitKernel: BKV must be multiple of 16");

  const LongType kvHead = static_cast<LongType>(blockIdx.x);
  const int splitIdx = static_cast<int>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int G = static_cast<int>(headsPerKvHead);
  const int Q = static_cast<int>(seqQ);
  const int totalQ = G * Q;
  const LongType h0 = kvHead * headsPerKvHead;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW, cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  KV* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
  KV* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
  const T* currentKBase = validCurrentWindow
      ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2)
      : nullptr;
  const T* currentVBase = validCurrentWindow
      ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2)
      : nullptr;

  if (writeCurrentToCacheCode != 0 && validCurrentWindow && splitIdx == 0) {
    flashWriteCurrentKvWindow<T, KV>(
        currentKBase, currentVBase, Kbase, Vbase,
        currentStart, currentSeq, headDim, valueDim,
        currentKStride1, currentKStride3, currentVStride1, currentVStride3,
        kStride1, kStride3, vStride1, vStride3);
    __syncthreads();
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  const LongType firstQueryPos = cacheWindow.queryPosition(0);
  const LongType lastQueryPos = cacheWindow.queryPosition(seqQ - 1);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = lastQueryPos + 1 < rawMaxKV ? lastQueryPos + 1 : rawMaxKV;
  } else if (windowSize > 0) {
    rawMaxKV = lastQueryPos + static_cast<LongType>(windowSize) < rawMaxKV
                   ? lastQueryPos + static_cast<LongType>(windowSize)
                   : rawMaxKV;
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? firstQueryPos - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? (rawMinKV < maxKV ? rawMinKV : maxKV) : 0;
  const LongType activeKV = maxKV - minKV;
  constexpr LongType kMinRowsPerSplit = BKV;
  const LongType rawPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType perSplit = rawPerSplit < kMinRowsPerSplit ? kMinRowsPerSplit : rawPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * perSplit;
  const LongType splitEnd = (splitStart + perSplit < maxKV) ? (splitStart + perSplit) : maxKV;

  const int threadId = static_cast<int>(threadIdx.x);
  if (splitStart >= splitEnd) {
    if (threadId < totalQ) {
      const int qRow = threadId / G;
      const int g = threadId - qRow * G;
      const LongType outIdx =
          ((batchIdx * seqQ + static_cast<LongType>(qRow)) * numQHeads + (h0 + static_cast<LongType>(g))) *
              static_cast<LongType>(numSplits) +
          static_cast<LongType>(splitIdx);
      partialMax[outIdx] = masked;
      partialSum[outIdx] = 0.0f;
    }
    return;
  }

  const int warpId = threadId >> 5;
  const int lane = threadId & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  const int dWarpTileBase = warpId * WARP_D_TILES;
  const int oWarpNTileBase = warpId * WARP_O_NTILES;

  const int qIdx0 = groupID;
  const int qIdx1 = groupID + 8;
  const bool validQ0 = qIdx0 < totalQ;
  const bool validQ1 = qIdx1 < totalQ;
  const int qRow0 = validQ0 ? (qIdx0 / G) : 0;
  const int g0 = validQ0 ? (qIdx0 - qRow0 * G) : 0;
  const int qRow1 = validQ1 ? (qIdx1 / G) : 0;
  const int g1 = validQ1 ? (qIdx1 - qRow1 * G) : 0;
  const LongType qHead0 = h0 + static_cast<LongType>(g0);
  const LongType qHead1 = h0 + static_cast<LongType>(g1);
  const int hDim = static_cast<int>(headDim);
  const int vDim = static_cast<int>(valueDim);

  const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow0) * qStride1 + qHead0 * qStride2) : nullptr;
  const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + static_cast<LongType>(qRow1) * qStride1 + qHead1 * qStride2) : nullptr;

  const bool sameKV =
      (reinterpret_cast<uintptr_t>(Kbase) == reinterpret_cast<uintptr_t>(Vbase)) &&
      (headDim == valueDim) && (kStride1 == vStride1) && (kStride3 == vStride3) &&
      (!validCurrentWindow ||
       (reinterpret_cast<uintptr_t>(currentKBase) == reinterpret_cast<uintptr_t>(currentVBase) &&
        currentKStride1 == currentVStride1 && currentKStride3 == currentVStride3));

  extern __shared__ char sharedMem[];
  uint16_t* sKV0 = reinterpret_cast<uint16_t*>(sharedMem);
  uint16_t* sKV1 = sKV0 + static_cast<size_t>(BKV) * PADDED_DIM;
  float* sPartialS = reinterpret_cast<float*>(sKV1 + static_cast<size_t>(BKV) * PADDED_DIM);

  // Each warp loads only its 128-col slice of Q (8 K-tiles = 32 regs) once.
  uint32_t qReg[WARP_D_TILES][4];
#pragma unroll
  for (int lkt = 0; lkt < WARP_D_TILES; ++lkt) {
    const int kt = dWarpTileBase + lkt;
    const int cLo = kt * 16 + tid * 2;
    const int cHi = cLo + 8;
    const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
    const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
    const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
    const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
    const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
    const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
    const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
    const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
    qReg[lkt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
    qReg[lkt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
    qReg[lkt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
    qReg[lkt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
  }

  float oAcc[WARP_O_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;
  const LongType firstQPos = cacheWindow.queryPosition(0);

  // Prologue: start async cp.async.cg fetch of first K tile into sKV0.
  {
    const int firstTileSize = static_cast<int>(min(static_cast<LongType>(BKV), splitEnd - splitStart));
    stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
        sKV0, firstTileSize, splitStart, hDim,
        Kbase, kStride1, kStride3,
        currentKBase, currentKStride1, currentKStride3,
        validCurrentWindow, currentStart, currentSeq);
    cpAsyncCommitGroup();
  }

  int stage = 0;
  for (LongType kvStart = splitStart; kvStart < splitEnd; kvStart += BKV) {
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), splitEnd - kvStart));
    const bool hasNext = (kvStart + BKV < splitEnd);
    uint16_t* sKCur = sameKV ? ((stage == 0) ? sKV0 : sKV1) : sKV0;
    uint16_t* sVCur = sameKV ? sKCur : sKV1;

    // Step 1: Overlap next tile (sameKV) or curr V tile (!sameKV) async fetch with Q_w @ K_w^T + softmax.
    if (sameKV) {
      if (hasNext) {
        uint16_t* sKNext = (stage == 0) ? sKV1 : sKV0;
        const LongType nextKvStart = kvStart + BKV;
        const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), splitEnd - nextKvStart));
        stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
            sKNext, nextTileSize, nextKvStart, hDim,
            Kbase, kStride1, kStride3,
            currentKBase, currentKStride1, currentKStride3,
            validCurrentWindow, currentStart, currentSeq);
        cpAsyncCommitGroup();
        cpAsyncWaitGroup<1>();
      } else {
        cpAsyncWaitGroup<0>();
      }
    } else {
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sVCur, tileSize, kvStart, vDim,
          Vbase, vStride1, vStride3,
          currentVBase, currentVStride1, currentVStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<1>();
    }
    __syncthreads();

    // Step 2: Each warp computes its 128-col partial dot product S_w = Q_w @ K_w^T via Tensor Cores.
    float sAcc[S_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] = 0.0f;
      sAcc[nt][1] = 0.0f;
      sAcc[nt][2] = 0.0f;
      sAcc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int lkt = 0; lkt < WARP_D_TILES; ++lkt) {
      const int kt = dWarpTileBase + lkt;
      const uint32_t a0 = qReg[lkt][0];
      const uint32_t a1 = qReg[lkt][1];
      const uint32_t a2 = qReg[lkt][2];
      const uint32_t a3 = qReg[lkt][3];
      const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
      for (int nt = 0; nt < S_NTILES; nt += 2) {
        const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
        const uint16_t* kPtr = sKCur + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
        mmaM16N8K16<UseBf16>(
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
      }
    }

    // Step 3: Publish warp partial scores to zero-bank-conflict SoA SMEM; wait for all 4 warps.
    float* myPartialS = sPartialS + warpId * PARTIAL_S_WARP_FLOATS + lane;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      myPartialS[nt * 128 + 0]  = sAcc[nt][0];
      myPartialS[nt * 128 + 32] = sAcc[nt][1];
      myPartialS[nt * 128 + 64] = sAcc[nt][2];
      myPartialS[nt * 128 + 96] = sAcc[nt][3];
    }
    __syncthreads();

    // Step 4: When V != K, prefetch next K tile into sKV0 overlapped with score reduction + softmax + P@V.
    if (!sameKV && hasNext) {
      const LongType nextKvStart = kvStart + BKV;
      const int nextTileSize = static_cast<int>(min(static_cast<LongType>(BKV), splitEnd - nextKvStart));
      stageGqaMmaRowsSwizzled<T, KV, UseBf16, PADDED_DIM, BKV>(
          sKV0, nextTileSize, nextKvStart, hDim,
          Kbase, kStride1, kStride3,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      cpAsyncCommitGroup();
    }

    // Step 5: All 4 warps sum the 4 partial scores in fixed order and compute identical softmax P + rescale own oAcc.
    const float* p0 = sPartialS + lane;
    const float* p1 = p0 + PARTIAL_S_WARP_FLOATS;
    const float* p2 = p1 + PARTIAL_S_WARP_FLOATS;
    const float* p3 = p2 + PARTIAL_S_WARP_FLOATS;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      const int baseOff = nt * 128;
      sAcc[nt][0] = p0[baseOff + 0]  + p1[baseOff + 0]  + p2[baseOff + 0]  + p3[baseOff + 0];
      sAcc[nt][1] = p0[baseOff + 32] + p1[baseOff + 32] + p2[baseOff + 32] + p3[baseOff + 32];
      sAcc[nt][2] = p0[baseOff + 64] + p1[baseOff + 64] + p2[baseOff + 64] + p3[baseOff + 64];
      sAcc[nt][3] = p0[baseOff + 96] + p1[baseOff + 96] + p2[baseOff + 96] + p3[baseOff + 96];
    }

    const bool tileFullyUnmasked =
        (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
        (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
        attnBias == nullptr;

    float tileMax0 = masked;
    float tileMax1 = masked;
    if (tileFullyUnmasked) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] *= scaleF;
        sAcc[nt][1] *= scaleF;
        sAcc[nt][2] *= scaleF;
        sAcc[nt][3] *= scaleF;
        if (validQ0) {
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
        }
        if (validQ1) {
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
        }
      }
    } else {
      const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(static_cast<LongType>(qRow0)) : 0;
      const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(static_cast<LongType>(qRow1)) : 0;
      const B* biasRow0 = (validQ0 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead0 * biasStride1 + static_cast<LongType>(qRow0) * biasStride2)
          : nullptr;
      const B* biasRow1 = (validQ1 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead1 * biasStride1 + static_cast<LongType>(qRow1) * biasStride2)
          : nullptr;
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int col1 = col0 + 1;
        const LongType kv0 = kvStart + col0;
        const LongType kv1 = kvStart + col1;
        const bool inTile0 = (col0 < tileSize) && (kv0 < writtenKV);
        const bool inTile1 = (col1 < tileSize) && (kv1 < writtenKV);

        if (validQ0 && inTile0 && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][0] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
          sAcc[nt][0] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][0] = masked;
        }
        if (validQ0 && inTile1 && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][1] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
          sAcc[nt][1] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][1] = masked;
        }
        if (validQ1 && inTile0 && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][2] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
          sAcc[nt][2] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][2] = masked;
        }
        if (validQ1 && inTile1 && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][3] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
          sAcc[nt][3] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][3] = masked;
        }
      }
    }

    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

    const bool hasActive0 = validQ0 && (tileMax0 != masked);
    const bool hasActive1 = validQ1 && (tileMax1 != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
    const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

    float tileSum0 = 0.0f;
    float tileSum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      if (hasActive0) {
        const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
        const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
        sAcc[nt][0] = p0;
        sAcc[nt][1] = p1;
        tileSum0 += p0 + p1;
      } else {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
      }
      if (hasActive1) {
        const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
        const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
        sAcc[nt][2] = p2;
        sAcc[nt][3] = p3;
        tileSum1 += p2 + p3;
      } else {
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }
    }
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

    if (hasActive0) {
      const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
      rowMax0 = frame0.max;
      rowSum0 = blend0.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= blend0.weightScale;
          sAcc[nt][1] *= blend0.weightScale;
        }
      }
      if (blend0.accumulatorWeight != 1.0f) {
        const float aw = blend0.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
          oAcc[nt][0] *= aw;
          oAcc[nt][1] *= aw;
        }
      }
    }
    if (hasActive1) {
      const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
      rowMax1 = frame1.max;
      rowSum1 = blend1.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][2] *= blend1.weightScale;
          sAcc[nt][3] *= blend1.weightScale;
        }
      }
      if (blend1.accumulatorWeight != 1.0f) {
        const float aw = blend1.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
          oAcc[nt][2] *= aw;
          oAcc[nt][3] *= aw;
        }
      }
    }

    uint32_t pReg[P_KTILES][4];
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      pReg[kt][0] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][0], sAcc[kt * 2 + 0][1]);
      pReg[kt][1] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][2], sAcc[kt * 2 + 0][3]);
      pReg[kt][2] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][0], sAcc[kt * 2 + 1][1]);
      pReg[kt][3] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][2], sAcc[kt * 2 + 1][3]);
    }

    if (!sameKV) {
      if (hasNext) {
        cpAsyncWaitGroup<1>();
      } else {
        cpAsyncWaitGroup<0>();
      }
      __syncthreads();
    }

    // Step 6: Each warp accumulates its own 128-col slice of O += P @ V via Tensor Cores.
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      const uint32_t a0 = pReg[kt][0];
      const uint32_t a1 = pReg[kt][1];
      const uint32_t a2 = pReg[kt][2];
      const uint32_t a3 = pReg[kt][3];
      const int vRow = kt * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
#pragma unroll
      for (int nt = 0; nt < WARP_O_NTILES; nt += 2) {
        const int globalNt = oWarpNTileBase + nt;
        const int vChunk = globalNt + (ldMatIdx >> 1);
        const uint16_t* vPtr = sVCur + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
        mmaM16N8K16<UseBf16>(
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
      }
    }
    if (hasNext) {
      __syncthreads();
      stage ^= 1;
    }
  }

  // Step 7: Each warp writes its disjoint 128-col slice of partialOut; warp 0 writes partialMax/Sum.
  const float outScale0 = (validQ0 && rowSum0 > 0.0f)
      ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv)
      : 0.0f;
  const float outScale1 = (validQ1 && rowSum1 > 0.0f)
      ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv)
      : 0.0f;
  const LongType outIdx0 = validQ0
      ? (((batchIdx * seqQ + static_cast<LongType>(qRow0)) * numQHeads + qHead0) *
             static_cast<LongType>(numSplits) +
         static_cast<LongType>(splitIdx))
      : 0;
  const LongType outIdx1 = validQ1
      ? (((batchIdx * seqQ + static_cast<LongType>(qRow1)) * numQHeads + qHead1) *
             static_cast<LongType>(numSplits) +
         static_cast<LongType>(splitIdx))
      : 0;
  float* dstOut0 = validQ0 ? (partialOut + outIdx0 * valueDim) : nullptr;
  float* dstOut1 = validQ1 ? (partialOut + outIdx1 * valueDim) : nullptr;
#pragma unroll
  for (int nt = 0; nt < WARP_O_NTILES; ++nt) {
    const int globalNt = oWarpNTileBase + nt;
    const int col0 = globalNt * 8 + tid * 2;
    const int col1 = col0 + 1;
    if (validQ0) {
      if (col0 < vDim) dstOut0[col0] = oAcc[nt][0] * outScale0;
      if (col1 < vDim) dstOut0[col1] = oAcc[nt][1] * outScale0;
    }
    if (validQ1) {
      if (col0 < vDim) dstOut1[col0] = oAcc[nt][2] * outScale1;
      if (col1 < vDim) dstOut1[col1] = oAcc[nt][3] * outScale1;
    }
  }
  if (warpId == 0 && tid == 0) {
    if (validQ0) {
      partialMax[outIdx0] = rowMax0;
      partialSum[outIdx0] = rowSum0;
    }
    if (validQ1) {
      partialMax[outIdx1] = rowMax1;
      partialSum[outIdx1] = rowSum1;
    }
  }
#else
  (void)query; (void)key; (void)value; (void)currentKeyWindow; (void)currentValueWindow;
  (void)currentKvPosition; (void)currentSeq; (void)attnBias;
  (void)partialOut; (void)partialMax; (void)partialSum;
  (void)batch; (void)seqQ; (void)seqKV; (void)numQHeads; (void)numKvHeads;
  (void)headDim; (void)valueDim; (void)headsPerKvHead; (void)numSplits;
  (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2; (void)kStride3;
  (void)vStride0; (void)vStride1; (void)vStride2; (void)vStride3;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)writeCurrentToCacheCode; (void)status;
#endif
}

//////////////////////////////////////////////////////////////////////////////
// Launcher for fused GQA decode/prefill — templated on (Q/O dtype T, KV dtype KV, bias dtype B)
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename KV, typename B>
void fusedGQADecodeImplLauncher(
   const int blocksPerGrid, const int threadsPerBlock,
   const int sharedMem, const cudaStream_t* stream,
   const void* vQuery, void* vKey, void* vValue,
   const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
   KvPositionArg vCurrentKvPosition, LongType currentSeq,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV,
   LongType numQHeads, LongType numKvHeads,
   LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
   LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
   LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
   LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
   LongType currentKStride0, LongType currentKStride1,
   LongType currentKStride2, LongType currentKStride3,
   LongType currentVStride0, LongType currentVStride1,
   LongType currentVStride2, LongType currentVStride3,
   LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
   LongType biasStride0, LongType biasStride1,
   LongType biasStride2, LongType biasStride3,
   int32_t writeCurrentToCacheCode,
   GqaDecodeRopeParams ropeParams,
   GqaOutputGateParams outputGateParams,
   GqaSparseBlockParams sparseParams,
   int32_t* status) {

 auto query = reinterpret_cast<const T*>(vQuery);
 auto key = reinterpret_cast<KV*>(vKey);
 auto value = reinterpret_cast<KV*>(vValue);
 auto currentKeyWindow = vCurrentKeyWindow != nullptr
     ? reinterpret_cast<const T*>(vCurrentKeyWindow) : nullptr;
 auto currentValueWindow = vCurrentValueWindow != nullptr
     ? reinterpret_cast<const T*>(vCurrentValueWindow) : nullptr;
 KvPositionArg currentKvPosition = vCurrentKvPosition;
 auto attnBias = vAttnBias != nullptr ? reinterpret_cast<const B*>(vAttnBias) : nullptr;
 auto output = reinterpret_cast<T*>(vOutput);

 using AccT = typename FlashAccType<T>::type;

 // FlashAttention-2 Q-tiled prefill fast path (seqQ >= 32, float accumulator, dim <= 512).
 // Keeps seqQ == 1 decode and small MTP verification (seqQ < 32) on the decode kernels,
 // and respects explicit BLOCK_SIZE_FUSED_GQA_DECODE overrides by falling back to the decode kernel.
 if constexpr (sizeof(AccT) == sizeof(float)) {
   const LongType maxDim = headDim > valueDim ? headDim : valueDim;
   if (seqQ >= 32 &&
       headDim > 0 && headDim <= 512 &&
       valueDim > 0 && valueDim <= 512 &&
       numQHeads <= 65535 && batch <= 65535 &&
       static_cast<int>(getLaunchDims("fused_gqa_decode").y) <= 0) {
     // Tensor Core MMA prefill fast path (sm_80+, dim <= 512) for 16-bit KV/Q storage or
     // when cublasTf32Enabled() opts into reduced-mantissa Tensor Core math.
     constexpr bool isHalfT =
#if defined(HAS_FLOAT16)
         std::is_same<T, float16>::value;
#else
         false;
#endif
     constexpr bool isHalfKV =
#if defined(HAS_FLOAT16)
         std::is_same<KV, float16>::value;
#else
         false;
#endif
     constexpr bool isBf16T =
#if defined(HAS_BFLOAT16)
         std::is_same<T, bfloat16>::value;
#else
         false;
#endif
     constexpr bool isBf16KV =
#if defined(HAS_BFLOAT16)
         std::is_same<KV, bfloat16>::value;
#else
         false;
#endif
     constexpr bool useBf16Mma = isBf16KV || isBf16T;
     constexpr bool lowPrecStorage = isHalfKV || isBf16KV || isHalfT || isBf16T;
     const bool mmaAllowed = lowPrecStorage || sd::Environment::getInstance().cublasTf32Enabled();
     int mmaDev = 0;
     const LongType qTilesMma = (seqQ + GQA_MMA_BQ - 1) / GQA_MMA_BQ;
     const LongType qBlocksPerKvHead = qTilesMma * headsPerKvHead;
     if (mmaAllowed && maxDim <= 256 && qBlocksPerKvHead <= 2147483647LL &&
         numKvHeads <= 65535 && batch <= 65535 &&
         !zluda::isZludaRuntimeAvailable() &&
         cudaGetDevice(&mmaDev) == cudaSuccess &&
         gqaDecodeDeviceSmMajor(mmaDev) >= 8) {
       const LongType paddedDimMma = maxDim <= 64 ? 64 : (maxDim <= 128 ? 128 : 256);
       const LongType bkvMma = maxDim <= 128 ? GQA_MMA_BKV : 32;
       // D<=128 stages sK + sV (2 * bkvMma * paddedDimMma); D=256 stages sQ (64*256) + reused sKV (32*256) = 48 KB.
       const size_t mmaSmem = maxDim <= 128
           ? static_cast<size_t>(2 * bkvMma * paddedDimMma) * sizeof(uint16_t)
           : static_cast<size_t>((GQA_MMA_BQ + bkvMma) * paddedDimMma) * sizeof(uint16_t);
       const dim3 mmaGrid(static_cast<unsigned int>(qBlocksPerKvHead),
                          static_cast<unsigned int>(numKvHeads),
                          static_cast<unsigned int>(batch));
       if (maxDim <= 64) {
         launchFusedGQAPrefillMma<T, KV, B, useBf16Mma, 4, GQA_MMA_BKV, 2>(
             mmaGrid, mmaSmem, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, sparseParams, status);
       } else if (maxDim <= 128) {
         if (seqQ >= 256) {
           // Round 78: 4-warp BQ=64, BKV=32, 3 CTAs/SM = 12 warps/SM (+50% occupancy vs 8-warp 1-CTA/SM):
           // 16 KB SMEM/CTA (3 x 16 = 48 KB standard SMEM) and zero-spill REG<=160 (vs STACK:48 at BKV=64).
           const size_t mmaSmem128_32 = static_cast<size_t>(2 * 32 * 128) * sizeof(uint16_t);
           launchFusedGQAPrefillMma<T, KV, B, useBf16Mma, 8, 32, 3, 4>(
               mmaGrid, mmaSmem128_32, stream,
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, output,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               oStride0, oStride1, oStride2, oStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               outputGateParams, sparseParams, status);
         } else {
           launchFusedGQAPrefillMma<T, KV, B, useBf16Mma, 8, GQA_MMA_BKV, 2>(
               mmaGrid, mmaSmem, stream,
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, output,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               oStride0, oStride1, oStride2, oStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               outputGateParams, sparseParams, status);
         }
       } else if (seqQ >= 256 &&
                  ((seqQ + 127) / 128) * numQHeads * batch >= static_cast<LongType>(gqaDecodeDeviceSmCount(mmaDev)) &&
                  gqaDecodeDeviceMaxOptinSmem(mmaDev) >=
                      (98304 + ((sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0)
                                    ? static_cast<int>(GQA_SPARSE_BITMAP_WORDS * sizeof(uint32_t))
                                    : 0) + 1024)) {
         // 8-warp 96 KB opt-in SMEM prefill (BQ=128, BKV=32 with separate 16 KB sK + 16 KB sV):
         // outperforms Split-D BQ=64/BKV=64 on DGX Spark GB10 (-20ms Gemma-4 D=256, -12ms Qwen3.6 D=256)
         // because BQ=128 halves global K/V DRAM reads and avoids Split-D sPartialS barriers.
         const LongType qTiles256_8w = (seqQ + 127) / 128;
         const dim3 mmaGrid256_8w(static_cast<unsigned int>(qTiles256_8w * headsPerKvHead),
                                  static_cast<unsigned int>(numKvHeads),
                                  static_cast<unsigned int>(batch));
         const size_t mmaSmem256_8w = static_cast<size_t>((128 + 2 * 32) * 256) * sizeof(uint16_t);
         launchFusedGQAPrefillMma<T, KV, B, useBf16Mma, 16, 32, 1, 8>(
             mmaGrid256_8w, mmaSmem256_8w, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, sparseParams, status);
       } else {
         launchFusedGQAPrefillMma<T, KV, B, useBf16Mma, 16, 32, 2>(
             mmaGrid, mmaSmem, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, sparseParams, status);
       }
       if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
         DebugHelper::checkGlobalErrorCode("fusedGQAPrefillMma failed");
       }
       return;
     }

     const LongType qTilesMma512 = (seqQ + GQA_MMA_512_BQ - 1) / GQA_MMA_512_BQ;
     const LongType qBlocksPerKvHead512 = qTilesMma512 * headsPerKvHead;
     if (mmaAllowed && maxDim > 256 && maxDim <= 512 && qBlocksPerKvHead512 <= 2147483647LL &&
         numKvHeads <= 65535 && batch <= 65535 &&
         !zluda::isZludaRuntimeAvailable() &&
         cudaGetDevice(&mmaDev) == cudaSuccess &&
         gqaDecodeDeviceSmMajor(mmaDev) >= 8) {
       const bool sameKV512 =
           (key == value) && (headDim == valueDim) &&
           (kStride0 == vStride0) && (kStride1 == vStride1) &&
           (kStride2 == vStride2) && (kStride3 == vStride3) &&
           (currentKeyWindow == currentValueWindow) &&
           (currentKStride0 == currentVStride0) && (currentKStride1 == currentVStride1) &&
           (currentKStride2 == currentVStride2) && (currentKStride3 == currentVStride3);
       const dim3 mmaGrid512(static_cast<unsigned int>(qBlocksPerKvHead512),
                             static_cast<unsigned int>(numKvHeads),
                             static_cast<unsigned int>(batch));
       if (sameKV512) {
         constexpr int kSameKvBkv = 32;
         const size_t mmaSmem512Same =
             static_cast<size_t>(kSameKvBkv * 512) * sizeof(uint16_t) +
             static_cast<size_t>(2 * 2 * 32 * (kSameKvBkv / 8) * 4) * sizeof(float);
         launchFusedGQAPrefillMmaDim512<T, KV, B, useBf16Mma, true, kSameKvBkv, 1>(
             mmaGrid512, mmaSmem512Same, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, status);
       } else if (seqQ >= 256 &&
                  ((seqQ + 63) / 64) * numQHeads * batch >= static_cast<LongType>(gqaDecodeDeviceSmCount(mmaDev)) &&
                  gqaDecodeDeviceMaxOptinSmem(mmaDev) >= 98304) {
         // 8-warp 96 KB opt-in SMEM prefill (BQ=64, BKV=32, 1 CTA/SM = 8 warps/SM):
         // sQ (64x512 = 64 KB) + reused sKV (32x512 = 32 KB, hosting K -> 16 KB sPartialS -> V).
         // Halves K+V traffic, sQ reloads, and the 6-barrier-per-tile overhead on Gemma-4 global prefill.
         const LongType qTiles512_8w = (seqQ + 63) / 64;
         const dim3 mmaGrid512_8w(static_cast<unsigned int>(qTiles512_8w * headsPerKvHead),
                                  static_cast<unsigned int>(numKvHeads),
                                  static_cast<unsigned int>(batch));
         const size_t mmaSmem512_8w = static_cast<size_t>((64 + 32) * 512) * sizeof(uint16_t);
         launchFusedGQAPrefillMmaDim512<T, KV, B, useBf16Mma, false, 32, 1, 8>(
             mmaGrid512_8w, mmaSmem512_8w, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, status);
       } else {
         // sQ (32x512 = 32 KB) + reused sKV (16x512 = 16 KB, hosting K -> 4 KB sPartialS -> V) = 48 KB -> 2 CTAs/SM.
         const size_t mmaSmem512 =
             static_cast<size_t>((GQA_MMA_512_BQ + GQA_MMA_512_BKV) * 512) * sizeof(uint16_t);
         launchFusedGQAPrefillMmaDim512<T, KV, B, useBf16Mma, false, GQA_MMA_512_BKV, 2>(
             mmaGrid512, mmaSmem512, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, status);
       }
       if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
         DebugHelper::checkGlobalErrorCode("fusedGQAPrefillMmaDim512 failed");
       }
       return;
     }

     // Keep short FP32 single-tile attention (seqKV <= 256) on fusedGQADecodeKernel so
     // native CUDA and Triton's AttentionStageHooks single-tile lowering share the exact
     // same 1-lane dot and 256-key single-pass softmax contract (0 ULP parity).
     if (maxDim <= 64 && (lowPrecStorage || seqKV > GQA_DECODE_TILE_SIZE_KV)) {
       const LongType qTiles64 = (seqQ + GQA_PREFILL64_BQ - 1) / GQA_PREFILL64_BQ;
       const size_t layoutSmem64 = static_cast<size_t>(
           64 * GQA_PREFILL64_BQ + GQA_PREFILL64_BKV * 64 + GQA_PREFILL64_BKV * GQA_PREFILL64_BQ) * sizeof(float);
       const size_t prefillSmem64 = layoutSmem64 > static_cast<size_t>(sharedMem)
           ? layoutSmem64
           : static_cast<size_t>(sharedMem);
       if (sparseParams.blocks == nullptr && qTiles64 <= 65535 && prefillSmem64 <= 48 * 1024) {
         const dim3 prefillGrid64(static_cast<unsigned int>(numQHeads),
                                  static_cast<unsigned int>(batch),
                                  static_cast<unsigned int>(qTiles64));
         launchFusedGQAPrefillDim64<T, KV, B>(
             prefillGrid64, prefillSmem64, stream,
             query, key, value,
             currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
             attnBias, output,
             batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
             headsPerKvHead, scale, isCausal, windowSize,
             qStride0, qStride1, qStride2, qStride3,
             kStride0, kStride1, kStride2, kStride3,
             vStride0, vStride1, vStride2, vStride3,
             currentKStride0, currentKStride1, currentKStride2, currentKStride3,
             currentVStride0, currentVStride1, currentVStride2, currentVStride3,
             oStride0, oStride1, oStride2, oStride3,
             biasStride0, biasStride1, biasStride2, biasStride3,
             outputGateParams, status);
         if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
           DebugHelper::checkGlobalErrorCode("fusedGQAPrefillDim64 failed");
         }
         return;
       }
     }

     const LongType qTiles = (seqQ + GQA_PREFILL_BQ - 1) / GQA_PREFILL_BQ;
     if (sparseParams.blocks == nullptr && maxDim <= 256 && qTiles <= 65535 && (lowPrecStorage || seqKV > GQA_DECODE_TILE_SIZE_KV)) {
       const LongType paddedDim = maxDim <= 64 ? 64 : (maxDim <= 128 ? 128 : 256);
       const size_t layoutSmem = static_cast<size_t>(
           GQA_PREFILL_BKV * paddedDim + GQA_PREFILL_BQ * (GQA_PREFILL_BKV + 1)) * sizeof(float);
       const size_t prefillSmem = layoutSmem > static_cast<size_t>(sharedMem)
           ? layoutSmem
           : static_cast<size_t>(sharedMem);
       if (prefillSmem <= 48 * 1024) {
         const dim3 prefillGrid(static_cast<unsigned int>(numQHeads),
                                static_cast<unsigned int>(batch),
                                static_cast<unsigned int>(qTiles));
         if (maxDim <= 64) {
           launchFusedGQAPrefill<T, KV, B, 16>(
               prefillGrid, prefillSmem, stream,
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, output,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               oStride0, oStride1, oStride2, oStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               outputGateParams, status);
         } else if (maxDim <= 128) {
           launchFusedGQAPrefill<T, KV, B, 32>(
               prefillGrid, prefillSmem, stream,
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, output,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               oStride0, oStride1, oStride2, oStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               outputGateParams, status);
         } else {
           launchFusedGQAPrefill<T, KV, B, 64>(
               prefillGrid, prefillSmem, stream,
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, output,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               oStride0, oStride1, oStride2, oStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               outputGateParams, status);
         }
         if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
           DebugHelper::checkGlobalErrorCode("fusedGQAPrefill failed");
         }
         return;
       }
     }
   }
 }

 validateFusedGQADecodeGrid(numQHeads, batch, seqQ);

 // Flash-Decoding Split-KV fast path for single-query decode with long KV caches.
 // Supports headDim/valueDim up to 576 (Gemma-4 512-dim global layers and DeepSeek MLA (576, 512) / (128, 512)).
 if (sparseParams.blocks == nullptr &&
     seqQ == 1 && seqKV >= 512 && headDim >= 32 && headDim <= 576 && valueDim >= 32 && valueDim <= 576 &&
     numQHeads <= 65535 && batch <= 65535) {
   const LongType totalHeads = numQHeads * batch;
   int dev = 0;
   if (cudaGetDevice(&dev) == cudaSuccess) {
     const int smCount = gqaDecodeDeviceSmCount(dev);
     const int vColsHost = static_cast<int>((valueDim + WARP_SIZE - 1) / WARP_SIZE);
     // Specialized fusedGQADecodeGqaSplitKernel instantiations keep Q in registers (kRegQ == true)
     // and offset sharedScores at 0 (never touching qSmem).
     const bool gqaSplitUsesRegQ =
         (headsPerKvHead == 3 && headDim == 64 && valueDim == 64) ||
         (headsPerKvHead == 4 && headDim == 64 && valueDim == 64) ||
         (headsPerKvHead == 2 && headDim == 128 && valueDim == 128) ||
         (headsPerKvHead == 4 && headDim == 128 && valueDim == 128) ||
         (headsPerKvHead == 5 && headDim == 128 && valueDim == 128) ||
         (headsPerKvHead == 8 && headDim == 128 && valueDim == 128) ||
         (headsPerKvHead == 2 && headDim == 256 && valueDim == 256) ||
         (headsPerKvHead == 4 && headDim == 256 && valueDim == 256);
     const size_t gqaSmem = (headsPerKvHead >= 2 && headsPerKvHead <= GQA_SPLITK_MAX_GROUP)
         ? static_cast<size_t>(
               (gqaSplitUsesRegQ ? static_cast<LongType>(0) : headsPerKvHead * headDim) +
               headsPerKvHead * GQA_SPLITK_TILE_KV +
               2 * headsPerKvHead * GQA_SPLITK_WARPS +
               headsPerKvHead * GQA_SPLITK_WARPS * valueDim +
               headsPerKvHead * valueDim) * sizeof(AccT)
         : static_cast<size_t>(0);
     const bool useGqaGroupedSplit =
         headDim <= 256 && valueDim <= 256 &&
         headsPerKvHead >= 2 && headsPerKvHead <= GQA_SPLITK_MAX_GROUP &&
         static_cast<int>(headsPerKvHead) * vColsHost <= GQA_SPLITK_MAX_GROUP_VCOLS &&
         (numQHeads % headsPerKvHead) == 0 &&
         (numQHeads / headsPerKvHead) == numKvHeads &&
         numKvHeads <= 65535 &&
         gqaSmem > 0 && gqaSmem <= 48 * 1024;
     // When G * vCols > GQA_SPLITK_MAX_GROUP_VCOLS (e.g. Qwen3.8-27B G=6, headDim=256 => 48 > 32,
     // or Gemma-4 symmetric 512x512 FP32/FP16/BF16 with G<=16) and fused RoPE is not active, prefer
     // fusedGQADecodeMultiQSplitKernel (below) over the ungrouped fusedGQADecodeSplitKernel so all G
     // query heads share a single KV cache pass.
     const bool preferMultiQGroupedForSeq1 =
         !useGqaGroupedSplit && ropeParams.cosDtype == 0 &&
         headDim == valueDim &&
         ((headDim == 64 || headDim == 128 || headDim == 256) ||
          (headDim == 512 && sizeof(AccT) == sizeof(float) && headsPerKvHead <= GQA_MULTIQ_WARPS)) &&
         headsPerKvHead >= 2 && headsPerKvHead <= GQA_MULTIQ_MAX_TOTAL_Q &&
         (numQHeads % headsPerKvHead) == 0 && (numQHeads / headsPerKvHead) == numKvHeads &&
         numKvHeads <= 65535 &&
         (headDim == 512 ||
          static_cast<size_t>(GQA_MULTIQ_TILE_KV) * static_cast<size_t>(headDim) * sizeof(KV) +
              static_cast<size_t>(headsPerKvHead + ((attnBias != nullptr && biasStride1 == 0) ? 1 : 0)) *
                  static_cast<size_t>(GQA_MULTIQ_TILE_KV) * sizeof(AccT) <= 48 * 1024);
     if (!preferMultiQGroupedForSeq1) {
     const LongType workUnits = useGqaGroupedSplit ? (numKvHeads * batch) : totalHeads;
     const LongType maxActiveKV = (windowSize > 0)
         ? (isCausal ? static_cast<LongType>(windowSize)
                     : static_cast<LongType>(2) * static_cast<LongType>(windowSize) - 1)
         : seqKV;
     const LongType effectiveSeqKV = (maxActiveKV < seqKV) ? maxActiveKV : seqKV;
     const int maxSplitCap = (useGqaGroupedSplit && workUnits * 32 <= smCount) ? 128 : 64;
     // Round 168: Match targetBlocks/fullWaveBlocks to actual __launch_bounds__ occupancy
     // (kG * kDimCols >= 16 => 3 CTAs/SM => 3 full waves = smCount*9, avoiding 2.67-wave tail on 48 SMs).
     const int gqaBlocksPerSm = (useGqaGroupedSplit && static_cast<int>(headsPerKvHead) * vColsHost >= 16) ? 3 : 4;
     const int targetBlocks = (useGqaGroupedSplit && gqaBlocksPerSm == 3)
         ? (smCount * 9 > 128 ? smCount * 9 : 128)
         : (smCount * 8 > 128 ? smCount * 8 : 128);
     const int baseMaxBySeq = static_cast<int>(effectiveSeqKV / 64 < maxSplitCap ? effectiveSeqKV / 64 : maxSplitCap);
     const int maxBySeq = (maxSplitCap == 128 && workUnits * baseMaxBySeq < static_cast<LongType>(smCount) * 2)
         ? static_cast<int>(effectiveSeqKV / 32 < maxSplitCap ? effectiveSeqKV / 32 : maxSplitCap)
         : ((workUnits * baseMaxBySeq < smCount)
                ? static_cast<int>(effectiveSeqKV / 32 < maxSplitCap ? effectiveSeqKV / 32 : maxSplitCap)
                : baseMaxBySeq);
     const int desired = static_cast<int>(targetBlocks / workUnits);
     int numSplits = desired < maxBySeq ? desired : maxBySeq;
     const LongType totalSplitBlocks = static_cast<LongType>(numSplits) * workUnits;
     if (maxSplitCap == 128) {
       // Small KV-head decode (e.g. 2-4 KV heads on 128 SMs): land cleanly on 2 waves
       // (2 blocks/SM = 8 warps/SM = 2 warps/SMSP) to hide HBM latency and keep tileSize <= 32.
       const int twoWaveSplits = static_cast<int>((static_cast<LongType>(smCount) * 2) / workUnits);
       if (totalSplitBlocks > static_cast<LongType>(smCount) * 2 &&
           twoWaveSplits >= 2 && twoWaveSplits <= maxSplitCap) {
         numSplits = twoWaveSplits;
       } else if (totalSplitBlocks > smCount && totalSplitBlocks <= (static_cast<LongType>(smCount) * 3) / 2) {
         const int oneWaveSplits = static_cast<int>(smCount / workUnits);
         if (oneWaveSplits >= 2) numSplits = oneWaveSplits;
       }
     } else {
       const int oneWaveSplits = static_cast<int>(smCount / workUnits);
       const LongType fullWaveBlocks = useGqaGroupedSplit
           ? static_cast<LongType>(smCount) * static_cast<LongType>(gqaBlocksPerSm)
           : static_cast<LongType>(smCount);
       const bool wasSingleTile = useGqaGroupedSplit &&
           ((effectiveSeqKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits)) <=
           static_cast<LongType>(GQA_SPLITK_TILE_KV);
       auto preservesSingleTile = [&](int candSplits) -> bool {
         return !wasSingleTile ||
                ((effectiveSeqKV + static_cast<LongType>(candSplits) - 1) / static_cast<LongType>(candSplits)) <=
                static_cast<LongType>(GQA_SPLITK_TILE_KV);
       };
       if (totalSplitBlocks > fullWaveBlocks && totalSplitBlocks <= (fullWaveBlocks * 3) / 2) {
         const int exactWaveSplits = static_cast<int>(fullWaveBlocks / workUnits);
         if (exactWaveSplits >= 2 && preservesSingleTile(exactWaveSplits)) numSplits = exactWaveSplits;
       } else if (totalSplitBlocks > smCount && totalSplitBlocks <= (static_cast<LongType>(smCount) * 3) / 2 &&
           oneWaveSplits >= 2 && preservesSingleTile(oneWaveSplits)) {
         numSplits = oneWaveSplits;
       }
     }
     numSplits = capSplitKvSplitsForScratch(numSplits, totalHeads, valueDim, sizeof(AccT));
     if (numSplits >= 2) {
       const size_t totalPartials = static_cast<size_t>(totalHeads) * static_cast<size_t>(numSplits);
       const size_t outElems = totalPartials * static_cast<size_t>(valueDim);
       const size_t scratchBytes = (outElems + 2 * totalPartials) * sizeof(AccT);
       void* scratch = ensureGqaSplitScratch(dev, scratchBytes, const_cast<cudaStream_t*>(stream));
       if (scratch != nullptr) {
         AccT* partialOut = reinterpret_cast<AccT*>(scratch);
         AccT* partialMax = partialOut + outElems;
         AccT* partialSum = partialMax + totalPartials;
         if (useGqaGroupedSplit) {
           // activeKV <= effectiveSeqKV always, so when ceil(effectiveSeqKV / numSplits) <= GQA_SPLITK_TILE_KV
           // (and kMinRowsPerSplit = 16 <= GQA_SPLITK_TILE_KV), every split executes the
           // singleTile fast path and never accesses runOutSmem.
           const bool guaranteedSingleTile =
               ((effectiveSeqKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits)) <=
               static_cast<LongType>(GQA_SPLITK_TILE_KV);
           const size_t launchGqaSmem = guaranteedSingleTile
               ? (gqaSmem - static_cast<size_t>(headsPerKvHead * valueDim) * sizeof(AccT))
               : gqaSmem;
           const dim3 gqaSplitGrid(static_cast<unsigned int>(numSplits),
                                   static_cast<unsigned int>(numKvHeads),
                                   static_cast<unsigned int>(batch));
           auto launchGqaSplit = [&](auto kernelFn) {
             kernelFn<<<gqaSplitGrid, GQA_SPLITK_THREADS, launchGqaSmem, *stream>>>(
                 query, key, value,
                 currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
                 attnBias, partialOut, partialMax, partialSum,
                 batch, seqKV, numQHeads, numKvHeads, headDim, valueDim,
                 headsPerKvHead, numSplits, scale, isCausal, windowSize,
                 qStride0, qStride2, qStride3,
                 kStride0, kStride1, kStride2, kStride3,
                 vStride0, vStride1, vStride2, vStride3,
                 currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                 currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                 biasStride0, biasStride1, biasStride3,
                 writeCurrentToCacheCode, ropeParams, status);
           };
           auto dispatchGqaSplit = [&](auto ropeTag) {
             constexpr bool kRope = decltype(ropeTag)::value;
             if (headsPerKvHead == 3 && headDim == 64 && valueDim == 64) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 3, 2, kRope>);
             } else if (headsPerKvHead == 4 && headDim == 64 && valueDim == 64) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 4, 2, kRope>);
             } else if (headsPerKvHead == 2 && headDim == 128 && valueDim == 128) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 2, 4, kRope>);
             } else if (headsPerKvHead == 4 && headDim == 128 && valueDim == 128) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 4, 4, kRope>);
             } else if (headsPerKvHead == 5 && headDim == 128 && valueDim == 128) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 5, 4, kRope>);
             } else if (headsPerKvHead == 8 && headDim == 128 && valueDim == 128) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 8, 4, kRope>);
             } else if (headsPerKvHead == 2 && headDim == 256 && valueDim == 256) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 2, 8, kRope>);
             } else if (headsPerKvHead == 4 && headDim == 256 && valueDim == 256) {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 4, 8, kRope>);
             } else {
               launchGqaSplit(fusedGQADecodeGqaSplitKernel<T, KV, B, 0, 0, kRope>);
             }
           };
           if (ropeParams.cosDtype != 0) {
             dispatchGqaSplit(std::true_type{});
           } else {
             dispatchGqaSplit(std::false_type{});
           }
         } else {
           const size_t splitSmem = static_cast<size_t>(
               GQA_SPLITK_TILE_KV + 2 * GQA_SPLITK_WARPS + GQA_SPLITK_WARPS * valueDim) * sizeof(AccT);
           const dim3 splitGrid(static_cast<unsigned int>(numSplits),
                                static_cast<unsigned int>(numQHeads),
                                static_cast<unsigned int>(batch));
           if (headDim <= 256 && valueDim <= 256) {
             fusedGQADecodeSplitKernel<T, KV, B, GQA_SPLITK_MAX_DIM_PER_LANE, 4><<<splitGrid, GQA_SPLITK_THREADS, splitSmem, *stream>>>(
                 query, key, value,
                 currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
                 attnBias, partialOut, partialMax, partialSum,
                 batch, seqKV, numQHeads, numKvHeads, headDim, valueDim,
                 headsPerKvHead, numSplits, scale, isCausal, windowSize,
                 qStride0, qStride2, qStride3,
                 kStride0, kStride1, kStride2, kStride3,
                 vStride0, vStride1, vStride2, vStride3,
                 currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                 currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                 biasStride0, biasStride1, biasStride3,
                 writeCurrentToCacheCode, status);
           } else {
             fusedGQADecodeSplitKernel<T, KV, B, GQA_SPLITK_WIDE_MAX_DIM_PER_LANE, 2><<<splitGrid, GQA_SPLITK_THREADS, splitSmem, *stream>>>(
                 query, key, value,
                 currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
                 attnBias, partialOut, partialMax, partialSum,
                 batch, seqKV, numQHeads, numKvHeads, headDim, valueDim,
                 headsPerKvHead, numSplits, scale, isCausal, windowSize,
                 qStride0, qStride2, qStride3,
                 kStride0, kStride1, kStride2, kStride3,
                 vStride0, vStride1, vStride2, vStride3,
                 currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                 currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                 biasStride0, biasStride1, biasStride3,
                 writeCurrentToCacheCode, status);
           }
         }
         const unsigned int combineThreads = valueDim <= 64 ? 64u : (valueDim <= 128 ? 128u : (valueDim <= 256 ? 256u : 512u));
         const unsigned int combineSlices = (numSplits >= 32 && numSplits <= 128)
             ? (combineThreads == 64u ? 8u : (combineThreads == 128u ? 4u : 1u))
             : ((numSplits >= 16 && numSplits <= 128)
                    ? (combineThreads == 64u ? 4u : (combineThreads == 128u ? 2u : 1u))
                    : 1u);
         const dim3 combineGrid(static_cast<unsigned int>(numQHeads), static_cast<unsigned int>(batch), 1u);
         const dim3 combineBlock(combineThreads, combineSlices, 1u);
         fusedGQADecodeSplitCombineKernel<T><<<combineGrid, combineBlock, 0, *stream>>>(
             partialOut, partialMax, partialSum, output,
             batch, numQHeads, valueDim, numSplits,
             oStride0, oStride2, oStride3, outputGateParams);
         if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
           DebugHelper::checkGlobalErrorCode("fusedGQADecodeSplit failed");
         }
         return;
       }
     }
     }
   }
 }
 if (ropeParams.cosDtype != 0) {
   THROW_EXCEPTION("fusedGQADecodeImplLauncher: fused RoPE decode requires GQA split-KV path");
 }

 // Multi-row (and high-G*vCols seqQ=1) GQA-grouped Split-KV fast path (seqQ in [1, 8],
 // headsPerKvHead * seqQ <= 64 [<= 32 for FP64 headDim=256, <= 16 for headDim=512],
 // headDim == valueDim in {64, 128, 256, 512}, seqKV >= 256). Loads each 32-row K/V tile
 // ONCE per (kvHead, split) in native KV dtype and shares it across all (headsPerKvHead * seqQ)
 // queries instead of reading the full KV cache (headsPerKvHead * seqQ) times.
 const LongType maxMultiQTotalQ =
     (headDim == 512)
         ? static_cast<LongType>(GQA_MULTIQ_WARPS)
         : ((sizeof(AccT) > sizeof(float) && headDim == 256)
                ? static_cast<LongType>(GQA_MULTIQ_WARPS * 2)
                : static_cast<LongType>(GQA_MULTIQ_MAX_TOTAL_Q));
 if (seqQ >= 1 && seqQ <= 8 && seqKV >= 256 &&
     headDim == valueDim &&
     (headDim == 64 || headDim == 128 || headDim == 256 ||
      (sparseParams.blocks == nullptr && headDim == 512 && sizeof(AccT) == sizeof(float))) &&
     headsPerKvHead >= 1 && (headsPerKvHead * seqQ) <= maxMultiQTotalQ &&
     (numQHeads % headsPerKvHead) == 0 && (numQHeads / headsPerKvHead) == numKvHeads &&
     numQHeads <= 65535 && numKvHeads <= 65535 && batch <= 65535) {
   int dev = 0;
   if (cudaGetDevice(&dev) == cudaSuccess) {
     const int smCount = gqaDecodeDeviceSmCount(dev);
     const LongType workUnits = numKvHeads * batch;
     const int totalQ = static_cast<int>(headsPerKvHead * seqQ);
     constexpr bool isHalfTMq =
#if defined(HAS_FLOAT16)
         std::is_same<T, float16>::value;
#else
         false;
#endif
     constexpr bool isHalfKVMq =
#if defined(HAS_FLOAT16)
         std::is_same<KV, float16>::value;
#else
         false;
#endif
     constexpr bool isBf16TMq =
#if defined(HAS_BFLOAT16)
         std::is_same<T, bfloat16>::value;
#else
         false;
#endif
     constexpr bool isBf16KVMq =
#if defined(HAS_BFLOAT16)
         std::is_same<KV, bfloat16>::value;
#else
         false;
#endif
     constexpr bool useBf16MultiQMma = isBf16KVMq || isBf16TMq;
     constexpr bool lowPrecMultiQ = isHalfKVMq || isBf16KVMq || isHalfTMq || isBf16TMq;
     const bool useMultiQMma =
         (sizeof(AccT) == sizeof(float)) && lowPrecMultiQ &&
         headDim <= 256 &&
         totalQ <= GQA_MMA_BQ &&
         !zluda::isZludaRuntimeAvailable() &&
         gqaDecodeDeviceSmMajor(dev) >= 8;
     const bool useMultiQMmaSplitD256Q32 =
         useMultiQMma && headDim == 256 && valueDim == 256 && totalQ > 16 && totalQ <= 32;
     const bool useMultiQMmaSplitD256Q16 =
         useMultiQMma && headDim == 256 && valueDim == 256 && totalQ <= 16;
     const bool useMultiQMmaSplitD128Q16 =
         useMultiQMma && headDim == 128 && valueDim == 128 && totalQ <= 16;
     // Round 168: D=128, 17<=totalQ<=32 (e.g. EXAONE-3.5-32B DRAFT K=3 M=4 verify: G=5, Q=4 => totalQ=20).
     // Replaces 253-reg 2-CTA/SM SplitKernel (where warps 2&3 were idle) with 2 Q-warps x 2 D-warps
     // DSplitKernel (<8,2,2,32,3>): ~145 regs STACK:0, 3 CTAs/SM (+50% occupancy), 100% active warps!
     const bool useMultiQMmaSplitD128Q32 =
         useMultiQMma && headDim == 128 && valueDim == 128 && totalQ > 16 && totalQ <= 32;
     const bool useMultiQMmaDim512 =
         sparseParams.blocks == nullptr &&
         (sizeof(AccT) == sizeof(float)) && lowPrecMultiQ &&
         headDim > 256 && headDim <= 512 && valueDim <= 512 &&
         totalQ <= 16 &&
         !zluda::isZludaRuntimeAvailable() &&
         gqaDecodeDeviceSmMajor(dev) >= 8;
     const bool anyMultiQMma = useMultiQMma || useMultiQMmaDim512;
     if (sparseParams.blocks == nullptr || useMultiQMma) {
     const int targetBlocks = useMultiQMmaSplitD256Q16
         ? (smCount * 4 > 64 ? smCount * 4 : 64)
         : ((useMultiQMmaSplitD256Q32 || useMultiQMmaSplitD128Q16 || useMultiQMmaSplitD128Q32)
             ? (smCount * 3 > 64 ? smCount * 3 : 64)
             : (anyMultiQMma
                 ? (smCount * 2 > 64 ? smCount * 2 : 64)
                 : (smCount * 4 > 64 ? smCount * 4 : 64)));
     const LongType maxActiveKVMq = (windowSize > 0)
         ? (isCausal ? static_cast<LongType>(windowSize)
                     : static_cast<LongType>(2) * static_cast<LongType>(windowSize) - 1)
         : seqKV;
     const LongType effectiveSeqKVMq = (maxActiveKVMq < seqKV) ? maxActiveKVMq : seqKV;
     const int minRowsPerSplitDiv = useMultiQMmaSplitD256Q16 ? 32 : 64;
     const int baseMaxBySeq = static_cast<int>(effectiveSeqKVMq / minRowsPerSplitDiv < 64 ? effectiveSeqKVMq / minRowsPerSplitDiv : 64);
     const int maxBySeq = (workUnits * baseMaxBySeq < smCount)
         ? static_cast<int>(effectiveSeqKVMq / 32 < 64 ? effectiveSeqKVMq / 32 : 64)
         : baseMaxBySeq;
     const int desired = static_cast<int>(targetBlocks / workUnits);
     int numSplits = desired < maxBySeq ? desired : maxBySeq;
     numSplits = capSplitKvSplitsForScratch(numSplits, batch * seqQ * numQHeads, valueDim, sizeof(AccT));
     if (numSplits >= 2) {
       const size_t totalPartials =
           static_cast<size_t>(batch) * static_cast<size_t>(seqQ) *
           static_cast<size_t>(numQHeads) * static_cast<size_t>(numSplits);
       const size_t outElems = totalPartials * static_cast<size_t>(valueDim);
       const size_t scratchBytes = (outElems + 2 * totalPartials) * sizeof(AccT);
       const size_t paddedDimMultiQMma = (headDim == 64) ? 64u : ((headDim == 128) ? 128u : 256u);
       const size_t multiQSmem = useMultiQMmaDim512
           ? (static_cast<size_t>(2u * 16u * 512u) * sizeof(uint16_t) +
              static_cast<size_t>(4u * 2u * 128u) * sizeof(float))
           : ((useMultiQMmaSplitD256Q32 || useMultiQMmaSplitD256Q16)
               ? (static_cast<size_t>(2u * 16u * 256u) * sizeof(uint16_t) +
                  static_cast<size_t>(4u * 16u * 24u) * sizeof(float))
               : ((useMultiQMmaSplitD128Q16 || useMultiQMmaSplitD128Q32)
                   ? (static_cast<size_t>(2u * 32u * 128u) * sizeof(uint16_t) +
                      static_cast<size_t>(4u * 16u * 40u) * sizeof(float))
                   : (useMultiQMma
                       ? static_cast<size_t>((paddedDimMultiQMma > 128 ? (GQA_MMA_BQ + 32) : (2 * 32)) * paddedDimMultiQMma) * sizeof(uint16_t)
                       : (static_cast<size_t>(GQA_MULTIQ_TILE_KV) * static_cast<size_t>(headDim) * sizeof(KV) +
                          (static_cast<size_t>(totalQ) * static_cast<size_t>(GQA_MULTIQ_TILE_KV) +
                           ((attnBias != nullptr && biasStride1 == 0)
                                ? static_cast<size_t>(seqQ) * static_cast<size_t>(GQA_MULTIQ_TILE_KV)
                                : static_cast<size_t>(0))) * sizeof(AccT)))));
       void* scratch = multiQSmem <= 48 * 1024
           ? ensureGqaSplitScratch(dev, scratchBytes, const_cast<cudaStream_t*>(stream))
           : nullptr;
       if (scratch != nullptr) {
         AccT* partialOut = reinterpret_cast<AccT*>(scratch);
         AccT* partialMax = partialOut + outElems;
         AccT* partialSum = partialMax + totalPartials;
         const dim3 multiQGrid(static_cast<unsigned int>(numKvHeads),
                               static_cast<unsigned int>(numSplits),
                               static_cast<unsigned int>(batch));
         if constexpr (sizeof(AccT) == sizeof(float)) {
           if (anyMultiQMma) {
             static bool configuredMultiQCarveout[8][16] = {};
             static bool configuredMultiQMaxSmem[8][16] = {};
             auto launchMultiQMmaDim512 = [&](auto kernelFn, int slot) {
               if (multiQSmem > 16384 && dev >= 0 && dev < 16 && !configuredMultiQCarveout[slot][dev]) {
                 cudaFuncSetAttribute(kernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
                 configuredMultiQCarveout[slot][dev] = true;
               }
               kernelFn<<<multiQGrid, GQA_MMA_THREADS, multiQSmem, *stream>>>(
                   query, key, value,
                   currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
                   attnBias, partialOut, partialMax, partialSum,
                   batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
                   headsPerKvHead, numSplits, scale, isCausal, windowSize,
                   qStride0, qStride1, qStride2, qStride3,
                   kStride0, kStride1, kStride2, kStride3,
                   vStride0, vStride1, vStride2, vStride3,
                   currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                   currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                   biasStride0, biasStride1, biasStride2, biasStride3,
                   writeCurrentToCacheCode, status);
             };
             auto launchMultiQMma = [&](auto kernelFn, int slot) {
               if (multiQSmem > 16384 && dev >= 0 && dev < 16 && !configuredMultiQCarveout[slot][dev]) {
                 cudaFuncSetAttribute(kernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
                 configuredMultiQCarveout[slot][dev] = true;
               }
               if (multiQSmem > 40960 && dev >= 0 && dev < 16 && !configuredMultiQMaxSmem[slot][dev]) {
                 cudaFuncSetAttribute(kernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(multiQSmem));
                 configuredMultiQMaxSmem[slot][dev] = true;
               }
               kernelFn<<<multiQGrid, GQA_MMA_THREADS, multiQSmem, *stream>>>(
                   query, key, value,
                   currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
                   attnBias, partialOut, partialMax, partialSum,
                   batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
                   headsPerKvHead, numSplits, scale, isCausal, windowSize,
                   qStride0, qStride1, qStride2, qStride3,
                   kStride0, kStride1, kStride2, kStride3,
                   vStride0, vStride1, vStride2, vStride3,
                   currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                   currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                   biasStride0, biasStride1, biasStride2, biasStride3,
                   writeCurrentToCacheCode, sparseParams, status);
             };
             if (useMultiQMmaDim512) {
               launchMultiQMmaDim512(fusedGQADecodeMultiQMmaDim512SplitKernel<T, KV, B, useBf16MultiQMma, 16, 2>, 0);
             } else if (useMultiQMmaSplitD256Q32) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitDSplitKernel<T, KV, B, useBf16MultiQMma, 16, 2, 2, 16, 3>, 1);
             } else if (useMultiQMmaSplitD256Q16) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitDSplitKernel<T, KV, B, useBf16MultiQMma, 16, 1, 4, 16, 4>, 2);
             } else if (useMultiQMmaSplitD128Q16) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitDSplitKernel<T, KV, B, useBf16MultiQMma, 8, 1, 4, 32, 3>, 3);
             } else if (useMultiQMmaSplitD128Q32) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitDSplitKernel<T, KV, B, useBf16MultiQMma, 8, 2, 2, 32, 3>, 7);
             } else if (headDim == 64) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitKernel<T, KV, B, useBf16MultiQMma, 4, 32, 2>, 4);
             } else if (headDim == 128) {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitKernel<T, KV, B, useBf16MultiQMma, 8, 32, 2>, 5);
             } else {
               launchMultiQMma(fusedGQADecodeMultiQMmaSplitKernel<T, KV, B, useBf16MultiQMma, 16, 32, 2>, 6);
             }
           }
         }
         if (!anyMultiQMma) {
         auto launchMultiQ = [&](auto kernelFn) {
           kernelFn<<<multiQGrid, GQA_MULTIQ_THREADS, multiQSmem, *stream>>>(
               query, key, value,
               currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
               attnBias, partialOut, partialMax, partialSum,
               batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
               headsPerKvHead, numSplits, scale, isCausal, windowSize,
               qStride0, qStride1, qStride2, qStride3,
               kStride0, kStride1, kStride2, kStride3,
               vStride0, vStride1, vStride2, vStride3,
               currentKStride0, currentKStride1, currentKStride2, currentKStride3,
               currentVStride0, currentVStride1, currentVStride2, currentVStride3,
               biasStride0, biasStride1, biasStride2, biasStride3,
               writeCurrentToCacheCode, status);
         };
         if (headDim == 64) {
           if (totalQ <= GQA_MULTIQ_WARPS) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 2, 1>);
           } else if (totalQ <= GQA_MULTIQ_WARPS * 2) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 2, 2>);
           } else if (totalQ <= GQA_MULTIQ_WARPS * 3) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 2, 3>);
           } else {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 2, 4>);
           }
         } else if (headDim == 128) {
           if (totalQ <= GQA_MULTIQ_WARPS) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 4, 1>);
           } else if (totalQ <= GQA_MULTIQ_WARPS * 2) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 4, 2>);
           } else if (totalQ <= GQA_MULTIQ_WARPS * 3) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 4, 3>);
           } else {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 4, 4>);
           }
         } else if (headDim == 256) {
           if (totalQ <= GQA_MULTIQ_WARPS) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 8, 1>);
           } else if (totalQ <= GQA_MULTIQ_WARPS * 2) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 8, 2>);
           } else if constexpr (sizeof(AccT) == sizeof(float)) {
             if (totalQ <= GQA_MULTIQ_WARPS * 3) {
               launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 8, 3>);
             } else {
               launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 8, 4>);
             }
           }
         } else {
           // headDim == 512 (totalQ <= GQA_MULTIQ_WARPS guaranteed by maxMultiQTotalQ).
           if constexpr (sizeof(AccT) == sizeof(float)) {
             launchMultiQ(fusedGQADecodeMultiQSplitKernel<T, KV, B, 16, 1>);
           }
         }
         }
         const unsigned int combineThreads = valueDim <= 64 ? 64u
             : (valueDim <= 128 ? 128u : (valueDim <= 256 ? 256u : 512u));
         const dim3 combineGrid(static_cast<unsigned int>(numQHeads),
                                static_cast<unsigned int>(seqQ),
                                static_cast<unsigned int>(batch));
         fusedGQADecodeMultiQSplitCombineKernel<T><<<combineGrid, combineThreads, 0, *stream>>>(
             partialOut, partialMax, partialSum, output,
             batch, seqQ, numQHeads, valueDim, numSplits,
             oStride0, oStride1, oStride2, oStride3, outputGateParams);
         if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
           DebugHelper::checkGlobalErrorCode("fusedGQADecodeMultiQSplit failed");
         }
         return;
       }
     }
     }
   }
 }

 // Warp-cooperative register-Q single-pass fast path for low-precision decode and
 // small multi-row verify (seqQ in [1, 31], headDim == valueDim in {128, 256}).
 if constexpr (sizeof(AccT) == sizeof(float)) {
   constexpr bool isLowPrec =
#if defined(HAS_FLOAT16)
       std::is_same<T, float16>::value || std::is_same<KV, float16>::value ||
#endif
#if defined(HAS_BFLOAT16)
       std::is_same<T, bfloat16>::value || std::is_same<KV, bfloat16>::value ||
#endif
       false;
   if (sparseParams.blocks == nullptr && isLowPrec && seqQ >= 1 && seqQ < 32 &&
       headDim == valueDim && (headDim == 128 || headDim == 256) &&
       numQHeads <= 65535 && batch <= 65535 && seqQ <= 65535 &&
       static_cast<int>(getLaunchDims("fused_gqa_decode").y) <= 0) {
     const dim3 warpGrid(static_cast<unsigned int>(numQHeads),
                         static_cast<unsigned int>(batch),
                         static_cast<unsigned int>(seqQ));
     if (headDim == 128) {
       fusedGQADecodeWarpRegKernel<T, KV, B, 4><<<warpGrid, GQA_WARPREG_THREADS, 0, *stream>>>(
           query, key, value,
           currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
           attnBias, output,
           batch, seqQ, seqKV, numQHeads, numKvHeads, headsPerKvHead, scale, isCausal, windowSize,
           qStride0, qStride1, qStride2, qStride3,
           kStride0, kStride1, kStride2, kStride3,
           vStride0, vStride1, vStride2, vStride3,
           currentKStride0, currentKStride1, currentKStride2, currentKStride3,
           currentVStride0, currentVStride1, currentVStride2, currentVStride3,
           oStride0, oStride1, oStride2, oStride3,
           biasStride0, biasStride1, biasStride2, biasStride3,
           writeCurrentToCacheCode, outputGateParams, status);
     } else {
       fusedGQADecodeWarpRegKernel<T, KV, B, 8><<<warpGrid, GQA_WARPREG_THREADS, 0, *stream>>>(
           query, key, value,
           currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
           attnBias, output,
           batch, seqQ, seqKV, numQHeads, numKvHeads, headsPerKvHead, scale, isCausal, windowSize,
           qStride0, qStride1, qStride2, qStride3,
           kStride0, kStride1, kStride2, kStride3,
           vStride0, vStride1, vStride2, vStride3,
           currentKStride0, currentKStride1, currentKStride2, currentKStride3,
           currentVStride0, currentVStride1, currentVStride2, currentVStride3,
           oStride0, oStride1, oStride2, oStride3,
           biasStride0, biasStride1, biasStride2, biasStride3,
           writeCurrentToCacheCode, outputGateParams, status);
     }
     if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
       DebugHelper::checkGlobalErrorCode("fusedGQADecodeWarpReg failed");
     }
     return;
   }
 }

 dim3 grid;
 if (seqQ <= 1) {
   grid = dim3(static_cast<unsigned int>(numQHeads * batch), 1u, 1u);
 } else {
   grid = dim3(static_cast<unsigned int>(numQHeads),
               static_cast<unsigned int>(batch),
               static_cast<unsigned int>(seqQ));
 }
 dim3 block(threadsPerBlock);
 auto layoutBytes = [&](LongType rows) -> LongType {
   return (GQA_DECODE_TILE_SIZE_KV + headDim + 2 * valueDim +
           rows * (sd::math::sd_max<LongType>(headDim, valueDim) + 1)) * static_cast<LongType>(sizeof(AccT));
 };
 LongType stageRows = GQA_DECODE_TILE_SIZE_KV;
 while (stageRows > 1 && layoutBytes(stageRows) > static_cast<LongType>(GQA_DECODE_SHARED_LIMIT)) stageRows /= 2;
 const size_t smem = static_cast<size_t>(
     sd::math::sd_max<LongType>(layoutBytes(stageRows), static_cast<LongType>(sharedMem)));
 if (smem + 1024 > 48 * 1024
     && cudaFuncSetAttribute(fusedGQADecodeKernel<T, KV, B>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem)) != cudaSuccess) {
   THROW_EXCEPTION("fusedGQADecode: shared-memory opt-in failed for this head dimension");
 }

 fusedGQADecodeKernel<T, KV, B><<<grid, block, smem, *stream>>>(
     query, key, value,
     currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
     attnBias, output,
     batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
     headsPerKvHead, scale, isCausal, windowSize,
     qStride0, qStride1, qStride2, qStride3,
     kStride0, kStride1, kStride2, kStride3,
     vStride0, vStride1, vStride2, vStride3,
     currentKStride0, currentKStride1, currentKStride2, currentKStride3,
     currentVStride0, currentVStride1, currentVStride2, currentVStride3,
     oStride0, oStride1, oStride2, oStride3,
     biasStride0, biasStride1, biasStride2, biasStride3,
     static_cast<int>(stageRows), writeCurrentToCacheCode, outputGateParams, sparseParams, status);
 if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("fusedGQADecode failed");
 }
}

#define SD_INSTANTIATE_FUSED_GQA_DECODE(T, KV, B)                                                              \
  template void fusedGQADecodeImplLauncher<T, KV, B>(                                                          \
      const int, const int, const int, const cudaStream_t*,                                                    \
      const void*, void*, void*, const void*, const void*, KvPositionArg, LongType,                            \
      const void*, void*, LongType, LongType, LongType, LongType, LongType,                                    \
      LongType, LongType, LongType, double, bool, int,                                                         \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      LongType, LongType, LongType, LongType,                                                                  \
      int32_t, GqaDecodeRopeParams, GqaOutputGateParams, GqaSparseBlockParams, int32_t*)

#else  // !SD_FLASH_ATTENTION_GQA_TU

template <typename T, typename KV, typename B>
void fusedGQADecodeImplLauncher(
    const int blocksPerGrid, const int threadsPerBlock,
    const int sharedMem, const cudaStream_t* stream,
    const void* vQuery, void* vKey, void* vValue,
    const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
    KvPositionArg vCurrentKvPosition, LongType currentSeq,
    const void* vAttnBias, void* vOutput,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads,
    LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType currentKStride0, LongType currentKStride1,
    LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1,
    LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1,
    LongType biasStride2, LongType biasStride3,
    int32_t writeCurrentToCacheCode,
    GqaDecodeRopeParams ropeParams,
    GqaOutputGateParams outputGateParams,
    GqaSparseBlockParams sparseParams,
    int32_t* status);

template <typename T, typename B>
static void fusedGQADecodeLauncher(
   const int blocksPerGrid, const int threadsPerBlock,
   const int sharedMem, const cudaStream_t* stream,
   const void* vQuery, void* vKey, void* vValue,
   const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
   KvPositionArg vCurrentKvPosition, LongType currentSeq,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV,
   LongType numQHeads, LongType numKvHeads,
   LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
   LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
   LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
   LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
   LongType currentKStride0, LongType currentKStride1,
   LongType currentKStride2, LongType currentKStride3,
   LongType currentVStride0, LongType currentVStride1,
   LongType currentVStride2, LongType currentVStride3,
   LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
   LongType biasStride0, LongType biasStride1,
   LongType biasStride2, LongType biasStride3,
   int32_t writeCurrentToCacheCode,
   GqaDecodeRopeParams ropeParams,
   GqaOutputGateParams outputGateParams,
   GqaSparseBlockParams sparseParams,
   int32_t* status) {
  fusedGQADecodeImplLauncher<T, T, B>(
      blocksPerGrid, threadsPerBlock, sharedMem, stream,
      vQuery, vKey, vValue, vCurrentKeyWindow, vCurrentValueWindow, vCurrentKvPosition, currentSeq,
      vAttnBias, vOutput, batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      writeCurrentToCacheCode, ropeParams, outputGateParams, sparseParams, status);
}

#if defined(HAS_FLOAT16)
template <typename B>
static void fusedGQADecodeF32HalfKvLauncher(
   const int blocksPerGrid, const int threadsPerBlock,
   const int sharedMem, const cudaStream_t* stream,
   const void* vQuery, void* vKey, void* vValue,
   const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
   KvPositionArg vCurrentKvPosition, LongType currentSeq,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV,
   LongType numQHeads, LongType numKvHeads,
   LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
   LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
   LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
   LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
   LongType currentKStride0, LongType currentKStride1,
   LongType currentKStride2, LongType currentKStride3,
   LongType currentVStride0, LongType currentVStride1,
   LongType currentVStride2, LongType currentVStride3,
   LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
   LongType biasStride0, LongType biasStride1,
   LongType biasStride2, LongType biasStride3,
   int32_t writeCurrentToCacheCode,
   GqaDecodeRopeParams ropeParams,
   GqaOutputGateParams outputGateParams,
   GqaSparseBlockParams sparseParams,
   int32_t* status) {
  fusedGQADecodeImplLauncher<float, float16, B>(
      blocksPerGrid, threadsPerBlock, sharedMem, stream,
      vQuery, vKey, vValue, vCurrentKeyWindow, vCurrentValueWindow, vCurrentKvPosition, currentSeq,
      vAttnBias, vOutput, batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      writeCurrentToCacheCode, ropeParams, outputGateParams, sparseParams, status);
}
#endif

#if defined(HAS_BFLOAT16)
template <typename B>
static void fusedGQADecodeF32Bf16KvLauncher(
   const int blocksPerGrid, const int threadsPerBlock,
   const int sharedMem, const cudaStream_t* stream,
   const void* vQuery, void* vKey, void* vValue,
   const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
   KvPositionArg vCurrentKvPosition, LongType currentSeq,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV,
   LongType numQHeads, LongType numKvHeads,
   LongType headDim, LongType valueDim, LongType headsPerKvHead, double scale, bool isCausal, int windowSize,
   LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
   LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
   LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
   LongType currentKStride0, LongType currentKStride1,
   LongType currentKStride2, LongType currentKStride3,
   LongType currentVStride0, LongType currentVStride1,
   LongType currentVStride2, LongType currentVStride3,
   LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
   LongType biasStride0, LongType biasStride1,
   LongType biasStride2, LongType biasStride3,
   int32_t writeCurrentToCacheCode,
   GqaDecodeRopeParams ropeParams,
   GqaOutputGateParams outputGateParams,
   GqaSparseBlockParams sparseParams,
   int32_t* status) {
  fusedGQADecodeImplLauncher<float, bfloat16, B>(
      blocksPerGrid, threadsPerBlock, sharedMem, stream,
      vQuery, vKey, vValue, vCurrentKeyWindow, vCurrentValueWindow, vCurrentKvPosition, currentSeq,
      vAttnBias, vOutput, batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, valueDim,
      headsPerKvHead, scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      writeCurrentToCacheCode, ropeParams, outputGateParams, sparseParams, status);
}
#endif

bool FlashAttentionHelper::supportsCudaFusedRopeDecode(NDArray* query4d, NDArray* pastKeyBhsd,
                                                       NDArray* pastValueBhsd, NDArray* ropeCos,
                                                       NDArray* ropeSin, int ropeType) {
  if (query4d == nullptr || pastKeyBhsd == nullptr || pastValueBhsd == nullptr ||
      ropeCos == nullptr || ropeSin == nullptr) {
    return false;
  }
  if (ropeType != 0 && ropeType != 2) return false;
  if (query4d->rankOf() != 4 || pastKeyBhsd->rankOf() != 4 || pastValueBhsd->rankOf() != 4) return false;
  const LongType batch = query4d->sizeAt(0);
  const LongType seqQ = query4d->sizeAt(1);
  const LongType numQHeads = query4d->sizeAt(2);
  const LongType headDim = query4d->sizeAt(3);
  const LongType numKvHeads = pastKeyBhsd->sizeAt(1);
  const LongType seqKV = pastKeyBhsd->sizeAt(2);
  const LongType valueDim = pastValueBhsd->sizeAt(3);
  if (seqQ != 1 || seqKV < 512 || headDim < 32 || headDim > 256 || (headDim & 1) != 0 ||
      valueDim < 32 || valueDim > 256 || numQHeads <= 0 || numKvHeads <= 0 ||
      batch <= 0 || batch > 65535 || numQHeads > 65535 || numKvHeads > 65535 ||
      (numQHeads % numKvHeads) != 0) {
    return false;
  }
  const int cosDtype = gqaRopeDtypeCode(ropeCos->dataType());
  const int sinDtype = gqaRopeDtypeCode(ropeSin->dataType());
  if (cosDtype == 0 || sinDtype == 0) return false;
  const int cosRank = ropeCos->rankOf();
  const int sinRank = ropeSin->rankOf();
  if (cosRank < 2 || cosRank > 4 || sinRank < 2 || sinRank > 4) return false;
  const LongType halfDim = headDim >> 1;
  if (ropeCos->sizeAt(cosRank - 1) < halfDim || ropeSin->sizeAt(sinRank - 1) < halfDim) return false;
  const LongType headsPerKvHead = numQHeads / numKvHeads;
  if (headsPerKvHead < 2 || headsPerKvHead > GQA_SPLITK_MAX_GROUP) return false;
  const int vColsHost = static_cast<int>((valueDim + WARP_SIZE - 1) / WARP_SIZE);
  if (static_cast<int>(headsPerKvHead) * vColsHost > GQA_SPLITK_MAX_GROUP_VCOLS) return false;
  const size_t accBytes = (query4d->dataType() == DataType::DOUBLE) ? sizeof(double) : sizeof(float);
  const bool gqaSplitUsesRegQ =
      (headsPerKvHead == 3 && headDim == 64 && valueDim == 64) ||
      (headsPerKvHead == 4 && headDim == 64 && valueDim == 64) ||
      (headsPerKvHead == 2 && headDim == 128 && valueDim == 128) ||
      (headsPerKvHead == 4 && headDim == 128 && valueDim == 128) ||
      (headsPerKvHead == 8 && headDim == 128 && valueDim == 128) ||
      (headsPerKvHead == 4 && headDim == 256 && valueDim == 256);
  const size_t gqaSmem = static_cast<size_t>(
      (gqaSplitUsesRegQ ? static_cast<LongType>(0) : headsPerKvHead * headDim) +
      headsPerKvHead * GQA_SPLITK_TILE_KV +
      2 * headsPerKvHead * GQA_SPLITK_WARPS +
      headsPerKvHead * GQA_SPLITK_WARPS * valueDim +
      headsPerKvHead * valueDim) * accBytes;
  if (gqaSmem == 0 || gqaSmem > 48 * 1024) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  const int smCount = gqaDecodeDeviceSmCount(dev);
  const LongType workUnits = numKvHeads * batch;
  const int targetBlocks = smCount * 8 > 128 ? smCount * 8 : 128;
  const int maxBySeq = static_cast<int>(seqKV / 64 < 64 ? seqKV / 64 : 64);
  const int desired = static_cast<int>(targetBlocks / workUnits);
  const int numSplits = desired < maxBySeq ? desired : maxBySeq;
  return numSplits >= 2;
}

//////////////////////////////////////////////////////////////////////////////
// Public interface for fused GQA decode attention
//////////////////////////////////////////////////////////////////////////////
void fusedGQADecodeCuda(
   NDArray* query, NDArray* key, NDArray* value,
   NDArray* output, double scale, bool isCausal,
   LaunchContext* context, NDArray* attentionBias,
   NDArray* currentKeyWindow, NDArray* currentValueWindow,
   const void* currentKvPosition, int windowSize,
   int32_t writeCurrentToCacheCode,
   NDArray* ropeCos, NDArray* ropeSin, int ropeType,
   NDArray* outputGate,
   NDArray* sparseBlockIndices, int sparseBlockSize,
   LongType currentKvPositionBatchStride) {

 auto stream = context->getCudaStream();

 // Input layout: BSHD — [batch, seq, heads, dim]
 const auto batch = query->sizeAt(0);
 const auto seqQ = query->sizeAt(1);
 const auto numQHeads = query->sizeAt(2);
 const auto headDim = query->sizeAt(3);
 const auto valueDim = value->sizeAt(3);
 const auto seqKV = key->sizeAt(1);
 const auto numKvHeads = key->sizeAt(2);
 if (numKvHeads <= 0 || numQHeads % numKvHeads != 0) {
   THROW_EXCEPTION("fusedGQADecodeCuda: qHeads must be a multiple of kvHeads");
 }
 // Zero work: an empty output writes nothing, and a zero-extent launch is invalid.
 if (batch == 0 || seqQ == 0 || numQHeads == 0 || headDim == 0) return;
 const auto headsPerKvHead = numQHeads / numKvHeads;
 const bool useCurrentWindow =
     currentKeyWindow != nullptr && currentValueWindow != nullptr
     && currentKvPosition != nullptr;
 const LongType currentSeq =
     useCurrentWindow ? currentKeyWindow->sizeAt(1) : 0;

 // Extract actual strides — kernel uses stride-based indexing so it works
 // correctly with non-contiguous views (e.g. BHSD→BSHD permuted arrays
 // from DSP pre-allocation or KV concat in onnx_mha.cpp).
 const LongType qStride0 = query->strideAt(0);
 const LongType qStride1 = query->strideAt(1);
 const LongType qStride2 = query->strideAt(2);
 const LongType qStride3 = query->strideAt(3);

 const LongType kStride0 = key->strideAt(0);
 const LongType kStride1 = key->strideAt(1);
 const LongType kStride2 = key->strideAt(2);
 const LongType kStride3 = key->strideAt(3);

 const LongType vStride0 = value->strideAt(0);
 const LongType vStride1 = value->strideAt(1);
 const LongType vStride2 = value->strideAt(2);
 const LongType vStride3 = value->strideAt(3);

 LongType currentKStride0 = 0, currentKStride1 = 0;
 LongType currentKStride2 = 0, currentKStride3 = 0;
 LongType currentVStride0 = 0, currentVStride1 = 0;
 LongType currentVStride2 = 0, currentVStride3 = 0;
 if (useCurrentWindow) {
   currentKStride0 = currentKeyWindow->strideAt(0);
   currentKStride1 = currentKeyWindow->strideAt(1);
   currentKStride2 = currentKeyWindow->strideAt(2);
   currentKStride3 = currentKeyWindow->strideAt(3);
   currentVStride0 = currentValueWindow->strideAt(0);
   currentVStride1 = currentValueWindow->strideAt(1);
   currentVStride2 = currentValueWindow->strideAt(2);
   currentVStride3 = currentValueWindow->strideAt(3);
 }

 const LongType oStride0 = output->strideAt(0);
 const LongType oStride1 = output->strideAt(1);
 const LongType oStride2 = output->strideAt(2);
 const LongType oStride3 = output->strideAt(3);

 LongType biasStride0 = 0, biasStride1 = 0, biasStride2 = 0, biasStride3 = 0;
 const void* biasPtr = nullptr;
 std::vector<NDArray*> inputs = {query, key, value};
 if (useCurrentWindow) {
   inputs.push_back(currentKeyWindow);
   inputs.push_back(currentValueWindow);
 }

 const bool hasBias = attentionBias != nullptr && !attentionBias->isEmpty();
 if (hasBias && !kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
   THROW_EXCEPTION("fusedGQADecodeCuda: the attention bias must be native float storage (SD_FLOAT_TYPES); "
                   "convert any other dtype to the query's accumulator dtype first");
 }
 // No bias: the bias dtype parameter is the query's (the kernel never reads it).
 const DataType biasType = hasBias ? attentionBias->dataType() : query->dataType();
 if (hasBias) {
   inputs.push_back(attentionBias);
   // Normalize rank-0..4 masks to logical [batch, head, query, key]
   // broadcast-safe strides. Dimensions of size one intentionally use stride zero.
   LongType biasStrides[4];
   gqaBiasStrides4D(attentionBias, biasStrides);
   biasStride0 = biasStrides[0];
   biasStride1 = biasStrides[1];
   biasStride2 = biasStrides[2];
   biasStride3 = biasStrides[3];
 }
 std::vector<NDArray*> outputs = {output};
 const int32_t activeWriteCode = (writeCurrentToCacheCode != 0 && useCurrentWindow && seqQ < 32)
     ? writeCurrentToCacheCode : 0;
 if (activeWriteCode != 0) {
   outputs.push_back(key);
   outputs.push_back(value);
 }
 GqaDecodeRopeParams ropeParams{};
 const bool useFusedRope = (ropeCos != nullptr && ropeSin != nullptr && (ropeType == 0 || ropeType == 2));
 if (useFusedRope) {
   inputs.push_back(ropeCos);
   inputs.push_back(ropeSin);
 }
 GqaOutputGateParams outputGateParams{};
 const bool useOutputGate = (outputGate != nullptr && !outputGate->isEmpty() && outputGate->rankOf() == 4);
 if (useOutputGate) {
   if (outputGate->sizeAt(0) != batch || outputGate->sizeAt(1) != seqQ ||
       outputGate->sizeAt(2) != numQHeads || outputGate->sizeAt(3) != valueDim) {
     THROW_EXCEPTION("fusedGQADecodeCuda: outputGate shape must match [batch, seqQ, numQHeads, valueDim]");
   }
   inputs.push_back(outputGate);
 }
 GqaSparseBlockParams sparseParams{};
 const bool useSparseBlocks =
     (sparseBlockIndices != nullptr && !sparseBlockIndices->isEmpty() &&
      sparseBlockIndices->dataType() == DataType::INT32 && sparseBlockIndices->rankOf() == 3 &&
      sparseBlockSize > 0);
 if (useSparseBlocks) {
   if (sparseBlockIndices->sizeAt(0) != batch || sparseBlockIndices->sizeAt(1) != seqQ) {
     THROW_EXCEPTION("fusedGQADecodeCuda: sparseBlockIndices must be INT32 [batch, seqQ, topK]");
   }
   inputs.push_back(sparseBlockIndices);
 }
 NDArray::prepareSpecialUse(outputs, inputs);
 // Read the device pointer only after prepareSpecialUse has synced a host-only bias/table.
 if (hasBias) biasPtr = attentionBias->specialBuffer();
 if (useSparseBlocks) {
   sparseParams.blocks = reinterpret_cast<const int32_t*>(sparseBlockIndices->specialBuffer());
   sparseParams.topK = sparseBlockIndices->sizeAt(2);
   sparseParams.blockSize = sparseBlockSize;
 }
 if (useOutputGate) {
   outputGateParams.gatePtr = outputGate->specialBuffer();
   outputGateParams.gateDtype = gqaRopeDtypeCode(outputGate->dataType());
   if (outputGateParams.gateDtype == 0) {
     THROW_EXCEPTION("fusedGQADecodeCuda: outputGate must be a native floating-point dtype");
   }
   outputGateParams.stride0 = outputGate->strideAt(0);
   outputGateParams.stride1 = outputGate->strideAt(1);
   outputGateParams.stride2 = outputGate->strideAt(2);
   outputGateParams.stride3 = outputGate->strideAt(3);
 }
 if (useFusedRope) {
   auto extractRopeStrides = [](NDArray* table, LongType& s0, LongType& s2) {
     const int tr = table->rankOf();
     s0 = 0;
     s2 = 1;
     if (tr == 2) {
       s2 = table->strideAt(1);
     } else if (tr == 3) {
       s0 = (table->sizeAt(0) > 1) ? table->strideAt(0) : 0;
       s2 = table->strideAt(2);
     } else if (tr == 4) {
       s0 = (table->sizeAt(0) > 1) ? table->strideAt(0) : 0;
       s2 = table->strideAt(3);
     }
   };
   ropeParams.cosPtr = ropeCos->specialBuffer();
   ropeParams.sinPtr = ropeSin->specialBuffer();
   extractRopeStrides(ropeCos, ropeParams.cosStride0, ropeParams.cosStride2);
   extractRopeStrides(ropeSin, ropeParams.sinStride0, ropeParams.sinStride2);
   ropeParams.cosDtype = gqaRopeDtypeCode(ropeCos->dataType());
   ropeParams.sinDtype = gqaRopeDtypeCode(ropeSin->dataType());
 }

 // Centralized launch dimensions computation
 int dtypeSize = query->sizeOfT();
 dim3 launchDims = getFusedGQADecodeDims(numQHeads, batch, seqKV, headDim, dtypeSize);

 const DataType qType = query->dataType();
 const DataType kType = key->dataType();
 const KvPositionArg kvPosArg(
     useCurrentWindow ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr,
     currentKvPositionBatchStride);
 const DataType vType = value->dataType();
 bool launchedMixedKv = false;
#if defined(HAS_FLOAT16)
 if (qType == DataType::FLOAT32 && kType == DataType::HALF && vType == DataType::HALF) {
   BUILD_SINGLE_SELECTOR(biasType, fusedGQADecodeF32HalfKvLauncher,
                         (launchDims.x, launchDims.y, launchDims.z, stream,
                          query->specialBuffer(), key->specialBuffer(),
                          value->specialBuffer(),
                          useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                          useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                          kvPosArg,
                          currentSeq, biasPtr, output->specialBuffer(),
                          batch, seqQ, seqKV, numQHeads, numKvHeads,
                          headDim, valueDim, headsPerKvHead, scale, isCausal, windowSize,
                          qStride0, qStride1, qStride2, qStride3,
                          kStride0, kStride1, kStride2, kStride3,
                          vStride0, vStride1, vStride2, vStride3,
                          currentKStride0, currentKStride1,
                          currentKStride2, currentKStride3,
                          currentVStride0, currentVStride1,
                          currentVStride2, currentVStride3,
                          oStride0, oStride1, oStride2, oStride3,
                          biasStride0, biasStride1, biasStride2, biasStride3,
                          activeWriteCode, ropeParams, outputGateParams, sparseParams, kernelStatusDeviceWords(context)),
                         SD_FLOAT_TYPES);
   launchedMixedKv = true;
 }
#endif
#if defined(HAS_BFLOAT16)
 if (!launchedMixedKv && qType == DataType::FLOAT32 && kType == DataType::BFLOAT16 && vType == DataType::BFLOAT16) {
   BUILD_SINGLE_SELECTOR(biasType, fusedGQADecodeF32Bf16KvLauncher,
                         (launchDims.x, launchDims.y, launchDims.z, stream,
                          query->specialBuffer(), key->specialBuffer(),
                          value->specialBuffer(),
                          useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                          useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                          kvPosArg,
                          currentSeq, biasPtr, output->specialBuffer(),
                          batch, seqQ, seqKV, numQHeads, numKvHeads,
                          headDim, valueDim, headsPerKvHead, scale, isCausal, windowSize,
                          qStride0, qStride1, qStride2, qStride3,
                          kStride0, kStride1, kStride2, kStride3,
                          vStride0, vStride1, vStride2, vStride3,
                          currentKStride0, currentKStride1,
                          currentKStride2, currentKStride3,
                          currentVStride0, currentVStride1,
                          currentVStride2, currentVStride3,
                          oStride0, oStride1, oStride2, oStride3,
                          biasStride0, biasStride1, biasStride2, biasStride3,
                          activeWriteCode, ropeParams, outputGateParams, sparseParams, kernelStatusDeviceWords(context)),
                         SD_FLOAT_TYPES);
   launchedMixedKv = true;
 }
#endif
 if (!launchedMixedKv) {
   BUILD_DOUBLE_SELECTOR(qType, biasType, fusedGQADecodeLauncher,
                         (launchDims.x, launchDims.y, launchDims.z, stream,
                          query->specialBuffer(), key->specialBuffer(),
                          value->specialBuffer(),
                          useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                          useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                          kvPosArg,
                          currentSeq, biasPtr, output->specialBuffer(),
                          batch, seqQ, seqKV, numQHeads, numKvHeads,
                          headDim, valueDim, headsPerKvHead, scale, isCausal, windowSize,
                          qStride0, qStride1, qStride2, qStride3,
                          kStride0, kStride1, kStride2, kStride3,
                          vStride0, vStride1, vStride2, vStride3,
                          currentKStride0, currentKStride1,
                          currentKStride2, currentKStride3,
                          currentVStride0, currentVStride1,
                          currentVStride2, currentVStride3,
                          oStride0, oStride1, oStride2, oStride3,
                          biasStride0, biasStride1, biasStride2, biasStride3,
                          activeWriteCode, ropeParams, outputGateParams, sparseParams, kernelStatusDeviceWords(context)),
                         SD_FLOAT_TYPES, SD_FLOAT_TYPES);
 }

 NDArray::registerSpecialUse(outputs, inputs);
 // A refused window recorded above reaches the host mirror without a host wait (skipped under capture).
 publishKernelStatus(context, static_cast<void*>(stream));
}

//////////////////////////////////////////////////////////////////////////////
// V2: fusedGQADecodeQuantisedKernel
//
// GQA decode over INT8 / FP8 / INT4 K/V caches for seqQ >= 1 query rows (a plain decode step is seqQ = 1, a
// speculative verify window seqQ = K + 1), templated on the model dtype T: the query, the
// current K/V window, the bias and the output are T. Each cache row carries one FLOAT32 scale,
// held in separate [batch, seqKV, kvHeads] caches or inline in the 4 bytes after the row's codeBytes of a
// [.., codeBytes + 4] row (ADR 0107 V2; codeBytes = headDim, ceil(headDim / 2) for INT4). For INT8
// (fp8Format == KV_RESOLVED_INT8) the K row scale folds into the dot product and the V row scale into the softmax
// weight; scores, softmax state and the output accumulator are AccT.
// fp8Format >= 0 (a per_token_quant.h FP8_QUANT_FORMAT_*) means the cache bytes are FP8 codes: every K and V
// element is decode(code) * rowScale (dequantizeFp8, the one FLOAT32 product of per_token_quant.h, as on the
// CPU), the dot product and the weighted sum run on those values in the same order as for float rows, and
// the V row scales of a tile are staged in shared memory after the output accumulator (the launcher sizes it).
// fp8Format == KV_RESOLVED_INT4 means the cache rows are the compact packed nibbles (element 2j in the low and
// 2j + 1 in the high nibble of byte j, kvInt4Code): every K and V element is code * rowScale (kvDequantizeInt4, the
// one product kvCacheDequantize forms), consumed exactly like the FP8 values, with the V row scales staged the same
// way (every format for which kvFoldsRowScale is false stages them).
// Grid and shared memory follow fusedGQADecodeKernel's contract: seqQ <= 1 is one block per (qHead, batch) with
// blockIdx.x = batch * numQHeads + qHead; seqQ > 1 is one block per (qHead, batch, query row) with
// (blockIdx.x, blockIdx.y, blockIdx.z) = (qHead, batch, queryIdx), so every query row is an independent block and
// each computes exactly what the single-token decode at its position computes.
//
// Query row qi sits at cache row currentStart + qi (right-aligned to the end of the cache, queryIdx + max(seqKV -
// seqQ, 0), without a window). Its OWN window row currentStart + qi is read from the T window, so this call never
// reads back the INT8 row it just wrote for that token and the token is not quantized twice; every other row it
// attends - the history and the other window rows alike - is read from the quantised cache, as the chained
// single-token decode reads it. Attention stops at the end of the window, further capped at the row's own position
// when isCausal (a verify window never sees its later rows), so unwritten or stale rows are never read whatever the
// bias holds. Without a window the bias alone masks.
//
// The optional score/logit outputs get the softmax weights and pre-softmax scores of that same
// computation; rows past the attended prefix get the masked logit and a zero score.
//////////////////////////////////////////////////////////////////////////////
// The row-inline scale of a cache row follows its codeBytes (headDim, or ceil(headDim / 2) for INT4).
static SD_DEVICE SD_INLINE float int8KvRowScale(const int8_t* row, LongType codeBytes, const float* separateScale) {
  if (separateScale != nullptr) return __ldg(separateScale);
  // Row-inline scales at 4-byte-aligned offsets (all headDim % 4 == 0 for INT8/FP8) use a single 32-bit __ldg;
  // unaligned offsets (e.g. odd INT4 byte widths) fall back to byte-safe memcpy.
  const int8_t* ptr = row + codeBytes;
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    return __ldg(reinterpret_cast<const float*>(ptr));
  }
  float rowScale;
  memcpy(&rowScale, ptr, sizeof(float));
  return rowScale;
}

// B: the bias's own floating storage dtype, converted straight to AccT (see fusedGQADecodeKernel).
template <typename T, typename B>
SD_KERNEL __launch_bounds__(512, 1) void fusedGQADecodeQuantisedKernel(
    const T* query,               // [batch, seqQ, numQHeads, headDim]
    const int8_t* keyCache,       // [batch, seqKV, numKvHeads, codeBytes] or [.., codeBytes + 4]
    const float* keyScales,       // [batch, seqKV, numKvHeads], nullptr when row-inline
    const int8_t* valueCache,     // [batch, seqKV, numKvHeads, codeBytes] or [.., codeBytes + 4]
    const float* valueScales,     // [batch, seqKV, numKvHeads], nullptr when row-inline
    const T* currentKeyWindow,    // [batch, currentSeq, numKvHeads, headDim] or nullptr
    const T* currentValueWindow,  // [batch, currentSeq, numKvHeads, headDim] or nullptr
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* attnBias,            // logical [batch, numQHeads, seqQ, seqKV] or nullptr
    T* output,                    // [batch, seqQ, numQHeads, headDim]
    T* attentionScores,           // [batch, numQHeads, seqQ, seqKV] or nullptr
    T* attentionLogits,           // [batch, numQHeads, seqQ, seqKV] or nullptr
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType headDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const LongType qStride0, const LongType qStride1, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType kScaleStride0, const LongType kScaleStride1, const LongType kScaleStride2,
    const LongType vScaleStride0, const LongType vScaleStride1, const LongType vScaleStride2,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1, const LongType oStride2, const LongType oStride3,
    // Broadcast-safe bias strides (zero on size-1 dims), in logical [batch, head, query, key] order.
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride2, const LongType biasStride3,
    const LongType scoresStride0, const LongType scoresStride1, const LongType scoresStride2,
    const LongType scoresStride3,
    const LongType logitsStride0, const LongType logitsStride1, const LongType logitsStride2,
    const LongType logitsStride3,
    // KV_RESOLVED_INT8 = INT8 codes, KV_RESOLVED_INT4 = packed nibbles, else the per_token_quant.h
    // FP8_QUANT_FORMAT_* of the cache bytes
    const int fp8Format,
    // The device's kernel status record (execution/KernelStatusRecord.h)
    int32_t* __restrict__ status,
    const int windowSize,
    const GqaSparseBlockParams sparseParams) {
  using AccT = typename FlashAccType<T>::type;

  // Legacy decode launches (seqQ <= 1) use blockIdx.x = batch * numQHeads + qHead. Multi-row windows (seqQ > 1) use
  // fusedGQADecodeKernel's decomposition (blockIdx.x = qHead, blockIdx.y = batch, blockIdx.z = queryIdx) set up by
  // the launcher, so every query row is an independent block.
  const LongType qHead = seqQ <= 1 ? blockIdx.x % numQHeads : blockIdx.x;
  const LongType batchIdx = seqQ <= 1 ? blockIdx.x / numQHeads : blockIdx.y;
  const LongType queryIdx = seqQ <= 1 ? 0 : blockIdx.z;
  if (batchIdx >= batch || qHead >= numQHeads || queryIdx >= seqQ) return;
  const LongType kvHead = qHead / headsPerKvHead;
  // The code bytes of one cache row (headDim, or ceil(headDim / 2) for INT4); a row-inline scale follows them.
  const LongType codeBytes = ops::helpers::kvRowCodeBytes(fp8Format, headDim);

  // Shared memory layout: scores tile + output accumulator [headDim], both AccT; for FP8 and INT4 caches the
  // tile's FLOAT32 V row scales follow (sharedVScale, GQA_DECODE_TILE_SIZE_KV floats, sized by the launcher).
  extern __shared__ char sharedMem[];
  AccT* sharedScores = reinterpret_cast<AccT*>(sharedMem);
  AccT* sharedOutput = sharedScores + GQA_DECODE_TILE_SIZE_KV;
  float* sharedVScale = reinterpret_cast<float*>(sharedOutput + headDim);
  __shared__ AccT reduceScratch[WARP_SIZE];
  __shared__ AccT globalMax;
  __shared__ AccT globalSum;
  __shared__ AccT tileRescale;
  __shared__ AccT tileOldWeight;
  __shared__ AccT tileInvLNew;
  // Unlike the unquantized kernels, FlashNormalizeBeforePv<T>'s storage-range argument does not
  // transfer here: each cache row's dequant scale is an independent, calibration-derived float32
  // value (int8KvRowScale) with no static bound tied to T, so the effective dequantized V
  // magnitude is not provably within T's own storage range for ANY T, including float16. This
  // kernel therefore always normalizes online rather than deferring the reciprocal, regardless
  // of T.

  const T* Q = query + batchIdx * qStride0 + queryIdx * qStride1 + qHead * qStride2;
  T* O = output + batchIdx * oStride0 + queryIdx * oStride1 + qHead * oStride2;
  const B* biasRow = attnBias != nullptr
                         ? attnBias + batchIdx * biasStride0 + qHead * biasStride1 + queryIdx * biasStride2
                         : nullptr;
  T* scoresRow = attentionScores != nullptr
                     ? attentionScores + batchIdx * scoresStride0 + qHead * scoresStride1 + queryIdx * scoresStride2
                     : nullptr;
  T* logitsRow = attentionLogits != nullptr
                     ? attentionLogits + batchIdx * logitsStride0 + qHead * logitsStride1 + queryIdx * logitsStride2
                     : nullptr;

  const int8_t* kBase = keyCache + batchIdx * kStride0 + kvHead * kStride2;
  const int8_t* vBase = valueCache + batchIdx * vStride0 + kvHead * vStride2;
  const float* kScaleBase =
      keyScales != nullptr ? keyScales + batchIdx * kScaleStride0 + kvHead * kScaleStride2 : nullptr;
  const float* vScaleBase =
      valueScales != nullptr ? valueScales + batchIdx * vScaleStride0 + kvHead * vScaleStride2 : nullptr;

  // The shared cache-window rule (AttentionCacheWindow.h); fusedGQADecodeQuantisedCuda hands
  // currentKvPosition only with a window.
  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  // A refused window (AttentionCacheWindow.h) attends no key, so every row of this launch outputs zeros; one
  // thread records the refusal in the device's kernel status record for the next consumer.
  if (cacheWindow.positionOutOfRange && status != nullptr && (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED, cacheWindow.requestedStart,
                       cacheWindow.startLimit);
  }
  const T* currentKBase =
      validCurrentWindow ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2 : nullptr;
  const T* currentVBase =
      validCurrentWindow ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2 : nullptr;
  // Right-aligned query rows without a window (as fusedGQADecodeKernel), anchored at the window's cache position
  // with one. The prefix written so far ends at currentStart + currentSeq; isCausal further caps a row at its own
  // position. ownRow is the one cache row this query reads from the float window: its own window row.
  const LongType queryPosition = cacheWindow.queryPosition(queryIdx);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = sd::math::sd_min<LongType>(queryPosition + 1, rawMaxKV);
  } else if (windowSize > 0) {
    rawMaxKV = sd::math::sd_min<LongType>(queryPosition + static_cast<LongType>(windowSize), rawMaxKV);
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? queryPosition - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? sd::math::sd_min<LongType>(rawMinKV, maxKV) : 0;
  const LongType ownRow = validCurrentWindow && queryIdx < currentSeq ? currentStart + queryIdx : -1;

  const FlashSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);
  const AccT scaleAcc = static_cast<AccT>(scale);

  // Q.K * scale + bias for one attended row. Step 1 and the score/logit outputs share it.
  auto scoreAt = [&](LongType kvIdx) -> AccT {
    AccT dot = static_cast<AccT>(0);
    if (kvIdx == ownRow) {
      const T* kRow = currentKBase + queryIdx * currentKStride1;
      for (LongType d = 0; d < headDim; d++) {
        dot += static_cast<AccT>(Q[d * qStride3]) * static_cast<AccT>(kRow[d * currentKStride3]);
      }
    } else {
      const int8_t* kRow = kBase + kvIdx * kStride1;
      const float kRowScale =
          int8KvRowScale(kRow, codeBytes, kScaleBase != nullptr ? kScaleBase + kvIdx * kScaleStride1 : nullptr);
      if (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) {
        const LongType packedBytes = ops::helpers::kvNvfp4PackedBytes(headDim);
        for (LongType j = 0; j < packedBytes; j++) {
          const LongType d = 2 * j;
          const uint8_t packed = static_cast<uint8_t>(kRow[j * kStride3]);
          const uint8_t scaleByte = static_cast<uint8_t>(kRow[(packedBytes + (d >> 4)) * kStride3]);
          float evenVal = 0.0f;
          float oddVal = 0.0f;
          ops::helpers::kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
          const AccT v0 = kRowScale == 1.0f
                              ? static_cast<AccT>(evenVal)
                              : ops::helpers::reproducible::multiply<AccT>(static_cast<AccT>(evenVal),
                                                                           static_cast<AccT>(kRowScale));
          dot += static_cast<AccT>(Q[d * qStride3]) * v0;
          if (d + 1 < headDim) {
            const AccT v1 = kRowScale == 1.0f
                                ? static_cast<AccT>(oddVal)
                                : ops::helpers::reproducible::multiply<AccT>(static_cast<AccT>(oddVal),
                                                                             static_cast<AccT>(kRowScale));
            dot += static_cast<AccT>(Q[(d + 1) * qStride3]) * v1;
          }
        }
      } else if (fp8Format == ops::helpers::KV_RESOLVED_INT4) {
        // INT4: every element is code * rowScale, then the float dot over those values.
        for (LongType d = 0; d < headDim; d++) {
          dot += static_cast<AccT>(Q[d * qStride3]) *
                 ops::helpers::kvDequantizeInt4<AccT>(ops::helpers::kvInt4Code(kRow, kStride3, d), kRowScale);
        }
      } else if (fp8Format >= 0) {
        // FP8: every element is decode(code) * rowScale, then the float dot over those values.
        for (LongType d = 0; d < headDim; d++) {
          dot += static_cast<AccT>(Q[d * qStride3]) *
                 ops::helpers::dequantizeFp8<AccT>(kRow[d * kStride3], kRowScale, fp8Format);
        }
      } else {
        for (LongType d = 0; d < headDim; d++) {
          dot += static_cast<AccT>(Q[d * qStride3]) * static_cast<AccT>(kRow[d * kStride3]);
        }
        dot *= static_cast<AccT>(kRowScale);
      }
    }
    AccT score = dot * scaleAcc;
    if (biasRow != nullptr) score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
    return score;
  };

  if (threadIdx.x == 0) {
    globalMax = masked;
    globalSum = static_cast<AccT>(0);
  }
  for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
    sharedOutput[d] = static_cast<AccT>(0);
  }
  __syncthreads();

  // Round 185: Compact QSA sparse block decode (strict O(topK * C) at 32K..1M context!).
  const int32_t* spRow = (sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0)
      ? (sparseParams.blocks + (batchIdx * seqQ + queryIdx) * sparseParams.topK)
      : nullptr;
  const bool useSparseDecode = (spRow != nullptr && spRow[0] != -2);
  const int spC = useSparseDecode ? sparseParams.blockSize : 1;
  const LongType spSelToks = useSparseDecode ? (sparseParams.topK * static_cast<LongType>(spC)) : 0;
  const LongType spTailStart = (useSparseDecode && queryPosition >= 0)
      ? (((queryPosition + 1) / static_cast<LongType>(spC)) * static_cast<LongType>(spC))
      : static_cast<LongType>(0);
  const LongType spTailLen = (useSparseDecode && queryPosition >= spTailStart)
      ? (queryPosition - spTailStart + 1)
      : static_cast<LongType>(0);
  const LongType spTotal = spSelToks + spTailLen;

  auto mapKvIdx = [&](LongType base, int k) -> LongType {
    if (!useSparseDecode) return base + k;
    const LongType sIdx = base + k;
    if (sIdx < spSelToks) {
      const int32_t blk = spRow[sIdx / spC];
      return (blk >= 0) ? (static_cast<LongType>(blk) * spC + (sIdx % spC)) : static_cast<LongType>(-1);
    }
    return spTailStart + (sIdx - spSelToks);
  };

  const LongType loopBegin = useSparseDecode ? static_cast<LongType>(0) : minKV;
  const LongType loopEnd = useSparseDecode ? spTotal : maxKV;

  for (LongType kvStart = loopBegin; kvStart < loopEnd; kvStart += GQA_DECODE_TILE_SIZE_KV) {
    const int tileSize = static_cast<int>(sd::math::sd_min<LongType>(GQA_DECODE_TILE_SIZE_KV, loopEnd - kvStart));

    // Step 1: scores = Q.K * scale + bias, plus a per-thread max.
    AccT localMax = masked;
    for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
      const LongType kvIdx = mapKvIdx(kvStart, k);
      const AccT score = (kvIdx >= minKV && kvIdx < maxKV) ? scoreAt(kvIdx) : masked;
      sharedScores[k] = score;
      localMax = kernelspec::softmaxRowMax(softmax, localMax, score);
    }

    // Step 2: tile max, valid in thread 0.
    const AccT tileMax = sd::device::blockReduceMax<AccT>(localMax, reduceScratch);

    // Step 3: only thread 0 moves the running (max, sum) frame, and the other threads read the
    // rescale factor after the barrier, so no thread reads globalMax while it changes.
    if (threadIdx.x == 0) {
      const auto frame = kernelspec::onlineSoftmaxFrame(softmax, globalMax, globalSum, tileMax);
      tileRescale = frame.rescale;
      globalSum = frame.mass;
      globalMax = frame.max;
    }
    __syncthreads();
    // Output already holds the normalized running mean (acc/globalSum), which is invariant to
    // this max-frame rescale, so there is nothing to multiply here (contrast with tileRescale's
    // use against sharedScores in the unquantized kernels).

    // Step 4: softmax numerators; a masked score has zero weight. The running sum takes the plain
    // weight (independent of any row's V dequant scale), while the stored weight of a cache row
    // also carries that row's V scale.
    AccT localSum = static_cast<AccT>(0);
    for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
      const AccT weight = kernelspec::softmaxWeight(softmax, sharedScores[k], globalMax);
      localSum += weight;
      const LongType kvIdx = mapKvIdx(kvStart, k);
      if (kvIdx < minKV || kvIdx >= maxKV) {
        sharedScores[k] = static_cast<AccT>(0);
      } else if (kvIdx == ownRow) {
        sharedScores[k] = weight;
      } else {
        const float vRowScale = int8KvRowScale(
            vBase + kvIdx * vStride1, codeBytes, vScaleBase != nullptr ? vScaleBase + kvIdx * vScaleStride1 : nullptr);
        if (!ops::helpers::kvFoldsRowScale(fp8Format)) {
          // FP8 / INT4: the weight stays plain; step 5 weighs the decoded element times the row scale, so the row
          // scale is staged per tile row instead of folding into the weight.
          sharedScores[k] = weight;
          sharedVScale[k] = vRowScale;
        } else {
          sharedScores[k] = weight * static_cast<AccT>(vRowScale);
        }
      }
    }
    // The barrier inside the reduction also publishes the weights to the normalize pass below.
    const AccT tileSum = sd::device::blockReduceSum<AccT>(localSum, reduceScratch);
    // Fold this tile into the frame (globalSum is still the rescaled old mass here), always in
    // normalized mode (see above).
    if (threadIdx.x == 0) {
      const kernelspec::OnlineSoftmaxFrame<AccT> frame{globalMax, globalSum, tileRescale};
      const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, tileSum, /*normalizeBeforePv=*/true);
      globalSum = blend.mass;
      tileInvLNew = blend.weightScale;
      tileOldWeight = blend.accumulatorWeight;
    }
    __syncthreads();
    // Normalize this tile's numerators (already carrying any V dequant scale) by 1/lNew before
    // the P@V accumulate below, so the raw int8 values are never weighted by an unnormalized
    // numerator.
    for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
      sharedScores[k] *= tileInvLNew;
    }
    __syncthreads();

    // Step 5: weighted V; each thread owns a disjoint set of output dimensions. sharedOutput
    // folds in via tileOldWeight (the normalized running mean blend) instead of +=.
    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
      AccT acc = static_cast<AccT>(0);
      for (int k = 0; k < tileSize; k++) {
        const LongType kvIdx = mapKvIdx(kvStart, k);
        if (kvIdx < minKV || kvIdx >= maxKV) continue;
        const AccT value = kvIdx == ownRow
                               ? static_cast<AccT>(currentVBase[queryIdx * currentVStride1 + d * currentVStride3])
                           : fp8Format == ops::helpers::KV_RESOLVED_NVFP4
                               ? ops::helpers::kvDequantizeNvfp4Element<AccT>(vBase + kvIdx * vStride1, vStride3,
                                                                              headDim, d, sharedVScale[k])
                           : fp8Format == ops::helpers::KV_RESOLVED_INT4
                               ? ops::helpers::kvDequantizeInt4<AccT>(
                                     ops::helpers::kvInt4Code(vBase + kvIdx * vStride1, vStride3, d), sharedVScale[k])
                           : fp8Format >= 0
                               ? ops::helpers::dequantizeFp8<AccT>(vBase[kvIdx * vStride1 + d * vStride3],
                                                                   sharedVScale[k], fp8Format)
                               : static_cast<AccT>(vBase[kvIdx * vStride1 + d * vStride3]);
        acc += sharedScores[k] * value;
      }
      sharedOutput[d] = sharedOutput[d] * tileOldWeight + acc;
    }
    __syncthreads();
  }

  // Step 6: sharedOutput already holds the final normalized mean (see the per-tile fold above);
  // write it straight out. If nothing was attended (every score masked, or an empty prefix),
  // tileOldWeight/tileInvLNew were never set above max(1)=0 => sharedOutput stays zero.
  for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
    O[d * oStride3] = static_cast<T>(sharedOutput[d]);
  }
  const AccT invSum = kernelspec::softmaxInverseMass(softmax, globalSum);

  // Step 7: the optional score/logit outputs. The shared tile only ever holds one tile, so the
  // scores are recomputed against the final max and sum. The last tile barrier published both.
  if (scoresRow != nullptr || logitsRow != nullptr) {
    for (LongType kvIdx = threadIdx.x; kvIdx < seqKV; kvIdx += blockDim.x) {
      const AccT score = (kvIdx >= minKV && kvIdx < maxKV) ? scoreAt(kvIdx) : masked;
      if (logitsRow != nullptr) logitsRow[kvIdx * logitsStride3] = static_cast<T>(score);
      if (scoresRow != nullptr) {
        scoresRow[kvIdx * scoresStride3] =
            static_cast<T>(kernelspec::softmaxProbability(softmax, score, globalMax, invSum));
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
// High-bandwidth GQA-grouped Split-KV Quantised Decode Kernel (FP8 E4M3/E5M2 + INT8)
//
// Shares each 1-byte/elem K and V row across all G = headsPerKvHead query heads in the group,
// loads 4-byte coalesced uint32_t chunks per warp lane (128B cache line per 128-dim KV row),
// decodes via a 256-entry SMEM LUT (zero bit-unpack branches, exact IEEE-754 decode), and
// splits long sequences across numSplits CTAs to saturate all SMs at 90%+ DRAM roof.
//////////////////////////////////////////////////////////////////////////////
SD_DEVICE SD_INLINE void flashDecodeQuant4(
    uint32_t packed, const float* __restrict__ sLut, int fp8Format,
    float& o0, float& o1, float& o2, float& o3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  (void)sLut;
  if (fp8Format < 0) {
    o0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
    o1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
    o2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
    o3 = static_cast<float>(static_cast<int8_t>(packed >> 24));
    return;
  }
  const uint16_t lo16 = static_cast<uint16_t>(packed & 0xFFFFu);
  const uint16_t hi16 = static_cast<uint16_t>(packed >> 16);
  uint32_t h0 = 0u;
  uint32_t h1 = 0u;
  if (fp8Format == ops::helpers::FP8_QUANT_FORMAT_E4M3) {
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi16));
  } else {
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h0) : "h"(lo16));
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h1) : "h"(hi16));
  }
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  o0 = f0.x;
  o1 = f0.y;
  o2 = f1.x;
  o3 = f1.y;
#else
  (void)fp8Format;
  o0 = sLut[packed & 0xFFu];
  o1 = sLut[(packed >> 8) & 0xFFu];
  o2 = sLut[(packed >> 16) & 0xFFu];
  o3 = sLut[packed >> 24];
#endif
}

SD_DEVICE SD_INLINE void flashDecodeQuant2(
    uint16_t packed, const float* __restrict__ sLut, int fp8Format, float& o0, float& o1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  (void)sLut;
  if (fp8Format < 0) {
    o0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
    o1 = static_cast<float>(static_cast<int8_t>(packed >> 8));
    return;
  }
  uint32_t h0 = 0u;
  if (fp8Format == ops::helpers::FP8_QUANT_FORMAT_E4M3) {
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(packed));
  } else {
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h0) : "h"(packed));
  }
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  o0 = f0.x;
  o1 = f0.y;
#else
  (void)fp8Format;
  o0 = sLut[packed & 0xFFu];
  o1 = sLut[packed >> 8];
#endif
}

SD_DEVICE SD_INLINE float flashDecodeQuant1(
    int8_t q, const float* __restrict__ sLut, int fp8Format) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  (void)sLut;
  if (fp8Format < 0) return static_cast<float>(q);
  float v0 = 0.0f;
  float dummy = 0.0f;
  flashDecodeQuant2(static_cast<uint16_t>(static_cast<uint8_t>(q)), sLut, fp8Format, v0, dummy);
  return v0;
#else
  (void)fp8Format;
  return sLut[static_cast<uint8_t>(q)];
#endif
}

template <int kMaxCols>
static SD_DEVICE SD_INLINE void flashLoadQuantLaneColsUnscaled(
    const int8_t* __restrict__ row, const float* __restrict__ sLut, int fp8Format, int lane, float out[kMaxCols]) {
  const int dBase = lane * kMaxCols;
  if (fp8Format == ops::helpers::KV_RESOLVED_INT4) {
    const int byteBase = dBase >> 1;
    if constexpr (kMaxCols == 2) {
      const uint8_t b0 = static_cast<uint8_t>(__ldcs(row + byteBase));
      out[0] = static_cast<float>(ops::helpers::kvUnpackInt4(b0, false));
      out[1] = static_cast<float>(ops::helpers::kvUnpackInt4(b0, true));
    } else if constexpr (kMaxCols == 4) {
      uint8_t b0, b1;
      if ((reinterpret_cast<uintptr_t>(row + byteBase) & 1u) == 0u) {
        const uint16_t packed = __ldcs(reinterpret_cast<const uint16_t*>(row + byteBase));
        b0 = static_cast<uint8_t>(packed & 0xFFu);
        b1 = static_cast<uint8_t>(packed >> 8);
      } else {
        b0 = static_cast<uint8_t>(__ldcs(row + byteBase));
        b1 = static_cast<uint8_t>(__ldcs(row + byteBase + 1));
      }
      out[0] = static_cast<float>(ops::helpers::kvUnpackInt4(b0, false));
      out[1] = static_cast<float>(ops::helpers::kvUnpackInt4(b0, true));
      out[2] = static_cast<float>(ops::helpers::kvUnpackInt4(b1, false));
      out[3] = static_cast<float>(ops::helpers::kvUnpackInt4(b1, true));
    } else if constexpr (kMaxCols == 8) {
      uint8_t b[4];
      if ((reinterpret_cast<uintptr_t>(row + byteBase) & 3u) == 0u) {
        const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(row + byteBase));
        b[0] = static_cast<uint8_t>(packed & 0xFFu);
        b[1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
        b[2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
        b[3] = static_cast<uint8_t>(packed >> 24);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          b[i] = static_cast<uint8_t>(__ldcs(row + byteBase + i));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[2 * i] = static_cast<float>(ops::helpers::kvUnpackInt4(b[i], false));
        out[2 * i + 1] = static_cast<float>(ops::helpers::kvUnpackInt4(b[i], true));
      }
    }
    return;
  }
  if (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) {
    constexpr int kPackedBytes = (32 * kMaxCols) >> 1;
    const int byteBase = dBase >> 1;
    // kMaxCols in {2, 4, 8} divides 16, so all elements owned by a lane share one NVFP4 micro-block scale.
    const uint8_t scaleByte = static_cast<uint8_t>(__ldcs(row + kPackedBytes + (dBase >> 4)));
    if constexpr (kMaxCols == 2) {
      const uint8_t b0 = static_cast<uint8_t>(__ldcs(row + byteBase));
      ops::helpers::kvDecodeNvfp4Pair(b0, scaleByte, out[0], out[1]);
    } else if constexpr (kMaxCols == 4) {
      uint8_t b0, b1;
      if ((reinterpret_cast<uintptr_t>(row + byteBase) & 1u) == 0u) {
        const uint16_t packed = __ldcs(reinterpret_cast<const uint16_t*>(row + byteBase));
        b0 = static_cast<uint8_t>(packed & 0xFFu);
        b1 = static_cast<uint8_t>(packed >> 8);
      } else {
        b0 = static_cast<uint8_t>(__ldcs(row + byteBase));
        b1 = static_cast<uint8_t>(__ldcs(row + byteBase + 1));
      }
      ops::helpers::kvDecodeNvfp4Pair(b0, scaleByte, out[0], out[1]);
      ops::helpers::kvDecodeNvfp4Pair(b1, scaleByte, out[2], out[3]);
    } else if constexpr (kMaxCols == 8) {
      uint8_t b[4];
      if ((reinterpret_cast<uintptr_t>(row + byteBase) & 3u) == 0u) {
        const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(row + byteBase));
        b[0] = static_cast<uint8_t>(packed & 0xFFu);
        b[1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
        b[2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
        b[3] = static_cast<uint8_t>(packed >> 24);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          b[i] = static_cast<uint8_t>(__ldcs(row + byteBase + i));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ops::helpers::kvDecodeNvfp4Pair(b[i], scaleByte, out[2 * i], out[2 * i + 1]);
      }
    }
    return;
  }
  if constexpr (kMaxCols == 4) {
    if ((reinterpret_cast<uintptr_t>(row) & 3u) == 0u) {
      const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(row + dBase));
      flashDecodeQuant4(packed, sLut, fp8Format, out[0], out[1], out[2], out[3]);
      return;
    }
  } else if constexpr (kMaxCols == 8) {
    if ((reinterpret_cast<uintptr_t>(row) & 3u) == 0u) {
      const uint32_t p0 = __ldcs(reinterpret_cast<const uint32_t*>(row + dBase));
      const uint32_t p1 = __ldcs(reinterpret_cast<const uint32_t*>(row + dBase + 4));
      flashDecodeQuant4(p0, sLut, fp8Format, out[0], out[1], out[2], out[3]);
      flashDecodeQuant4(p1, sLut, fp8Format, out[4], out[5], out[6], out[7]);
      return;
    }
  } else if constexpr (kMaxCols == 2) {
    if ((reinterpret_cast<uintptr_t>(row) & 1u) == 0u) {
      const uint16_t packed = __ldcs(reinterpret_cast<const uint16_t*>(row + dBase));
      flashDecodeQuant2(packed, sLut, fp8Format, out[0], out[1]);
      return;
    }
  }
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const int8_t q = __ldcs(row + dBase + c);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (fp8Format < 0) {
      out[c] = static_cast<float>(q);
    } else {
      float dummy = 0.0f;
      flashDecodeQuant2(static_cast<uint16_t>(static_cast<uint8_t>(q)), sLut, fp8Format, out[c], dummy);
    }
#else
    out[c] = sLut[static_cast<uint8_t>(q)];
#endif
  }
}

template <typename T, typename B, int kMaxG, int kMaxCols>
SD_KERNEL __launch_bounds__(GQA_SPLITK_THREADS, (kMaxG * kMaxCols >= 64) ? 1 : ((kMaxG * kMaxCols > 16) ? 2 : 5))
void fusedGQADecodeGqaSplitQuantisedKernel(
    const T* __restrict__ query,
    const int8_t* __restrict__ keyCache,
    const float* __restrict__ keyScales,
    const int8_t* __restrict__ valueCache,
    const float* __restrict__ valueScales,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    float* __restrict__ partialOut,
    float* __restrict__ partialMax,
    float* __restrict__ partialSum,
    const LongType batch,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType headsPerKvHead,
    const int numSplits,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0,
    const LongType qStride2,
    const LongType qStride3,
    const LongType kStride0,
    const LongType kStride1,
    const LongType kStride2,
    const LongType vStride0,
    const LongType vStride1,
    const LongType vStride2,
    const LongType kScaleStride0,
    const LongType kScaleStride1,
    const LongType kScaleStride2,
    const LongType vScaleStride0,
    const LongType vScaleStride1,
    const LongType vScaleStride2,
    const LongType currentKStride0,
    const LongType currentKStride1,
    const LongType currentKStride2,
    const LongType currentKStride3,
    const LongType currentVStride0,
    const LongType currentVStride1,
    const LongType currentVStride2,
    const LongType currentVStride3,
    const LongType biasStride0,
    const LongType biasStride1,
    const LongType biasStride3,
    const int fp8Format,
    int32_t* status) {
  const int splitIdx = static_cast<int>(blockIdx.x);
  const LongType kvHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  if (splitIdx >= numSplits || kvHead >= numKvHeads || batchIdx >= batch) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warpId = tid >> 5;
  const int lane = tid & 31;
  const int G = static_cast<int>(headsPerKvHead);
  const LongType h0 = kvHead * headsPerKvHead;

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, 1);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (splitIdx == 0 && kvHead == 0 && batchIdx == 0)) && tid == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }
  const LongType queryPosition = cacheWindow.queryPosition(0);
  const LongType writtenKV = cacheWindow.writtenKV;
  LongType rawMaxKV = writtenKV;
  if (isCausal) {
    rawMaxKV = sd::math::sd_min<LongType>(queryPosition + 1, rawMaxKV);
  } else if (windowSize > 0) {
    rawMaxKV = sd::math::sd_min<LongType>(queryPosition + static_cast<LongType>(windowSize), rawMaxKV);
  }
  const LongType maxKV = rawMaxKV > 0 ? rawMaxKV : 0;
  const LongType rawMinKV = windowSize > 0 ? queryPosition - static_cast<LongType>(windowSize) + 1 : 0;
  const LongType minKV = rawMinKV > 0 ? sd::math::sd_min<LongType>(rawMinKV, maxKV) : 0;
  const LongType ownRow = (validCurrentWindow && currentSeq > 0) ? currentStart : -1;

  const LongType activeKV = maxKV > minKV ? (maxKV - minKV) : 0;
  constexpr LongType kMinRowsPerSplit = 16;
  const LongType rawRowsPerSplit = (activeKV + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
  const LongType rowsPerSplit = rawRowsPerSplit > kMinRowsPerSplit ? rawRowsPerSplit : kMinRowsPerSplit;
  const LongType splitStart = minKV + static_cast<LongType>(splitIdx) * rowsPerSplit;
  const LongType splitEndRaw = splitStart + rowsPerSplit;
  const LongType splitEnd = splitEndRaw < maxKV ? splitEndRaw : maxKV;

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  if (splitStart >= splitEnd) {
    for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
      const LongType outIdx = (batchIdx * numQHeads + (h0 + g)) * static_cast<LongType>(numSplits) +
                              static_cast<LongType>(splitIdx);
      float* pOut = partialOut + outIdx * headDim;
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        pOut[lane * kMaxCols + c] = 0.0f;
      }
      if (lane == 0) {
        partialMax[outIdx] = masked;
        partialSum[outIdx] = 0.0f;
      }
    }
    return;
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float* sLut = nullptr;
#else
  __shared__ float sLut[256];
  if (fp8Format != ops::helpers::KV_RESOLVED_INT4 && fp8Format != ops::helpers::KV_RESOLVED_NVFP4) {
    for (int i = tid; i < 256; i += GQA_SPLITK_THREADS) {
      sLut[i] = (fp8Format >= 0)
          ? ops::helpers::dequantizeFp8<float>(static_cast<int8_t>(i), 1.0f, fp8Format)
          : static_cast<float>(static_cast<int8_t>(i));
    }
  }
#endif
  const LongType codeBytes = ops::helpers::kvRowCodeBytes(fp8Format, headDim);

  extern __shared__ unsigned char smemRaw[];
  float* sharedScores = reinterpret_cast<float*>(smemRaw);
  const LongType scoreOrReduceFloats =
      static_cast<LongType>(G) * GQA_SPLITK_TILE_KV > static_cast<LongType>(GQA_SPLITK_WARPS) * headDim
          ? static_cast<LongType>(G) * GQA_SPLITK_TILE_KV
          : static_cast<LongType>(GQA_SPLITK_WARPS) * headDim;
  float* warpMax = sharedScores + scoreOrReduceFloats;

  if (tid < G) {
    warpMax[tid * GQA_SPLITK_WARPS + 2] = masked;
    warpMax[tid * GQA_SPLITK_WARPS + 3] = 0.0f;
  }
  __syncthreads();

  float qReg[kMaxG][kMaxCols];
  float accW[kMaxG][kMaxCols];
  const int dBase = lane * kMaxCols;
#pragma unroll
  for (int g = 0; g < kMaxG; ++g) {
    if (g < G) {
      const T* Qg = query + batchIdx * qStride0 + (h0 + g) * qStride2;
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        qReg[g][c] = static_cast<float>(Qg[(dBase + c) * qStride3]);
        accW[g][c] = 0.0f;
      }
    }
  }

  const int8_t* kBase = keyCache + batchIdx * kStride0 + kvHead * kStride2;
  const int8_t* vBase = valueCache + batchIdx * vStride0 + kvHead * vStride2;
  const float* kScaleBase =
      keyScales != nullptr ? keyScales + batchIdx * kScaleStride0 + kvHead * kScaleStride2 : nullptr;
  const float* vScaleBase =
      valueScales != nullptr ? valueScales + batchIdx * vScaleStride0 + kvHead * vScaleStride2 : nullptr;
  const T* currentKBase =
      validCurrentWindow ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2 : nullptr;
  const T* currentVBase =
      validCurrentWindow ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2 : nullptr;

  const float scaleAcc = static_cast<float>(scale);

  for (LongType kvStart = splitStart; kvStart < splitEnd; kvStart += GQA_SPLITK_TILE_KV) {
    const LongType remaining = splitEnd - kvStart;
    const int tileSize = remaining < GQA_SPLITK_TILE_KV ? static_cast<int>(remaining) : GQA_SPLITK_TILE_KV;
    const bool tilePureCache = (ownRow < kvStart) || (ownRow >= kvStart + tileSize);

    // Step 1: Warp-cooperative Q @ K^T — load each quantized K row ONCE for all G query heads.
    if (tilePureCache && (attnBias == nullptr || biasStride1 == 0)) {
      const B* const sharedBiasRow = (attnBias != nullptr) ? (attnBias + batchIdx * biasStride0) : nullptr;
      int r = warpId;
      for (; r + GQA_SPLITK_WARPS < tileSize; r += 2 * GQA_SPLITK_WARPS) {
        const LongType kv0 = kvStart + r;
        const LongType kv1 = kv0 + GQA_SPLITK_WARPS;
        const int8_t* kRow0 = kBase + kv0 * kStride1;
        const int8_t* kRow1 = kBase + kv1 * kStride1;
        const float kScale0 = (lane == 0)
            ? (int8KvRowScale(kRow0, codeBytes, kScaleBase != nullptr ? kScaleBase + kv0 * kScaleStride1 : nullptr) * scaleAcc)
            : 0.0f;
        const float kScale1 = (lane == 0)
            ? (int8KvRowScale(kRow1, codeBytes, kScaleBase != nullptr ? kScaleBase + kv1 * kScaleStride1 : nullptr) * scaleAcc)
            : 0.0f;
        float kReg0[kMaxCols];
        float kReg1[kMaxCols];
        flashLoadQuantLaneColsUnscaled<kMaxCols>(kRow0, sLut, fp8Format, lane, kReg0);
        flashLoadQuantLaneColsUnscaled<kMaxCols>(kRow1, sLut, fp8Format, lane, kReg1);
        const float b0 = (sharedBiasRow != nullptr && lane == 0) ? static_cast<float>(sharedBiasRow[kv0 * biasStride3]) : 0.0f;
        const float b1 = (sharedBiasRow != nullptr && lane == 0) ? static_cast<float>(sharedBiasRow[kv1 * biasStride3]) : 0.0f;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          float dot0 = 0.0f;
          float dot1 = 0.0f;
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            dot0 += qReg[g][c] * kReg0[c];
            dot1 += qReg[g][c] * kReg1[c];
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot0 += __shfl_down_sync(0xffffffffu, dot0, offset);
            dot1 += __shfl_down_sync(0xffffffffu, dot1, offset);
          }
          if (lane == 0) {
            sharedScores[g * GQA_SPLITK_TILE_KV + r] = dot0 * kScale0 + b0;
            sharedScores[g * GQA_SPLITK_TILE_KV + r + GQA_SPLITK_WARPS] = dot1 * kScale1 + b1;
          }
        }
      }
      for (; r < tileSize; r += GQA_SPLITK_WARPS) {
        const LongType kvIdx = kvStart + r;
        const int8_t* kRow = kBase + kvIdx * kStride1;
        const float kScale = (lane == 0)
            ? (int8KvRowScale(kRow, codeBytes, kScaleBase != nullptr ? kScaleBase + kvIdx * kScaleStride1 : nullptr) * scaleAcc)
            : 0.0f;
        float kReg[kMaxCols];
        flashLoadQuantLaneColsUnscaled<kMaxCols>(kRow, sLut, fp8Format, lane, kReg);
        const float b0 = (sharedBiasRow != nullptr && lane == 0) ? static_cast<float>(sharedBiasRow[kvIdx * biasStride3]) : 0.0f;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          float dot = 0.0f;
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            dot += qReg[g][c] * kReg[c];
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
          }
          if (lane == 0) {
            sharedScores[g * GQA_SPLITK_TILE_KV + r] = dot * kScale + b0;
          }
        }
      }
    } else {
      for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
        const LongType kvIdx = kvStart + r;
        float kReg[kMaxCols];
        float kScale = scaleAcc;
        if (kvIdx == ownRow) {
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            kReg[c] = static_cast<float>(currentKBase[(dBase + c) * currentKStride3]);
          }
        } else {
          const int8_t* kRow = kBase + kvIdx * kStride1;
          if (lane == 0) {
            kScale =
                int8KvRowScale(kRow, codeBytes, kScaleBase != nullptr ? kScaleBase + kvIdx * kScaleStride1 : nullptr) * scaleAcc;
          }
          flashLoadQuantLaneColsUnscaled<kMaxCols>(kRow, sLut, fp8Format, lane, kReg);
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          float dot = 0.0f;
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            dot += qReg[g][c] * kReg[c];
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
          }
          if (lane == 0) {
            float score = dot * kScale;
            if (attnBias != nullptr) {
              const B* biasRow = attnBias + batchIdx * biasStride0 + (h0 + g) * biasStride1;
              score += static_cast<float>(biasRow[kvIdx * biasStride3]);
            }
            sharedScores[g * GQA_SPLITK_TILE_KV + r] = score;
          }
        }
      }
    }
    __syncthreads();

    // Step 2+3: Online softmax across all G heads (single-warp per head when G >= 4, else block-wide).
    float wScale[kMaxG];
    for (int g = warpId; g < G; g += GQA_SPLITK_WARPS) {
      float* scoresG = sharedScores + g * GQA_SPLITK_TILE_KV;
      float sVals[4];
      float localMax = masked;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = lane + p * 32;
        sVals[p] = (idx < tileSize) ? scoresG[idx] : masked;
        localMax = kernelspec::softmaxRowMax(softmax, localMax, sVals[p]);
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        localMax = kernelspec::softmaxRowMax(softmax, localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
      }
      const float tileMax = __shfl_sync(0xffffffffu, localMax, 0);
      const float prevMax = warpMax[g * GQA_SPLITK_WARPS + 2];
      const float prevSum = warpMax[g * GQA_SPLITK_WARPS + 3];
      const auto frame = kernelspec::onlineSoftmaxFrame(softmax, prevMax, prevSum, tileMax);
      float localSum = 0.0f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = lane + p * 32;
        if (idx < tileSize) {
          const float w = kernelspec::softmaxWeight(softmax, sVals[p], frame.max);
          scoresG[idx] = w;
          localSum += w;
        }
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
      }
      if (lane == 0) {
        const auto blend = kernelspec::onlineSoftmaxBlend(softmax, frame, localSum, /*normalizeBeforePv=*/true);
        warpMax[g * GQA_SPLITK_WARPS + 0] = blend.accumulatorWeight;
        warpMax[g * GQA_SPLITK_WARPS + 1] = blend.weightScale;
        warpMax[g * GQA_SPLITK_WARPS + 2] = frame.max;
        warpMax[g * GQA_SPLITK_WARPS + 3] = blend.mass;
      }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < kMaxG; ++g) {
      if (g >= G) break;
      wScale[g] = warpMax[g * GQA_SPLITK_WARPS + 1];
      if (kvStart > splitStart) {
        const float aw = warpMax[g * GQA_SPLITK_WARPS + 0];
#pragma unroll
        for (int c = 0; c < kMaxCols; ++c) {
          accW[g][c] *= aw;
        }
      }
    }

    // Step 4: Warp-cooperative P @ V — accumulate directly into per-warp running register accW (linear in aw).
    if (tilePureCache) {
      int r = warpId;
      for (; r + GQA_SPLITK_WARPS < tileSize; r += 2 * GQA_SPLITK_WARPS) {
        float w0[kMaxG];
        float w1[kMaxG];
        bool any0 = false;
        bool any1 = false;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g < G) {
            w0[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
            w1[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r + GQA_SPLITK_WARPS] * wScale[g];
            any0 = any0 || (w0[g] != 0.0f);
            any1 = any1 || (w1[g] != 0.0f);
          }
        }
        if (any0 && any1) {
          const LongType kv0 = kvStart + r;
          const LongType kv1 = kv0 + GQA_SPLITK_WARPS;
          const int8_t* vRow0 = vBase + kv0 * vStride1;
          const int8_t* vRow1 = vBase + kv1 * vStride1;
          const float vScale0 = int8KvRowScale(vRow0, codeBytes, vScaleBase != nullptr ? vScaleBase + kv0 * vScaleStride1 : nullptr);
          const float vScale1 = int8KvRowScale(vRow1, codeBytes, vScaleBase != nullptr ? vScaleBase + kv1 * vScaleStride1 : nullptr);
          float vReg0[kMaxCols];
          float vReg1[kMaxCols];
          flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow0, sLut, fp8Format, lane, vReg0);
          flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow1, sLut, fp8Format, lane, vReg1);
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            if (g >= G) break;
            const float ws0 = w0[g] * vScale0;
            const float ws1 = w1[g] * vScale1;
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              accW[g][c] = fmaf(ws0, vReg0[c], fmaf(ws1, vReg1[c], accW[g][c]));
            }
          }
        } else if (any0) {
          const LongType kv0 = kvStart + r;
          const int8_t* vRow0 = vBase + kv0 * vStride1;
          const float vScale0 = int8KvRowScale(vRow0, codeBytes, vScaleBase != nullptr ? vScaleBase + kv0 * vScaleStride1 : nullptr);
          float vReg0[kMaxCols];
          flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow0, sLut, fp8Format, lane, vReg0);
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            if (g >= G) break;
            const float ws0 = w0[g] * vScale0;
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              accW[g][c] = fmaf(ws0, vReg0[c], accW[g][c]);
            }
          }
        } else if (any1) {
          const LongType kv1 = kvStart + r + GQA_SPLITK_WARPS;
          const int8_t* vRow1 = vBase + kv1 * vStride1;
          const float vScale1 = int8KvRowScale(vRow1, codeBytes, vScaleBase != nullptr ? vScaleBase + kv1 * vScaleStride1 : nullptr);
          float vReg1[kMaxCols];
          flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow1, sLut, fp8Format, lane, vReg1);
#pragma unroll
          for (int g = 0; g < kMaxG; ++g) {
            if (g >= G) break;
            const float ws1 = w1[g] * vScale1;
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
              accW[g][c] = fmaf(ws1, vReg1[c], accW[g][c]);
            }
          }
        }
      }
      for (; r < tileSize; r += GQA_SPLITK_WARPS) {
        float w[kMaxG];
        bool anyW = false;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g < G) {
            w[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
            anyW = anyW || (w[g] != 0.0f);
          }
        }
        if (!anyW) continue;
        const LongType kvIdx = kvStart + r;
        const int8_t* vRow = vBase + kvIdx * vStride1;
        const float vScale = int8KvRowScale(vRow, codeBytes, vScaleBase != nullptr ? vScaleBase + kvIdx * vScaleStride1 : nullptr);
        float vReg[kMaxCols];
        flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow, sLut, fp8Format, lane, vReg);
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          const float ws = w[g] * vScale;
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            accW[g][c] = fmaf(ws, vReg[c], accW[g][c]);
          }
        }
      }
    } else {
      for (int r = warpId; r < tileSize; r += GQA_SPLITK_WARPS) {
        float w[kMaxG];
        bool anyW = false;
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g < G) {
            w[g] = sharedScores[g * GQA_SPLITK_TILE_KV + r] * wScale[g];
            anyW = anyW || (w[g] != 0.0f);
          }
        }
        if (!anyW) continue;
        const LongType kvIdx = kvStart + r;
        float vReg[kMaxCols];
        float vScale = 1.0f;
        if (kvIdx == ownRow) {
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            vReg[c] = static_cast<float>(currentVBase[(dBase + c) * currentVStride3]);
          }
        } else {
          const int8_t* vRow = vBase + kvIdx * vStride1;
          vScale = int8KvRowScale(vRow, codeBytes, vScaleBase != nullptr ? vScaleBase + kvIdx * vScaleStride1 : nullptr);
          flashLoadQuantLaneColsUnscaled<kMaxCols>(vRow, sLut, fp8Format, lane, vReg);
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
          if (g >= G) break;
          const float ws = w[g] * vScale;
#pragma unroll
          for (int c = 0; c < kMaxCols; ++c) {
            accW[g][c] = fmaf(ws, vReg[c], accW[g][c]);
          }
        }
      }
    }
    if (kvStart + GQA_SPLITK_TILE_KV < splitEnd) __syncthreads();
  }

  // Final single-shot cross-warp reduction per head reusing sharedScores (zero per-tile SMEM traffic).
  __syncthreads();
  float* reduceBuf = sharedScores;
#pragma unroll
  for (int g = 0; g < kMaxG; ++g) {
    if (g >= G) break;
    float* dstWarp = reduceBuf + static_cast<LongType>(warpId) * headDim;
#pragma unroll
    for (int c = 0; c < kMaxCols; ++c) {
      dstWarp[dBase + c] = accW[g][c];
    }
    __syncthreads();
    if (warpId == 0) {
      const LongType outIdx = (batchIdx * numQHeads + (h0 + g)) * static_cast<LongType>(numSplits) +
                              static_cast<LongType>(splitIdx);
      float* pOut = partialOut + outIdx * headDim;
#pragma unroll
      for (int c = 0; c < kMaxCols; ++c) {
        const int d = dBase + c;
        pOut[d] = (reduceBuf[d] + reduceBuf[headDim + d]) +
                  (reduceBuf[2 * headDim + d] + reduceBuf[3 * headDim + d]);
      }
      if (lane == 0) {
        partialMax[outIdx] = warpMax[g * GQA_SPLITK_WARPS + 2];
        partialSum[outIdx] = warpMax[g * GQA_SPLITK_WARPS + 3];
      }
    }
    if (g + 1 < G) __syncthreads();
  }
}

template <typename T>
SD_KERNEL void fusedGQADecodeQuantisedCombineKernel(
    const float* __restrict__ partialOut,
    const float* __restrict__ partialMax,
    const float* __restrict__ partialSum,
    T* __restrict__ output,
    const LongType batch,
    const LongType numQHeads,
    const LongType headDim,
    const int numSplits,
    const LongType oStride0,
    const LongType oStride2,
    const LongType oStride3) {
  const LongType qHead = static_cast<LongType>(blockIdx.x);
  const LongType batchIdx = static_cast<LongType>(blockIdx.y);
  const LongType d = static_cast<LongType>(threadIdx.x);
  if (qHead >= numQHeads || batchIdx >= batch || d >= headDim) return;

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const LongType headBase = (batchIdx * numQHeads + qHead) * static_cast<LongType>(numSplits);

  float globalMax = masked;
  for (int s = 0; s < numSplits; ++s) {
    const LongType idx = headBase + static_cast<LongType>(s);
    const float m = __ldg(&partialMax[idx]);
    const float l = __ldg(&partialSum[idx]);
    if (!(l == 0.0f && !sd::math::sd_isnan(m) && !sd::math::sd_isnan(l))) {
      globalMax = kernelspec::softmaxRowMax(softmax, globalMax, m);
    }
  }

  float globalSum = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < numSplits; ++s) {
    const LongType idx = headBase + static_cast<LongType>(s);
    const float m = __ldg(&partialMax[idx]);
    const float l = __ldg(&partialSum[idx]);
    if (l == 0.0f && !sd::math::sd_isnan(m) && !sd::math::sd_isnan(l)) continue;
    const float w = kernelspec::softmaxWeight(softmax, m, globalMax) * l;
    globalSum += w;
    acc = fmaf(w, __ldg(&partialOut[idx * headDim + d]), acc);
  }
  const float invSum = (globalSum > 0.0f || sd::math::sd_isnan(globalSum))
      ? kernelspec::softmaxInverseMass(softmax, globalSum)
      : 0.0f;
  T* O = output + batchIdx * oStride0 + qHead * oStride2;
  O[d * oStride3] = static_cast<T>(acc * invSum);
}

//////////////////////////////////////////////////////////////////////////////
// Quantised FP8/INT8 KV Tensor Core MMA Prefill Kernel (sm_80+, seqQ >= 16)
//
// Stages 1-byte/elem FP8 E4M3/E5M2 or INT8 K/V cache tiles (plus unquantized
// currentKeyWindow/currentValueWindow rows) directly into swizzled uint16_t
// SMEM via a 256-entry SMEM LUT and per-row scale, then runs full Tensor Core
// mma.m16n8k16 for both Q @ K^T and P @ V. Cuts chunked-prefill KV memory
// bandwidth in half while matching FA-2 MMA compute throughput.
//////////////////////////////////////////////////////////////////////////////
template <typename T, bool UseBf16, int PADDED_DIM, int BKV, int THREADS>
static SD_DEVICE SD_INLINE bool stageGqaMmaQuantRowsSwizzled(
    uint16_t* __restrict__ sTile,
    const float* __restrict__ sLut,
    const int fp8Format,
    const int tileSize,
    const LongType firstKv,
    const int dim,
    const int8_t* __restrict__ cacheBase,
    const LongType cacheRowStride,
    const float* __restrict__ scaleBase,
    const LongType scaleRowStride,
    const T* __restrict__ windowBase,
    const LongType windowRowStride,
    const LongType windowDimStride,
    const bool validWindow,
    const LongType windowStart,
    const LongType windowSeq) {
  constexpr int CHUNKS_PER_ROW = PADDED_DIM / 8;
  constexpr int TOTAL_CHUNKS = BKV * CHUNKS_PER_ROW;
  constexpr bool directWindowCopy =
      (std::is_same<T, float16>::value && !UseBf16) ||
      (std::is_same<T, bfloat16>::value && UseBf16);
  const bool fastAlignedWindow =
      validWindow && directWindowCopy && (windowDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(windowBase) & 15u) == 0u) &&
      (((static_cast<size_t>(windowRowStride) * sizeof(T)) & 15u) == 0u);
  const bool fastAlignedFloatWindow =
      validWindow && std::is_same<T, float>::value && (windowDimStride == 1) && (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(windowBase) & 15u) == 0u) &&
      (((static_cast<size_t>(windowRowStride) * sizeof(T)) & 15u) == 0u);
  const bool fastAlignedQuantCache =
      (dim == PADDED_DIM) &&
      ((reinterpret_cast<uintptr_t>(cacheBase) & 3u) == 0u) &&
      ((static_cast<size_t>(cacheRowStride) & 3u) == 0u);

  if constexpr ((THREADS % CHUNKS_PER_ROW) == 0 && (BKV % (THREADS / CHUNKS_PER_ROW)) == 0) {
    if (tileSize == BKV) {
      constexpr int ROW_STEP = THREADS / CHUNKS_PER_ROW;
      const int c = static_cast<int>(threadIdx.x) & (CHUNKS_PER_ROW - 1);
      const int r0 = static_cast<int>(threadIdx.x) / CHUNKS_PER_ROW;
      if (fastAlignedQuantCache && fp8Format != ops::helpers::KV_RESOLVED_NVFP4 &&
          (!validWindow || (firstKv + BKV <= windowStart) || (firstKv >= windowStart + windowSeq))) {
        const int8_t* rowPtr = cacheBase + (firstKv + r0) * cacheRowStride;
        const LongType rowStep = static_cast<LongType>(ROW_STEP) * cacheRowStride;
#pragma unroll
        for (int r = r0; r < BKV; r += ROW_STEP) {
          const LongType kvIdx = firstKv + r;
          const float rowScale = int8KvRowScale(
              rowPtr, dim, scaleBase != nullptr ? (scaleBase + kvIdx * scaleRowStride) : nullptr);
          const int8_t* src = rowPtr + c * 8;
          uint32_t p0, p1;
          if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
            const uint2 packed8 = __ldg(reinterpret_cast<const uint2*>(src));
            p0 = packed8.x;
            p1 = packed8.y;
          } else {
            p0 = __ldg(reinterpret_cast<const uint32_t*>(src));
            p1 = __ldg(reinterpret_cast<const uint32_t*>(src + 4));
          }
          float v0, v1, v2, v3, v4, v5, v6, v7;
          flashDecodeQuant4(p0, sLut, fp8Format, v0, v1, v2, v3);
          flashDecodeQuant4(p1, sLut, fp8Format, v4, v5, v6, v7);
          *reinterpret_cast<uint4*>(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8) = make_uint4(
              mmaPackPair<UseBf16>(v0 * rowScale, v1 * rowScale),
              mmaPackPair<UseBf16>(v2 * rowScale, v3 * rowScale),
              mmaPackPair<UseBf16>(v4 * rowScale, v5 * rowScale),
              mmaPackPair<UseBf16>(v6 * rowScale, v7 * rowScale));
          rowPtr += rowStep;
        }
        return false;
      }
      if (fastAlignedWindow &&
          (firstKv >= windowStart) && (firstKv + BKV <= windowStart + windowSeq)) {
        const T* srcRow = windowBase + (firstKv - windowStart + r0) * windowRowStride + c * 8;
        const LongType srcStep = static_cast<LongType>(ROW_STEP) * windowRowStride;
#pragma unroll
        for (int r = r0; r < BKV; r += ROW_STEP) {
          cpAsyncCg16(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8, srcRow);
          srcRow += srcStep;
        }
        return true;
      }
      if constexpr (std::is_same<T, float>::value) {
        if (fastAlignedFloatWindow &&
            (firstKv >= windowStart) && (firstKv + BKV <= windowStart + windowSeq)) {
          const float* srcRow =
              reinterpret_cast<const float*>(windowBase + (firstKv - windowStart + r0) * windowRowStride + c * 8);
          const LongType srcStep = static_cast<LongType>(ROW_STEP) * windowRowStride;
#pragma unroll
          for (int r = r0; r < BKV; r += ROW_STEP) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(srcRow));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(srcRow + 4));
            *reinterpret_cast<uint4*>(sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8) = make_uint4(
                mmaPackPair<UseBf16>(v0.x, v0.y), mmaPackPair<UseBf16>(v0.z, v0.w),
                mmaPackPair<UseBf16>(v1.x, v1.y), mmaPackPair<UseBf16>(v1.z, v1.w));
            srcRow += srcStep;
          }
          return false;
        }
      }
    }
  }

  bool usedAsync = false;
  for (int idx = static_cast<int>(threadIdx.x); idx < TOTAL_CHUNKS; idx += THREADS) {
    const int r = idx / CHUNKS_PER_ROW;
    const int c = idx - r * CHUNKS_PER_ROW;
    uint16_t* dstChunk = sTile + r * PADDED_DIM + mmaSwizzleChunk(r, c) * 8;
    if (r >= tileSize) {
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const LongType kvIdx = firstKv + r;
    const LongType windowIndex = kvIdx - windowStart;
    const bool fromWindow = validWindow && windowIndex >= 0 && windowIndex < windowSeq;
    const int colBase = c * 8;
    if (fromWindow) {
      const T* srcRow = windowBase + windowIndex * windowRowStride;
      if (fastAlignedWindow) {
        cpAsyncCg16(dstChunk, srcRow + colBase);
        usedAsync = true;
      } else {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = colBase + i;
          vals[i] = (col < dim) ? static_cast<float>(srcRow[col * windowDimStride]) : 0.0f;
        }
        *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
            mmaPackPair<UseBf16>(vals[0], vals[1]), mmaPackPair<UseBf16>(vals[2], vals[3]),
            mmaPackPair<UseBf16>(vals[4], vals[5]), mmaPackPair<UseBf16>(vals[6], vals[7]));
      }
    } else if (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) {
      const int8_t* rowPtr = cacheBase + kvIdx * cacheRowStride;
      const LongType packedBytes = ops::helpers::kvNvfp4PackedBytes(dim);
      const LongType codeBytes = packedBytes + ops::helpers::kvNvfp4NumBlocks(dim);
      const float rowScale = int8KvRowScale(
          rowPtr, codeBytes, scaleBase != nullptr ? (scaleBase + kvIdx * scaleRowStride) : nullptr);
      const uint8_t scaleByte = static_cast<uint8_t>(__ldg(rowPtr + packedBytes + (colBase >> 4)));
      float vals[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = colBase + 2 * j;
        if (col < dim) {
          const uint8_t packed = static_cast<uint8_t>(__ldg(rowPtr + (col >> 1)));
          float ev = 0.0f, od = 0.0f;
          ops::helpers::kvDecodeNvfp4Pair(packed, scaleByte, ev, od);
          vals[2 * j] = (rowScale == 1.0f) ? ev : (ev * rowScale);
          vals[2 * j + 1] = (col + 1 < dim) ? ((rowScale == 1.0f) ? od : (od * rowScale)) : 0.0f;
        } else {
          vals[2 * j] = 0.0f;
          vals[2 * j + 1] = 0.0f;
        }
      }
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
          mmaPackPair<UseBf16>(vals[0], vals[1]), mmaPackPair<UseBf16>(vals[2], vals[3]),
          mmaPackPair<UseBf16>(vals[4], vals[5]), mmaPackPair<UseBf16>(vals[6], vals[7]));
    } else {
      const int8_t* rowPtr = cacheBase + kvIdx * cacheRowStride;
      const float rowScale = int8KvRowScale(
          rowPtr, dim, scaleBase != nullptr ? (scaleBase + kvIdx * scaleRowStride) : nullptr);
      float vals[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = colBase + i;
        vals[i] = (col < dim) ? (flashDecodeQuant1(__ldg(rowPtr + col), sLut, fp8Format) * rowScale) : 0.0f;
      }
      *reinterpret_cast<uint4*>(dstChunk) = make_uint4(
          mmaPackPair<UseBf16>(vals[0], vals[1]), mmaPackPair<UseBf16>(vals[2], vals[3]),
          mmaPackPair<UseBf16>(vals[4], vals[5]), mmaPackPair<UseBf16>(vals[6], vals[7]));
    }
  }
  return usedAsync;
}

// Basalt PR #5641: Raw compact NVFP4 SMEM staging (36/72/144 B/row instead of 128/256/512 B/row FP16
// expansion). Stages packed E2M1 nibbles + UE4M3 micro-block scales into sRaw (16B-padded row stride,
// cp.async.cg when 16B-aligned) and row scales into sRawScale, so MMA warps decode B fragments directly
// in registers via hardware cvt.rn.f16x2.e2m1x2 + mul.rn.f16x2.
template <int PADDED_DIM, int BKV, int THREADS>
static SD_DEVICE SD_INLINE bool stageGqaMmaNvfp4Raw(
    uint8_t* __restrict__ sRaw,
    float* __restrict__ sRawScale,
    const int tileSize,
    const LongType firstKv,
    const int8_t* __restrict__ cacheBase,
    const LongType cacheRowStride,
    const float* __restrict__ scaleBase,
    const LongType scaleRowStride) {
  constexpr int kPackedBytes = PADDED_DIM / 2;
  constexpr int kScaleBytes = PADDED_DIM / 16;
  constexpr int kCodeBytes = kPackedBytes + kScaleBytes;
  constexpr int kRawStride = (kCodeBytes + 15) & ~15;
  constexpr int kWordsPerRow = kCodeBytes / 4;
  constexpr bool kExact16B = ((kCodeBytes & 15) == 0);
  const bool canAsync16 = kExact16B &&
                          ((reinterpret_cast<uintptr_t>(cacheBase) & 15u) == 0u) &&
                          ((static_cast<size_t>(cacheRowStride) & 15u) == 0u);
  bool usedAsync = false;

  if (canAsync16) {
    constexpr int kChunks16 = kCodeBytes / 16;
    const int totalChunks = tileSize * kChunks16;
    for (int idx = static_cast<int>(threadIdx.x); idx < totalChunks; idx += THREADS) {
      const int r = idx / kChunks16;
      const int c = idx - r * kChunks16;
      const int8_t* src = cacheBase + (firstKv + r) * cacheRowStride + c * 16;
      cpAsyncCg16(sRaw + r * kRawStride + c * 16, src);
    }
    usedAsync = (totalChunks > 0);
  } else {
    const int totalWords = tileSize * kWordsPerRow;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(cacheBase) & 3u) == 0u) &&
                          ((static_cast<size_t>(cacheRowStride) & 3u) == 0u);
    for (int idx = static_cast<int>(threadIdx.x); idx < totalWords; idx += THREADS) {
      const int r = idx / kWordsPerRow;
      const int w = idx - r * kWordsPerRow;
      const int8_t* src = cacheBase + (firstKv + r) * cacheRowStride + w * 4;
      uint32_t word = 0u;
      if (aligned4) {
        word = __ldg(reinterpret_cast<const uint32_t*>(src));
      } else {
        word = static_cast<uint32_t>(static_cast<uint8_t>(__ldg(src + 0))) |
               (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(src + 1))) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(src + 2))) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(src + 3))) << 24);
      }
      *reinterpret_cast<uint32_t*>(sRaw + r * kRawStride + w * 4) = word;
    }
  }

  for (int r = static_cast<int>(threadIdx.x); r < BKV; r += THREADS) {
    if (r < tileSize) {
      const LongType kvIdx = firstKv + r;
      const int8_t* rowPtr = cacheBase + kvIdx * cacheRowStride;
      sRawScale[r] = int8KvRowScale(
          rowPtr, kCodeBytes, scaleBase != nullptr ? (scaleBase + kvIdx * scaleRowStride) : nullptr);
    } else {
      sRawScale[r] = 0.0f;
    }
  }
  return usedAsync;
}

template <typename T, typename B, bool UseBf16, int D_TILES, int BKV, int MinBlocksPerSm, int WARPS>
SD_KERNEL __launch_bounds__(WARPS * WARP_SIZE, MinBlocksPerSm) void fusedGQAPrefillQuantisedMmaKernel(
    const T* __restrict__ query,
    const int8_t* __restrict__ keyCache,
    const float* __restrict__ keyScales,
    const int8_t* __restrict__ valueCache,
    const float* __restrict__ valueScales,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition,
    const LongType currentSeq,
    const B* __restrict__ attnBias,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqQ,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType numKvHeads,
    const LongType headDim,
    const LongType headsPerKvHead,
    const double scale,
    const bool isCausal,
    const int windowSize,
    const LongType qStride0, const LongType qStride1,
    const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2,
    const LongType vStride0, const LongType vStride1, const LongType vStride2,
    const LongType kScaleStride0, const LongType kScaleStride1, const LongType kScaleStride2,
    const LongType vScaleStride0, const LongType vScaleStride1, const LongType vScaleStride2,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride1,
    const LongType oStride2, const LongType oStride3,
    const LongType biasStride0, const LongType biasStride1,
    const LongType biasStride2, const LongType biasStride3,
    const int fp8Format,
    const GqaSparseBlockParams sparseParams,
    int32_t* __restrict__ status) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
  constexpr bool normalizeBeforePv = FlashNormalizeBeforePv<T>::value;
  constexpr int THREADS = WARPS * WARP_SIZE;
  constexpr int BQ = WARPS * 16;
  constexpr int PADDED_DIM = D_TILES * 16;
  constexpr int O_NTILES = D_TILES * 2;
  constexpr int S_NTILES = BKV / 8;
  constexpr int P_KTILES = BKV / 16;
  static_assert((BKV % 16) == 0 && (S_NTILES % 2) == 0, "fusedGQAPrefillQuantisedMmaKernel: BKV must be multiple of 16");

  const LongType kvHead = static_cast<LongType>(blockIdx.y);
  const LongType batchIdx = static_cast<LongType>(blockIdx.z);
  LongType qTileIdx = static_cast<LongType>(blockIdx.x) / headsPerKvHead;
  const LongType qHeadInGroup = static_cast<LongType>(blockIdx.x) - qTileIdx * headsPerKvHead;
  if (isCausal) {
    const LongType numQTiles = (seqQ + BQ - 1) / BQ;
    if (qTileIdx < numQTiles) qTileIdx = numQTiles - 1 - qTileIdx;
  }
  const LongType qHead = kvHead * headsPerKvHead + qHeadInGroup;
  const LongType qTileStart = qTileIdx * BQ;
  if (batchIdx >= batch || kvHead >= numKvHeads || qHead >= numQHeads || qTileStart >= seqQ) return;

  const int warpId = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int groupID = lane >> 2;
  const int tid = lane & 3;

  const LongType q0 = qTileStart + static_cast<LongType>(warpId * 16 + groupID);
  const LongType q1 = q0 + 8;
  const bool validQ0 = q0 < seqQ;
  const bool validQ1 = q1 < seqQ;
  const int hDim = static_cast<int>(headDim);

  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  if (cacheWindow.positionOutOfRange && status != nullptr &&
      (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED,
                       cacheWindow.requestedStart, cacheWindow.startLimit);
  }

  const int8_t* kBase = keyCache + batchIdx * kStride0 + kvHead * kStride2;
  const int8_t* vBase = valueCache + batchIdx * vStride0 + kvHead * vStride2;
  const float* kScaleBase =
      keyScales != nullptr ? (keyScales + batchIdx * kScaleStride0 + kvHead * kScaleStride2) : nullptr;
  const float* vScaleBase =
      valueScales != nullptr ? (valueScales + batchIdx * vScaleStride0 + kvHead * vScaleStride2) : nullptr;
  const T* currentKBase =
      validCurrentWindow ? (currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2) : nullptr;
  const T* currentVBase =
      validCurrentWindow ? (currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2) : nullptr;

  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType firstValidQ = qTileStart;
  const LongType lastValidQ = min(qTileStart + static_cast<LongType>(BQ), seqQ) - 1;

  LongType blockMinKV = 0;
  LongType blockMaxKV = writtenKV;
  if (isCausal) {
    const LongType causalEnd = cacheWindow.queryPosition(lastValidQ) + 1;
    if (causalEnd < blockMaxKV) blockMaxKV = causalEnd;
  } else if (windowSize > 0) {
    const LongType bandEnd = cacheWindow.queryPosition(lastValidQ) + windowSize;
    if (bandEnd < blockMaxKV) blockMaxKV = bandEnd;
  }
  if (windowSize > 0) {
    const LongType bandStart = cacheWindow.queryPosition(firstValidQ) - windowSize + 1;
    if (bandStart > blockMinKV) blockMinKV = bandStart;
  }
  if (blockMaxKV < 0) blockMaxKV = 0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float* sLut = nullptr;
#else
  __shared__ float sLut[256];
  for (int i = static_cast<int>(threadIdx.x); i < 256; i += THREADS) {
    sLut[i] = (fp8Format >= 0)
        ? ops::helpers::dequantizeFp8<float>(static_cast<int8_t>(i), 1.0f, fp8Format)
        : static_cast<float>(static_cast<int8_t>(i));
  }
#endif

  constexpr bool kStageQInSmem = (D_TILES >= 16);
  constexpr bool kSeparateKv = !kStageQInSmem;
  constexpr int NVFP4_PACKED_BYTES = PADDED_DIM / 2;
  constexpr int NVFP4_SCALE_BYTES = PADDED_DIM / 16;
  constexpr int NVFP4_CODE_BYTES = NVFP4_PACKED_BYTES + NVFP4_SCALE_BYTES;
  constexpr int NVFP4_RAW_STRIDE = (NVFP4_CODE_BYTES + 15) & ~15;
  constexpr size_t NVFP4_TILE_BYTES =
      static_cast<size_t>(BKV) * NVFP4_RAW_STRIDE + static_cast<size_t>(BKV) * sizeof(float);
  const bool pureNvfp4Smem =
      (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) && (currentKeyWindow == nullptr || currentSeq <= 0);
  extern __shared__ char sharedMem[];
  uint16_t* sQ = kStageQInSmem ? reinterpret_cast<uint16_t*>(sharedMem) : nullptr;
  char* kvSmemBase = kStageQInSmem ? reinterpret_cast<char*>(sQ + BQ * PADDED_DIM) : sharedMem;
  uint16_t* sK = reinterpret_cast<uint16_t*>(kvSmemBase);
  uint16_t* sV = kSeparateKv ? (sK + BKV * PADDED_DIM) : sK;
  uint8_t* sRawK = reinterpret_cast<uint8_t*>(kvSmemBase);
  float* sRawScaleK = reinterpret_cast<float*>(sRawK + BKV * NVFP4_RAW_STRIDE);
  uint8_t* sRawV = pureNvfp4Smem
      ? (kSeparateKv ? (sRawK + NVFP4_TILE_BYTES) : sRawK)
      : reinterpret_cast<uint8_t*>(sV);
  float* sRawScaleV = reinterpret_cast<float*>(sRawV + BKV * NVFP4_RAW_STRIDE);
  uint32_t* sTileBitmap = pureNvfp4Smem
      ? reinterpret_cast<uint32_t*>(sRawV + NVFP4_TILE_BYTES)
      : reinterpret_cast<uint32_t*>(sV + BKV * PADDED_DIM);
  const int ldMatIdx = lane >> 3;
  const int ldRowInMat = lane & 7;

  uint32_t qReg[kStageQInSmem ? 1 : D_TILES][4];
  if constexpr (kStageQInSmem) {
    const int tileQRows = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
    const T* Qbase = query + batchIdx * qStride0 + qHead * qStride2;
    stageGqaMmaQSwizzled<T, UseBf16, PADDED_DIM, BQ, THREADS>(
        sQ, tileQRows, qTileStart, hDim, Qbase, qStride1, qStride3);
    cpAsyncCommitGroup();
    cpAsyncWaitGroup<0>();
    __syncthreads();
  } else {
    const T* Q0 = validQ0 ? (query + batchIdx * qStride0 + q0 * qStride1 + qHead * qStride2) : nullptr;
    const T* Q1 = validQ1 ? (query + batchIdx * qStride0 + q1 * qStride1 + qHead * qStride2) : nullptr;
#pragma unroll
    for (int kt = 0; kt < D_TILES; ++kt) {
      const int cLo = kt * 16 + tid * 2;
      const int cHi = cLo + 8;
      const float q0_0 = (validQ0 && cLo + 0 < hDim) ? static_cast<float>(Q0[(cLo + 0) * qStride3]) : 0.0f;
      const float q0_1 = (validQ0 && cLo + 1 < hDim) ? static_cast<float>(Q0[(cLo + 1) * qStride3]) : 0.0f;
      const float q1_0 = (validQ1 && cLo + 0 < hDim) ? static_cast<float>(Q1[(cLo + 0) * qStride3]) : 0.0f;
      const float q1_1 = (validQ1 && cLo + 1 < hDim) ? static_cast<float>(Q1[(cLo + 1) * qStride3]) : 0.0f;
      const float q0_2 = (validQ0 && cHi + 0 < hDim) ? static_cast<float>(Q0[(cHi + 0) * qStride3]) : 0.0f;
      const float q0_3 = (validQ0 && cHi + 1 < hDim) ? static_cast<float>(Q0[(cHi + 1) * qStride3]) : 0.0f;
      const float q1_2 = (validQ1 && cHi + 0 < hDim) ? static_cast<float>(Q1[(cHi + 0) * qStride3]) : 0.0f;
      const float q1_3 = (validQ1 && cHi + 1 < hDim) ? static_cast<float>(Q1[(cHi + 1) * qStride3]) : 0.0f;
      qReg[kt][0] = mmaPackPair<UseBf16>(q0_0, q0_1);
      qReg[kt][1] = mmaPackPair<UseBf16>(q1_0, q1_1);
      qReg[kt][2] = mmaPackPair<UseBf16>(q0_2, q0_3);
      qReg[kt][3] = mmaPackPair<UseBf16>(q1_2, q1_3);
    }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 890)
    __syncthreads();
#endif
  }

  float oAcc[O_NTILES][4];
#pragma unroll
  for (int nt = 0; nt < O_NTILES; ++nt) {
    oAcc[nt][0] = 0.0f;
    oAcc[nt][1] = 0.0f;
    oAcc[nt][2] = 0.0f;
    oAcc[nt][3] = 0.0f;
  }

  const FlashSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);
  const float scaleF = static_cast<float>(scale);
  float rowMax0 = masked;
  float rowSum0 = 0.0f;
  float rowMax1 = masked;
  float rowSum1 = 0.0f;

  const bool fullBlockQ = (qTileStart + BQ) <= seqQ;
  const LongType firstQPos = cacheWindow.queryPosition(firstValidQ);

  // Round 185: Compact QSA sparse block iteration via 1 KB CTA tile bitmap + __shared__ cursor state
  // (keeps ALL sparse loop metadata out of live registers so D=256 WARPS=8 stays 100% STACK:0!).
  // Thread 0 exclusively owns cursor state (sSpNextWin/sSpWordIdx/sSpWordBits) and publishes
  // immutable-between-barriers sSpAction (0=DONE, 1=FILL_WINDOW, 2=HAVE_TILE) + broadcast fields
  // before __syncthreads() so every CTA barrier is 100% race-free and uniform across all warps.
  const bool hasSparseInput = (sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0);
  const int tileQRowsAll = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
  __shared__ int sAnySparseRow;
  __shared__ LongType sSpNextWin;
  __shared__ LongType sSpCurWin;
  __shared__ LongType sSpWinEnd;
  __shared__ LongType sSpKvStart;
  __shared__ int sSpWinWords;
  __shared__ int sSpWordIdx;
  __shared__ uint32_t sSpWordBits;
  __shared__ int sSpAction;
  __shared__ int32_t sSpPtr[BQ];
  if (hasSparseInput) {
    if (threadIdx.x == 0) {
      sAnySparseRow = 0;
      sSpNextWin = 0;
      sSpCurWin = 0;
      sSpWinEnd = 0;
      sSpWinWords = 0;
      sSpWordIdx = 0;
      sSpWordBits = 0u;
      sSpAction = 0;
    }
    for (int qr = static_cast<int>(threadIdx.x); qr < BQ; qr += THREADS) {
      sSpPtr[qr] = 0;
    }
    __syncthreads();
    for (int qr = static_cast<int>(threadIdx.x); qr < tileQRowsAll; qr += THREADS) {
      const LongType qIdx = qTileStart + qr;
      if (sparseParams.blocks[(batchIdx * seqQ + qIdx) * sparseParams.topK] != -2) {
        sAnySparseRow = 1;
      }
    }
    __syncthreads();
  }
  const bool activeSparse = hasSparseInput && (sAnySparseRow != 0);

  LongType kvStart = blockMinKV;
  while (true) {
    if (activeSparse) {
      const LongType totalKvTiles = (blockMaxKV > blockMinKV) ? ((blockMaxKV - blockMinKV + BKV - 1) / BKV) : 0;
      while (true) {
        if (threadIdx.x == 0) {
          uint32_t wb = sSpWordBits;
          while (wb == 0u && sSpWordIdx < sSpWinWords) {
            wb = sTileBitmap[sSpWordIdx++];
          }
          if (wb != 0u) {
            const int bit = __ffs(wb) - 1;
            sSpWordBits = wb & (wb - 1u);
            const LongType relTile = sSpCurWin + static_cast<LongType>(sSpWordIdx - 1) * 32LL + bit;
            sSpKvStart = blockMinKV + relTile * BKV;
            sSpAction = 2;
          } else if (sSpNextWin < totalKvTiles) {
            sSpCurWin = sSpNextWin;
            const LongType winCand = sSpCurWin + static_cast<LongType>(GQA_SPARSE_BITMAP_WORDS) * static_cast<LongType>(32);
            const LongType winEndTile = (winCand < totalKvTiles) ? winCand : totalKvTiles;
            sSpNextWin = winEndTile;
            sSpWinEnd = winEndTile;
            sSpWinWords = static_cast<int>((winEndTile - sSpCurWin + 31LL) / 32LL);
            sSpWordIdx = 0;
            sSpWordBits = 0u;
            sSpAction = 1;
          } else {
            sSpWordBits = 0u;
            sSpKvStart = -1;
            sSpAction = 0;
          }
        }
        __syncthreads();
        const int action = sSpAction;
        if (action == 2) {
          kvStart = sSpKvStart;
          break;
        }
        if (action == 0) {
          kvStart = -1;
          break;
        }
        const LongType curWin = sSpCurWin;
        const LongType winEndTile = sSpWinEnd;
        const int winWords = sSpWinWords;
        const LongType spTopK = sparseParams.topK;
        const int spBlockSize = sparseParams.blockSize;
        for (int w = static_cast<int>(threadIdx.x); w < winWords; w += THREADS) {
          sTileBitmap[w] = 0u;
        }
        __syncthreads();
        const LongType totalChecks = static_cast<LongType>(tileQRowsAll) * spTopK;
        for (LongType idx = static_cast<LongType>(threadIdx.x); idx < totalChecks; idx += THREADS) {
          const int qr = static_cast<int>(idx / spTopK);
          const LongType j = idx - static_cast<LongType>(qr) * spTopK;
          const LongType qIdx = qTileStart + qr;
          const int32_t* qSpRow = sparseParams.blocks + (batchIdx * seqQ + qIdx) * spTopK;
          if (qSpRow[0] == -2) continue;
          const int32_t blk = qSpRow[j];
          if (blk < 0) continue;
          const LongType kvLo = static_cast<LongType>(blk) * spBlockSize;
          const LongType kvHi = kvLo + spBlockSize - 1;
          if (kvHi < blockMinKV || kvLo >= blockMaxKV) continue;
          const LongType tLo = (max(kvLo, blockMinKV) - blockMinKV) / BKV;
          const LongType tHi = (min(kvHi, blockMaxKV - 1) - blockMinKV) / BKV;
          for (LongType t = tLo; t <= tHi; ++t) {
            if (t >= curWin && t < winEndTile) {
              const int rel = static_cast<int>(t - curWin);
              atomicOr(&sTileBitmap[rel >> 5], 1u << (rel & 31));
            }
          }
        }
        for (int qr = static_cast<int>(threadIdx.x); qr < tileQRowsAll; qr += THREADS) {
          const LongType qIdx = qTileStart + qr;
          const LongType qPos = cacheWindow.queryPosition(qIdx);
          if (qPos < blockMinKV) continue;
          const int32_t* qSpRow = sparseParams.blocks + (batchIdx * seqQ + qIdx) * spTopK;
          const LongType kvLo = (qSpRow[0] == -2)
              ? blockMinKV
              : max(blockMinKV, ((qPos + 1) / spBlockSize) * spBlockSize);
          const LongType kvHi = min(qPos, blockMaxKV - 1);
          if (kvLo <= kvHi) {
            const LongType tLo = max(curWin, (kvLo - blockMinKV) / BKV);
            const LongType tHi = min(winEndTile - 1, (kvHi - blockMinKV) / BKV);
            for (LongType t = tLo; t <= tHi; ++t) {
              const int rel = static_cast<int>(t - curWin);
              atomicOr(&sTileBitmap[rel >> 5], 1u << (rel & 31));
            }
          }
        }
        __syncthreads();
      }
      if (kvStart < 0 || kvStart >= blockMaxKV) break;
    } else {
      if (kvStart >= blockMaxKV) break;
    }
    const int tileSize = static_cast<int>(min(static_cast<LongType>(BKV), blockMaxKV - kvStart));

    // Round 184: Skip all-masked KV tiles (e.g. Qwen4 QSA topK=2048 masks 94%-99% of KV tiles at 32K..1M)
    // BEFORE dequantizing INT8/FP8 K/V or launching Tensor Core MMAs!
    if (attnBias != nullptr) {
      int anyActive = 0;
      const int tileQRows = static_cast<int>(min(static_cast<LongType>(BQ), seqQ - qTileStart));
      const int totalCheck = tileQRows * tileSize;
      const B* biasBase = attnBias + batchIdx * biasStride0 + qHead * biasStride1;
      for (int idx = static_cast<int>(threadIdx.x); idx < totalCheck && !anyActive; idx += THREADS) {
        const int qr = idx / tileSize;
        const int kc = idx - qr * tileSize;
        const LongType kvIdx = kvStart + kc;
        if (kvIdx < writtenKV) {
          const LongType qIdx = qTileStart + qr;
          const LongType qPos = cacheWindow.queryPosition(qIdx);
          if (!flashWindowKeyExcluded(qPos, kvIdx, isCausal, windowSize)) {
            const float bVal = static_cast<float>(biasBase[qIdx * biasStride2 + kvIdx * biasStride3]);
            if (bVal > -1e8f) anyActive = 1;
          }
        }
      }
      if (!__syncthreads_or(anyActive)) {
        if (!activeSparse) kvStart += BKV;
        continue;
      }
    }

    const bool tileUsesRawNvfp4 =
        (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) &&
        (!validCurrentWindow || (kvStart + tileSize <= currentStart) || (kvStart >= currentStart + currentSeq));
    bool usedAsync = false;
    if (tileUsesRawNvfp4) {
      usedAsync = stageGqaMmaNvfp4Raw<PADDED_DIM, BKV, THREADS>(
          sRawK, sRawScaleK, tileSize, kvStart, kBase, kStride1, kScaleBase, kScaleStride1);
      if constexpr (kSeparateKv) {
        usedAsync = stageGqaMmaNvfp4Raw<PADDED_DIM, BKV, THREADS>(
            sRawV, sRawScaleV, tileSize, kvStart, vBase, vStride1, vScaleBase, vScaleStride1) || usedAsync;
      }
    } else {
      usedAsync = stageGqaMmaQuantRowsSwizzled<T, UseBf16, PADDED_DIM, BKV, THREADS>(
          sK, sLut, fp8Format, tileSize, kvStart, hDim,
          kBase, kStride1, kScaleBase, kScaleStride1,
          currentKBase, currentKStride1, currentKStride3,
          validCurrentWindow, currentStart, currentSeq);
      if constexpr (kSeparateKv) {
        usedAsync = stageGqaMmaQuantRowsSwizzled<T, UseBf16, PADDED_DIM, BKV, THREADS>(
            sV, sLut, fp8Format, tileSize, kvStart, hDim,
            vBase, vStride1, vScaleBase, vScaleStride1,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq) || usedAsync;
      }
    }
    if (usedAsync) {
      cpAsyncCommitGroup();
      cpAsyncWaitGroup<0>();
    }
    __syncthreads();

    float sAcc[S_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      sAcc[nt][0] = 0.0f;
      sAcc[nt][1] = 0.0f;
      sAcc[nt][2] = 0.0f;
      sAcc[nt][3] = 0.0f;
    }

    auto loadNvfp4KFrag = [&](int r, int ktBlock, uint32_t& b0, uint32_t& b1) {
      if (r >= tileSize) {
        b0 = 0u;
        b1 = 0u;
        return;
      }
      const uint8_t* rawRow = sRawK + r * NVFP4_RAW_STRIDE;
      const uint8_t scaleByte = rawRow[NVFP4_PACKED_BYTES + ktBlock];
      const float rScale = sRawScaleK[r];
      float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
      ops::helpers::kvDecodeNvfp4Pair(rawRow[ktBlock * 8 + tid], scaleByte, e0, e1);
      ops::helpers::kvDecodeNvfp4Pair(rawRow[ktBlock * 8 + 4 + tid], scaleByte, e2, e3);
      if (rScale != 1.0f) {
        e0 *= rScale;
        e1 *= rScale;
        e2 *= rScale;
        e3 *= rScale;
      }
      b0 = mmaPackPair<UseBf16>(e0, e1);
      b1 = mmaPackPair<UseBf16>(e2, e3);
    };

#pragma unroll
    for (int kt = 0; kt < D_TILES; ++kt) {
      uint32_t a0, a1, a2, a3;
      if constexpr (kStageQInSmem) {
        const int qRow = warpId * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
        const int qChunk = kt * 2 + (ldMatIdx >> 1);
        const uint16_t* qPtr = sQ + qRow * PADDED_DIM + mmaSwizzleChunk(qRow, qChunk) * 8;
        ldmatrixX4(a0, a1, a2, a3, qPtr);
      } else {
        a0 = qReg[kt][0];
        a1 = qReg[kt][1];
        a2 = qReg[kt][2];
        a3 = qReg[kt][3];
      }
      const int kChunk = kt * 2 + (ldMatIdx & 1);
#pragma unroll
      for (int nt = 0; nt < S_NTILES; nt += 2) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        if (tileUsesRawNvfp4) {
          loadNvfp4KFrag(nt * 8 + groupID, kt, b0_0, b1_0);
          loadNvfp4KFrag((nt + 1) * 8 + groupID, kt, b0_1, b1_1);
        } else {
          const int kRow = (nt + (ldMatIdx >> 1)) * 8 + ldRowInMat;
          const uint16_t* kPtr = sK + kRow * PADDED_DIM + mmaSwizzleChunk(kRow, kChunk) * 8;
          ldmatrixX4(b0_0, b1_0, b0_1, b1_1, kPtr);
        }
        mmaM16N8K16<UseBf16>(
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            sAcc[nt][0], sAcc[nt][1], sAcc[nt][2], sAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            sAcc[nt + 1][0], sAcc[nt + 1][1], sAcc[nt + 1][2], sAcc[nt + 1][3]);
      }
    }

    bool usedAsyncV = false;
    if constexpr (!kSeparateKv) {
      __syncthreads();
      if (tileUsesRawNvfp4) {
        usedAsyncV = stageGqaMmaNvfp4Raw<PADDED_DIM, BKV, THREADS>(
            sRawV, sRawScaleV, tileSize, kvStart, vBase, vStride1, vScaleBase, vScaleStride1);
      } else {
        usedAsyncV = stageGqaMmaQuantRowsSwizzled<T, UseBf16, PADDED_DIM, BKV, THREADS>(
            sV, sLut, fp8Format, tileSize, kvStart, hDim,
            vBase, vStride1, vScaleBase, vScaleStride1,
            currentVBase, currentVStride1, currentVStride3,
            validCurrentWindow, currentStart, currentSeq);
      }
      if (usedAsyncV) cpAsyncCommitGroup();
    }

    const bool blockTileFullyUnmasked =
        fullBlockQ && (tileSize == BKV) && (kvStart + BKV <= writtenKV) &&
        (!isCausal || kvStart + BKV - 1 <= firstQPos) &&
        (windowSize <= 0 || kvStart > firstQPos - windowSize) &&
        attnBias == nullptr && !activeSparse;

    float tileMax0 = masked;
    float tileMax1 = masked;
    if (blockTileFullyUnmasked) {
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        sAcc[nt][0] *= scaleF;
        sAcc[nt][1] *= scaleF;
        sAcc[nt][2] *= scaleF;
        sAcc[nt][3] *= scaleF;
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][0]);
        tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sAcc[nt][1]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][2]);
        tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sAcc[nt][3]);
      }
    } else {
      const LongType qPos0 = validQ0 ? cacheWindow.queryPosition(q0) : 0;
      const LongType qPos1 = validQ1 ? cacheWindow.queryPosition(q1) : 0;
      const B* biasRow0 = (validQ0 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q0 * biasStride2) : nullptr;
      const B* biasRow1 = (validQ1 && attnBias != nullptr)
          ? (attnBias + batchIdx * biasStride0 + qHead * biasStride1 + q1 * biasStride2) : nullptr;
      const LongType spTopK = sparseParams.topK;
      const int spBlockSize = sparseParams.blockSize;
      const LongType spBlkStart = activeSparse ? (kvStart / spBlockSize) : 0;
      const LongType spBlkEnd = activeSparse ? ((kvStart + tileSize - 1) / spBlockSize) : 0;
      const int qr0 = warpId * 16 + groupID;
      const int qr1 = qr0 + 8;
      const LongType spTailStart0 = (activeSparse && validQ0 && qPos0 >= 0) ? (((qPos0 + 1) / spBlockSize) * spBlockSize) : 0;
      const LongType spTailStart1 = (activeSparse && validQ1 && qPos1 >= 0) ? (((qPos1 + 1) / spBlockSize) * spBlockSize) : 0;
      uint64_t spMask0 = ~0ULL;
      uint64_t spMask1 = ~0ULL;
      if (activeSparse) {
        uint32_t m0Lo = 0xFFFFFFFFu, m0Hi = 0xFFFFFFFFu;
        uint32_t m1Lo = 0xFFFFFFFFu, m1Hi = 0xFFFFFFFFu;
        if (tid == 0) {
          if (validQ0) {
            const int32_t* spRow0 = sparseParams.blocks + (batchIdx * seqQ + q0) * spTopK;
            if (spRow0[0] != -2) {
              int32_t ptr = sSpPtr[qr0];
              while (ptr < spTopK) {
                const int32_t b = spRow0[ptr];
                if (b < 0 || static_cast<LongType>(b) >= spBlkStart) break;
                ++ptr;
              }
              uint64_t m = 0ULL;
              int32_t nextPtr = ptr;
              for (int32_t p = ptr; p < spTopK; ++p) {
                const int32_t b = spRow0[p];
                if (b < 0 || static_cast<LongType>(b) > spBlkEnd) break;
                m |= (1ULL << static_cast<unsigned int>(static_cast<LongType>(b) - spBlkStart));
                if (static_cast<LongType>(b) < spBlkEnd) nextPtr = p + 1;
              }
              sSpPtr[qr0] = nextPtr;
              m0Lo = static_cast<uint32_t>(m & 0xFFFFFFFFu);
              m0Hi = static_cast<uint32_t>(m >> 32);
            }
          }
          if (validQ1) {
            const int32_t* spRow1 = sparseParams.blocks + (batchIdx * seqQ + q1) * spTopK;
            if (spRow1[0] != -2) {
              int32_t ptr = sSpPtr[qr1];
              while (ptr < spTopK) {
                const int32_t b = spRow1[ptr];
                if (b < 0 || static_cast<LongType>(b) >= spBlkStart) break;
                ++ptr;
              }
              uint64_t m = 0ULL;
              int32_t nextPtr = ptr;
              for (int32_t p = ptr; p < spTopK; ++p) {
                const int32_t b = spRow1[p];
                if (b < 0 || static_cast<LongType>(b) > spBlkEnd) break;
                m |= (1ULL << static_cast<unsigned int>(static_cast<LongType>(b) - spBlkStart));
                if (static_cast<LongType>(b) < spBlkEnd) nextPtr = p + 1;
              }
              sSpPtr[qr1] = nextPtr;
              m1Lo = static_cast<uint32_t>(m & 0xFFFFFFFFu);
              m1Hi = static_cast<uint32_t>(m >> 32);
            }
          }
        }
        const int srcLane = groupID * 4;
        m0Lo = __shfl_sync(0xffffffffu, m0Lo, srcLane);
        m0Hi = __shfl_sync(0xffffffffu, m0Hi, srcLane);
        m1Lo = __shfl_sync(0xffffffffu, m1Lo, srcLane);
        m1Hi = __shfl_sync(0xffffffffu, m1Hi, srcLane);
        spMask0 = (static_cast<uint64_t>(m0Hi) << 32) | static_cast<uint64_t>(m0Lo);
        spMask1 = (static_cast<uint64_t>(m1Hi) << 32) | static_cast<uint64_t>(m1Lo);
      }
#pragma unroll
      for (int nt = 0; nt < S_NTILES; ++nt) {
        const int col0 = nt * 8 + tid * 2;
        const int col1 = col0 + 1;
        const LongType kv0 = kvStart + col0;
        const LongType kv1 = kvStart + col1;
        const bool inTile0 = (col0 < tileSize) && (kv0 < writtenKV);
        const bool inTile1 = (col1 < tileSize) && (kv1 < writtenKV);
        const unsigned int blkOff0 = activeSparse ? static_cast<unsigned int>(kv0 / spBlockSize - spBlkStart) : 0u;
        const unsigned int blkOff1 = activeSparse ? static_cast<unsigned int>(kv1 / spBlockSize - spBlkStart) : 0u;
        const bool spKeep00 = !activeSparse || (((spMask0 >> blkOff0) & 1ULL) != 0ULL) || (kv0 >= spTailStart0 && kv0 <= qPos0);
        const bool spKeep01 = !activeSparse || (((spMask0 >> blkOff1) & 1ULL) != 0ULL) || (kv1 >= spTailStart0 && kv1 <= qPos0);
        const bool spKeep10 = !activeSparse || (((spMask1 >> blkOff0) & 1ULL) != 0ULL) || (kv0 >= spTailStart1 && kv0 <= qPos1);
        const bool spKeep11 = !activeSparse || (((spMask1 >> blkOff1) & 1ULL) != 0ULL) || (kv1 >= spTailStart1 && kv1 <= qPos1);
        if (validQ0 && inTile0 && spKeep00 && !flashWindowKeyExcluded(qPos0, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][0] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv0 * biasStride3]);
          sAcc[nt][0] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][0] = masked;
        }
        if (validQ0 && inTile1 && spKeep01 && !flashWindowKeyExcluded(qPos0, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][1] * scaleF;
          if (biasRow0 != nullptr) sc += static_cast<float>(biasRow0[kv1 * biasStride3]);
          sAcc[nt][1] = sc;
          tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, sc);
        } else {
          sAcc[nt][1] = masked;
        }
        if (validQ1 && inTile0 && spKeep10 && !flashWindowKeyExcluded(qPos1, kv0, isCausal, windowSize)) {
          float sc = sAcc[nt][2] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv0 * biasStride3]);
          sAcc[nt][2] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][2] = masked;
        }
        if (validQ1 && inTile1 && spKeep11 && !flashWindowKeyExcluded(qPos1, kv1, isCausal, windowSize)) {
          float sc = sAcc[nt][3] * scaleF;
          if (biasRow1 != nullptr) sc += static_cast<float>(biasRow1[kv1 * biasStride3]);
          sAcc[nt][3] = sc;
          tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, sc);
        } else {
          sAcc[nt][3] = masked;
        }
      }
    }

    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
    tileMax0 = kernelspec::softmaxRowMax(softmax, tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
    tileMax1 = kernelspec::softmaxRowMax(softmax, tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

    const bool hasActive0 = validQ0 && (tileMax0 != masked);
    const bool hasActive1 = validQ1 && (tileMax1 != masked);
    const kernelspec::OnlineSoftmaxFrame<float> frame0 = hasActive0
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax0, rowSum0, tileMax0)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax0, rowSum0, 1.0f};
    const kernelspec::OnlineSoftmaxFrame<float> frame1 = hasActive1
        ? kernelspec::onlineSoftmaxFrame(softmax, rowMax1, rowSum1, tileMax1)
        : kernelspec::OnlineSoftmaxFrame<float>{rowMax1, rowSum1, 1.0f};

    float tileSum0 = 0.0f;
    float tileSum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < S_NTILES; ++nt) {
      if (hasActive0) {
        const float p0 = kernelspec::softmaxWeight(softmax, sAcc[nt][0], frame0.max);
        const float p1 = kernelspec::softmaxWeight(softmax, sAcc[nt][1], frame0.max);
        sAcc[nt][0] = p0;
        sAcc[nt][1] = p1;
        tileSum0 += p0 + p1;
      } else {
        sAcc[nt][0] = 0.0f;
        sAcc[nt][1] = 0.0f;
      }
      if (hasActive1) {
        const float p2 = kernelspec::softmaxWeight(softmax, sAcc[nt][2], frame1.max);
        const float p3 = kernelspec::softmaxWeight(softmax, sAcc[nt][3], frame1.max);
        sAcc[nt][2] = p2;
        sAcc[nt][3] = p3;
        tileSum1 += p2 + p3;
      } else {
        sAcc[nt][2] = 0.0f;
        sAcc[nt][3] = 0.0f;
      }
    }
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
    tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
    tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);

    if (hasActive0) {
      const auto blend0 = kernelspec::onlineSoftmaxBlend(softmax, frame0, tileSum0, normalizeBeforePv);
      rowMax0 = frame0.max;
      rowSum0 = blend0.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][0] *= blend0.weightScale;
          sAcc[nt][1] *= blend0.weightScale;
        }
      }
      if (blend0.accumulatorWeight != 1.0f) {
        const float aw = blend0.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_NTILES; ++nt) {
          oAcc[nt][0] *= aw;
          oAcc[nt][1] *= aw;
        }
      }
    }
    if (hasActive1) {
      const auto blend1 = kernelspec::onlineSoftmaxBlend(softmax, frame1, tileSum1, normalizeBeforePv);
      rowMax1 = frame1.max;
      rowSum1 = blend1.mass;
      if (normalizeBeforePv) {
#pragma unroll
        for (int nt = 0; nt < S_NTILES; ++nt) {
          sAcc[nt][2] *= blend1.weightScale;
          sAcc[nt][3] *= blend1.weightScale;
        }
      }
      if (blend1.accumulatorWeight != 1.0f) {
        const float aw = blend1.accumulatorWeight;
#pragma unroll
        for (int nt = 0; nt < O_NTILES; ++nt) {
          oAcc[nt][2] *= aw;
          oAcc[nt][3] *= aw;
        }
      }
    }

    uint32_t pReg[P_KTILES][4];
#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      pReg[kt][0] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][0], sAcc[kt * 2 + 0][1]);
      pReg[kt][1] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 0][2], sAcc[kt * 2 + 0][3]);
      pReg[kt][2] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][0], sAcc[kt * 2 + 1][1]);
      pReg[kt][3] = mmaPackPair<UseBf16>(sAcc[kt * 2 + 1][2], sAcc[kt * 2 + 1][3]);
    }

    if constexpr (!kSeparateKv) {
      if (usedAsyncV) cpAsyncWaitGroup<0>();
      __syncthreads();
    }

    auto loadNvfp4VElem = [&](int r, int col, int blk) -> float {
      if (r >= tileSize) return 0.0f;
      const uint8_t* rawRow = sRawV + r * NVFP4_RAW_STRIDE;
      const uint8_t packed = rawRow[col >> 1];
      const uint8_t scaleByte = rawRow[NVFP4_PACKED_BYTES + blk];
      float ev = 0.0f, od = 0.0f;
      ops::helpers::kvDecodeNvfp4Pair(packed, scaleByte, ev, od);
      const float val = ((col & 1) != 0) ? od : ev;
      const float rScale = sRawScaleV[r];
      return (rScale == 1.0f) ? val : (val * rScale);
    };

#pragma unroll
    for (int kt = 0; kt < P_KTILES; ++kt) {
      const uint32_t a0 = pReg[kt][0];
      const uint32_t a1 = pReg[kt][1];
      const uint32_t a2 = pReg[kt][2];
      const uint32_t a3 = pReg[kt][3];
      const int vRow = kt * 16 + (ldMatIdx & 1) * 8 + ldRowInMat;
      const int r0 = kt * 16 + tid * 2;
      const int r1 = r0 + 1;
      const int r2 = r0 + 8;
      const int r3 = r0 + 9;
#pragma unroll
      for (int nt = 0; nt < O_NTILES; nt += 2) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        if (tileUsesRawNvfp4) {
          const int col0 = nt * 8 + groupID;
          const int col1 = col0 + 8;
          const int blk = nt >> 1;
          b0_0 = mmaPackPair<UseBf16>(loadNvfp4VElem(r0, col0, blk), loadNvfp4VElem(r1, col0, blk));
          b1_0 = mmaPackPair<UseBf16>(loadNvfp4VElem(r2, col0, blk), loadNvfp4VElem(r3, col0, blk));
          b0_1 = mmaPackPair<UseBf16>(loadNvfp4VElem(r0, col1, blk), loadNvfp4VElem(r1, col1, blk));
          b1_1 = mmaPackPair<UseBf16>(loadNvfp4VElem(r2, col1, blk), loadNvfp4VElem(r3, col1, blk));
        } else {
          const int vChunk = nt + (ldMatIdx >> 1);
          const uint16_t* vPtr = sV + vRow * PADDED_DIM + mmaSwizzleChunk(vRow, vChunk) * 8;
          ldmatrixX4Trans(b0_0, b1_0, b0_1, b1_1, vPtr);
        }
        mmaM16N8K16<UseBf16>(
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3],
            a0, a1, a2, a3, b0_0, b1_0,
            oAcc[nt][0], oAcc[nt][1], oAcc[nt][2], oAcc[nt][3]);
        mmaM16N8K16<UseBf16>(
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3],
            a0, a1, a2, a3, b0_1, b1_1,
            oAcc[nt + 1][0], oAcc[nt + 1][1], oAcc[nt + 1][2], oAcc[nt + 1][3]);
      }
    }
    __syncthreads();
    if (!activeSparse) kvStart += BKV;
  }

  T* O0 = validQ0 ? (output + batchIdx * oStride0 + q0 * oStride1 + qHead * oStride2) : nullptr;
  T* O1 = validQ1 ? (output + batchIdx * oStride0 + q1 * oStride1 + qHead * oStride2) : nullptr;
  const float outScale0 = validQ0 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum0, normalizeBeforePv) : 0.0f;
  const float outScale1 = validQ1 ? kernelspec::onlineSoftmaxOutputScale(softmax, rowSum1, normalizeBeforePv) : 0.0f;
  const bool vec2StoreO = (sizeof(T) == 2) && (oStride3 == 1) && ((hDim & 1) == 0) &&
                          (!validQ0 || ((reinterpret_cast<uintptr_t>(O0) & 3u) == 0u)) &&
                          (!validQ1 || ((reinterpret_cast<uintptr_t>(O1) & 3u) == 0u));
#pragma unroll
  for (int nt = 0; nt < O_NTILES; ++nt) {
    const int col0 = nt * 8 + tid * 2;
    const int col1 = col0 + 1;
    if (vec2StoreO && col1 < hDim) {
      if (validQ0) {
        *reinterpret_cast<uint32_t*>(O0 + col0) =
            mmaPackPair<std::is_same<T, bfloat16>::value>(oAcc[nt][0] * outScale0, oAcc[nt][1] * outScale0);
      }
      if (validQ1) {
        *reinterpret_cast<uint32_t*>(O1 + col0) =
            mmaPackPair<std::is_same<T, bfloat16>::value>(oAcc[nt][2] * outScale1, oAcc[nt][3] * outScale1);
      }
    } else {
      if (validQ0) {
        if (col0 < hDim) O0[col0 * oStride3] = static_cast<T>(oAcc[nt][0] * outScale0);
        if (col1 < hDim) O0[col1 * oStride3] = static_cast<T>(oAcc[nt][1] * outScale0);
      }
      if (validQ1) {
        if (col0 < hDim) O1[col0 * oStride3] = static_cast<T>(oAcc[nt][2] * outScale1);
        if (col1 < hDim) O1[col1 * oStride3] = static_cast<T>(oAcc[nt][3] * outScale1);
      }
    }
  }
#else
  (void)query; (void)keyCache; (void)keyScales; (void)valueCache; (void)valueScales;
  (void)currentKeyWindow; (void)currentValueWindow; (void)currentKvPosition; (void)currentSeq;
  (void)attnBias; (void)output; (void)batch; (void)seqQ; (void)seqKV;
  (void)numQHeads; (void)numKvHeads; (void)headDim; (void)headsPerKvHead;
  (void)scale; (void)isCausal; (void)windowSize;
  (void)qStride0; (void)qStride1; (void)qStride2; (void)qStride3;
  (void)kStride0; (void)kStride1; (void)kStride2;
  (void)vStride0; (void)vStride1; (void)vStride2;
  (void)kScaleStride0; (void)kScaleStride1; (void)kScaleStride2;
  (void)vScaleStride0; (void)vScaleStride1; (void)vScaleStride2;
  (void)currentKStride0; (void)currentKStride1; (void)currentKStride2; (void)currentKStride3;
  (void)currentVStride0; (void)currentVStride1; (void)currentVStride2; (void)currentVStride3;
  (void)oStride0; (void)oStride1; (void)oStride2; (void)oStride3;
  (void)biasStride0; (void)biasStride1; (void)biasStride2; (void)biasStride3;
  (void)fp8Format; (void)sparseParams; (void)status;
#endif
}

template <typename T, typename B, bool UseBf16, int D_TILES, int BKV, int MinBlocksPerSm, int WARPS>
static void launchFusedGQAPrefillQuantisedMma(
    const dim3 prefillGrid, const size_t prefillSmem, const cudaStream_t* stream,
    const T* query, const int8_t* keyCache, const float* keyScales,
    const int8_t* valueCache, const float* valueScales,
    const T* currentKeyWindow, const T* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq,
    const B* attnBias, T* output,
    LongType batch, LongType seqQ, LongType seqKV,
    LongType numQHeads, LongType numKvHeads, LongType headDim, LongType headsPerKvHead,
    double scale, bool isCausal, int windowSize,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2,
    LongType vStride0, LongType vStride1, LongType vStride2,
    LongType kScaleStride0, LongType kScaleStride1, LongType kScaleStride2,
    LongType vScaleStride0, LongType vScaleStride1, LongType vScaleStride2,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    int fp8Format, GqaSparseBlockParams sparseParams, int32_t* status) {
  auto* kernelFn = fusedGQAPrefillQuantisedMmaKernel<T, B, UseBf16, D_TILES, BKV, MinBlocksPerSm, WARPS>;
  const size_t totalSmem = prefillSmem +
      ((sparseParams.blocks != nullptr && sparseParams.topK > 0 && sparseParams.blockSize > 0)
           ? (static_cast<size_t>(GQA_SPARSE_BITMAP_WORDS) * sizeof(uint32_t))
           : 0u);
  if (totalSmem > 45056) {
    static size_t configuredSmem[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && configuredSmem[dev] < totalSmem) {
      if (cudaFuncSetAttribute(kernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(totalSmem)) == cudaSuccess) {
        configuredSmem[dev] = totalSmem;
      }
    }
  }
  kernelFn<<<prefillGrid, WARPS * WARP_SIZE, totalSmem, *stream>>>(
      query, keyCache, keyScales, valueCache, valueScales,
      currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
      attnBias, output, batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, headsPerKvHead,
      scale, isCausal, windowSize,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2,
      vStride0, vStride1, vStride2,
      kScaleStride0, kScaleStride1, kScaleStride2,
      vScaleStride0, vScaleStride1, vScaleStride2,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      fp8Format, sparseParams, status);
}

//////////////////////////////////////////////////////////////////////////////
// Launcher for fusedGQADecodeQuantised
//////////////////////////////////////////////////////////////////////////////
template <typename T, typename B>
static void fusedGQADecodeQuantisedLauncher(
    const int blocksPerGrid, const int threadsPerBlock, const int sharedMem, const cudaStream_t* stream,
    const void* vQuery, const void* vKeyCache, const void* vKeyScales,
    const void* vValueCache, const void* vValueScales,
    const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
    KvPositionArg vCurrentKvPosition, LongType currentSeq,
    const void* vAttnBias, void* vOutput, void* vAttentionScores, void* vAttentionLogits,
    LongType batch, LongType seqQ, LongType seqKV, LongType numQHeads, LongType headDim, LongType headsPerKvHead,
    double scale, bool isCausal,
    LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType kScaleStride0, LongType kScaleStride1, LongType kScaleStride2,
    LongType vScaleStride0, LongType vScaleStride1, LongType vScaleStride2,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride2, LongType biasStride3,
    LongType scoresStride0, LongType scoresStride1, LongType scoresStride2, LongType scoresStride3,
    LongType logitsStride0, LongType logitsStride1, LongType logitsStride2, LongType logitsStride3,
    const int fp8Format, int32_t* status, const int windowSize,
    const GqaSparseBlockParams sparseParams) {
  using AccT = typename FlashAccType<T>::type;

  // High-throughput Tensor Core MMA prefill fast path for FP8 E4M3/E5M2, INT8, and NVFP4 KV caches (seqQ >= 16, sm_80+).
  // Basalt PR #5641: NVFP4 uses compact raw SMEM staging (36/72/144 B/row) + register-level E2M1 decode.
  // Round 184: Support float32 attentionBias alongside BFLOAT16/HALF queries (e.g. Qwen4 QSA effectiveMask)
  // instead of falling back to scalar fusedGQADecodeQuantisedKernel!
  if constexpr (sizeof(AccT) == sizeof(float) && (std::is_same<B, T>::value || std::is_same<B, float>::value)) {
    const LongType numKvHeads = (headsPerKvHead > 0) ? (numQHeads / headsPerKvHead) : 0;
    if (seqQ >= 16 && vAttentionScores == nullptr && vAttentionLogits == nullptr &&
        fp8Format != ops::helpers::KV_RESOLVED_INT4 &&
        (headDim == 64 || headDim == 128 || headDim == 256) &&
        (numQHeads % headsPerKvHead) == 0 && numKvHeads > 0 && numKvHeads <= 65535 &&
        batch > 0 && batch <= 65535 && kStride3 == 1 && vStride3 == 1 &&
        (vCurrentKeyWindow == nullptr || currentSeq == seqQ)) {
      int dev = 0;
      int smMajor = 0;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&smMajor, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
          smMajor >= 8) {
        const B* typedBias = reinterpret_cast<const B*>(vAttnBias);
        const bool pureNvfp4Smem =
            (fp8Format == ops::helpers::KV_RESOLVED_NVFP4) && (vCurrentKeyWindow == nullptr || currentSeq <= 0);
        auto launchMma = [&](auto tagD, auto tagBkv, auto tagMinBlk, auto tagWarps) {
          constexpr bool kUseBf16 = !std::is_same<T, float16>::value;
          constexpr int D_TILES = decltype(tagD)::value;
          constexpr int BKV = decltype(tagBkv)::value;
          constexpr int MIN_BLK = decltype(tagMinBlk)::value;
          constexpr int WARPS = decltype(tagWarps)::value;
          constexpr int BQ = WARPS * 16;
          constexpr int PADDED_DIM = D_TILES * 16;
          constexpr bool kStageQ = (D_TILES >= 16);
          constexpr int kNvfp4RawStride = ((PADDED_DIM / 2 + PADDED_DIM / 16) + 15) & ~15;
          constexpr size_t kNvfp4TileBytes =
              static_cast<size_t>(BKV) * kNvfp4RawStride + static_cast<size_t>(BKV) * sizeof(float);
          const LongType numQTiles = (seqQ + BQ - 1) / BQ;
          const dim3 prefillGrid(static_cast<unsigned int>(numQTiles * headsPerKvHead),
                                 static_cast<unsigned int>(numKvHeads),
                                 static_cast<unsigned int>(batch));
          const size_t kvBufBytes =
              pureNvfp4Smem ? kNvfp4TileBytes : (static_cast<size_t>(BKV) * PADDED_DIM * sizeof(uint16_t));
          const size_t prefillSmem = kStageQ
              ? (static_cast<size_t>(BQ) * PADDED_DIM * sizeof(uint16_t) + kvBufBytes)
              : (static_cast<size_t>(2) * kvBufBytes);
          launchFusedGQAPrefillQuantisedMma<T, B, kUseBf16, D_TILES, BKV, MIN_BLK, WARPS>(
              prefillGrid, prefillSmem, stream,
              reinterpret_cast<const T*>(vQuery),
              reinterpret_cast<const int8_t*>(vKeyCache), reinterpret_cast<const float*>(vKeyScales),
              reinterpret_cast<const int8_t*>(vValueCache), reinterpret_cast<const float*>(vValueScales),
              reinterpret_cast<const T*>(vCurrentKeyWindow), reinterpret_cast<const T*>(vCurrentValueWindow),
              vCurrentKvPosition, currentSeq,
              typedBias, reinterpret_cast<T*>(vOutput),
              batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, headsPerKvHead,
              scale, isCausal, windowSize,
              qStride0, qStride1, qStride2, qStride3,
              kStride0, kStride1, kStride2,
              vStride0, vStride1, vStride2,
              kScaleStride0, kScaleStride1, kScaleStride2,
              vScaleStride0, vScaleStride1, vScaleStride2,
              currentKStride0, currentKStride1, currentKStride2, currentKStride3,
              currentVStride0, currentVStride1, currentVStride2, currentVStride3,
              oStride0, oStride1, oStride2, oStride3,
              biasStride0, biasStride1, biasStride2, biasStride3,
              fp8Format, sparseParams, status);
        };
        if (headDim == 64) {
          launchMma(std::integral_constant<int, 4>{}, std::integral_constant<int, 64>{},
                    std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        } else if (headDim == 128) {
          launchMma(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{},
                    std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
        } else {
          launchMma(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{},
                    std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
        }
        if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
          DebugHelper::checkGlobalErrorCode("fusedGQAPrefillQuantisedMma failed");
        }
        return;
      }
    }
  }

  // High-bandwidth GQA-grouped Split-KV fast path for FP8 E4M3/E5M2, INT8, INT4, and NVFP4 decode (seqQ == 1).
  if constexpr (sizeof(AccT) == sizeof(float)) {
    const LongType numKvHeads = (headsPerKvHead > 0) ? (numQHeads / headsPerKvHead) : 0;
    const bool shapeSupported =
        (headDim == 64 || headDim == 128 || headDim == 256) &&
        headsPerKvHead >= 1 && headsPerKvHead <= 8;
    if (sparseParams.blocks == nullptr && seqQ == 1 && vAttentionScores == nullptr && vAttentionLogits == nullptr &&
        shapeSupported && (numQHeads % headsPerKvHead) == 0 &&
        numKvHeads > 0 && numKvHeads <= 65535 && batch > 0 && batch <= 65535 &&
        kStride3 == 1 && vStride3 == 1 && seqKV >= 64) {
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        const int smCount = gqaDecodeDeviceSmCount(dev);
        const LongType workUnits = numKvHeads * batch;
        const LongType maxActiveKV = (windowSize > 0)
            ? (isCausal ? static_cast<LongType>(windowSize)
                        : static_cast<LongType>(2) * static_cast<LongType>(windowSize) - 1)
            : seqKV;
        const LongType effectiveSeqKV = (maxActiveKV < seqKV) ? maxActiveKV : seqKV;
        const bool is4BitKv = (fp8Format == ops::helpers::KV_RESOLVED_INT4 ||
                               fp8Format == ops::helpers::KV_RESOLVED_NVFP4);
        const int ctasPerSm = (headDim <= 128 && headsPerKvHead <= 4) ? 5 : 4;
        const LongType oneWaveBlocks = static_cast<LongType>(smCount) * static_cast<LongType>(ctasPerSm);
        // WaveFit (arXiv:2612.48034) wave-aware split selection: adapt wave count to effectiveSeqKV and
        // KV bit-width so long sequences in both small and large batches avoid single-wave starvation while
        // snapping awkward 1.0x..1.5x tail waves cleanly to a full wave.
        const int minRowsPerSplit = is4BitKv ? 96 : 64;
        const int maxSplitCap = (workUnits * 32 <= smCount) ? 128 : 64;
        const int maxBySeq = static_cast<int>(
            effectiveSeqKV / minRowsPerSplit < maxSplitCap ? effectiveSeqKV / minRowsPerSplit : maxSplitCap);
        const LongType desiredWaves = (effectiveSeqKV >= (is4BitKv ? 2048 : 1024)) ? 2 : 1;
        const LongType targetBlocks = oneWaveBlocks * desiredWaves > 128 ? oneWaveBlocks * desiredWaves : 128;
        int desired = static_cast<int>(targetBlocks / workUnits);
        if (desired < 2 && maxBySeq >= 2 && effectiveSeqKV >= (is4BitKv ? 1024 : 512)) {
          desired = maxBySeq < 4 ? maxBySeq : 4;
        }
        int numSplits = desired < maxBySeq ? desired : maxBySeq;
        const LongType totalSplitBlocks = static_cast<LongType>(numSplits) * workUnits;
        if (totalSplitBlocks > oneWaveBlocks && totalSplitBlocks <= (oneWaveBlocks * 3) / 2) {
          const int exactOneWave = static_cast<int>(oneWaveBlocks / workUnits);
          if (exactOneWave >= 2) numSplits = exactOneWave;
        }
        if (numSplits < 1) numSplits = 1;
        numSplits = capSplitKvSplitsForScratch(numSplits, numQHeads * batch, headDim, sizeof(float));
        const size_t totalPartials = numSplits >= 1 ? (static_cast<size_t>(numQHeads * batch) * static_cast<size_t>(numSplits)) : 0u;
        const size_t outElems = totalPartials * static_cast<size_t>(headDim);
        const size_t scratchBytes = (outElems + 2 * totalPartials) * sizeof(float);
        void* scratch = numSplits >= 1 ? ensureGqaSplitScratch(dev, scratchBytes, const_cast<cudaStream_t*>(stream)) : nullptr;
        if (scratch != nullptr) {
          float* partialOut = reinterpret_cast<float*>(scratch);
          float* partialMax = partialOut + outElems;
          float* partialSum = partialMax + totalPartials;
          const size_t scoreOrReduceFloats =
              static_cast<size_t>(headsPerKvHead) * GQA_SPLITK_TILE_KV >
                      static_cast<size_t>(GQA_SPLITK_WARPS) * static_cast<size_t>(headDim)
                  ? static_cast<size_t>(headsPerKvHead) * GQA_SPLITK_TILE_KV
                  : static_cast<size_t>(GQA_SPLITK_WARPS) * static_cast<size_t>(headDim);
          const size_t fullSmem =
              (scoreOrReduceFloats + static_cast<size_t>(headsPerKvHead) * GQA_SPLITK_WARPS) * sizeof(float);
          const dim3 splitGrid(static_cast<unsigned int>(numSplits),
                               static_cast<unsigned int>(numKvHeads),
                               static_cast<unsigned int>(batch));
          auto launchQuantSplit = [&](auto kernelFn) {
            kernelFn<<<splitGrid, GQA_SPLITK_THREADS, fullSmem, *stream>>>(
                reinterpret_cast<const T*>(vQuery),
                reinterpret_cast<const int8_t*>(vKeyCache), reinterpret_cast<const float*>(vKeyScales),
                reinterpret_cast<const int8_t*>(vValueCache), reinterpret_cast<const float*>(vValueScales),
                reinterpret_cast<const T*>(vCurrentKeyWindow), reinterpret_cast<const T*>(vCurrentValueWindow),
                vCurrentKvPosition, currentSeq,
                reinterpret_cast<const B*>(vAttnBias), partialOut, partialMax, partialSum,
                batch, seqKV, numQHeads, numKvHeads, headDim, headsPerKvHead, numSplits,
                scale, isCausal, windowSize,
                qStride0, qStride2, qStride3,
                kStride0, kStride1, kStride2,
                vStride0, vStride1, vStride2,
                kScaleStride0, kScaleStride1, kScaleStride2,
                vScaleStride0, vScaleStride1, vScaleStride2,
                currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                biasStride0, biasStride1, biasStride3,
                fp8Format, status);
          };
          if (headDim == 128) {
            if (headsPerKvHead <= 4) {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 4, 4>);
            } else {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 8, 4>);
            }
          } else if (headDim == 64) {
            if (headsPerKvHead <= 4) {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 4, 2>);
            } else {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 8, 2>);
            }
          } else {
            if (headsPerKvHead <= 4) {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 4, 8>);
            } else {
              launchQuantSplit(fusedGQADecodeGqaSplitQuantisedKernel<T, B, 8, 8>);
            }
          }
          const dim3 combineGrid(static_cast<unsigned int>(numQHeads), static_cast<unsigned int>(batch), 1u);
          fusedGQADecodeQuantisedCombineKernel<T><<<combineGrid, static_cast<unsigned int>(headDim), 0, *stream>>>(
              partialOut, partialMax, partialSum, reinterpret_cast<T*>(vOutput),
              batch, numQHeads, headDim, numSplits, oStride0, oStride2, oStride3);
          if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
            DebugHelper::checkGlobalErrorCode("fusedGQADecodeGqaSplitQuantised failed");
          }
          return;
        }
      }
    }
  }
  // Never launch with less than the score tile plus the headDim accumulator in AccT, and for FP8 and INT4 caches
  // (every format that does not fold the row scale) the tile's FLOAT32 V row scales after them (the kernel's
  // sharedVScale).
  const size_t required = static_cast<size_t>(GQA_DECODE_TILE_SIZE_KV + headDim) * sizeof(AccT) +
                          (!ops::helpers::kvFoldsRowScale(fp8Format)
                               ? static_cast<size_t>(GQA_DECODE_TILE_SIZE_KV) * sizeof(float)
                               : 0);
  const size_t smem = static_cast<size_t>(sharedMem) > required ? static_cast<size_t>(sharedMem) : required;

  // Grid: one block per (qHead, batch, query row), as fusedGQADecodeLauncher. getFusedGQADecodeDims() returns
  // grid.x = numQHeads * batch, which is exactly the legacy seqQ <= 1 grid (blockIdx.x = batch * numQHeads + qHead);
  // a seqQ > 1 window decomposes the product into (qHead, batch, queryIdx) so every query row gets its own
  // blockIdx.z instead of aliasing batch row 0.
  validateFusedGQADecodeGrid(numQHeads, batch, seqQ);
  const dim3 grid = seqQ <= 1 ? dim3(static_cast<unsigned int>(blocksPerGrid), 1u, 1u)
                              : dim3(static_cast<unsigned int>(numQHeads), static_cast<unsigned int>(batch),
                                     static_cast<unsigned int>(seqQ));

  fusedGQADecodeQuantisedKernel<T, B><<<grid, threadsPerBlock, smem, *stream>>>(
      reinterpret_cast<const T*>(vQuery),
      reinterpret_cast<const int8_t*>(vKeyCache), reinterpret_cast<const float*>(vKeyScales),
      reinterpret_cast<const int8_t*>(vValueCache), reinterpret_cast<const float*>(vValueScales),
      reinterpret_cast<const T*>(vCurrentKeyWindow), reinterpret_cast<const T*>(vCurrentValueWindow),
      vCurrentKvPosition, currentSeq,
      reinterpret_cast<const B*>(vAttnBias), reinterpret_cast<T*>(vOutput),
      reinterpret_cast<T*>(vAttentionScores), reinterpret_cast<T*>(vAttentionLogits),
      batch, seqQ, seqKV, numQHeads, headDim, headsPerKvHead, scale, isCausal,
      qStride0, qStride1, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      kScaleStride0, kScaleStride1, kScaleStride2,
      vScaleStride0, vScaleStride1, vScaleStride2,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride1, oStride2, oStride3,
      biasStride0, biasStride1, biasStride2, biasStride3,
      scoresStride0, scoresStride1, scoresStride2, scoresStride3,
      logitsStride0, logitsStride1, logitsStride2, logitsStride3,
      fp8Format, status, windowSize, sparseParams);
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("fusedGQADecodeQuantised failed");
  }
}

//////////////////////////////////////////////////////////////////////////////
// Public interface: fusedGQADecodeQuantisedCuda. Same validation as fusedGQADecodeQuantisedCpu.
//////////////////////////////////////////////////////////////////////////////
void fusedGQADecodeQuantisedCuda(
    NDArray* query,
    NDArray* quantKeyCache,
    NDArray* keyScaleCache,
    NDArray* quantValCache,
    NDArray* valScaleCache,
    NDArray* output,
    double scale,
    LaunchContext* context,
    NDArray* attentionBias,
    NDArray* currentKeyWindow,
    NDArray* currentValueWindow,
    const void* currentKvPosition,
    NDArray* attentionScores,
    NDArray* attentionLogits,
    int quantFormat,
    bool isCausal,
    int windowSize,
    NDArray* sparseBlockIndices,
    int sparseBlockSize,
    LongType currentKvPositionBatchStride) {

  // KV_RESOLVED_INT8, KV_RESOLVED_INT4 or the FP8 format whose bytes the caches hold; an unknown format throws
  // rather than being read as INT8.
  const int fp8Format = ops::helpers::kvResolveFp8Format(quantFormat, "fusedGQADecodeQuantisedCuda");
  const DataType dtype = query->dataType();
  if (query->rankOf() != 4) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: query must be [batch, seqQ, qHeads, headDim]");
  }
  const LongType batch = query->sizeAt(0);
  const LongType seqQ = query->sizeAt(1);
  const LongType numQHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  if (output->dataType() != dtype || output->rankOf() != 4 || output->sizeAt(0) != batch ||
      output->sizeAt(1) != seqQ || output->sizeAt(2) != numQHeads || output->sizeAt(3) != headDim) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: output must match the query shape and dtype");
  }
  if (quantKeyCache->dataType() != DataType::INT8 || quantValCache->dataType() != DataType::INT8 ||
      quantKeyCache->rankOf() != 4 || !quantKeyCache->isSameShape(quantValCache)) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: key/value caches must be INT8 rank-4 with the same shape");
  }
  if (quantKeyCache->sizeAt(0) != batch) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: cache batch must match the query batch");
  }
  const LongType seqKV = quantKeyCache->sizeAt(1);
  const LongType numKvHeads = quantKeyCache->sizeAt(2);
  if (numKvHeads <= 0 || numQHeads % numKvHeads != 0) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: qHeads must be a multiple of kvHeads");
  }

  // ADR 0107 V2 ROW-INLINE: null scale caches mean each cache row carries its FLOAT32 scale right after its code
  // bytes (row + codeBytes), inside the logical tensor. Non-null scales are the separate [batch, seqKV, kvHeads]
  // layout. A cache row is kvQuantizedRowWidth wide: headDim (+4 row-inline) for INT8/FP8, ceil(headDim / 2) (+4)
  // for INT4.
  const bool inlineScales = (keyScaleCache == nullptr);
  if (inlineScales != (valScaleCache == nullptr)) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: key and value scale caches must both be set or both be null");
  }
  const LongType expectedRowWidth = ops::helpers::kvQuantizedRowWidth(fp8Format, headDim, inlineScales);
  LongType kScaleStride0 = 0, kScaleStride1 = 0, kScaleStride2 = 0;
  LongType vScaleStride0 = 0, vScaleStride1 = 0, vScaleStride2 = 0;
  if (inlineScales) {
    if (quantKeyCache->sizeAt(3) != expectedRowWidth || quantKeyCache->strideAt(3) != 1 ||
        quantValCache->strideAt(3) != 1) {
      THROW_EXCEPTION_FORMATTED(
          "fusedGQADecodeQuantisedCuda: row-inline caches must be [batch, seqKV, kvHeads, %lld] (code bytes + 4) "
          "with a unit last-dimension stride, got last dim %lld",
          static_cast<long long>(expectedRowWidth), static_cast<long long>(quantKeyCache->sizeAt(3)));
    }
  } else {
    if (quantKeyCache->sizeAt(3) != expectedRowWidth) {
      THROW_EXCEPTION_FORMATTED(
          "fusedGQADecodeQuantisedCuda: separate-scale cache last dim must equal the code bytes %lld, got %lld",
          static_cast<long long>(expectedRowWidth), static_cast<long long>(quantKeyCache->sizeAt(3)));
    }
    const std::vector<LongType> scaleShape = {batch, seqKV, numKvHeads};
    if (keyScaleCache->dataType() != DataType::FLOAT32 || valScaleCache->dataType() != DataType::FLOAT32 ||
        !keyScaleCache->isSameShape(scaleShape) || !valScaleCache->isSameShape(scaleShape)) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: scale caches must be FLOAT32 [batch, seqKV, kvHeads]");
    }
    kScaleStride0 = keyScaleCache->strideAt(0);
    kScaleStride1 = keyScaleCache->strideAt(1);
    kScaleStride2 = keyScaleCache->strideAt(2);
    vScaleStride0 = valScaleCache->strideAt(0);
    vScaleStride1 = valScaleCache->strideAt(1);
    vScaleStride2 = valScaleCache->strideAt(2);
  }

  const bool hasWindow = currentKeyWindow != nullptr && currentValueWindow != nullptr;
  if (hasWindow) {
    if (currentKeyWindow->dataType() != dtype || currentValueWindow->dataType() != dtype ||
        currentKeyWindow->rankOf() != 4 || !currentKeyWindow->isSameShape(currentValueWindow) ||
        currentKeyWindow->sizeAt(0) != batch || currentKeyWindow->sizeAt(2) != numKvHeads ||
        currentKeyWindow->sizeAt(3) != headDim) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: current K/V windows must be [batch, seq, kvHeads, headDim] "
                      "in the query dtype");
    }
  }
  const bool hasBias = attentionBias != nullptr && !attentionBias->isEmpty();
  if (hasBias && !kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attentionBias must be native float storage (SD_FLOAT_TYPES); "
                    "convert any other dtype to the query's accumulator dtype first");
  }
  // No bias: the bias dtype parameter is the query's (the kernel never reads it).
  const DataType biasType = hasBias ? attentionBias->dataType() : dtype;
  // The kernel reads the bias at every kvIdx below the device-resident written-prefix bound, so a
  // wide last dim must cover the whole cache; the other dims broadcast or match exactly (the query axis is 1 or
  // seqQ).
  if (hasBias) {
    const int biasRank = attentionBias->rankOf();
    auto broadcastsTo = [attentionBias](int dim, LongType full) {
      return attentionBias->sizeAt(dim) == 1 || attentionBias->sizeAt(dim) == full;
    };
    const LongType biasKv = biasRank == 0 ? 1 : attentionBias->sizeAt(biasRank - 1);
    bool biasFits = biasRank <= 4 && (biasKv == 1 || biasKv >= seqKV);
    if (biasRank == 4) {
      biasFits = biasFits && broadcastsTo(0, batch) && broadcastsTo(1, numQHeads) && broadcastsTo(2, seqQ);
    } else if (biasRank == 3) {
      biasFits = biasFits && broadcastsTo(0, batch) && broadcastsTo(1, seqQ);
    } else if (biasRank == 2) {
      biasFits = biasFits && broadcastsTo(0, seqQ);
    }
    if (!biasFits) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attentionBias must broadcast to [batch, qHeads, seqQ, seqKV]");
    }
  }
  // Null or empty aux outputs are not requested (the DSP executor passes empty placeholders for
  // dead outputs); requested ones must be the dpa_v2 score layout in the query dtype.
  NDArray* scoresOut = attentionScores != nullptr && !attentionScores->isEmpty() ? attentionScores : nullptr;
  NDArray* logitsOut = attentionLogits != nullptr && !attentionLogits->isEmpty() ? attentionLogits : nullptr;
  const std::vector<LongType> auxShape = {batch, numQHeads, seqQ, seqKV};
  for (NDArray* aux : {scoresOut, logitsOut}) {
    if (aux != nullptr && (aux->dataType() != dtype || !aux->isSameShape(auxShape))) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attention scores/logits must be [batch, qHeads, seqQ, seqKV] "
                      "in the query dtype");
    }
  }

  if (batch == 0 || seqQ == 0 || numQHeads == 0 || headDim == 0) return;

  // "Current window" contract (mirrors fusedGQADecodeCuda): the device-resident cache position
  // anchors the pre-quantization window rows inside the cache.
  const bool useCurrentWindow = hasWindow && currentKvPosition != nullptr;
  const LongType currentSeq = useCurrentWindow ? currentKeyWindow->sizeAt(1) : 0;
  LongType currentKStride0 = 0, currentKStride1 = 0, currentKStride2 = 0, currentKStride3 = 0;
  LongType currentVStride0 = 0, currentVStride1 = 0, currentVStride2 = 0, currentVStride3 = 0;
  if (useCurrentWindow) {
    currentKStride0 = currentKeyWindow->strideAt(0);
    currentKStride1 = currentKeyWindow->strideAt(1);
    currentKStride2 = currentKeyWindow->strideAt(2);
    currentKStride3 = currentKeyWindow->strideAt(3);
    currentVStride0 = currentValueWindow->strideAt(0);
    currentVStride1 = currentValueWindow->strideAt(1);
    currentVStride2 = currentValueWindow->strideAt(2);
    currentVStride3 = currentValueWindow->strideAt(3);
  }

  // Additive bias, broadcast through zero strides on size-1 dims, in logical [batch, head, query, key] order as
  // fusedGQADecodeCuda reads it: rank 4 is [batch, heads, query, key], rank 3 [batch, query, key], rank 2
  // [query, key], rank 1 [key]. A query axis of seqQ rows is indexed by the query row; a size-1 query axis broadcasts.
  LongType biasStride0 = 0, biasStride1 = 0, biasStride2 = 0, biasStride3 = 0;
  if (hasBias) {
    auto strideIfWide = [attentionBias](int dim) -> LongType {
      return attentionBias->sizeAt(dim) > 1 ? attentionBias->strideAt(dim) : 0;
    };
    const int biasRank = attentionBias->rankOf();
    if (biasRank == 4) {
      biasStride0 = strideIfWide(0);
      biasStride1 = strideIfWide(1);
      biasStride2 = strideIfWide(2);
      biasStride3 = strideIfWide(3);
    } else if (biasRank == 3) {
      biasStride0 = strideIfWide(0);
      biasStride2 = strideIfWide(1);
      biasStride3 = strideIfWide(2);
    } else if (biasRank == 2) {
      biasStride2 = strideIfWide(0);
      biasStride3 = strideIfWide(1);
    } else {
      biasStride3 = attentionBias->lengthOf() > 1 ? attentionBias->strideAt(0) : 0;
    }
  }

  // Row-inline scales live inside the cache buffers, so separate scale caches are only listed
  // when they exist.
  std::vector<NDArray*> inputs = {query, quantKeyCache, quantValCache};
  if (!inlineScales) {
    inputs.push_back(keyScaleCache);
    inputs.push_back(valScaleCache);
  }
  if (useCurrentWindow) {
    inputs.push_back(currentKeyWindow);
    inputs.push_back(currentValueWindow);
  }
  if (hasBias) inputs.push_back(attentionBias);
  GqaSparseBlockParams sparseParams{};
  const bool useSparseBlocks =
      (sparseBlockIndices != nullptr && !sparseBlockIndices->isEmpty() &&
       sparseBlockIndices->dataType() == DataType::INT32 && sparseBlockIndices->rankOf() == 3 &&
       sparseBlockSize > 0);
  if (useSparseBlocks) {
    if (sparseBlockIndices->sizeAt(0) != batch || sparseBlockIndices->sizeAt(1) != seqQ) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: sparseBlockIndices must be INT32 [batch, seqQ, topK]");
    }
    inputs.push_back(sparseBlockIndices);
  }
  std::vector<NDArray*> outputs = {output};
  if (scoresOut != nullptr) outputs.push_back(scoresOut);
  if (logitsOut != nullptr) outputs.push_back(logitsOut);
  NDArray::prepareSpecialUse(outputs, inputs);
  if (useSparseBlocks) {
    sparseParams.blocks = reinterpret_cast<const int32_t*>(sparseBlockIndices->specialBuffer());
    sparseParams.topK = sparseBlockIndices->sizeAt(2);
    sparseParams.blockSize = sparseBlockSize;
  }

  const dim3 launchDims = getFusedGQADecodeDims(static_cast<int>(numQHeads), static_cast<int>(batch),
                                                static_cast<int>(seqKV), static_cast<int>(headDim),
                                                static_cast<int>(query->sizeOfT()));

  const KvPositionArg kvPosArg(
      useCurrentWindow ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr,
      currentKvPositionBatchStride);
  BUILD_DOUBLE_SELECTOR(dtype, biasType, fusedGQADecodeQuantisedLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(),
                         query->specialBuffer(),
                         quantKeyCache->specialBuffer(), inlineScales ? nullptr : keyScaleCache->specialBuffer(),
                         quantValCache->specialBuffer(), inlineScales ? nullptr : valScaleCache->specialBuffer(),
                         useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                         useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                         kvPosArg, currentSeq,
                         hasBias ? attentionBias->specialBuffer() : nullptr, output->specialBuffer(),
                         scoresOut != nullptr ? scoresOut->specialBuffer() : nullptr,
                         logitsOut != nullptr ? logitsOut->specialBuffer() : nullptr,
                         batch, seqQ, seqKV, numQHeads, headDim, numQHeads / numKvHeads, scale, isCausal,
                         query->strideAt(0), query->strideAt(1), query->strideAt(2), query->strideAt(3),
                         quantKeyCache->strideAt(0), quantKeyCache->strideAt(1),
                         quantKeyCache->strideAt(2), quantKeyCache->strideAt(3),
                         quantValCache->strideAt(0), quantValCache->strideAt(1),
                         quantValCache->strideAt(2), quantValCache->strideAt(3),
                         kScaleStride0, kScaleStride1, kScaleStride2,
                         vScaleStride0, vScaleStride1, vScaleStride2,
                         currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                         currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                         output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3),
                         biasStride0, biasStride1, biasStride2, biasStride3,
                         scoresOut != nullptr ? scoresOut->strideAt(0) : 0,
                         scoresOut != nullptr ? scoresOut->strideAt(1) : 0,
                         scoresOut != nullptr ? scoresOut->strideAt(2) : 0,
                         scoresOut != nullptr ? scoresOut->strideAt(3) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(0) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(1) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(2) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(3) : 0,
                         fp8Format, kernelStatusDeviceWords(context), windowSize, sparseParams),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerSpecialUse(outputs, inputs);
  // A refused window recorded above reaches the host mirror without a host wait (skipped under capture).
  publishKernelStatus(context, static_cast<void*>(context->getCudaStream()));
}

//////////////////////////////////////////////////////////////////////////////
// Public interface for direct rank-4 GQA attention with scores and logits.
//////////////////////////////////////////////////////////////////////////////
void fusedGQAAttentionCudaWithScores(
    NDArray* query,
    NDArray* key,
    NDArray* value,
    NDArray* output,
    NDArray* attentionLogits,
    NDArray* attentionScores,
    double scale,
    bool isCausal,
    LaunchContext* context,
    NDArray* attentionBias,
    NDArray* currentKeyWindow,
    NDArray* currentValueWindow,
    const void* currentKvPosition,
    int windowSize,
    LongType currentKvPositionBatchStride) {
  auto stream = context->getCudaStream();

  const LongType batch = query->sizeAt(0);
  const LongType seqQ = query->sizeAt(1);
  const LongType numQHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  const LongType seqKV = key->sizeAt(1);
  const LongType numKvHeads = key->sizeAt(2);
  if (numKvHeads <= 0 || numQHeads % numKvHeads != 0) {
    THROW_EXCEPTION("fusedGQAAttentionCudaWithScores: qHeads must be a multiple of kvHeads");
  }
  // Zero work: no (batch, head, query) row to compute, and a zero-extent launch is invalid.
  if (batch == 0 || seqQ == 0 || numQHeads == 0) return;
  const LongType headsPerKvHead = numQHeads / numKvHeads;
  const bool useCurrentWindow =
      currentKeyWindow != nullptr && currentValueWindow != nullptr
      && currentKvPosition != nullptr;
  const LongType currentSeq =
      useCurrentWindow ? currentKeyWindow->sizeAt(1) : 0;

  GQAAttentionStrides4D strides{};
  strides.valueDim = value->sizeAt(3);
  for (int i = 0; i < 4; i++) {
    strides.q[i] = query->strideAt(i);
    strides.k[i] = key->strideAt(i);
    strides.v[i] = value->strideAt(i);
    strides.o[i] = output->strideAt(i);
    if (attentionLogits != nullptr) strides.logits[i] = attentionLogits->strideAt(i);
    if (attentionScores != nullptr) strides.scores[i] = attentionScores->strideAt(i);
    if (useCurrentWindow) {
      strides.currentK[i] = currentKeyWindow->strideAt(i);
      strides.currentV[i] = currentValueWindow->strideAt(i);
    }
  }

  const void* biasPtr = nullptr;
  std::vector<NDArray*> inputs = {query, key, value};
  if (useCurrentWindow) {
    inputs.push_back(currentKeyWindow);
    inputs.push_back(currentValueWindow);
  }
  const bool hasBias = attentionBias != nullptr && !attentionBias->isEmpty();
  if (hasBias) {
    if (!kernelspec::isNativeFloatStorage(attentionBias->dataType())) {
      THROW_EXCEPTION("fusedGQAAttentionCudaWithScores: the attention bias must be native float storage "
                      "(SD_FLOAT_TYPES); convert any other dtype to the query's accumulator dtype first");
    }
    inputs.push_back(attentionBias);
    // Same rank-0..4 broadcast mapping as fusedGQADecodeCuda (a rank-1/0 bias must not
    // be read through the rank-2 [query, key] branch).
    gqaBiasStrides4D(attentionBias, strides.bias);
  }
  // No bias: the bias dtype parameter is the query's (the kernel never reads it).
  const DataType biasType = hasBias ? attentionBias->dataType() : query->dataType();

  // Either aux output may be null (the kernel skips it on a uniform flag, no scratch); at least
  // one must be present, since output-only calls take fusedGQADecodeCuda.
  if (attentionLogits == nullptr && attentionScores == nullptr) {
    THROW_EXCEPTION("fusedGQAAttentionCudaWithScores: needs attention logits or scores; "
                    "output-only attention runs fusedGQADecodeCuda");
  }
  std::vector<NDArray*> outputs = {output};
  if (attentionLogits != nullptr) outputs.push_back(attentionLogits);
  if (attentionScores != nullptr) outputs.push_back(attentionScores);
  NDArray* accumulatorScratch = nullptr;
  if (query->dataType() == DataType::HALF || query->dataType() == DataType::BFLOAT16) {
    // Reuse the plan/stream-scoped attention workspace. Include the shape in
    // the key so another attention slot cannot evict storage captured here.
    const std::string scratchKey = "gqa_with_scores_acc_" + std::to_string(batch)
        + "_" + std::to_string(numQHeads) + "_" + std::to_string(seqQ)
        + "_" + std::to_string(seqKV);
    accumulatorScratch = AttentionWorkspace::getInstance()->getBuffer(
        scratchKey, {batch, numQHeads, seqQ, 2, seqKV}, DataType::FLOAT32, context);
    outputs.push_back(accumulatorScratch);
  }
  NDArray::prepareSpecialUse(outputs, inputs);
  // Read the device pointer only after prepareSpecialUse has synced a host-only bias.
  if (hasBias) biasPtr = attentionBias->specialBuffer();

  const KvPositionArg kvPosArg(
      useCurrentWindow ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr,
      currentKvPositionBatchStride);
  BUILD_DOUBLE_SELECTOR(
      query->dataType(), biasType, fusedGQAAttentionWithScores4DLauncher,
      (stream,
       query->specialBuffer(),
       key->specialBuffer(),
       value->specialBuffer(),
       useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
       useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
       kvPosArg,
       currentSeq,
       biasPtr,
       output->specialBuffer(),
       attentionLogits != nullptr ? attentionLogits->specialBuffer() : nullptr,
       attentionScores != nullptr ? attentionScores->specialBuffer() : nullptr,
       accumulatorScratch != nullptr ? accumulatorScratch->specialBuffer() : nullptr,
       batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
       headsPerKvHead, scale, isCausal, windowSize, strides, kernelStatusDeviceWords(context)),
      SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerSpecialUse(outputs, inputs);
  // A refused window recorded above reaches the host mirror without a host wait (skipped under capture).
  publishKernelStatus(context, static_cast<void*>(stream));
}

//////////////////////////////////////////////////////////////////////////////
// Key mask -> additive exclusion bias, in place on a floating-point mask of ANY layout: a kept
// key (non-zero mask) becomes 0, a masked key (zero) becomes -inf, which the direct GQA kernels
// give weight exactly 0 (and a fully masked row zero scores/output).
// The buffer is always addressed through the array's shapeInfo: `dense` is set by the host
// only when shape::strideDescendingCAscendingF proves the buffer is one gap-free c- or f-run of
// exactly length elements (the map is per-element, so walking buffer[0..length) in storage
// order touches every element once whatever the order); every other layout (views,
// permutes, broadcast/zero strides, padded strides) goes linear -> coords -> strided offset.
// specialBuffer() already carries the array offset, so no offset() is added here.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void attentionMaskExclusionBiasKernel(T* __restrict__ buffer, const LongType* __restrict__ shapeInfo,
                                                LongType length, bool dense) {
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  // A true -inf on every float storage, HALF/BFLOAT16 included (cpuMaskExclusionBias_'s twin):
  // every attention softmax lane weighs an excluded (-inf) logit exactly 0 and yields a zero row
  // when every key is excluded, which the finite token-sampler sentinel would not for HALF/BFLOAT16.
  const T excluded = -DataTypeUtils::infinityOrMax<T>();
  if (dense) {
    for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
         linear += step) {
      buffer[linear] = buffer[linear] != static_cast<T>(0) ? static_cast<T>(0) : excluded;
    }
    return;
  }
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += step) {
    LongType rem = linear;
    LongType offset = 0;
    for (int d = rank - 1; d >= 0; --d) {
      const LongType dim = shapeOf[d];
      if (dim > 1) {
        const LongType coord = rem % dim;
        rem /= dim;
        offset += coord * strides[d];
      }
    }
    buffer[offset] = buffer[offset] != static_cast<T>(0) ? static_cast<T>(0) : excluded;
  }
}

template <typename T>
static void attentionMaskExclusionBiasLauncher(cudaStream_t* stream, void* buffer, const LongType* shapeInfo,
                                               LongType length, bool dense) {
  // Named "attention_mask_bias" dims, validated with signed values: x = grid-stride grid shrunk to
  // ceil(length / block) (a tiny mask launches one block), y = block in [1, 1024], z = dynamic
  // shared memory (0).
  const dim3 launchDims = getAttentionMaskBiasDims(length);
  attentionMaskExclusionBiasKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<T*>(buffer), shapeInfo, length, dense);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("attentionMaskExclusionBias failed");
}

void attentionMaskExclusionBiasCuda(NDArray* maskInQueryType, LaunchContext* context) {
  if (maskInQueryType == nullptr || maskInQueryType->isEmpty() || maskInQueryType->lengthOf() == 0) return;
  if (!maskInQueryType->isR()) {
    THROW_EXCEPTION("attentionMaskExclusionBiasCuda: the mask must already be cast to the floating-point query type");
  }
  // Contiguity proof, never ews(): only a gap-free c/f run may take the linear fast path.
  const bool dense = shape::strideDescendingCAscendingF(maskInQueryType->shapeInfo());
  NDArray::prepareSpecialUse({maskInQueryType}, {maskInQueryType});
  BUILD_SINGLE_SELECTOR(maskInQueryType->dataType(), attentionMaskExclusionBiasLauncher,
                        (context->getCudaStream(), maskInQueryType->specialBuffer(),
                         maskInQueryType->specialShapeInfo(), maskInQueryType->lengthOf(), dense),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({maskInQueryType}, {maskInQueryType});
}

//////////////////////////////////////////////////////////////////////////////
// out[b, q, h, :] = sum_{kv < maxKV} weights[b, h, q, kv] * V(kv), with the in-place KV bound of
// fusedGQAAttentionWithScores4DKernel (written prefix min(cache_position + currentSeq, seqKV),
// capped at cache_position + q + 1 when causal) and the window rows read from the current V
// window. Rows past the bound are never read: unwritten cache rows may hold anything and
// 0 * NaN would poison the output. Used after dropout rescales the kernel's weights.
// ownRowOnly (the quantised caches' route, where `value` is the dequantized cache): query row q reads only ITS OWN
// window row cache_position + q from the current V window; every other row of `value` (window rows included) is read
// as it is, exactly as fusedGQADecodeQuantisedKernel reads the rows of the same bound.
// grid (seqQ, numQHeads, batch); each thread owns output dims d, summing in ascending kv order.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void boundedWeightedValueSum4DKernel(
    const T* __restrict__ weights, const T* __restrict__ value, const T* __restrict__ currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq, T* __restrict__ output,
    LongType batch, LongType seqQ, LongType seqKV, LongType numQHeads, LongType numKvHeads, LongType headDim,
    LongType headsPerKvHead, bool isCausal, bool ownRowOnly, GQAAttentionStrides4D strides,
    // The device's kernel status record (execution/KernelStatusRecord.h)
    int32_t* __restrict__ status) {
  using AccT = typename FlashAccType<T>::type;
  const LongType queryIdx = blockIdx.x;
  const LongType qHead = blockIdx.y;
  const LongType batchIdx = blockIdx.z;
  if (batchIdx >= batch || qHead >= numQHeads || queryIdx >= seqQ) return;
  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  // The shared cache-window rule (AttentionCacheWindow.h); boundedWeightedValueSumCuda hands
  // currentKvPosition only with a window.
  const AttentionCacheWindow cacheWindow = attentionCacheWindow(currentKvPosition.atBatch(batchIdx), currentSeq, seqKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const LongType queryPosition = cacheWindow.queryPosition(queryIdx);
  const LongType writtenKV = cacheWindow.writtenKV;
  const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;
  const LongType ownRow = validCurrentWindow && queryIdx < currentSeq ? currentStart + queryIdx : -1;
  // A refused window (AttentionCacheWindow.h) attends no key (maxKV 0), so every row of this launch outputs zeros;
  // one thread records the refusal in the device's kernel status record for the next consumer.
  if (cacheWindow.positionOutOfRange && status != nullptr && (currentKvPosition.batchStride != 0 || (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)) && threadIdx.x == 0) {
    recordKernelStatus(status, KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM, cacheWindow.requestedStart,
                       cacheWindow.startLimit);
  }

  // strides.scores carries the weights strides, [batch, head, query, key].
  const T* wRow = weights + batchIdx * strides.scores[0] + qHead * strides.scores[1] + queryIdx * strides.scores[2];
  const T* vBase = value + batchIdx * strides.v[0] + kvHead * strides.v[2];
  const T* currentVBase = validCurrentWindow
      ? currentValueWindow + batchIdx * strides.currentV[0] + kvHead * strides.currentV[2]
      : nullptr;
  T* outRow = output + batchIdx * strides.o[0] + queryIdx * strides.o[1] + qHead * strides.o[2];

  for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
    AccT accumulated = static_cast<AccT>(0);
    for (LongType kv = 0; kv < maxKV; kv++) {
      const AccT weight = static_cast<AccT>(wRow[kv * strides.scores[3]]);
      // The window row of key kv: its own row (index queryIdx) for ownRowOnly, any window row otherwise.
      const LongType currentIndex = ownRowOnly ? (kv == ownRow ? queryIdx : -1) : kv - currentStart;
      const bool useCurrent = validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
      const T* vRow = useCurrent ? currentVBase + currentIndex * strides.currentV[1] : vBase + kv * strides.v[1];
      const LongType vDimStride = useCurrent ? strides.currentV[3] : strides.v[3];
      accumulated += weight * static_cast<AccT>(vRow[d * vDimStride]);
    }
    outRow[d * strides.o[3]] = static_cast<T>(accumulated);
  }
}

template <typename T>
static void boundedWeightedValueSum4DLauncher(
    const cudaStream_t* stream, const void* weights, const void* value, const void* currentValueWindow,
    KvPositionArg currentKvPosition, LongType currentSeq, void* output, LongType batch, LongType seqQ,
    LongType seqKV, LongType numQHeads, LongType numKvHeads, LongType headDim, LongType headsPerKvHead,
    bool isCausal, bool ownRowOnly, GQAAttentionStrides4D strides, int32_t* status) {
  // The grid is structural, one block per (query row, head, batch), checked against the per-axis
  // limits by the named "attention_value_sum" validator; it also gives the block (headDim rounded
  // up to whole warps, capped by BLOCK) and the dynamic shared memory (z, 0).
  const dim3 launchDims = getAttentionValueSumDims(seqQ, numQHeads, batch, headDim);
  dim3 grid(launchDims.x, static_cast<unsigned int>(numQHeads), static_cast<unsigned int>(batch));
  boundedWeightedValueSum4DKernel<T><<<grid, launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<const T*>(weights), reinterpret_cast<const T*>(value),
      reinterpret_cast<const T*>(currentValueWindow), currentKvPosition,
      currentSeq, reinterpret_cast<T*>(output), batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
      headsPerKvHead, isCausal, ownRowOnly, strides, status);
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("boundedWeightedValueSum4D failed");
  }
}

void boundedWeightedValueSumCuda(NDArray* weights, NDArray* value, NDArray* output, bool isCausal,
                                 LaunchContext* context, NDArray* currentValueWindow,
                                 const void* currentKvPosition, bool ownRowOnly,
                                 LongType currentKvPositionBatchStride) {
  const LongType batch = output->sizeAt(0);
  const LongType seqQ = output->sizeAt(1);
  const LongType numQHeads = output->sizeAt(2);
  const LongType headDim = output->sizeAt(3);
  const LongType seqKV = value->sizeAt(1);
  const LongType numKvHeads = value->sizeAt(2);
  const bool useCurrentWindow = currentValueWindow != nullptr && currentKvPosition != nullptr;
  const LongType currentSeq = useCurrentWindow ? currentValueWindow->sizeAt(1) : 0;
  if (numKvHeads <= 0 || numQHeads % numKvHeads != 0) {
    THROW_EXCEPTION("boundedWeightedValueSumCuda: query heads must be a positive multiple of value heads");
  }
  // Zero-work: an empty batch, query axis, head axis or head dimension leaves nothing to write.
  if (batch == 0 || seqQ == 0 || numQHeads == 0 || headDim == 0) return;

  GQAAttentionStrides4D strides{};
  for (int i = 0; i < 4; i++) {
    strides.scores[i] = weights->strideAt(i);
    strides.v[i] = value->strideAt(i);
    strides.o[i] = output->strideAt(i);
    if (useCurrentWindow) strides.currentV[i] = currentValueWindow->strideAt(i);
  }
  std::vector<NDArray*> inputs = {weights, value};
  if (useCurrentWindow) inputs.push_back(currentValueWindow);
  NDArray::prepareSpecialUse({output}, inputs);
  const KvPositionArg kvPosArg(
      useCurrentWindow ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr,
      currentKvPositionBatchStride);
  BUILD_SINGLE_SELECTOR(
      output->dataType(), boundedWeightedValueSum4DLauncher,
      (context->getCudaStream(), weights->specialBuffer(), value->specialBuffer(),
       useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
       kvPosArg, currentSeq, output->specialBuffer(),
       batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, numQHeads / numKvHeads, isCausal, ownRowOnly, strides,
       kernelStatusDeviceWords(context)),
      SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, inputs);
  // A refused window recorded above reaches the host mirror without a host wait (skipped under capture).
  publishKernelStatus(context, static_cast<void*>(context->getCudaStream()));
}

void copyDeviceLongsToHostCuda(const void* devPtr, LongType* hostDst, LongType count,
                               LaunchContext* context) {
  if (devPtr == nullptr || hostDst == nullptr || count <= 0) return;
  const cudaStream_t* stream = context->getCudaStream();
  const cudaError_t err = cudaMemcpyAsync(hostDst, devPtr, static_cast<size_t>(count) * sizeof(LongType),
                                          cudaMemcpyDeviceToHost, *stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION("copyDeviceLongsToHostCuda: cudaMemcpyAsync D2H failed");
  }
  const cudaError_t syncErr = cudaStreamSynchronize(*stream);
  if (syncErr != cudaSuccess) {
    THROW_EXCEPTION("copyDeviceLongsToHostCuda: cudaStreamSynchronize failed");
  }
}

#endif  // SD_FLASH_ATTENTION_GQA_TU

}  // namespace sd
