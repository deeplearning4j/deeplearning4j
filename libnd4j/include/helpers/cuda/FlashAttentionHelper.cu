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
#include <cublas_v2.h>
#include <helpers/DebugHelper.h>
#include <graph/DspDiagnostics.h>
#include <helpers/PointersManager.h>
#include <helpers/FlashAttentionHelper.h>
#include <array/NDArray.h>
#include <types/float16.h>
#include <execution/cuda/LaunchDims.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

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

   // Pass 1: Apply causal mask and find max.
   AccT threadMax = -DataTypeUtils::infOrMax<AccT>();
   for (LongType j = threadIdx.x; j < seqKV; j += blockDim.x) {
     AccT val;
     if (isCausal && j > queryPos) {
       val = -DataTypeUtils::infOrMax<AccT>();
     } else {
       val = static_cast<AccT>(rowIn[j * inStep]);
     }
     // Store masked logits if requested
     if (rowLogits != nullptr) {
       rowLogits[j * logitsStep] = static_cast<T>(val);
     }
     threadMax = sd::math::sd_max<AccT>(threadMax, val);
   }

   // Warp reduce max.
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     threadMax = sd::math::sd_max<AccT>(threadMax, __shfl_down_sync(0xffffffff, threadMax, offset));
   }
   if (lane == 0) sdata[wid] = threadMax;
   __syncthreads();

   AccT rowMax = -DataTypeUtils::infOrMax<AccT>();
   if (threadIdx.x < numWarps) rowMax = sdata[threadIdx.x];
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     rowMax = sd::math::sd_max<AccT>(rowMax, __shfl_down_sync(0xffffffff, rowMax, offset));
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
     } else if (isCausal && j > queryPos) {
       val = -DataTypeUtils::infOrMax<AccT>();
     } else {
       val = static_cast<AccT>(rowIn[j * inStep]);
     }
     // Excluded positions (causal or a -inf additive bias) contribute exactly 0; a fully
     // excluded row therefore sums to 0 and Pass 3 writes zeros instead of exp(-inf - -inf) = NaN.
     threadSum += (val == -DataTypeUtils::infOrMax<AccT>()) ? static_cast<AccT>(0) : flashExp<AccT>(val - rowMax);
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
   const AccT invSum = (sharedSum > static_cast<AccT>(0)) ? (static_cast<AccT>(1) / sharedSum) : static_cast<AccT>(0);

   // Pass 3: Compute exp and normalize in one pass, write to output.
   // Safe for in-place (input == output): each thread reads input[j] then writes
   // output[j] at the same index. Threads handle non-overlapping j values
   // (stride = blockDim.x), so no thread reads a location another thread has
   // already written in this pass.
   for (LongType j = threadIdx.x; j < seqKV; j += blockDim.x) {
     AccT val;
     if (rowLogits != nullptr) {
       val = static_cast<AccT>(rowLogits[j * logitsStep]);
     } else if (isCausal && j > queryPos) {
       val = -DataTypeUtils::infOrMax<AccT>();
     } else {
       val = static_cast<AccT>(rowIn[j * inStep]);
     }
     AccT expVal = (val == -DataTypeUtils::infOrMax<AccT>()) ? static_cast<AccT>(0) : flashExp<AccT>(val - rowMax);
     rowOut[j * outStep] = static_cast<T>(expVal * invSum);
   }

   // The next row rewrites sdata, sharedMax and sharedSum: every thread must have read this
   // row's values first.
   __syncthreads();
 }
}

template <typename T>
static void fusedCausalMaskSoftmaxLauncher(cudaStream_t* stream, const void* vInput, void* vOutput,
                                          void* vLogitsOut, LongType batch, LongType seqQ, LongType seqKV,
                                          bool isCausal, SoftmaxRowStrides3D strides) {
 auto input = reinterpret_cast<const T*>(vInput);
 auto output = reinterpret_cast<T*>(vOutput);
 auto logitsOut = vLogitsOut != nullptr ? reinterpret_cast<T*>(vLogitsOut) : nullptr;
 using AccT = typename FlashAccType<T>::type;
 // Named "fused_causal_softmax" dims: x = row-block cap, y = whole-warp block, z = the
 // numWarps * sizeof(AccT) reduction scratch (or the larger SHARED floor).
 const dim3 launchDims = getFusedCausalSoftmaxDims(batch * seqQ, seqKV, static_cast<int>(sizeof(AccT)));
 fusedCausalMaskSoftmaxKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
     input, output, logitsOut, batch, seqQ, seqKV, isCausal, strides);
 if (!DebugHelper::inGraphCapture(stream)) DebugHelper::checkGlobalErrorCode("fusedCausalMaskSoftmax failed");
}

BUILD_SINGLE_TEMPLATE(void fusedCausalMaskSoftmaxLauncher,
                     (cudaStream_t* stream, const void* vInput, void* vOutput, void* vLogitsOut,
                      LongType batch, LongType seqQ, LongType seqKV, bool isCausal,
                      SoftmaxRowStrides3D strides),
                     SD_FLOAT_TYPES);

// Public interface for fused causal mask + softmax.
// input/output/logitsOut are rank 3 [batch, seqQ, seqKV] of the same floating type, any
// strides (each is read/written through its own strides).
void fusedCausalMaskSoftmaxCuda(NDArray* input, NDArray* output, NDArray* logitsOut,
                               bool isCausal, LaunchContext* context) {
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
                        batch, seqQ, seqKV, isCausal, strides),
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

template <typename T>
SD_KERNEL __launch_bounds__(512, 1) void fusedAttention3DKernel(
   const T* __restrict__ query,    // [batch, seqQ, qkDim]
   const T* __restrict__ key,      // [batch, seqKV, qkDim]
   const T* __restrict__ value,    // [batch, seqKV, valueDim]
   const T* __restrict__ attnBias, // [batch, seqQ, seqKV] or [batch, 1, seqQ, seqKV] or nullptr
   T* __restrict__ output,         // [batch, seqQ, valueDim]
   const LongType batch,
   const LongType seqQ,
   const LongType seqKV,
   const LongType qkDim,
   const LongType valueDim,
   const double scale,
   const bool isCausal,
   const int biasRank,             // 0=no bias, 1=[seqKV], 2=[seqQ,seqKV], 3=[batch,seqQ,seqKV], 4=[batch,1,seqQ,seqKV]
   const LongType biasStride0,     // Stride for batch dimension
   const LongType biasStride1,     // Stride for seqQ (or heads) dimension
   const LongType biasStride2,     // Stride for seqKV dimension
   const Attention3DStrides strides) {

 using AccT = typename FlashAccType<T>::type;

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
 const T* biasRow = nullptr;
 if (attnBias != nullptr && biasRank > 0) {
   // For rank 3: [batch, seqQ, seqKV] -> offset = batch*biasStride0 + queryIdx*biasStride1
   // For rank 4: [batch, 1, seqQ, seqKV] -> offset = batch*biasStride0 + queryIdx*biasStride1
   biasRow = attnBias + batchIdx * biasStride0 + queryIdx * biasStride1;
 }

 // Global max and sum for this query position in accumulator precision.
 __shared__ AccT globalMax;
 __shared__ AccT globalSum;
 __shared__ AccT tileRescale;
 if (threadIdx.x == 0) {
   globalMax = -DataTypeUtils::infOrMax<AccT>();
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

     // Apply causal mask
     if (isCausal && kvIdx > queryPos) {
       score = -DataTypeUtils::infOrMax<AccT>();
     }

     sharedScores[k] = score;
   }
   __syncthreads();

   // Step 2: Find max in this tile (for numerical stability).
   AccT tileMax = -DataTypeUtils::infOrMax<AccT>();
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     tileMax = sd::math::sd_max<AccT>(tileMax, sharedScores[k]);
   }

   // Warp reduce to find max.
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = sd::math::sd_max<AccT>(tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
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
     tileMax = -DataTypeUtils::infOrMax<AccT>();
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = sd::math::sd_max<AccT>(tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   // Step 3: only thread 0 updates the running max and sum; the other threads read the rescale
   // factor after the barrier, so no thread compares against globalMax while it changes. Before
   // any finite score there is nothing to rescale (the accumulator and sum are still 0).
   if (threadIdx.x == 0) {
     const AccT newMax = sd::math::sd_max<AccT>(globalMax, tileMax);
     tileRescale = (globalMax == -DataTypeUtils::infOrMax<AccT>() || newMax == globalMax)
         ? static_cast<AccT>(1)
         : flashExp<AccT>(globalMax - newMax);
     globalSum *= tileRescale;
     globalMax = newMax;
   }
   __syncthreads();

   // Rescale the previous output if the max changed. Each thread owns its d values, and
   // Step 5 runs after the next barrier.
   if (tileRescale != static_cast<AccT>(1)) {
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
     AccT expScore = sharedScores[k] == -DataTypeUtils::infOrMax<AccT>()
         ? static_cast<AccT>(0)
         : flashExp<AccT>(sharedScores[k] - globalMax);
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

   if (threadIdx.x == 0) {
     globalSum += tileSum;
   }
   __syncthreads();

   // Step 5: Accumulate weighted values: output += exp_scores @ V.
   for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
     AccT acc = static_cast<AccT>(0);
     for (int k = 0; k < tileSize; k++) {
       const LongType kvIdx = kvStart + k;
       acc += sharedScores[k] * static_cast<AccT>(V[kvIdx * strides.v[1] + d * strides.v[2]]);
     }
     sharedOutput[d] += acc;
   }
   __syncthreads();
 }

 // Step 6: Normalize by sum and write output.
 AccT invSum3d = (globalSum > static_cast<AccT>(0)) ? (static_cast<AccT>(1) / globalSum) : static_cast<AccT>(0);
 for (LongType d = threadIdx.x; d < valueDim; d += blockDim.x) {
   O[d * strides.o[2]] = static_cast<T>(sharedOutput[d] * invSum3d);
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
};

template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void fusedGQAAttentionWithScores4DKernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const T* __restrict__ currentKeyWindow,
    const T* __restrict__ currentValueWindow,
    const LongType* __restrict__ currentKvPosition,
    LongType currentSeq,
    const T* __restrict__ attentionBias,
    T* __restrict__ output,
    T* __restrict__ attentionLogits,
    T* __restrict__ attentionScores,
    LongType batch,
    LongType seqQ,
    LongType seqKV,
    LongType numQHeads,
    LongType numKvHeads,
    LongType headDim,
    LongType headsPerKvHead,
    double scale,
    bool isCausal,
    GQAAttentionStrides4D strides) {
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
  const bool hasCurrentWindow =
      currentKeyWindow != nullptr && currentValueWindow != nullptr
      && currentKvPosition != nullptr && currentSeq > 0;
  const LongType currentStart = hasCurrentWindow ? currentKvPosition[0] : -1;
  const bool validCurrentWindow =
      hasCurrentWindow && currentStart >= 0 && currentStart < seqKV;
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

  __shared__ AccT warpMaxes[32];
  __shared__ AccT warpSums[32];
  __shared__ AccT globalMax;
  __shared__ AccT globalSum;
  __shared__ AccT probabilityTile[GQA_DECODE_TILE_SIZE_KV];

  const LongType causalOffset = seqKV > seqQ ? seqKV - seqQ : 0;
  const LongType queryPosition = validCurrentWindow
      ? currentStart + queryIdx
      : queryIdx + causalOffset;
  // A current window ends the written cache prefix at currentStart + currentSeq; rows past it are
  // unwritten or stale, so they are never attended whatever the bias holds.
  const LongType writtenKV = validCurrentWindow ? min(currentStart + currentSeq, seqKV) : seqKV;
  const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;

  AccT threadMax = -DataTypeUtils::infOrMax<AccT>();
  for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
    AccT logit = -DataTypeUtils::infOrMax<AccT>();
    if (kv < maxKV) {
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
    threadMax = sd::math::sd_max<AccT>(threadMax, logit);
  }

  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    threadMax = sd::math::sd_max<AccT>(
        threadMax, __shfl_down_sync(0xffffffff, threadMax, offset));
  }
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int warpCount = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
  if (lane == 0) warpMaxes[warp] = threadMax;
  __syncthreads();

  if (warp == 0) {
    AccT blockMax = lane < warpCount
        ? warpMaxes[lane]
        : -DataTypeUtils::infOrMax<AccT>();
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      blockMax = sd::math::sd_max<AccT>(
          blockMax, __shfl_down_sync(0xffffffff, blockMax, offset));
    }
    if (lane == 0) globalMax = blockMax;
  }
  __syncthreads();

  AccT threadSum = static_cast<AccT>(0);
  for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
    const AccT logit = static_cast<AccT>(stagedLogits[kv * stagedStride]);
    // An excluded logit (-inf from the bias) weighs exactly 0 like a masked row, so a
    // fully excluded row gives zero scores/output (decode-kernel semantics), never
    // exp(-inf - -inf) = NaN.
    const AccT probability = kv < maxKV && logit != -DataTypeUtils::infOrMax<AccT>()
        ? flashExp<AccT>(logit - globalMax)
        : static_cast<AccT>(0);
    if (hasScores) scoresRow[kv * strides.scores[3]] = static_cast<T>(probability);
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

  const AccT invSum = globalSum > static_cast<AccT>(0)
      ? static_cast<AccT>(1) / globalSum
      : static_cast<AccT>(0);
  if (hasScores) {
    for (LongType kv = threadIdx.x; kv < seqKV; kv += blockDim.x) {
      const LongType scoreOffset = kv * strides.scores[3];
      scoresRow[scoreOffset] = static_cast<T>(
          static_cast<AccT>(scoresRow[scoreOffset]) * invSum);
    }
  }
  __syncthreads();

  if (hasScores) {
    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
      AccT accumulated = static_cast<AccT>(0);
      // Rows >= maxKV carry probability 0 and are never read: unwritten cache rows may
      // hold anything, and 0 * NaN would poison the output.
      for (LongType kv = 0; kv < maxKV; kv++) {
        const AccT probability = static_cast<AccT>(
            scoresRow[kv * strides.scores[3]]);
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
      outRow[d * strides.o[3]] = static_cast<T>(accumulated);
    }
    return;
  }

  // Logits-only: rebuild each normalised probability once per tile into shared memory with the
  // same two T roundings the scores row applies (T(exp) then T(p * invSum)), so the output is
  // bit-identical to the scores path, and accumulate in the same ascending kv order. The d0 and
  // tile loops are block-uniform, so every __syncthreads is reached by all threads.
  for (LongType d0 = 0; d0 < headDim; d0 += blockDim.x) {
    const LongType d = d0 + threadIdx.x;
    AccT accumulated = static_cast<AccT>(0);
    for (LongType tileStart = 0; tileStart < maxKV; tileStart += GQA_DECODE_TILE_SIZE_KV) {
      const LongType tileLen = min(static_cast<LongType>(GQA_DECODE_TILE_SIZE_KV), maxKV - tileStart);
      for (LongType t = threadIdx.x; t < tileLen; t += blockDim.x) {
        const LongType kv = tileStart + t;
        const AccT logit = static_cast<AccT>(logitsRow[kv * strides.logits[3]]);
        const AccT unnormalised = logit != -DataTypeUtils::infOrMax<AccT>()
            ? static_cast<AccT>(static_cast<T>(flashExp<AccT>(logit - globalMax)))
            : static_cast<AccT>(0);
        probabilityTile[t] = static_cast<AccT>(static_cast<T>(unnormalised * invSum));
      }
      __syncthreads();
      if (d < headDim) {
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
    if (d < headDim) outRow[d * strides.o[3]] = static_cast<T>(accumulated);
  }
}

template <typename T>
static void fusedGQAAttentionWithScores4DLauncher(
    const cudaStream_t* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* currentKeyWindow,
    const void* currentValueWindow,
    const void* currentKvPosition,
    LongType currentSeq,
    const void* attentionBias,
    void* output,
    void* attentionLogits,
    void* attentionScores,
    LongType batch,
    LongType seqQ,
    LongType seqKV,
    LongType numQHeads,
    LongType numKvHeads,
    LongType headDim,
    LongType headsPerKvHead,
    double scale,
    bool isCausal,
    GQAAttentionStrides4D strides) {
  // Named "fused_gqa_scores" dims: structural grid (seqQ, qHeads, batch), checked against the
  // per-axis limits; y = whole-warp block <= 256; z = dynamic shared memory (static only, 0).
  const dim3 launchDims = getFusedGQAScoresDims(seqQ, numQHeads, batch);
  dim3 grid(launchDims.x,
            static_cast<unsigned int>(numQHeads),
            static_cast<unsigned int>(batch));
  fusedGQAAttentionWithScores4DKernel<T><<<grid, launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<const T*>(query),
      reinterpret_cast<const T*>(key),
      reinterpret_cast<const T*>(value),
      reinterpret_cast<const T*>(currentKeyWindow),
      reinterpret_cast<const T*>(currentValueWindow),
      reinterpret_cast<const LongType*>(currentKvPosition),
      currentSeq,
      reinterpret_cast<const T*>(attentionBias),
      reinterpret_cast<T*>(output),
      reinterpret_cast<T*>(attentionLogits),
      reinterpret_cast<T*>(attentionScores),
      batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
      headsPerKvHead, scale, isCausal, strides);
  if (!DebugHelper::inGraphCapture(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("fusedGQAAttentionWithScores4D failed");
  }
}

//////////////////////////////////////////////////////////////////////////////
// Void*-based launcher for 3D fused attention with optional attention bias
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void fusedAttention3DLauncher(
   const void* vQuery, const void* vKey, const void* vValue,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV, LongType qkDim, LongType valueDim,
   double scale, bool isCausal,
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

 fusedAttention3DKernel<T><<<grid, launchDims.y, launchDims.z, *stream>>>(
     reinterpret_cast<const T*>(vQuery),
     reinterpret_cast<const T*>(vKey),
     reinterpret_cast<const T*>(vValue),
     reinterpret_cast<const T*>(vAttnBias),
     reinterpret_cast<T*>(vOutput),
     batch, seqQ, seqKV, qkDim, valueDim,
     scale, isCausal,
     biasRank, biasStride0, biasStride1, biasStride2, strides);

 if (!DebugHelper::inGraphCapture(stream)) DebugHelper::checkGlobalErrorCode("fusedAttention3D failed");
}

BUILD_SINGLE_TEMPLATE(void fusedAttention3DLauncher,
                      (const void*, const void*, const void*,
                       const void*, void*,
                       LongType, LongType, LongType, LongType, LongType,
                       double, bool,
                       int, LongType, LongType, LongType,
                       Attention3DStrides, cudaStream_t*),
                      SD_FLOAT_TYPES);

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
   NDArray* attentionBias) {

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
   if (attentionBias->dataType() != dtype) {
     THROW_EXCEPTION("fusedAttentionCuda: the attention bias must be cast to the query dtype");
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

 BUILD_SINGLE_SELECTOR(dtype, fusedAttention3DLauncher,
                       (query->specialBuffer(), key->specialBuffer(),
                        value->specialBuffer(), biasPtr,
                        output->specialBuffer(),
                        batch, seqQ, seqKV, qkDim, valueDim, scale, isCausal,
                        biasRank, biasStride0, biasStride1, biasStride2, strides, stream),
                       SD_FLOAT_TYPES);

 if (attentionBias != nullptr && !attentionBias->isEmpty()) {
   NDArray::registerSpecialUse({output}, {query, key, value, attentionBias});
 } else {
   NDArray::registerSpecialUse({output}, {query, key, value});
 }
}

// Bytes of V rows the direct GQA kernel stages in shared memory per weighted-V pass.
constexpr LongType GQA_DECODE_VALUE_STAGE_BYTES = 16 * 1024;
// Loads each thread issues before storing them while staging V rows.
constexpr int GQA_DECODE_STAGE_BATCH = 4;

// Row kvIdx of a K/V operand: the current producer window holds rows
// [windowStart, windowStart + windowSeq) when windowBase is set, the cache every other row.
template <typename T>
SD_DEVICE SD_INLINE const T* gqaKvRow(const T* cacheBase, LongType cacheRowStride, LongType cacheDimStride,
                                      const T* windowBase, LongType windowRowStride, LongType windowDimStride,
                                      LongType windowStart, LongType windowSeq, LongType kvIdx,
                                      LongType* dimStride) {
  const LongType windowIndex = kvIdx - windowStart;
  if (windowBase != nullptr && windowIndex >= 0 && windowIndex < windowSeq) {
    *dimStride = windowDimStride;
    return windowBase + windowIndex * windowRowStride;
  }
  *dimStride = cacheDimStride;
  return cacheBase + kvIdx * cacheRowStride;
}

// V rows per staged pass: the stage budget in whole rows, at least one and at most one KV tile.
template <typename T>
SD_HOST_DEVICE SD_INLINE int gqaDecodeValueStageRows(LongType headDim) {
  const LongType rows = GQA_DECODE_VALUE_STAGE_BYTES / (headDim * static_cast<LongType>(sizeof(T)));
  if (rows < 1) return 1;
  return rows > GQA_DECODE_TILE_SIZE_KV ? GQA_DECODE_TILE_SIZE_KV : static_cast<int>(rows);
}

// Byte offset of the staged V rows. They follow scores[TILE], output[headDim], query[headDim]
// and the per-dim tile accumulator[headDim], all AccT, rounded up to a 16-byte vector.
template <typename T>
SD_HOST_DEVICE SD_INLINE size_t gqaDecodeValueStageOffset(LongType headDim) {
  using AccT = typename FlashAccType<T>::type;
  const size_t accBytes = static_cast<size_t>(GQA_DECODE_TILE_SIZE_KV + 3 * headDim) * sizeof(AccT);
  return (accBytes + 15) & ~static_cast<size_t>(15);
}

// Whether every row of a [rows, headDim] operand can be read as 16-byte vectors: unit element
// stride, a 16-byte aligned base, a row stride that keeps later rows aligned, and whole vectors
// per row.
template <typename T>
SD_DEVICE SD_INLINE bool gqaRowsVectorizable(const T* base, LongType rowStride, LongType dimStride,
                                             LongType headDim) {
  constexpr LongType vecElems = 16 / sizeof(T);
  return dimStride == 1 && headDim % vecElems == 0
      && (reinterpret_cast<uintptr_t>(base) & 15) == 0
      && ((rowStride * static_cast<LongType>(sizeof(T))) & 15) == 0;
}

//////////////////////////////////////////////////////////////////////////////
// Direct GQA attention kernel — 4D BSHD inputs, tiled online softmax.
// Each block handles one (batch, qHead, queryIdx) tuple.
// K/V are indexed via kvHead = qHead / headsPerKvHead, so multi-row GQA
// avoids both K/V head materialization and Q/K/V permutation round-trips.
// NO atomicAdd — each thread owns output dimensions.
//
// The grid holds one block per query head and row (9 blocks for a single-row SmolDocling
// decode), so the kernel is latency bound: the weighted-V pass stages V rows in shared memory
// with every thread's loads in flight, the query sits in shared memory as AccT, and
// vector-aligned K rows load 16 bytes at a time. The arithmetic is unchanged: every score is
// one serial FMA chain over d, every output dim one serial FMA chain over the tile's keys, and
// the tile max/sum keep their thread-tree order, so results match the unstaged kernel bit for
// bit (OnnxGqaDecodeKernelBitsTest).
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(512, 1) void fusedGQADecodeKernel(
   const T* __restrict__ query,      // [batch, seqQ, numQHeads, headDim] BSHD
   const T* __restrict__ key,        // [batch, seqKV, numKvHeads, headDim] BSHD
   const T* __restrict__ value,      // [batch, seqKV, numKvHeads, headDim] BSHD
   const T* __restrict__ currentKeyWindow,
   const T* __restrict__ currentValueWindow,
   const LongType* __restrict__ currentKvPosition,
   const LongType currentSeq,
   const T* __restrict__ attnBias,   // [batch, numQHeads, seqQ, seqKV] or nullptr
   T* __restrict__ output,           // [batch, seqQ, numQHeads, headDim] BSHD
   const LongType batch,
   const LongType seqQ,
   const LongType seqKV,
   const LongType numQHeads,
   const LongType numKvHeads,
   const LongType headDim,
   const LongType headsPerKvHead,
   const double scale,
   const bool isCausal,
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
   const LongType biasStride3) {

 using AccT = typename FlashAccType<T>::type;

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

 // Shared memory layout: scores tile, output accumulator [headDim], query [headDim] and the
 // weighted-V tile accumulator [headDim] in accumulator precision, then the staged V rows in T.
 extern __shared__ char sharedMem[];
 AccT* sharedScores = reinterpret_cast<AccT*>(sharedMem);
 AccT* sharedOutput = sharedScores + GQA_DECODE_TILE_SIZE_KV;
 AccT* sharedQuery = sharedOutput + headDim;
 AccT* sharedTileAcc = sharedQuery + headDim;
 T* sharedValue = reinterpret_cast<T*>(sharedMem + gqaDecodeValueStageOffset<T>(headDim));
 const int valueStageRows = gqaDecodeValueStageRows<T>(headDim);
 constexpr int vecElems = 16 / sizeof(T);

 // Q pointer: query[batchIdx, queryIdx, qHead, :] — stride-based indexing
 const T* Q = query + batchIdx * qStride0 + queryIdx * qStride1 + qHead * qStride2;

 // K/V base: key[batchIdx, :, kvHead, :] — stride-based indexing
 const T* Kbase = key + batchIdx * kStride0 + kvHead * kStride2;
 const T* Vbase = value + batchIdx * vStride0 + kvHead * vStride2;
 const bool hasCurrentWindow =
     currentKeyWindow != nullptr && currentValueWindow != nullptr
     && currentKvPosition != nullptr && currentSeq > 0;
 const LongType currentStart = hasCurrentWindow ? currentKvPosition[0] : -1;
 const bool validCurrentWindow =
     hasCurrentWindow && currentStart >= 0 && currentStart < seqKV;
 const T* currentKBase = validCurrentWindow
     ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2
     : nullptr;
 const T* currentVBase = validCurrentWindow
     ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2
     : nullptr;
 const bool vectorK = gqaRowsVectorizable(Kbase, kStride1, kStride3, headDim)
     && (!validCurrentWindow
         || gqaRowsVectorizable(currentKBase, currentKStride1, currentKStride3, headDim));
 const bool vectorV = gqaRowsVectorizable(Vbase, vStride1, vStride3, headDim)
     && (!validCurrentWindow
         || gqaRowsVectorizable(currentVBase, currentVStride1, currentVStride3, headDim));

 // Output: output[batchIdx, queryIdx, qHead, :]
 T* O = output + batchIdx * oStride0 + queryIdx * oStride1 + qHead * oStride2;

 // Bias row: attnBias[batchIdx, qHead, queryIdx, :]
 const T* biasRow = nullptr;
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
 const LongType causalOffset = seqKV > seqQ ? seqKV - seqQ : 0;
 const LongType queryPosition = validCurrentWindow
     ? currentStart + queryIdx
     : queryIdx + causalOffset;
 const LongType writtenKV = validCurrentWindow ? min(currentStart + currentSeq, seqKV) : seqKV;
 const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;

 // Online softmax state (block-wide via shared memory)
 __shared__ AccT globalMax;
 __shared__ AccT globalSum;
 if (threadIdx.x == 0) {
   globalMax = -DataTypeUtils::infOrMax<AccT>();
   globalSum = static_cast<AccT>(0);
 }

 // Initialize the output accumulator and widen the query once; the conversion is exact.
 for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
   sharedOutput[d] = static_cast<AccT>(0);
   sharedQuery[d] = static_cast<AccT>(Q[d * qStride3]);
 }
 __syncthreads();

 // An empty prefix (seqKV == 0 or nothing written yet) skips the tile loop, and Step 6 writes the
 // zero output of a row with nothing attended.

 // Tile only over the device-resident logical prefix. The cache tensor remains max-sized
 // (and therefore capture-stable), while cache_position controls the actual work per replay.
 for (LongType kvStart = 0; kvStart < maxKV; kvStart += GQA_DECODE_TILE_SIZE_KV) {
   const LongType kvEnd = min(kvStart + GQA_DECODE_TILE_SIZE_KV, maxKV);
   const int tileSize = static_cast<int>(kvEnd - kvStart);
   if (tileSize <= 0) continue;

   // Step 1: Compute Q @ K^T scores for this tile + add bias.
   // Positions beyond this query row's causal boundary remain -inf.
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     const LongType kvIdx = kvStart + k;
     AccT score = -DataTypeUtils::infOrMax<AccT>();
     if (kvIdx < maxKV) {
       const LongType currentIndex = kvIdx - currentStart;
       const bool useCurrent =
           validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
       const T* Krow = useCurrent
           ? currentKBase + currentIndex * currentKStride1
           : Kbase + kvIdx * kStride1;
       const LongType kDimStride = useCurrent ? currentKStride3 : kStride3;
       score = static_cast<AccT>(0);
       if (vectorK) {
#pragma unroll 4
         for (LongType d = 0; d < headDim; d += vecElems) {
           const uint4 packed = *reinterpret_cast<const uint4*>(Krow + d);
           const T* lanes = reinterpret_cast<const T*>(&packed);
#pragma unroll
           for (int j = 0; j < vecElems; j++) {
             score += sharedQuery[d + j] * static_cast<AccT>(lanes[j]);
           }
         }
       } else {
         for (LongType d = 0; d < headDim; d++) {
           score += sharedQuery[d] * static_cast<AccT>(Krow[d * kDimStride]);
         }
       }
       score *= static_cast<AccT>(scale);

       if (biasRow != nullptr) {
         score += static_cast<AccT>(biasRow[kvIdx * biasStride3]);
       }
     }

     sharedScores[k] = score;
   }
   __syncthreads();

   // Step 2: Find max in this tile
   AccT tileMax = -DataTypeUtils::infOrMax<AccT>();
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     tileMax = sd::math::sd_max<AccT>(tileMax, sharedScores[k]);
   }

   // Warp reduce max
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = sd::math::sd_max<AccT>(tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   __shared__ AccT warpMaxes[32];
   if (threadIdx.x % WARP_SIZE == 0) {
     warpMaxes[threadIdx.x / WARP_SIZE] = tileMax;
   }
   __syncthreads();

   if (threadIdx.x < blockDim.x / WARP_SIZE) {
     tileMax = warpMaxes[threadIdx.x];
   } else {
     tileMax = -DataTypeUtils::infOrMax<AccT>();
   }
   for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
     tileMax = sd::math::sd_max<AccT>(tileMax, __shfl_down_sync(0xffffffff, tileMax, offset));
   }

   // Step 3: only thread 0 updates the running max and sum; the other threads read the rescale
   // factor after the barrier, so no thread compares against globalMax while it changes (the
   // previous `newMax > globalMax` test raced with thread 0's globalMax write, and a thread that
   // lost the race skipped rescaling its output dims). Before any finite score there is nothing
   // to rescale (the accumulator and sum are still 0).
   __shared__ AccT tileRescale;
   if (threadIdx.x == 0) {
     const AccT newMax = sd::math::sd_max<AccT>(globalMax, tileMax);
     tileRescale = (globalMax == -DataTypeUtils::infOrMax<AccT>() || newMax == globalMax)
         ? static_cast<AccT>(1)
         : flashExp<AccT>(globalMax - newMax);
     globalSum *= tileRescale;
     globalMax = newMax;
   }
   __syncthreads();

   // Rescale the previous output accumulator if the max changed. Each thread owns its d values,
   // and Step 5 runs after the next barrier.
   if (tileRescale != static_cast<AccT>(1)) {
     for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
       sharedOutput[d] *= tileRescale;
     }
   }

   // Step 4: Compute exp(score - max) and accumulate sum
   AccT tileSum = static_cast<AccT>(0);
   for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
     // A masked score has zero weight even before any finite tile is seen.
     // Otherwise an all-masked leading tile evaluates -inf - -inf and poisons
     // the online sum/output before later, valid sliding-window tiles arrive.
     AccT expScore = sharedScores[k] == -DataTypeUtils::infOrMax<AccT>()
         ? static_cast<AccT>(0)
         : flashExp<AccT>(sharedScores[k] - globalMax);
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

   if (threadIdx.x == 0) {
     globalSum += tileSum;
   }
   __syncthreads();

   // Step 5: Accumulate weighted V — each thread owns a subset of output dims. The whole block
   // stages valueStageRows V rows at a time in shared memory with its loads in flight together;
   // a dim's tile accumulator carries across passes in sharedTileAcc, so its FMA chain over the
   // tile's keys runs in the same order as when every V row was read from global memory.
   for (int chunkStart = 0; chunkStart < tileSize; chunkStart += valueStageRows) {
     const int chunkRows = min(valueStageRows, tileSize - chunkStart);
     const LongType chunkKv = kvStart + chunkStart;
     if (vectorV) {
       const int rowVectors = static_cast<int>(headDim / vecElems);
       const int chunkVectors = chunkRows * rowVectors;
       uint4* stagedVectors = reinterpret_cast<uint4*>(sharedValue);
       for (int first = threadIdx.x; first < chunkVectors;
            first += GQA_DECODE_STAGE_BATCH * blockDim.x) {
         uint4 packed[GQA_DECODE_STAGE_BATCH];
#pragma unroll
         for (int j = 0; j < GQA_DECODE_STAGE_BATCH; j++) {
           const int v = first + j * blockDim.x;
           if (v < chunkVectors) {
             const int row = v / rowVectors;
             LongType dimStride;
             const T* Vrow = gqaKvRow(Vbase, vStride1, vStride3, currentVBase, currentVStride1,
                                      currentVStride3, currentStart, currentSeq, chunkKv + row, &dimStride);
             packed[j] = *reinterpret_cast<const uint4*>(Vrow + (v - row * rowVectors) * vecElems);
           }
         }
#pragma unroll
         for (int j = 0; j < GQA_DECODE_STAGE_BATCH; j++) {
           const int v = first + j * blockDim.x;
           if (v < chunkVectors) stagedVectors[v] = packed[j];
         }
       }
     } else {
       const int chunkElements = chunkRows * static_cast<int>(headDim);
       for (int first = threadIdx.x; first < chunkElements;
            first += GQA_DECODE_STAGE_BATCH * blockDim.x) {
         T values[GQA_DECODE_STAGE_BATCH];
#pragma unroll
         for (int j = 0; j < GQA_DECODE_STAGE_BATCH; j++) {
           const int e = first + j * blockDim.x;
           if (e < chunkElements) {
             const int row = e / static_cast<int>(headDim);
             LongType dimStride;
             const T* Vrow = gqaKvRow(Vbase, vStride1, vStride3, currentVBase, currentVStride1,
                                      currentVStride3, currentStart, currentSeq, chunkKv + row, &dimStride);
             values[j] = Vrow[(e - row * static_cast<int>(headDim)) * dimStride];
           }
         }
#pragma unroll
         for (int j = 0; j < GQA_DECODE_STAGE_BATCH; j++) {
           const int e = first + j * blockDim.x;
           if (e < chunkElements) sharedValue[e] = values[j];
         }
       }
     }
     __syncthreads();

     for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
       AccT acc = chunkStart == 0 ? static_cast<AccT>(0) : sharedTileAcc[d];
       for (int row = 0; row < chunkRows; row++) {
         acc += sharedScores[chunkStart + row] * static_cast<AccT>(sharedValue[row * headDim + d]);
       }
       if (chunkStart + chunkRows < tileSize) {
         sharedTileAcc[d] = acc;
       } else {
         sharedOutput[d] += acc;
       }
     }
     // The next pass overwrites the staged rows, and the next tile the scores.
     __syncthreads();
   }
 }

 // Step 6: Normalize by sum and write output
 // Guard against globalSum == 0 (all positions masked → exp sums to 0).
 // Output zeros when nothing is attended to, matching PyTorch behavior.
 AccT invSum = (globalSum > static_cast<AccT>(0)) ? (static_cast<AccT>(1) / globalSum) : static_cast<AccT>(0);
 for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
   O[d * oStride3] = static_cast<T>(sharedOutput[d] * invSum);
 }
}

//////////////////////////////////////////////////////////////////////////////
// Launcher for fused GQA decode — uses void* params + BUILD_SINGLE_SELECTOR
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void fusedGQADecodeLauncher(
   const int blocksPerGrid, const int threadsPerBlock,
   const int sharedMem, const cudaStream_t* stream,
   const void* vQuery, const void* vKey, const void* vValue,
   const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
   const void* vCurrentKvPosition, LongType currentSeq,
   const void* vAttnBias, void* vOutput,
   LongType batch, LongType seqQ, LongType seqKV,
   LongType numQHeads, LongType numKvHeads,
   LongType headDim, LongType headsPerKvHead, double scale, bool isCausal,
   LongType qStride0, LongType qStride1, LongType qStride2, LongType qStride3,
   LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
   LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
   LongType currentKStride0, LongType currentKStride1,
   LongType currentKStride2, LongType currentKStride3,
   LongType currentVStride0, LongType currentVStride1,
   LongType currentVStride2, LongType currentVStride3,
   LongType oStride0, LongType oStride1, LongType oStride2, LongType oStride3,
   LongType biasStride0, LongType biasStride1,
   LongType biasStride2, LongType biasStride3) {

 auto query = reinterpret_cast<const T*>(vQuery);
 auto key = reinterpret_cast<const T*>(vKey);
 auto value = reinterpret_cast<const T*>(vValue);
 auto currentKeyWindow = vCurrentKeyWindow != nullptr
     ? reinterpret_cast<const T*>(vCurrentKeyWindow) : nullptr;
 auto currentValueWindow = vCurrentValueWindow != nullptr
     ? reinterpret_cast<const T*>(vCurrentValueWindow) : nullptr;
 auto currentKvPosition = vCurrentKvPosition != nullptr
     ? reinterpret_cast<const LongType*>(vCurrentKvPosition) : nullptr;
 auto attnBias = vAttnBias != nullptr ? reinterpret_cast<const T*>(vAttnBias) : nullptr;
 auto output = reinterpret_cast<T*>(vOutput);

 // Grid: one block per (qHead, batch, queryIdx) tuple.
 // getFusedGQADecodeDims() was built for the seqQ==1 decode contract and returns
 // grid.x = numQHeads*batch. For seqQ == 1 that product equals the legacy 2D
 // grid and blockIdx.z (always 0) is unused by callers that read blockIdx.y as
 // the batch index. For seqQ > 1 (W-wide MTP verification), the product form is
 // AMBIGUOUS: the kernel reads blockIdx.y as batchIdx, so batch >= 2 collapses
 // every query row onto batch row 0. Decompose the product explicitly into
 // (qHead, batch, queryIdx) triples so every verification row gets its own
 // blockIdx.z while the seqQ == 1 decode path stays bit-identical.
 validateFusedGQADecodeGrid(numQHeads, batch, seqQ);
 dim3 grid;
 if (seqQ <= 1) {
   grid = dim3(static_cast<unsigned int>(numQHeads * batch), 1u, 1u);
 } else {
   grid = dim3(static_cast<unsigned int>(numQHeads),
               static_cast<unsigned int>(batch),
               static_cast<unsigned int>(seqQ));
 }
 dim3 block(threadsPerBlock);

 // The kernel's layout (AccT scores, output, query and tile accumulator, then the staged V rows)
 // is the floor; a named SHARED override may only grow it.
 const size_t required = gqaDecodeValueStageOffset<T>(headDim)
     + static_cast<size_t>(gqaDecodeValueStageRows<T>(headDim)) * static_cast<size_t>(headDim) * sizeof(T);
 const size_t smem = sharedMem > 0 && static_cast<size_t>(sharedMem) > required
     ? static_cast<size_t>(sharedMem) : required;
 // Past the 48KB default (only very wide heads), counting the kernel's static shared state of
 // under 1KB, the launch needs the dynamic shared-memory opt-in.
 if (smem + 1024 > 48 * 1024
     && cudaFuncSetAttribute(fusedGQADecodeKernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem)) != cudaSuccess) {
   THROW_EXCEPTION("fusedGQADecode: shared-memory opt-in failed for this head dimension");
 }

 fusedGQADecodeKernel<T><<<grid, block, smem, *stream>>>(
     query, key, value,
     currentKeyWindow, currentValueWindow, currentKvPosition, currentSeq,
     attnBias, output,
     batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
     headsPerKvHead, scale, isCausal,
     qStride0, qStride1, qStride2, qStride3,
     kStride0, kStride1, kStride2, kStride3,
     vStride0, vStride1, vStride2, vStride3,
     currentKStride0, currentKStride1, currentKStride2, currentKStride3,
     currentVStride0, currentVStride1, currentVStride2, currentVStride3,
     oStride0, oStride1, oStride2, oStride3,
     biasStride0, biasStride1, biasStride2, biasStride3);
 if (!DebugHelper::inGraphCapture(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("fusedGQADecode failed");
 }
}

//////////////////////////////////////////////////////////////////////////////
// Public interface for fused GQA decode attention
//////////////////////////////////////////////////////////////////////////////
void fusedGQADecodeCuda(
   NDArray* query, NDArray* key, NDArray* value,
   NDArray* output, double scale, bool isCausal,
   LaunchContext* context, NDArray* attentionBias,
   NDArray* currentKeyWindow, NDArray* currentValueWindow,
   const void* currentKvPosition) {

 auto stream = context->getCudaStream();

 // Input layout: BSHD — [batch, seq, heads, dim]
 const auto batch = query->sizeAt(0);
 const auto seqQ = query->sizeAt(1);
 const auto numQHeads = query->sizeAt(2);
 const auto headDim = query->sizeAt(3);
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
 NDArray::prepareSpecialUse({output}, inputs);
 // Read the device pointer only after prepareSpecialUse has synced a host-only bias.
 if (hasBias) biasPtr = attentionBias->specialBuffer();

 // Centralized launch dimensions computation
 int dtypeSize = query->sizeOfT();
 dim3 launchDims = getFusedGQADecodeDims(numQHeads, batch, seqKV, headDim, dtypeSize);

 BUILD_SINGLE_SELECTOR(query->dataType(), fusedGQADecodeLauncher,
                       (launchDims.x, launchDims.y, launchDims.z, stream,
                        query->specialBuffer(), key->specialBuffer(),
                        value->specialBuffer(),
                        useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                        useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                        useCurrentWindow ? currentKvPosition : nullptr,
                        currentSeq, biasPtr, output->specialBuffer(),
                        batch, seqQ, seqKV, numQHeads, numKvHeads,
                        headDim, headsPerKvHead, scale, isCausal,
                        qStride0, qStride1, qStride2, qStride3,
                        kStride0, kStride1, kStride2, kStride3,
                        vStride0, vStride1, vStride2, vStride3,
                        currentKStride0, currentKStride1,
                        currentKStride2, currentKStride3,
                        currentVStride0, currentVStride1,
                        currentVStride2, currentVStride3,
                        oStride0, oStride1, oStride2, oStride3,
                        biasStride0, biasStride1, biasStride2, biasStride3),
                       SD_FLOAT_TYPES);

 NDArray::registerSpecialUse({output}, inputs);
}

//////////////////////////////////////////////////////////////////////////////
// V2: fusedGQADecodeQuantisedKernel
//
// Single-token GQA decode over INT8 K/V caches, templated on the model dtype T: the query, the
// current K/V window, the bias and the output are T. Each cache row carries one FLOAT32 scale,
// held in separate [batch, seqKV, kvHeads] caches or inline in bytes [headDim, headDim + 4) of a
// [.., headDim + 4] row (ADR 0107 V2). The K row scale folds into the dot product and the V row
// scale into the softmax weight; scores, softmax state and the output accumulator are AccT.
// Grid and shared memory follow fusedGQADecodeKernel's seqQ == 1 contract: one block per
// (qHead, batch) with blockIdx.x = batch * numQHeads + qHead.
//
// Rows inside the current window [currentStart, currentStart + currentSeq) are read from the T
// window, so this call never reads back the INT8 rows it just wrote and the current token is not
// quantized twice. Attention stops at the end of that window, which for the single decode query
// is also its causal bound, so unwritten or stale rows are never read whatever the bias holds.
// Without a window the bias alone masks.
//
// The optional score/logit outputs get the softmax weights and pre-softmax scores of that same
// computation; rows past the attended prefix get the masked logit and a zero score.
//////////////////////////////////////////////////////////////////////////////
static SD_DEVICE SD_INLINE float int8KvRowScale(const int8_t* row, LongType headDim, const float* separateScale) {
  if (separateScale != nullptr) return *separateScale;
  // A row-inline scale sits at an arbitrary byte offset, so read it without assuming alignment.
  float rowScale;
  memcpy(&rowScale, row + headDim, sizeof(float));
  return rowScale;
}

template <typename T>
SD_KERNEL __launch_bounds__(512, 1) void fusedGQADecodeQuantisedKernel(
    const T* query,               // [batch, 1, numQHeads, headDim]
    const int8_t* keyCache,       // [batch, seqKV, numKvHeads, headDim] or [.., headDim + 4]
    const float* keyScales,       // [batch, seqKV, numKvHeads], nullptr when row-inline
    const int8_t* valueCache,     // [batch, seqKV, numKvHeads, headDim] or [.., headDim + 4]
    const float* valueScales,     // [batch, seqKV, numKvHeads], nullptr when row-inline
    const T* currentKeyWindow,    // [batch, currentSeq, numKvHeads, headDim] or nullptr
    const T* currentValueWindow,  // [batch, currentSeq, numKvHeads, headDim] or nullptr
    const LongType* currentKvPosition,
    const LongType currentSeq,
    const T* attnBias,            // logical [batch, numQHeads, 1, seqKV] or nullptr
    T* output,                    // [batch, 1, numQHeads, headDim]
    T* attentionScores,           // [batch, numQHeads, 1, seqKV] or nullptr
    T* attentionLogits,           // [batch, numQHeads, 1, seqKV] or nullptr
    const LongType batch,
    const LongType seqKV,
    const LongType numQHeads,
    const LongType headDim,
    const LongType headsPerKvHead,
    const double scale,
    const LongType qStride0, const LongType qStride2, const LongType qStride3,
    const LongType kStride0, const LongType kStride1, const LongType kStride2, const LongType kStride3,
    const LongType vStride0, const LongType vStride1, const LongType vStride2, const LongType vStride3,
    const LongType kScaleStride0, const LongType kScaleStride1, const LongType kScaleStride2,
    const LongType vScaleStride0, const LongType vScaleStride1, const LongType vScaleStride2,
    const LongType currentKStride0, const LongType currentKStride1,
    const LongType currentKStride2, const LongType currentKStride3,
    const LongType currentVStride0, const LongType currentVStride1,
    const LongType currentVStride2, const LongType currentVStride3,
    const LongType oStride0, const LongType oStride2, const LongType oStride3,
    // Broadcast-safe bias strides (zero on size-1 dims); seqQ == 1 needs no query stride.
    const LongType biasStride0, const LongType biasStride1, const LongType biasStride3,
    const LongType scoresStride0, const LongType scoresStride1, const LongType scoresStride3,
    const LongType logitsStride0, const LongType logitsStride1, const LongType logitsStride3) {
  using AccT = typename FlashAccType<T>::type;

  const LongType qHead = blockIdx.x % numQHeads;
  const LongType batchIdx = blockIdx.x / numQHeads;
  if (batchIdx >= batch) return;
  const LongType kvHead = qHead / headsPerKvHead;

  // Shared memory layout: scores tile + output accumulator [headDim], both AccT.
  extern __shared__ char sharedMem[];
  AccT* sharedScores = reinterpret_cast<AccT*>(sharedMem);
  AccT* sharedOutput = sharedScores + GQA_DECODE_TILE_SIZE_KV;
  __shared__ AccT reduceScratch[WARP_SIZE];
  __shared__ AccT globalMax;
  __shared__ AccT globalSum;
  __shared__ AccT tileRescale;

  const T* Q = query + batchIdx * qStride0 + qHead * qStride2;
  T* O = output + batchIdx * oStride0 + qHead * oStride2;
  const T* biasRow = attnBias != nullptr ? attnBias + batchIdx * biasStride0 + qHead * biasStride1 : nullptr;
  T* scoresRow = attentionScores != nullptr ? attentionScores + batchIdx * scoresStride0 + qHead * scoresStride1
                                            : nullptr;
  T* logitsRow = attentionLogits != nullptr ? attentionLogits + batchIdx * logitsStride0 + qHead * logitsStride1
                                            : nullptr;

  const int8_t* kBase = keyCache + batchIdx * kStride0 + kvHead * kStride2;
  const int8_t* vBase = valueCache + batchIdx * vStride0 + kvHead * vStride2;
  const float* kScaleBase =
      keyScales != nullptr ? keyScales + batchIdx * kScaleStride0 + kvHead * kScaleStride2 : nullptr;
  const float* vScaleBase =
      valueScales != nullptr ? valueScales + batchIdx * vScaleStride0 + kvHead * vScaleStride2 : nullptr;

  const bool hasCurrentWindow = currentKeyWindow != nullptr && currentValueWindow != nullptr &&
                                currentKvPosition != nullptr && currentSeq > 0;
  const LongType currentStart = hasCurrentWindow ? currentKvPosition[0] : -1;
  const bool validCurrentWindow = hasCurrentWindow && currentStart >= 0 && currentStart < seqKV;
  const T* currentKBase =
      validCurrentWindow ? currentKeyWindow + batchIdx * currentKStride0 + kvHead * currentKStride2 : nullptr;
  const T* currentVBase =
      validCurrentWindow ? currentValueWindow + batchIdx * currentVStride0 + kvHead * currentVStride2 : nullptr;
  const LongType maxKV =
      validCurrentWindow ? sd::math::sd_min<LongType>(currentStart + currentSeq, seqKV) : seqKV;

  const AccT masked = -DataTypeUtils::infOrMax<AccT>();
  const AccT scaleAcc = static_cast<AccT>(scale);

  // Q.K * scale + bias for one attended row. Step 1 and the score/logit outputs share it.
  auto scoreAt = [&](LongType kvIdx) -> AccT {
    const LongType currentIndex = kvIdx - currentStart;
    AccT dot = static_cast<AccT>(0);
    if (validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq) {
      const T* kRow = currentKBase + currentIndex * currentKStride1;
      for (LongType d = 0; d < headDim; d++) {
        dot += static_cast<AccT>(Q[d * qStride3]) * static_cast<AccT>(kRow[d * currentKStride3]);
      }
    } else {
      const int8_t* kRow = kBase + kvIdx * kStride1;
      for (LongType d = 0; d < headDim; d++) {
        dot += static_cast<AccT>(Q[d * qStride3]) * static_cast<AccT>(kRow[d * kStride3]);
      }
      dot *= static_cast<AccT>(
          int8KvRowScale(kRow, headDim, kScaleBase != nullptr ? kScaleBase + kvIdx * kScaleStride1 : nullptr));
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

  for (LongType kvStart = 0; kvStart < maxKV; kvStart += GQA_DECODE_TILE_SIZE_KV) {
    const int tileSize = static_cast<int>(sd::math::sd_min<LongType>(GQA_DECODE_TILE_SIZE_KV, maxKV - kvStart));

    // Step 1: scores = Q.K * scale + bias, plus a per-thread max.
    AccT localMax = masked;
    for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
      const AccT score = scoreAt(kvStart + k);
      sharedScores[k] = score;
      localMax = sd::math::sd_max<AccT>(localMax, score);
    }

    // Step 2: tile max, valid in thread 0.
    const AccT tileMax = sd::device::blockReduceMax<AccT>(localMax, reduceScratch);

    // Step 3: only thread 0 updates the running max and sum, and the other threads read the
    // rescale factor after the barrier, so no thread reads globalMax while it changes. Before any
    // finite score there is nothing to rescale, which also keeps a fully masked leading tile from
    // evaluating -inf - -inf.
    if (threadIdx.x == 0) {
      const AccT newMax = sd::math::sd_max<AccT>(globalMax, tileMax);
      tileRescale = (globalMax == masked || newMax == globalMax) ? static_cast<AccT>(1)
                                                                  : flashExp<AccT>(globalMax - newMax);
      globalSum *= tileRescale;
      globalMax = newMax;
    }
    __syncthreads();
    if (tileRescale != static_cast<AccT>(1)) {
      for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
        sharedOutput[d] *= tileRescale;
      }
    }

    // Step 4: softmax numerators; a masked score has zero weight. The running sum takes the plain
    // weight, while the stored weight of a cache row also carries that row's V scale.
    AccT localSum = static_cast<AccT>(0);
    for (int k = threadIdx.x; k < tileSize; k += blockDim.x) {
      const AccT score = sharedScores[k];
      const AccT weight = score == masked ? static_cast<AccT>(0) : flashExp<AccT>(score - globalMax);
      localSum += weight;
      const LongType kvIdx = kvStart + k;
      const LongType currentIndex = kvIdx - currentStart;
      if (validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq) {
        sharedScores[k] = weight;
      } else {
        sharedScores[k] = weight * static_cast<AccT>(int8KvRowScale(
            vBase + kvIdx * vStride1, headDim, vScaleBase != nullptr ? vScaleBase + kvIdx * vScaleStride1 : nullptr));
      }
    }
    // The barrier inside the reduction also publishes the weights to Step 5.
    const AccT tileSum = sd::device::blockReduceSum<AccT>(localSum, reduceScratch);
    if (threadIdx.x == 0) globalSum += tileSum;

    // Step 5: weighted V; each thread owns a disjoint set of output dimensions.
    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
      AccT acc = static_cast<AccT>(0);
      for (int k = 0; k < tileSize; k++) {
        const LongType kvIdx = kvStart + k;
        const LongType currentIndex = kvIdx - currentStart;
        const AccT value = validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq
                               ? static_cast<AccT>(currentVBase[currentIndex * currentVStride1 + d * currentVStride3])
                               : static_cast<AccT>(vBase[kvIdx * vStride1 + d * vStride3]);
        acc += sharedScores[k] * value;
      }
      sharedOutput[d] += acc;
    }
    __syncthreads();
  }

  // Step 6: normalize. If nothing was attended (every score masked, or an empty prefix) the
  // output is zero.
  const AccT invSum = globalSum > static_cast<AccT>(0) ? static_cast<AccT>(1) / globalSum : static_cast<AccT>(0);
  for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
    O[d * oStride3] = static_cast<T>(sharedOutput[d] * invSum);
  }

  // Step 7: the optional score/logit outputs. The shared tile only ever holds one tile, so the
  // scores are recomputed against the final max and sum. The last tile barrier published both.
  if (scoresRow != nullptr || logitsRow != nullptr) {
    for (LongType kvIdx = threadIdx.x; kvIdx < seqKV; kvIdx += blockDim.x) {
      const AccT score = kvIdx < maxKV ? scoreAt(kvIdx) : masked;
      if (logitsRow != nullptr) logitsRow[kvIdx * logitsStride3] = static_cast<T>(score);
      if (scoresRow != nullptr) {
        const AccT weight = score == masked ? static_cast<AccT>(0) : flashExp<AccT>(score - globalMax);
        scoresRow[kvIdx * scoresStride3] = static_cast<T>(weight * invSum);
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
// Launcher for fusedGQADecodeQuantised
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void fusedGQADecodeQuantisedLauncher(
    const int blocksPerGrid, const int threadsPerBlock, const int sharedMem, const cudaStream_t* stream,
    const void* vQuery, const void* vKeyCache, const void* vKeyScales,
    const void* vValueCache, const void* vValueScales,
    const void* vCurrentKeyWindow, const void* vCurrentValueWindow,
    const void* vCurrentKvPosition, LongType currentSeq,
    const void* vAttnBias, void* vOutput, void* vAttentionScores, void* vAttentionLogits,
    LongType batch, LongType seqKV, LongType numQHeads, LongType headDim, LongType headsPerKvHead, double scale,
    LongType qStride0, LongType qStride2, LongType qStride3,
    LongType kStride0, LongType kStride1, LongType kStride2, LongType kStride3,
    LongType vStride0, LongType vStride1, LongType vStride2, LongType vStride3,
    LongType kScaleStride0, LongType kScaleStride1, LongType kScaleStride2,
    LongType vScaleStride0, LongType vScaleStride1, LongType vScaleStride2,
    LongType currentKStride0, LongType currentKStride1, LongType currentKStride2, LongType currentKStride3,
    LongType currentVStride0, LongType currentVStride1, LongType currentVStride2, LongType currentVStride3,
    LongType oStride0, LongType oStride2, LongType oStride3,
    LongType biasStride0, LongType biasStride1, LongType biasStride3,
    LongType scoresStride0, LongType scoresStride1, LongType scoresStride3,
    LongType logitsStride0, LongType logitsStride1, LongType logitsStride3) {
  using AccT = typename FlashAccType<T>::type;
  // Never launch with less than the score tile plus the headDim accumulator in AccT.
  const size_t required = static_cast<size_t>(GQA_DECODE_TILE_SIZE_KV + headDim) * sizeof(AccT);
  const size_t smem = static_cast<size_t>(sharedMem) > required ? static_cast<size_t>(sharedMem) : required;

  fusedGQADecodeQuantisedKernel<T><<<blocksPerGrid, threadsPerBlock, smem, *stream>>>(
      reinterpret_cast<const T*>(vQuery),
      reinterpret_cast<const int8_t*>(vKeyCache), reinterpret_cast<const float*>(vKeyScales),
      reinterpret_cast<const int8_t*>(vValueCache), reinterpret_cast<const float*>(vValueScales),
      reinterpret_cast<const T*>(vCurrentKeyWindow), reinterpret_cast<const T*>(vCurrentValueWindow),
      reinterpret_cast<const LongType*>(vCurrentKvPosition), currentSeq,
      reinterpret_cast<const T*>(vAttnBias), reinterpret_cast<T*>(vOutput),
      reinterpret_cast<T*>(vAttentionScores), reinterpret_cast<T*>(vAttentionLogits),
      batch, seqKV, numQHeads, headDim, headsPerKvHead, scale,
      qStride0, qStride2, qStride3,
      kStride0, kStride1, kStride2, kStride3,
      vStride0, vStride1, vStride2, vStride3,
      kScaleStride0, kScaleStride1, kScaleStride2,
      vScaleStride0, vScaleStride1, vScaleStride2,
      currentKStride0, currentKStride1, currentKStride2, currentKStride3,
      currentVStride0, currentVStride1, currentVStride2, currentVStride3,
      oStride0, oStride2, oStride3,
      biasStride0, biasStride1, biasStride3,
      scoresStride0, scoresStride1, scoresStride3,
      logitsStride0, logitsStride1, logitsStride3);
  if (!DebugHelper::inGraphCapture(const_cast<cudaStream_t*>(stream))) {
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
    NDArray* attentionLogits) {

  const DataType dtype = query->dataType();
  if (query->rankOf() != 4 || query->sizeAt(1) != 1) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: query must be [batch, 1, qHeads, headDim]");
  }
  const LongType batch = query->sizeAt(0);
  const LongType numQHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  if (output->dataType() != dtype || output->rankOf() != 4 || output->sizeAt(0) != batch ||
      output->sizeAt(1) != 1 || output->sizeAt(2) != numQHeads || output->sizeAt(3) != headDim) {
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

  // ADR 0107 V2 ROW-INLINE: null scale caches mean each cache row carries its FLOAT32 scale at
  // row + headDim, inside the logical tensor. Non-null scales are the separate [batch, seqKV, kvHeads]
  // layout.
  const bool inlineScales = (keyScaleCache == nullptr);
  if (inlineScales != (valScaleCache == nullptr)) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: key and value scale caches must both be set or both be null");
  }
  LongType kScaleStride0 = 0, kScaleStride1 = 0, kScaleStride2 = 0;
  LongType vScaleStride0 = 0, vScaleStride1 = 0, vScaleStride2 = 0;
  if (inlineScales) {
    if (quantKeyCache->sizeAt(3) != headDim + 4 || quantKeyCache->strideAt(3) != 1 ||
        quantValCache->strideAt(3) != 1) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: row-inline caches must be [batch, seqKV, kvHeads, headDim+4] "
                      "with a unit last-dimension stride");
    }
  } else {
    if (quantKeyCache->sizeAt(3) != headDim) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: separate-scale cache last dim must equal headDim");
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
  if (hasBias && attentionBias->dataType() != dtype) {
    THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attentionBias must be in the query dtype");
  }
  // The kernel reads the bias at every kvIdx below the device-resident written-prefix bound, so a
  // wide last dim must cover the whole cache; the other dims broadcast or match exactly.
  if (hasBias) {
    const int biasRank = attentionBias->rankOf();
    auto broadcastsTo = [attentionBias](int dim, LongType full) {
      return attentionBias->sizeAt(dim) == 1 || attentionBias->sizeAt(dim) == full;
    };
    const LongType biasKv = biasRank == 0 ? 1 : attentionBias->sizeAt(biasRank - 1);
    bool biasFits = biasRank <= 4 && (biasKv == 1 || biasKv >= seqKV);
    if (biasRank == 4) {
      biasFits = biasFits && broadcastsTo(0, batch) && broadcastsTo(1, numQHeads) && attentionBias->sizeAt(2) == 1;
    } else if (biasRank == 3) {
      biasFits = biasFits && broadcastsTo(0, batch) && attentionBias->sizeAt(1) == 1;
    } else if (biasRank == 2) {
      biasFits = biasFits && attentionBias->sizeAt(0) == 1;
    }
    if (!biasFits) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attentionBias must broadcast to [batch, qHeads, 1, seqKV]");
    }
  }
  // Null or empty aux outputs are not requested (the DSP executor passes empty placeholders for
  // dead outputs); requested ones must be the dpa_v2 score layout in the query dtype.
  NDArray* scoresOut = attentionScores != nullptr && !attentionScores->isEmpty() ? attentionScores : nullptr;
  NDArray* logitsOut = attentionLogits != nullptr && !attentionLogits->isEmpty() ? attentionLogits : nullptr;
  const std::vector<LongType> auxShape = {batch, numQHeads, 1, seqKV};
  for (NDArray* aux : {scoresOut, logitsOut}) {
    if (aux != nullptr && (aux->dataType() != dtype || !aux->isSameShape(auxShape))) {
      THROW_EXCEPTION("fusedGQADecodeQuantisedCuda: attention scores/logits must be [batch, qHeads, 1, seqKV] "
                      "in the query dtype");
    }
  }

  if (batch == 0 || numQHeads == 0 || headDim == 0) return;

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

  // Additive bias, broadcast through zero strides on size-1 dims. seqQ == 1, so the query
  // dimension never contributes an offset. Rank 3 is [batch, seqQ, seqKV], rank 2 [seqQ, seqKV].
  LongType biasStride0 = 0, biasStride1 = 0, biasStride3 = 0;
  if (hasBias) {
    auto strideIfWide = [attentionBias](int dim) -> LongType {
      return attentionBias->sizeAt(dim) > 1 ? attentionBias->strideAt(dim) : 0;
    };
    const int biasRank = attentionBias->rankOf();
    if (biasRank == 4) {
      biasStride0 = strideIfWide(0);
      biasStride1 = strideIfWide(1);
      biasStride3 = strideIfWide(3);
    } else if (biasRank == 3) {
      biasStride0 = strideIfWide(0);
      biasStride3 = strideIfWide(2);
    } else if (biasRank == 2) {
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
  std::vector<NDArray*> outputs = {output};
  if (scoresOut != nullptr) outputs.push_back(scoresOut);
  if (logitsOut != nullptr) outputs.push_back(logitsOut);
  NDArray::prepareSpecialUse(outputs, inputs);

  const dim3 launchDims = getFusedGQADecodeDims(static_cast<int>(numQHeads), static_cast<int>(batch),
                                                static_cast<int>(seqKV), static_cast<int>(headDim),
                                                static_cast<int>(query->sizeOfT()));

  BUILD_SINGLE_SELECTOR(dtype, fusedGQADecodeQuantisedLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(),
                         query->specialBuffer(),
                         quantKeyCache->specialBuffer(), inlineScales ? nullptr : keyScaleCache->specialBuffer(),
                         quantValCache->specialBuffer(), inlineScales ? nullptr : valScaleCache->specialBuffer(),
                         useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
                         useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
                         useCurrentWindow ? currentKvPosition : nullptr, currentSeq,
                         hasBias ? attentionBias->specialBuffer() : nullptr, output->specialBuffer(),
                         scoresOut != nullptr ? scoresOut->specialBuffer() : nullptr,
                         logitsOut != nullptr ? logitsOut->specialBuffer() : nullptr,
                         batch, seqKV, numQHeads, headDim, numQHeads / numKvHeads, scale,
                         query->strideAt(0), query->strideAt(2), query->strideAt(3),
                         quantKeyCache->strideAt(0), quantKeyCache->strideAt(1),
                         quantKeyCache->strideAt(2), quantKeyCache->strideAt(3),
                         quantValCache->strideAt(0), quantValCache->strideAt(1),
                         quantValCache->strideAt(2), quantValCache->strideAt(3),
                         kScaleStride0, kScaleStride1, kScaleStride2,
                         vScaleStride0, vScaleStride1, vScaleStride2,
                         currentKStride0, currentKStride1, currentKStride2, currentKStride3,
                         currentVStride0, currentVStride1, currentVStride2, currentVStride3,
                         output->strideAt(0), output->strideAt(2), output->strideAt(3),
                         biasStride0, biasStride1, biasStride3,
                         scoresOut != nullptr ? scoresOut->strideAt(0) : 0,
                         scoresOut != nullptr ? scoresOut->strideAt(1) : 0,
                         scoresOut != nullptr ? scoresOut->strideAt(3) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(0) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(1) : 0,
                         logitsOut != nullptr ? logitsOut->strideAt(3) : 0),
                        SD_FLOAT_TYPES);

  NDArray::registerSpecialUse(outputs, inputs);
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
    const void* currentKvPosition) {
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
    inputs.push_back(attentionBias);
    // Same rank-0..4 broadcast mapping as fusedGQADecodeCuda (a rank-1/0 bias must not
    // be read through the rank-2 [query, key] branch).
    gqaBiasStrides4D(attentionBias, strides.bias);
  }

  // Either aux output may be null (the kernel skips it on a uniform flag, no scratch); at least
  // one must be present, since output-only calls take fusedGQADecodeCuda.
  if (attentionLogits == nullptr && attentionScores == nullptr) {
    THROW_EXCEPTION("fusedGQAAttentionCudaWithScores: needs attention logits or scores; "
                    "output-only attention runs fusedGQADecodeCuda");
  }
  std::vector<NDArray*> outputs = {output};
  if (attentionLogits != nullptr) outputs.push_back(attentionLogits);
  if (attentionScores != nullptr) outputs.push_back(attentionScores);
  NDArray::prepareSpecialUse(outputs, inputs);
  // Read the device pointer only after prepareSpecialUse has synced a host-only bias.
  if (hasBias) biasPtr = attentionBias->specialBuffer();

  BUILD_SINGLE_SELECTOR(
      query->dataType(), fusedGQAAttentionWithScores4DLauncher,
      (stream,
       query->specialBuffer(),
       key->specialBuffer(),
       value->specialBuffer(),
       useCurrentWindow ? currentKeyWindow->specialBuffer() : nullptr,
       useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
       useCurrentWindow ? currentKvPosition : nullptr,
       currentSeq,
       biasPtr,
       output->specialBuffer(),
       attentionLogits != nullptr ? attentionLogits->specialBuffer() : nullptr,
       attentionScores != nullptr ? attentionScores->specialBuffer() : nullptr,
       batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
       headsPerKvHead, scale, isCausal, strides),
      SD_FLOAT_TYPES);

  NDArray::registerSpecialUse(outputs, inputs);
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
  const T excluded = -DataTypeUtils::infOrMax<T>();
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
  LongType coords[SD_MAX_RANK];
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += step) {
    LongType offset;
    INDEX2COORDS(linear, rank, shapeOf, coords);
    COORDS2INDEX(rank, strides, coords, offset);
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
  if (!DebugHelper::inGraphCapture(stream)) DebugHelper::checkGlobalErrorCode("attentionMaskExclusionBias failed");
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
// grid (seqQ, numQHeads, batch); each thread owns output dims d, summing in ascending kv order.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void boundedWeightedValueSum4DKernel(
    const T* __restrict__ weights, const T* __restrict__ value, const T* __restrict__ currentValueWindow,
    const LongType* __restrict__ currentKvPosition, LongType currentSeq, T* __restrict__ output,
    LongType batch, LongType seqQ, LongType seqKV, LongType numQHeads, LongType numKvHeads, LongType headDim,
    LongType headsPerKvHead, bool isCausal, GQAAttentionStrides4D strides) {
  using AccT = typename FlashAccType<T>::type;
  const LongType queryIdx = blockIdx.x;
  const LongType qHead = blockIdx.y;
  const LongType batchIdx = blockIdx.z;
  if (batchIdx >= batch || qHead >= numQHeads || queryIdx >= seqQ) return;
  const LongType kvHead = qHead / headsPerKvHead;
  if (kvHead >= numKvHeads) return;

  const bool hasCurrentWindow = currentValueWindow != nullptr && currentKvPosition != nullptr && currentSeq > 0;
  const LongType currentStart = hasCurrentWindow ? currentKvPosition[0] : -1;
  const bool validCurrentWindow = hasCurrentWindow && currentStart >= 0 && currentStart < seqKV;
  const LongType causalOffset = seqKV > seqQ ? seqKV - seqQ : 0;
  const LongType queryPosition = validCurrentWindow ? currentStart + queryIdx : queryIdx + causalOffset;
  const LongType writtenKV = validCurrentWindow ? min(currentStart + currentSeq, seqKV) : seqKV;
  const LongType maxKV = isCausal ? min(queryPosition + 1, writtenKV) : writtenKV;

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
      const LongType currentIndex = kv - currentStart;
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
    const void* currentKvPosition, LongType currentSeq, void* output, LongType batch, LongType seqQ,
    LongType seqKV, LongType numQHeads, LongType numKvHeads, LongType headDim, LongType headsPerKvHead,
    bool isCausal, GQAAttentionStrides4D strides) {
  // The grid is structural, one block per (query row, head, batch), checked against the per-axis
  // limits by the named "attention_value_sum" validator; it also gives the block (headDim rounded
  // up to whole warps, capped by BLOCK) and the dynamic shared memory (z, 0).
  const dim3 launchDims = getAttentionValueSumDims(seqQ, numQHeads, batch, headDim);
  dim3 grid(launchDims.x, static_cast<unsigned int>(numQHeads), static_cast<unsigned int>(batch));
  boundedWeightedValueSum4DKernel<T><<<grid, launchDims.y, launchDims.z, *stream>>>(
      reinterpret_cast<const T*>(weights), reinterpret_cast<const T*>(value),
      reinterpret_cast<const T*>(currentValueWindow), reinterpret_cast<const LongType*>(currentKvPosition),
      currentSeq, reinterpret_cast<T*>(output), batch, seqQ, seqKV, numQHeads, numKvHeads, headDim,
      headsPerKvHead, isCausal, strides);
  if (!DebugHelper::inGraphCapture(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("boundedWeightedValueSum4D failed");
  }
}

void boundedWeightedValueSumCuda(NDArray* weights, NDArray* value, NDArray* output, bool isCausal,
                                 LaunchContext* context, NDArray* currentValueWindow,
                                 const void* currentKvPosition) {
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
  BUILD_SINGLE_SELECTOR(
      output->dataType(), boundedWeightedValueSum4DLauncher,
      (context->getCudaStream(), weights->specialBuffer(), value->specialBuffer(),
       useCurrentWindow ? currentValueWindow->specialBuffer() : nullptr,
       useCurrentWindow ? currentKvPosition : nullptr, currentSeq, output->specialBuffer(),
       batch, seqQ, seqKV, numQHeads, numKvHeads, headDim, numQHeads / numKvHeads, isCausal, strides),
      SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, inputs);
}

}  // namespace sd
