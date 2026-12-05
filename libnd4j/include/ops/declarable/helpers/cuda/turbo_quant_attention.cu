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

#include <ops/declarable/helpers/turbo_quant_attention.h>
#include <array/NDArrayFactory.h>
#include <math/templatemath.h>
#include <helpers/PointersManager.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <system/type_boilerplate.h>

#if NOT_EXCLUDED(OP_turbo_quant_attention)

namespace sd {
namespace ops {
namespace helpers {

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

// ──────────────────────────────────────────────────────────────────────────
// CUDA kernel: TurboQuant asymmetric attention
//
// Grid layout:  (batch * numHeads, seqQ, 1)
// Block layout: (blockDim.x threads) — cooperate on one (b, h, sq) triple
//
// Each block computes attention output for one query position across
// all key positions. Uses shared memory for the reduction.
// ──────────────────────────────────────────────────────────────────────────

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// Softmax exponent on a max-subtracted (<=0) score. __expf matches the
// existing float/half contract: its ulp error scales with exp(x), and since
// every term here is in (0, 1] with the max term exactly 1, the normalized
// weights stay within a few ulp of an accurate exp. double uses the accurate
// clamped sd_exp so the double accumulation path below is not silently
// narrowed back to float just to exponentiate.
template <typename AccT>
SD_DEVICE SD_INLINE AccT turboQuantSoftmaxExp(AccT x);
template <>
SD_DEVICE SD_INLINE float turboQuantSoftmaxExp<float>(float x) { return __expf(x); }
template <>
SD_DEVICE SD_INLINE double turboQuantSoftmaxExp<double>(double x) { return sd::math::sd_exp<double, double>(x); }

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void turboQuantAttentionKernel(
    const T* __restrict__ query,         // [B, H, Sq, D]
    const T* __restrict__ kMse,          // [B, H, Sk, D]
    const int8_t* __restrict__ qjlSigns, // [B, H, Sk, D]
    const T* __restrict__ residualNorms, // [B, H, Sk]
    const T* __restrict__ qjlMatrix,     // [D, D]
    const T* __restrict__ values,        // [B, H, Sk, D]
    const T* __restrict__ attnMask,      // [B, 1, 1, Sk] or null
    T* __restrict__ output,              // [B, H, Sq, D]
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    typename AccType<T>::type scale,
    typename AccType<T>::type qjlCorrectionScale,
    int maskRank,
    int maskDim1,
    int maskDim2,
    int maskDim3) {

  // Map grid position to (b, h, sq)
  int bhIdx = blockIdx.x;
  int b = bhIdx / numHeads;
  int h = bhIdx % numHeads;
  int sq = blockIdx.y;
  int tid = threadIdx.x;

  if (b >= batch || h >= numHeads || sq >= seqQ) return;

  using AccT = typename AccType<T>::type;

  // Strides for [B, H, S, D] layout
  int strideB = numHeads * seqQ * headDim;      // for query
  int strideH = seqQ * headDim;
  int strideBk = numHeads * seqK * headDim;     // for key/value
  int strideHk = seqK * headDim;
  int strideNB = numHeads * seqK;               // for norms [B, H, Sk]
  int strideNH = seqK;

  // Query base pointer for this (b, h, sq)
  int qOffset = b * strideB + h * strideH + sq * headDim;

  // ---- Phase 1: Compute attention scores ----

  extern __shared__ char smem[];
  AccT* sharedScores = reinterpret_cast<AccT*>(smem);
  AccT* sharedMax = sharedScores + seqK;  // single element for max

  // Each thread handles a subset of key positions
  AccT localMax = static_cast<AccT>(-1e30);

  for (int sk = tid; sk < seqK; sk += blockDim.x) {
    int kOffset = b * strideBk + h * strideHk + sk * headDim;

    // Term 1: dot(q, k_mse)
    AccT term1 = static_cast<AccT>(0);
    for (int d = 0; d < headDim; d++) {
      term1 += static_cast<AccT>(query[qOffset + d]) *
               static_cast<AccT>(kMse[kOffset + d]);
    }

    // Term 2: QJL correction
    // For efficiency, compute q_proj on the fly and dot with signs
    AccT qjlIp = static_cast<AccT>(0);
    for (int d = 0; d < headDim; d++) {
      // q_proj[d] = sum_j q[j] * S[d][j]
      AccT qProjD = static_cast<AccT>(0);
      for (int j = 0; j < headDim; j++) {
        qProjD += static_cast<AccT>(query[qOffset + j]) *
                  static_cast<AccT>(qjlMatrix[d * headDim + j]);
      }
      AccT signVal = static_cast<AccT>(qjlSigns[kOffset + d]);
      qjlIp += qProjD * signVal;
    }

    int normOffset = b * strideNB + h * strideNH + sk;
    AccT residNorm = static_cast<AccT>(residualNorms[normOffset]);
    AccT term2 = residNorm * qjlCorrectionScale * qjlIp;

    AccT score = (term1 + term2) * scale;

    // Apply attention mask
    if (attnMask != nullptr && maskRank == 4) {
      int mb = min(b, maskDim1 > 0 ? maskDim1 - 1 : 0);
      int msk = min(sk, maskDim3 > 0 ? maskDim3 - 1 : 0);
      // Mask is [B, 1, 1, Sk] — index as [mb, 0, 0, msk]
      AccT maskVal = static_cast<AccT>(attnMask[mb * maskDim3 + msk]);
      score += maskVal;
    }

    sharedScores[sk] = score;
    if (score > localMax) localMax = score;
  }
  __syncthreads();

  // Reduce to find global max across threads
  // Use simple sequential reduction in shared memory
  if (tid == 0) {
    AccT globalMax = static_cast<AccT>(-1e30);
    for (int sk = 0; sk < seqK; sk++) {
      if (sharedScores[sk] > globalMax) globalMax = sharedScores[sk];
    }
    sharedMax[0] = globalMax;
  }
  __syncthreads();

  AccT maxVal = sharedMax[0];

  // ---- Phase 2: Softmax (exp and sum) ----
  AccT localSum = static_cast<AccT>(0);
  for (int sk = tid; sk < seqK; sk += blockDim.x) {
    AccT w = turboQuantSoftmaxExp<AccT>(sharedScores[sk] - maxVal);
    sharedScores[sk] = w;
    localSum += w;
  }
  __syncthreads();

  // Reduce sum
  if (tid == 0) {
    AccT totalSum = static_cast<AccT>(0);
    for (int sk = 0; sk < seqK; sk++) {
      totalSum += sharedScores[sk];
    }
    if (totalSum > static_cast<AccT>(0)) {
      for (int sk = 0; sk < seqK; sk++) {
        sharedScores[sk] /= totalSum;
      }
    }
  }
  __syncthreads();

  // ---- Phase 3: Weighted sum of values ----
  int outOffset = b * strideB + h * strideH + sq * headDim;

  for (int d = tid; d < headDim; d += blockDim.x) {
    AccT acc = static_cast<AccT>(0);
    for (int sk = 0; sk < seqK; sk++) {
      int vOffset = b * strideBk + h * strideHk + sk * headDim + d;
      acc += sharedScores[sk] * static_cast<AccT>(values[vOffset]);
    }
    output[outOffset + d] = static_cast<T>(acc);
  }
}

// Type-erased launcher: one instantiation per rendered floating type (BUILD_SINGLE_TEMPLATE below), selected by
// BUILD_SINGLE_SELECTOR in the public entry. The accumulator-typed scalars and the shared-memory size follow AccType<T>.
// The named y is the block cap (the kernel strides over blockDim.x and reduces serially in thread 0); the grid is
// structural, its x validated against the named cap by the public entry; the named z is a shared-memory floor.
template <typename T>
static void turboQuantAttentionLauncher(cudaStream_t stream,
                                        const void* vQuery, const void* vKMse, const void* vQjlSigns,
                                        const void* vResidualNorms, const void* vQjlMatrix, const void* vValues,
                                        const void* vMask, void* vOutput,
                                        int batch, int numHeads, int seqQ, int seqK, int headDim,
                                        double scale, double qjlCorrectionScale,
                                        int maskRank, int maskDim1, int maskDim2, int maskDim3, dim3 dims) {
  using AccT = typename AccType<T>::type;

  dim3 grid(batch * numHeads, seqQ, 1);
  int blockSize = std::min(static_cast<int>(dims.y), seqK);
  if (blockSize < 32) blockSize = 32;
  dim3 block(blockSize, 1, 1);

  // Shared memory: scores array + 1 AccT slot for max.
  int smemSize = std::max<int>((seqK + 1) * static_cast<int>(sizeof(AccT)), static_cast<int>(dims.z));

  turboQuantAttentionKernel<T><<<grid, block, smemSize, stream>>>(
      reinterpret_cast<const T*>(vQuery),
      reinterpret_cast<const T*>(vKMse),
      reinterpret_cast<const int8_t*>(vQjlSigns),
      reinterpret_cast<const T*>(vResidualNorms),
      reinterpret_cast<const T*>(vQjlMatrix),
      reinterpret_cast<const T*>(vValues),
      reinterpret_cast<const T*>(vMask),
      reinterpret_cast<T*>(vOutput),
      batch, numHeads, seqQ, seqK, headDim,
      static_cast<AccT>(scale), static_cast<AccT>(qjlCorrectionScale),
      maskRank, maskDim1, maskDim2, maskDim3);
}

BUILD_SINGLE_TEMPLATE(void turboQuantAttentionLauncher,
                      (cudaStream_t stream,
                       const void* vQuery, const void* vKMse, const void* vQjlSigns,
                       const void* vResidualNorms, const void* vQjlMatrix, const void* vValues,
                       const void* vMask, void* vOutput,
                       int batch, int numHeads, int seqQ, int seqK, int headDim,
                       double scale, double qjlCorrectionScale,
                       int maskRank, int maskDim1, int maskDim2, int maskDim3, dim3 dims),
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

static NDArray* allocDenseC(NDArray* out, LaunchContext* context) {
  std::vector<LongType> dims(static_cast<size_t>(out->rankOf()));
  for (int d = 0; d < out->rankOf(); ++d) dims[static_cast<size_t>(d)] = out->sizeAt(d);
  return NDArrayFactory::create('c', dims, out->dataType(), context);
}

void turboQuantAttentionForward(
    NDArray* query,
    NDArray* kMse,
    NDArray* qjlSigns,
    NDArray* residualNorms,
    NDArray* qjlMatrix,
    NDArray* values,
    NDArray* attentionMask,
    NDArray* output,
    const TurboQuantAttentionConfig& config,
    LaunchContext* context) {

  // The header defaults the context to nullptr: resolve it, never dereference a null stream.
  if (context == nullptr) context = LaunchContext::defaultContext();
  auto stream = context->getCudaStream();

  int batch = static_cast<int>(query->sizeAt(0));
  int numHeads = static_cast<int>(query->sizeAt(1));
  int seqQ = static_cast<int>(query->sizeAt(2));
  int headDim = static_cast<int>(query->sizeAt(3));
  int seqK = static_cast<int>(kMse->sizeAt(2));

  double scale = config.scale;
  if (scale <= 0.0) {
    scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  }

  double qjlCorrectionScale = sd::math::sd_sqrt<double, double>(static_cast<double>(M_PI / 2.0)) / static_cast<double>(headDim);

  // Every THROW precedes the bracket. An unsupported dtype used to launch nothing and still register the output as
  // device-written.
  if (!DataTypeUtils::isR(query->dataType())) {
    THROW_EXCEPTION("turboQuantAttentionForward: unsupported query data type (need a floating-point type)");
  }

  const dim3 dims = namedBlockDims("turbo_quant_attention", static_cast<LongType>(batch) * numHeads, 32, 256, 1);

  NDArray* qC = isContiguousC(query) ? query : query->dup('c');
  NDArray* kC = isContiguousC(kMse) ? kMse : kMse->dup('c');
  NDArray* signsC = isContiguousC(qjlSigns) ? qjlSigns : qjlSigns->dup('c');
  NDArray* normsC = isContiguousC(residualNorms) ? residualNorms : residualNorms->dup('c');
  NDArray* qjlC = isContiguousC(qjlMatrix) ? qjlMatrix : qjlMatrix->dup('c');
  NDArray* vC = isContiguousC(values) ? values : values->dup('c');
  NDArray* maskC = (attentionMask != nullptr && attentionMask->lengthOf() > 0 && !isContiguousC(attentionMask))
      ? attentionMask->dup('c')
      : attentionMask;
  const bool outNeedsCopy = !isContiguousC(output);
  NDArray* outC = outNeedsCopy ? allocDenseC(output, context) : output;

  // Prepare device buffers via standard coherence API
  std::vector<NDArray*> reads = {qC, kC, signsC, normsC, qjlC, vC};
  if (maskC != nullptr) reads.push_back(maskC);
  std::vector<NDArray*> writes = {outC};
  NDArray::prepareSpecialUse(writes, reads);

  // Mask info
  int maskRank = 0;
  int maskDim1 = 0, maskDim2 = 0, maskDim3 = 0;
  const void* maskPtr = nullptr;
  if (maskC != nullptr && maskC->lengthOf() > 0) {
    maskRank = static_cast<int>(maskC->rankOf());
    if (maskRank == 4) {
      maskDim1 = static_cast<int>(maskC->sizeAt(0));
      maskDim2 = static_cast<int>(maskC->sizeAt(1));
      maskDim3 = static_cast<int>(maskC->sizeAt(3));
      maskPtr = maskC->specialBuffer();
    }
  }

  // Dispatch over the rendered floating types by the query data type.
  BUILD_SINGLE_SELECTOR(qC->dataType(), turboQuantAttentionLauncher,
                        (*stream, qC->specialBuffer(), kC->specialBuffer(), signsC->specialBuffer(),
                         normsC->specialBuffer(), qjlC->specialBuffer(), vC->specialBuffer(),
                         maskPtr, outC->specialBuffer(),
                         batch, numHeads, seqQ, seqK, headDim, scale, qjlCorrectionScale,
                         maskRank, maskDim1, maskDim2, maskDim3, dims),
                        SD_FLOAT_TYPES);

  // Register device writes/reads via standard coherence API
  NDArray::registerSpecialUse(writes, reads);

  if (outNeedsCopy) {
    output->assign(outC);
    MmulHelper::deleteTemporary(outC);
  }
  if (qC != query) MmulHelper::deleteTemporary(qC);
  if (kC != kMse) MmulHelper::deleteTemporary(kC);
  if (signsC != qjlSigns) MmulHelper::deleteTemporary(signsC);
  if (normsC != residualNorms) MmulHelper::deleteTemporary(normsC);
  if (qjlC != qjlMatrix) MmulHelper::deleteTemporary(qjlC);
  if (vC != values) MmulHelper::deleteTemporary(vC);
  if (maskC != attentionMask) MmulHelper::deleteTemporary(maskC);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_turbo_quant_attention)
