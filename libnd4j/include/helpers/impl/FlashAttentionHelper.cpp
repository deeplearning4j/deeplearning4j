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

//
// @author Adam Gibson
//
// Flash Attention Helper - Optimized with workspace buffers to eliminate allocation overhead
// Key optimizations:
// 1. Workspace buffer pool - reuses memory across calls
// 2. Minimized permute/reshape operations
// 3. Direct output to user buffers where possible
//

#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionWorkspace.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspDiagnostics.h>
#include <cmath>
#include <algorithm>
#include <limits>

namespace sd {

namespace {

// Use the framework's storage-to-accumulator policy instead of a backend-local type list.
template <typename T>
struct HostAttentionAcc {
  using type = typename simdOps::AggregateType<T>::type;
};

// Fixed-lane dot product q . k over headDim. q is the query row already converted to AccT
// (contiguous); k is a key row with element stride kStride. Each lane l sums the terms
// d = l (mod kDotLanes) in ascending d and the lanes are combined in one fixed tree, so the
// result does not depend on which loop below ran: a key row read from the contiguous current
// window and the same row read back from a strided cache produce bit-identical logits. That
// keeps a multi-row window bit-identical to the chained single-row decode. The lane loop is
// the vector body (8 FP32 lanes = one AVX2 register).
constexpr int kDotLanes = 8;
template <typename AccT, typename T>
static inline AccT laneDot(const AccT* q, const T* k, LongType kStride, LongType n) {
  AccT part[kDotLanes];
  for (int l = 0; l < kDotLanes; ++l) part[l] = static_cast<AccT>(0);
  const LongType full = n - n % kDotLanes;
  if (kStride == 1) {
    for (LongType d = 0; d < full; d += kDotLanes) {
      PRAGMA_OMP_SIMD
      for (int l = 0; l < kDotLanes; ++l) {
        part[l] += q[d + l] * static_cast<AccT>(k[d + l]);
      }
    }
  } else {
    for (LongType d = 0; d < full; d += kDotLanes) {
      PRAGMA_OMP_SIMD
      for (int l = 0; l < kDotLanes; ++l) {
        part[l] += q[d + l] * static_cast<AccT>(k[(d + l) * kStride]);
      }
    }
  }
  for (LongType d = full; d < n; ++d) {
    part[d - full] += q[d] * static_cast<AccT>(k[d * kStride]);
  }
  return ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
}

// acc[d] += weight * v[d * vStride]. Every acc element keeps its own ascending-t sum, so
// vectorizing over d never reorders a sum: the contiguous and strided loops give identical bits.
template <typename AccT, typename T>
static inline void axpyRow(AccT* acc, AccT weight, const T* v, LongType vStride, LongType n) {
  if (vStride == 1) {
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) acc[d] += weight * static_cast<AccT>(v[d]);
  } else {
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) acc[d] += weight * static_cast<AccT>(v[d * vStride]);
  }
}

// Per-row BSHD attention on the host: one (batch, query row, head) per work item. Mirrors the
// CUDA fusedGQADecodeKernel / fusedGQAAttentionWithScores4DKernel contract row for row, so a
// multi-row target window and the chained single-token decode share one reduction path (window
// row qi computes exactly what the decode at cache_position + qi computes). With an admitted
// current window (currentKeyWindow/currentValueWindow [batch, currentSeq, kvHeads, headDim] plus
// the cache_position scalar) query row qi sits at cache row currentStart + qi, rows
// [currentStart, currentStart + currentSeq) are read from the window, and only the written
// prefix [0, min(currentStart + currentSeq, seqKV)) is attended (further capped at
// currentStart + qi + 1 when causal), whatever the bias holds. Without a window the query rows
// are right-aligned to the end of the cache and the bias alone masks. The bias (query dtype) is
// read through fusedGQADecodeCuda's broadcast-safe [batch, head, query, key] strides: rank 0-4,
// size-1 dims read with stride zero. Logits, softmax state and the output accumulator use the
// CUDA kernels' AccT; an excluded logit (-inf, from the bound or the bias) weighs exactly 0, so
// a fully excluded row yields zero scores and a zero output, like the CUDA kernels.
template <typename T>
static void cpuDecode4D_(NDArray* query, NDArray* key, NDArray* value,
                         NDArray* output, double scale, bool isCausal,
                         NDArray* attentionBias,
                         NDArray* attentionScores,
                         NDArray* attentionLogits,
                         NDArray* currentKeyWindow,
                         NDArray* currentValueWindow,
                         const void* currentKvPosition) {
  using AccT = typename HostAttentionAcc<T>::type;
  const LongType batch = query->sizeAt(0);
  const LongType seqQ = query->sizeAt(1);
  const LongType numHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  const LongType seqLenKV = key->sizeAt(1);
  const LongType numKvHeads = key->sizeAt(2);
  const LongType headsPerKvHead = numHeads / numKvHeads;

  // Host builds hand the op's INT64 cache_position host buffer through dspBufferConst.
  const LongType currentSeq =
      currentKeyWindow != nullptr ? currentKeyWindow->sizeAt(1) : 0;
  const bool hasCurrentWindow = currentKeyWindow != nullptr && currentValueWindow != nullptr
                                && currentKvPosition != nullptr && currentSeq > 0;
  const LongType currentStart =
      hasCurrentWindow ? *reinterpret_cast<const LongType*>(currentKvPosition) : -1;
  const bool validCurrentWindow =
      hasCurrentWindow && currentStart >= 0 && currentStart < seqLenKV;
  const T* curKBuf = validCurrentWindow ? currentKeyWindow->bufferAsT<T>() : nullptr;
  const T* curVBuf = validCurrentWindow ? currentValueWindow->bufferAsT<T>() : nullptr;
  const LongType cK0 = validCurrentWindow ? currentKeyWindow->strideAt(0) : 0;
  const LongType cK1 = validCurrentWindow ? currentKeyWindow->strideAt(1) : 0;
  const LongType cK2 = validCurrentWindow ? currentKeyWindow->strideAt(2) : 0;
  const LongType cK3 = validCurrentWindow ? currentKeyWindow->strideAt(3) : 0;
  const LongType cV0 = validCurrentWindow ? currentValueWindow->strideAt(0) : 0;
  const LongType cV1 = validCurrentWindow ? currentValueWindow->strideAt(1) : 0;
  const LongType cV2 = validCurrentWindow ? currentValueWindow->strideAt(2) : 0;
  const LongType cV3 = validCurrentWindow ? currentValueWindow->strideAt(3) : 0;

  // Same bounds as the CUDA kernels: right-aligned query rows without a window, anchored at
  // cache_position with one.
  const LongType causalOffset = seqLenKV > seqQ ? seqLenKV - seqQ : 0;
  const LongType writtenKV = validCurrentWindow
      ? sd::math::sd_min<LongType>(currentStart + currentSeq, seqLenKV)
      : seqLenKV;

  const T* qBuf = query->bufferAsT<T>();
  const T* kBuf = key->bufferAsT<T>();
  const T* vBuf = value->bufferAsT<T>();
  T* outBuf = output->bufferAsT<T>();

  // The caller admits only query-dtype scores/logits/bias (forward4D casts a bias first).
  T* scoresBuf = (attentionScores != nullptr && !attentionScores->isEmpty())
                     ? attentionScores->bufferAsT<T>() : nullptr;
  T* logitsBuf = (attentionLogits != nullptr && !attentionLogits->isEmpty())
                     ? attentionLogits->bufferAsT<T>() : nullptr;
  const T* biasBuf = (attentionBias != nullptr && !attentionBias->isEmpty())
                       ? attentionBias->bufferAsT<T>() : nullptr;

  const LongType qS0 = query->strideAt(0);
  const LongType qS1 = query->strideAt(1);
  const LongType qS2 = query->strideAt(2);
  const LongType qS3 = query->strideAt(3);
  const LongType kS0 = key->strideAt(0);
  const LongType kS1 = key->strideAt(1);
  const LongType kS2 = key->strideAt(2);
  const LongType kS3 = key->strideAt(3);
  const LongType vS0 = value->strideAt(0);
  const LongType vS1 = value->strideAt(1);
  const LongType vS2 = value->strideAt(2);
  const LongType vS3 = value->strideAt(3);
  const LongType oS0 = output->strideAt(0);
  const LongType oS1 = output->strideAt(1);
  const LongType oS2 = output->strideAt(2);
  const LongType oS3 = output->strideAt(3);

  // Scores/logits are [batch, numHeads, seqQ, seqKV].
  LongType scoreS0 = 0, scoreS1 = 0, scoreS2 = 0, scoreS3 = 0;
  if (scoresBuf != nullptr) {
    scoreS0 = attentionScores->strideAt(0);
    scoreS1 = attentionScores->strideAt(1);
    scoreS2 = attentionScores->strideAt(2);
    scoreS3 = attentionScores->strideAt(3);
  }
  LongType logitsS0 = 0, logitsS1 = 0, logitsS2 = 0, logitsS3 = 0;
  if (logitsBuf != nullptr) {
    logitsS0 = attentionLogits->strideAt(0);
    logitsS1 = attentionLogits->strideAt(1);
    logitsS2 = attentionLogits->strideAt(2);
    logitsS3 = attentionLogits->strideAt(3);
  }

  // fusedGQADecodeCuda's bias normalization: logical [batch, head, query, key] strides, zero on
  // size-1 dims, so a broadcast bias never reads past its storage.
  LongType biasS0 = 0, biasS1 = 0, biasS2 = 0, biasS3 = 0;
  if (biasBuf != nullptr) {
    const int biasRank = attentionBias->rankOf();
    if (biasRank == 4) {
      biasS0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS1 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
      biasS2 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
      biasS3 = attentionBias->sizeAt(3) > 1 ? attentionBias->strideAt(3) : 0;
    } else if (biasRank == 3) {
      biasS0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS2 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
      biasS3 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
    } else if (biasRank == 2) {
      biasS2 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS3 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
    } else {
      biasS3 = attentionBias->lengthOf() > 1 ? attentionBias->strideAt(0) : 0;
    }
  }

  const AccT masked = -DataTypeUtils::infOrMax<AccT>();
  const AccT scaleAcc = static_cast<AccT>(scale);
  const LongType rowsPerBatch = seqQ * numHeads;
  int numeratorExponent = 0;
  std::frexp(static_cast<AccT>(seqLenKV), &numeratorExponent);
  const AccT numeratorScale = std::ldexp(static_cast<AccT>(1), -numeratorExponent);

  // One (batch, query row, head) per iteration; every row writes disjoint output/score/logit rows.
  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> weights(static_cast<size_t>(seqLenKV > 0 ? seqLenKV : 0));
    std::vector<AccT> acc(static_cast<size_t>(headDim > 0 ? headDim : 0));
    std::vector<AccT> qRow(static_cast<size_t>(headDim > 0 ? headDim : 0));
    for (auto row = start; row < stop; row += increment) {
      const LongType b = row / rowsPerBatch;
      const LongType qi = (row % rowsPerBatch) / numHeads;
      const LongType h = row % numHeads;
      const LongType kvHead = h / headsPerKvHead;
      const LongType queryPosition = validCurrentWindow ? currentStart + qi : qi + causalOffset;
      const LongType boundKV = isCausal
          ? sd::math::sd_min<LongType>(queryPosition + 1, writtenKV)
          : writtenKV;
      const LongType maxKV = boundKV > 0 ? boundKV : 0;
      const T* q = qBuf + b * qS0 + qi * qS1 + h * qS2;
      T* logitsRow = logitsBuf != nullptr
          ? logitsBuf + b * logitsS0 + h * logitsS1 + qi * logitsS2 : nullptr;
      T* scoresRow = scoresBuf != nullptr
          ? scoresBuf + b * scoreS0 + h * scoreS1 + qi * scoreS2 : nullptr;
      const T* biasRow = biasBuf != nullptr
          ? biasBuf + b * biasS0 + h * biasS1 + qi * biasS2 : nullptr;
      AccT* w = weights.data();
      AccT* a = acc.data();
      AccT* qa = qRow.data();

      // The query row is converted to AccT once per row instead of once per key.
      if (qS3 == 1) {
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < headDim; ++d) qa[d] = static_cast<AccT>(q[d]);
      } else {
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < headDim; ++d) qa[d] = static_cast<AccT>(q[d * qS3]);
      }

      AccT maxLogit = masked;
      for (LongType t = 0; t < maxKV; ++t) {
        const LongType currentIndex = t - currentStart;
        const bool useCurrent =
            validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
        const T* k = useCurrent ? curKBuf + b * cK0 + currentIndex * cK1 + kvHead * cK2
                                : kBuf + b * kS0 + t * kS1 + kvHead * kS2;
        AccT logit = laneDot<AccT, T>(qa, k, useCurrent ? cK3 : kS3, headDim) * scaleAcc;
        if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
        w[t] = logit;
        if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
        if (logit > maxLogit) maxLogit = logit;
      }

      // An excluded (-inf) logit has zero weight, so a fully excluded row yields zeros rather
      // than exp(-inf - -inf) = NaN.
      AccT sumExp = static_cast<AccT>(0);
      for (LongType t = 0; t < maxKV; ++t) {
        const AccT logit = w[t];
        const AccT e = logit == masked ? static_cast<AccT>(0) : std::exp(logit - maxLogit);
        w[t] = e;
        sumExp += e;
      }
      const AccT invSum = sumExp > static_cast<AccT>(0)
          ? static_cast<AccT>(1) / sumExp : static_cast<AccT>(0);

      // Context normalization must not depend on whether auxiliary outputs were requested.
      // Only the public scores are normalized here; PV keeps binary-scaled exponential weights.
      if (scoresRow != nullptr) {
        for (LongType t = 0; t < maxKV; ++t) scoresRow[t * scoreS3] = static_cast<T>(w[t] * invSum);
      }
      // Rows past the attended prefix get the masked logit and a zero score.
      for (LongType t = maxKV; t < seqLenKV; ++t) {
        if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(masked);
        if (scoresRow != nullptr) scoresRow[t * scoreS3] = static_cast<T>(0);
      }

      // Row-major over V: each output dim sums its terms in ascending t order.
      for (LongType d = 0; d < headDim; ++d) a[d] = static_cast<AccT>(0);
      for (LongType t = 0; t < maxKV; ++t) {
        const LongType currentIndex = t - currentStart;
        const bool useCurrent =
            validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
        const T* v = useCurrent ? curVBuf + b * cV0 + currentIndex * cV1 + kvHead * cV2
                                : vBuf + b * vS0 + t * vS1 + kvHead * vS2;
        axpyRow<AccT, T>(a, w[t] * numeratorScale, v, useCurrent ? cV3 : vS3, headDim);
      }
      T* out = outBuf + b * oS0 + qi * oS1 + h * oS2;
      const AccT outputScale = std::ldexp(invSum, numeratorExponent);
      if (oS3 == 1) {
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < headDim; ++d) out[d] = static_cast<T>(a[d] * outputScale);
      } else {
        for (LongType d = 0; d < headDim; ++d) out[d * oS3] = static_cast<T>(a[d] * outputScale);
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, batch * seqQ * numHeads);

  output->tickWriteHost();
  if (attentionScores != nullptr && !attentionScores->isEmpty()) attentionScores->tickWriteHost();
  if (attentionLogits != nullptr && !attentionLogits->isEmpty()) attentionLogits->tickWriteHost();
}

// Row softmax for the host workspace fallback. work is [rows..., seqQ, seqKV] (rank 3 or 4)
// holding scaled logits plus bias; query row qi is right-aligned to key qi + (seqKV - seqQ),
// exactly like fusedCausalMaskSoftmaxKernel. Causally excluded keys get the -inf logit (never a
// finite -1e9 stand-in), every -inf logit weighs exactly 0, and a fully excluded row yields zero
// scores - the CUDA kernels' result. logitsOut (same logical shape as work, may be null)
// receives the masked logits. Softmax state is AccT, so HALF/BFLOAT16 never exponentiate in
// their own range.
template <typename T>
static void cpuMaskedRowSoftmax_(NDArray* work, NDArray* logitsOut, bool isCausal,
                                 NDArray* weights = nullptr, NDArray* inverseSums = nullptr) {
  using AccT = typename HostAttentionAcc<T>::type;
  const int rank = work->rankOf();
  const LongType seqQ = work->sizeAt(rank - 2);
  const LongType seqKV = work->sizeAt(rank - 1);
  const LongType rows = seqKV > 0 ? work->lengthOf() / seqKV : 0;
  if (rows == 0 || seqQ == 0) return;
  const LongType causalOffset = seqKV > seqQ ? seqKV - seqQ : 0;

  std::vector<LongType> rowShape(static_cast<size_t>(rank - 1));
  std::vector<LongType> workStrides(static_cast<size_t>(rank - 1));
  std::vector<LongType> logitStrides(static_cast<size_t>(rank - 1), 0);
  std::vector<LongType> weightStrides(static_cast<size_t>(rank - 1), 0);
  std::vector<LongType> inverseStrides(static_cast<size_t>(rank - 1), 0);
  for (int d = 0; d < rank - 1; ++d) {
    rowShape[static_cast<size_t>(d)] = work->sizeAt(d);
    workStrides[static_cast<size_t>(d)] = work->strideAt(d);
    if (logitsOut != nullptr) logitStrides[static_cast<size_t>(d)] = logitsOut->strideAt(d);
    if (weights != nullptr) weightStrides[static_cast<size_t>(d)] = weights->strideAt(d);
    if (inverseSums != nullptr) inverseStrides[static_cast<size_t>(d)] = inverseSums->strideAt(d);
  }
  const LongType workKeyStride = work->strideAt(rank - 1);
  const LongType logitKeyStride = logitsOut != nullptr ? logitsOut->strideAt(rank - 1) : 0;
  work->syncToHost();
  T* workBuf = work->bufferAsT<T>();
  T* logitBuf = logitsOut != nullptr ? logitsOut->bufferAsT<T>() : nullptr;
  AccT* weightBuf = weights != nullptr ? weights->bufferAsT<AccT>() : nullptr;
  AccT* inverseBuf = inverseSums != nullptr ? inverseSums->bufferAsT<AccT>() : nullptr;
  const LongType weightKeyStride = weights != nullptr ? weights->strideAt(rank - 1) : 0;
  int numeratorExponent = 0;
  std::frexp(static_cast<AccT>(seqKV), &numeratorExponent);
  const AccT numeratorScale = std::ldexp(static_cast<AccT>(1), -numeratorExponent);
  const AccT masked = -DataTypeUtils::infOrMax<AccT>();
  DSP_DIAG(BACKEND, "CPU_ATTENTION_ROW_MATH storage=%d rows=%lld keys=%lld scaledPv=%d logits=%d",
           static_cast<int>(work->dataType()), static_cast<long long>(rows),
           static_cast<long long>(seqKV), weights != nullptr ? 1 : 0, logitsOut != nullptr ? 1 : 0);

  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> vals(static_cast<size_t>(seqKV));
    for (auto row = start; row < stop; row += increment) {
      LongType rem = row;
      LongType workOffset = 0, logitOffset = 0, weightOffset = 0, inverseOffset = 0;
      for (int d = rank - 2; d >= 0; --d) {
        const LongType coord = rem % rowShape[static_cast<size_t>(d)];
        rem /= rowShape[static_cast<size_t>(d)];
        workOffset += coord * workStrides[static_cast<size_t>(d)];
        logitOffset += coord * logitStrides[static_cast<size_t>(d)];
        weightOffset += coord * weightStrides[static_cast<size_t>(d)];
        inverseOffset += coord * inverseStrides[static_cast<size_t>(d)];
      }
      const LongType queryIdx = row % seqQ;
      const LongType maxKV = isCausal
          ? sd::math::sd_min<LongType>(queryIdx + causalOffset + 1, seqKV) : seqKV;
      T* x = workBuf + workOffset;
      AccT* v = vals.data();
      AccT rowMax = masked;
      for (LongType j = 0; j < seqKV; ++j) {
        const AccT val = j < maxKV ? static_cast<AccT>(x[j * workKeyStride]) : masked;
        v[j] = val;
        if (val > rowMax) rowMax = val;
      }
      if (logitBuf != nullptr) {
        T* l = logitBuf + logitOffset;
        for (LongType j = 0; j < seqKV; ++j) l[j * logitKeyStride] = static_cast<T>(v[j]);
      }
      AccT sum = static_cast<AccT>(0);
      for (LongType j = 0; j < seqKV; ++j) {
        const AccT e = v[j] == masked ? static_cast<AccT>(0) : std::exp(v[j] - rowMax);
        v[j] = e;
        sum += e;
      }
      const AccT invSum = sum > static_cast<AccT>(0) ? static_cast<AccT>(1) / sum : static_cast<AccT>(0);
      if (inverseBuf != nullptr) inverseBuf[inverseOffset] = std::ldexp(invSum, numeratorExponent);
      if (row == 0) {
        DSP_DIAG(VERIFY, "CPU_ATTENTION_ROW_STATE storage=%d max=%.17g sum=%.17g inv=%.17g scoreCast=%.17g",
                 static_cast<int>(work->dataType()), static_cast<double>(rowMax),
                 static_cast<double>(sum), static_cast<double>(invSum),
                 static_cast<double>(static_cast<T>(invSum)));
      }
      for (LongType j = 0; j < seqKV; ++j) {
        if (weightBuf != nullptr) weightBuf[weightOffset + j * weightKeyStride] = v[j] * numeratorScale;
        // A separate score output retains its normalized storage contract. Output-only
        // attention can reuse work for the unnormalized numerator when T is already AccT.
        if (weights != work) x[j * workKeyStride] = static_cast<T>(v[j] * invSum);
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, rows);
  work->tickWriteHost();
  if (logitsOut != nullptr) logitsOut->tickWriteHost();
  if (weights != nullptr && weights != work) weights->tickWriteHost();
  if (inverseSums != nullptr) inverseSums->tickWriteHost();
}
BUILD_SINGLE_TEMPLATE(void cpuMaskedRowSoftmax_,
                      (NDArray*, NDArray*, bool, NDArray*, NDArray*), SD_FLOAT_TYPES);

// Keep exp/log-sum state and the PV numerator in the framework accumulator type until
// final row normalization. Binary-scaling the exponential weights below 1/keyCount bounds
// the numerator even for values near AccT's limit, without prematurely rounding 1/sum.
// All scratch is plan-scoped reusable workspace, and the ordinary GEMM path is retained.
template <typename T>
static void cpuAttentionFromLogits_(NDArray* work, NDArray* values, NDArray*& result,
                                    NDArray* logitsOut, bool isCausal, bool wantScores,
                                    AttentionWorkspace* workspace, LaunchContext* context) {
  using AccT = typename HostAttentionAcc<T>::type;
  const auto accType = DataTypeUtils::fromT<AccT>();
  const std::vector<LongType> scoresShape(work->shapeOf(), work->shapeOf() + work->rankOf());
  std::vector<LongType> rowShape = scoresShape;
  rowShape.back() = 1;
  std::vector<LongType> outShape = scoresShape;
  outShape.back() = values->sizeAt(-1);
  result = workspace->getBuffer("forward4d_outAcc", outShape, accType, context);
  if (work->isEmpty()) {
    result->nullify();
    return;
  }

  NDArray* weights = !wantScores && work->dataType() == accType ? work
      : workspace->getBuffer("forward4d_expWeights", scoresShape, accType, context);
  NDArray* inverseSums = workspace->getBuffer("forward4d_inverseSums", rowShape, accType, context);
  cpuMaskedRowSoftmax_<T>(work, logitsOut, isCausal, weights, inverseSums);

  NDArray* valuesAcc = values;
  if (values->dataType() != accType) {
    std::vector<LongType> valueShape(values->shapeOf(), values->shapeOf() + values->rankOf());
    valuesAcc = workspace->getBuffer("forward4d_valuesAcc", valueShape, accType, context);
    valuesAcc->assign(values);
  }
  MmulHelper::matmul(weights, valuesAcc, result, false, false, 1.0, 0.0);
  result->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), inverseSums, result, false);
}
BUILD_SINGLE_TEMPLATE(void cpuAttentionFromLogits_,
                      (NDArray*, NDArray*, NDArray*&, NDArray*, bool, bool,
                       AttentionWorkspace*, LaunchContext*), SD_FLOAT_TYPES);

// A view of src with a unit axis inserted at `axis` (rank 3 -> rank 4). Inserting a size-1
// axis never needs a copy; the check keeps an output from silently landing in a temporary.
static NDArray* unitAxisView(NDArray* src, int axis) {
  std::vector<LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
  shape.insert(shape.begin() + axis, 1);
  NDArray* view = src->reshape(src->ordering(), shape, false);
  if (view->getDataBuffer() != src->getDataBuffer()) {
    delete view;
    THROW_EXCEPTION("FlashAttentionHelper: inserting a unit axis produced a copy instead of a view");
  }
  return view;
}

// Host twin of attentionMaskExclusionBiasCuda: in place on a query-dtype key mask of ANY layout,
// kept (non-zero) -> 0, masked (zero) -> -inf. bufferAsT() already carries the array offset.
// Only a buffer PROVEN gap-free by shape::strideDescendingCAscendingF (never ews()) is walked
// linearly - the map is per element, so storage order does not matter; every other layout
// (views, permutes, zero/broadcast or padded strides) goes linear -> coords -> strided offset.
template <typename T>
static void cpuMaskExclusionBias_(NDArray* buffer) {
  const LongType length = buffer->lengthOf();
  T* x = buffer->bufferAsT<T>();
  const T kept = static_cast<T>(0);
  const T excluded = -DataTypeUtils::infOrMax<T>();
  if (shape::strideDescendingCAscendingF(buffer->shapeInfo())) {
    auto func = PRAGMA_THREADS_FOR {
      for (auto linear = start; linear < stop; linear += increment) {
        x[linear] = x[linear] != kept ? kept : excluded;
      }
    };
    samediff::Threads::parallel_for(func, 0, length);
  } else {
    const int rank = buffer->rankOf();
    const LongType* shapeOf = buffer->shapeOf();
    const LongType* strides = buffer->stridesOf();
    auto func = PRAGMA_THREADS_FOR {
      LongType coords[SD_MAX_RANK];
      for (auto linear = start; linear < stop; linear += increment) {
        LongType offset;
        INDEX2COORDS(linear, rank, shapeOf, coords);
        COORDS2INDEX(rank, strides, coords, offset);
        x[offset] = x[offset] != kept ? kept : excluded;
      }
    };
    samediff::Threads::parallel_for(func, 0, length);
  }
  buffer->tickWriteHost();
}

// A view of a persistent (c-contiguous) workspace buffer with another shape of the same length.
// The view object is owned by `views`; it never owns storage, so dropping it cannot free memory
// a captured kernel still addresses.
static NDArray* workspaceView(NDArray* contiguous, const std::vector<LongType>& shape,
                              std::vector<std::unique_ptr<NDArray>>& views) {
  std::vector<LongType> viewShape(shape);
  NDArray* view = contiguous->reshape('c', viewShape, false);
  if (view->getDataBuffer() != contiguous->getDataBuffer()) {
    delete view;
    THROW_EXCEPTION("FlashAttentionHelper: reshaping a workspace buffer produced a copy instead of a view");
  }
  views.emplace_back(view);
  return view;
}

// Value (key) mask -> additive exclusion bias in the query dtype, the one definition shared by
// the masked forward and the backward recompute. Zero = masked key (-inf), anything else = kept
// (0). The bias lives in the persistent workspace buffer `bufferKey` and is returned as a
// [batch, head, query, key] view: rank 1 [key] -> [1, 1, 1, key], rank 2 [batch, key] ->
// [batch, 1, 1, key], rank 3 [batch, query, key] -> [batch, 1, query, key], rank 4 as is.
static NDArray* keyMaskExclusionBias4D(NDArray* valueMask, LongType seqKV, DataType qType, const char* bufferKey,
                                       LaunchContext* context, std::vector<std::unique_ptr<NDArray>>& views) {
  const int maskRank = valueMask->rankOf();
  REQUIRE_TRUE(maskRank >= 1 && maskRank <= 4 && valueMask->sizeAt(maskRank - 1) == seqKV, 0,
               "FlashAttentionHelper: the value mask (rank %i) must be rank 1-4 and end in the key length %lld",
               maskRank, (long long)seqKV);
  std::vector<LongType> shape(valueMask->shapeOf(), valueMask->shapeOf() + maskRank);
  NDArray* keyBias = AttentionWorkspace::getInstance()->getBuffer(bufferKey, shape, qType, context);
  keyBias->assign(valueMask);
  if (sd::graph::dspIsCudaBuild()) {
    attentionMaskExclusionBiasCuda(keyBias, context);
  } else {
    // Host execution; a non-host device build (Vulkan) syncs the host copy, as runHostRows does.
    NDArray::preparePrimaryUse({keyBias}, {keyBias});
    BUILD_SINGLE_SELECTOR(qType, cpuMaskExclusionBias_, (keyBias), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({keyBias}, {keyBias});
  }
  if (maskRank == 4) return keyBias;
  std::vector<LongType> s4 = {1, 1, 1, seqKV};
  if (maskRank == 3) s4 = {keyBias->sizeAt(0), 1, keyBias->sizeAt(1), seqKV};
  if (maskRank == 2) s4 = {keyBias->sizeAt(0), 1, 1, seqKV};
  return workspaceView(keyBias, s4, views);
}

// Inverted-dropout factor of a kept weight for DROP probability p: 1 / (1 - p); p >= 1 drops
// everything, so the factor is 0 (never 1 / 0).
static inline double keptWeightScale(double dropProbability) {
  return dropProbability < 1.0 ? 1.0 / (1.0 - dropProbability) : 0.0;
}

// Host twin of boundedWeightedValueSumCuda: output [batch, seqQ, heads, headDim] =
// weights [batch, heads, seqQ, seqKV] @ V over exactly cpuDecode4D_'s bound (written prefix,
// causal cap, window rows from the current V window). Rows past the bound are never read.
template <typename T>
static void cpuBoundedWeightedValueSum4D_(NDArray* weights, NDArray* value, NDArray* output, bool isCausal,
                                          NDArray* currentValueWindow, const void* currentKvPosition) {
  using AccT = typename HostAttentionAcc<T>::type;
  const LongType batch = output->sizeAt(0);
  const LongType seqQ = output->sizeAt(1);
  const LongType numHeads = output->sizeAt(2);
  const LongType headDim = output->sizeAt(3);
  const LongType seqLenKV = value->sizeAt(1);
  const LongType numKvHeads = value->sizeAt(2);
  const LongType headsPerKvHead = numHeads / numKvHeads;

  const LongType currentSeq = currentValueWindow != nullptr ? currentValueWindow->sizeAt(1) : 0;
  const bool hasCurrentWindow = currentValueWindow != nullptr && currentKvPosition != nullptr && currentSeq > 0;
  const LongType currentStart = hasCurrentWindow ? *reinterpret_cast<const LongType*>(currentKvPosition) : -1;
  const bool validCurrentWindow = hasCurrentWindow && currentStart >= 0 && currentStart < seqLenKV;
  const LongType causalOffset = seqLenKV > seqQ ? seqLenKV - seqQ : 0;
  const LongType writtenKV = validCurrentWindow
      ? sd::math::sd_min<LongType>(currentStart + currentSeq, seqLenKV) : seqLenKV;

  const T* wBuf = weights->bufferAsT<T>();
  const T* vBuf = value->bufferAsT<T>();
  const T* curVBuf = validCurrentWindow ? currentValueWindow->bufferAsT<T>() : nullptr;
  T* outBuf = output->bufferAsT<T>();
  const LongType w0 = weights->strideAt(0), w1 = weights->strideAt(1), w2 = weights->strideAt(2),
                 w3 = weights->strideAt(3);
  const LongType vS0 = value->strideAt(0), vS1 = value->strideAt(1), vS2 = value->strideAt(2),
                 vS3 = value->strideAt(3);
  const LongType cV0 = validCurrentWindow ? currentValueWindow->strideAt(0) : 0;
  const LongType cV1 = validCurrentWindow ? currentValueWindow->strideAt(1) : 0;
  const LongType cV2 = validCurrentWindow ? currentValueWindow->strideAt(2) : 0;
  const LongType cV3 = validCurrentWindow ? currentValueWindow->strideAt(3) : 0;
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2),
                 oS3 = output->strideAt(3);
  const LongType rowsPerBatch = seqQ * numHeads;

  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> acc(static_cast<size_t>(headDim > 0 ? headDim : 0));
    for (auto row = start; row < stop; row += increment) {
      const LongType b = row / rowsPerBatch;
      const LongType qi = (row % rowsPerBatch) / numHeads;
      const LongType h = row % numHeads;
      const LongType kvHead = h / headsPerKvHead;
      const LongType queryPosition = validCurrentWindow ? currentStart + qi : qi + causalOffset;
      const LongType boundKV = isCausal ? sd::math::sd_min<LongType>(queryPosition + 1, writtenKV) : writtenKV;
      const LongType maxKV = boundKV > 0 ? boundKV : 0;
      const T* wRow = wBuf + b * w0 + h * w1 + qi * w2;
      AccT* a = acc.data();
      for (LongType d = 0; d < headDim; ++d) a[d] = static_cast<AccT>(0);
      for (LongType t = 0; t < maxKV; ++t) {
        const LongType currentIndex = t - currentStart;
        const bool useCurrent = validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
        const T* v = useCurrent ? curVBuf + b * cV0 + currentIndex * cV1 + kvHead * cV2
                                : vBuf + b * vS0 + t * vS1 + kvHead * vS2;
        axpyRow<AccT, T>(a, static_cast<AccT>(wRow[t * w3]), v, useCurrent ? cV3 : vS3, headDim);
      }
      T* out = outBuf + b * oS0 + qi * oS1 + h * oS2;
      for (LongType d = 0; d < headDim; ++d) out[d * oS3] = static_cast<T>(a[d]);
    }
  };
  samediff::Threads::parallel_tad(func, 0, batch * seqQ * numHeads);
  output->tickWriteHost();
}

}  // namespace

//////////////////////////////////////////////////////////////////////////////
// KVCache Implementation
//////////////////////////////////////////////////////////////////////////////

KVCache::KVCache(LongType maxSeqLen, LongType numKvHeads, LongType headDim,
                 LongType batchSize, DataType dtype)
    : maxSeqLen_(maxSeqLen), numKvHeads_(numKvHeads), headDim_(headDim),
      batchSize_(batchSize), currentLength_(0), dtype_(dtype) {

  std::vector<LongType> cacheShape = {batchSize, maxSeqLen, numKvHeads, headDim};
  keyCache_ = new NDArray('c', cacheShape, dtype);
  valueCache_ = new NDArray('c', cacheShape, dtype);
  keyCache_->nullify();
  valueCache_->nullify();
}

KVCache::~KVCache() {
  delete keyCache_;
  delete valueCache_;
}

void KVCache::update(NDArray* newKeys, NDArray* newValues, LongType position) {
  auto newSeqLen = newKeys->sizeAt(1);
  if (position + newSeqLen > maxSeqLen_) {
    THROW_EXCEPTION("KVCache: Cannot update beyond maximum sequence length");
  }

  auto keyCacheSlice = (*keyCache_)({0, batchSize_, position, position + newSeqLen, 0, numKvHeads_, 0, headDim_});
  auto valueCacheSlice = (*valueCache_)({0, batchSize_, position, position + newSeqLen, 0, numKvHeads_, 0, headDim_});
  keyCacheSlice->assign(newKeys);
  valueCacheSlice->assign(newValues);
  delete keyCacheSlice;
  delete valueCacheSlice;

  currentLength_ = std::max(currentLength_, position + newSeqLen);
}

NDArray* KVCache::getKeys(LongType seqLen) {
  if (seqLen == 0 || seqLen > currentLength_) seqLen = currentLength_;
  if (seqLen == maxSeqLen_) return keyCache_;
  return (*keyCache_)({0, batchSize_, 0, seqLen, 0, numKvHeads_, 0, headDim_});
}

NDArray* KVCache::getValues(LongType seqLen) {
  if (seqLen == 0 || seqLen > currentLength_) seqLen = currentLength_;
  if (seqLen == maxSeqLen_) return valueCache_;
  return (*valueCache_)({0, batchSize_, 0, seqLen, 0, numKvHeads_, 0, headDim_});
}

void KVCache::clear() {
  keyCache_->nullify();
  valueCache_->nullify();
  currentLength_ = 0;
}

void KVCache::reset() { clear(); }

//////////////////////////////////////////////////////////////////////////////
// Flash Attention Forward - Supports both 3D and 4D inputs
// 3D: [batch, seqLen, dim] - single head attention
// 4D: [batch, seqLen, numHeads, headDim] - multi-head attention
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forward(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  auto rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::forward: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank, 0,
               "FlashAttentionHelper::forward: query, key, value must have same rank");

  if (rank == 3) {
    forward3D(query, key, value, output, config, softmaxLse, attentionScores, attentionLogits, context,
              attentionBias);
  } else {
    forward4D(query, key, value, output, config, softmaxLse, attentionScores, attentionLogits, context,
              attentionBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Attention with a key mask, a query mask, an additive bias and/or dropout, with or without an
// in-place KV cache. See the header for the contract. Every step runs the same buffers through
// the CUDA kernels or their host twins, so CPU and CUDA share one definition:
//   1. key mask -> additive exclusion bias (0 kept / -inf masked), added to the user bias;
//   2. forward4D: logits = scale * Q K^T + bias, causal (right-aligned) and in-place prefix
//      exclusion, row softmax with a fully excluded row giving P = 0;
//   3. training dropout with DROP probability p: binary keep mask M (keep probability 1 - p),
//      Pd = P * M / (1 - p), output = Pd @ V over the same bound; otherwise M = 1;
//   4. the query mask multiplies the returned weights.
// The INT8 in-place KV route (forwardMaskedQuantised) runs the very same steps; only step 2's
// kernel is the fused quantised decode and step 3 re-sums over the dequantized value cache.
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forwardMasked(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias) {
  forwardMaskedImpl(query, key, value, output, config, queryMask, valueMask, dropout, training, dropoutRng,
                    attentionScores, attentionLogits, dropoutMask, context, attentionBias, nullptr);
}

void FlashAttentionHelper::forwardMaskedQuantised(
    NDArray* query, const QuantisedKv& kv,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias) {
  REQUIRE_TRUE(kv.keyCache != nullptr && kv.valueCache != nullptr, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: both INT8 caches are required");
  REQUIRE_TRUE(kv.keyCache->dataType() == DataType::INT8 && kv.valueCache->dataType() == DataType::INT8, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the key/value caches must be INT8, got %i and %i",
               static_cast<int>(kv.keyCache->dataType()), static_cast<int>(kv.valueCache->dataType()));
  REQUIRE_TRUE((kv.keyScaleCache == nullptr) == (kv.valueScaleCache == nullptr), 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the key and value scale caches must both be set "
               "(separate scales) or both be null (row-inline)");
  REQUIRE_TRUE(query->rankOf() == 4 && query->sizeAt(1) == 1, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache supports rank-4 single-token decode "
               "only ([batch, 1, heads, headDim]), got rank %i",
               query->rankOf());
  forwardMaskedImpl(query, kv.keyCache, kv.valueCache, output, config, queryMask, valueMask, dropout, training,
                    dropoutRng, attentionScores, attentionLogits, dropoutMask, context, attentionBias, &kv);
}

void FlashAttentionHelper::forwardMaskedImpl(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias, const QuantisedKv* quantised) {
  const int rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::forwardMasked: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank && output->rankOf() == rank, 0,
               "FlashAttentionHelper::forwardMasked: query, key, value and output must all be rank %i", rank);
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "FlashAttentionHelper::forwardMasked: the dropout (drop) probability must be in [0, 1], got %f",
               dropout);
  const bool hasWindow = config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr
                         || config.currentKvPosition != nullptr;
  REQUIRE_TRUE(!hasWindow
                   || (config.currentKeyWindow != nullptr && config.currentValueWindow != nullptr
                       && config.currentKvPosition != nullptr && config.currentKeyWindow->rankOf() == rank
                       && config.currentValueWindow->rankOf() == rank),
               0, "FlashAttentionHelper::forwardMasked: an in-place KV call needs both current K/V windows (rank %i) "
                  "and cache_position",
               rank);
  const DataType qType = query->dataType();
  REQUIRE_TRUE(output->dataType() == qType, 0,
               "FlashAttentionHelper::forwardMasked: output dtype %i must equal the query dtype %i",
               static_cast<int>(output->dataType()), static_cast<int>(qType));
  const bool cudaBuild = sd::graph::dspIsCudaBuild();
  auto* workspace = AttentionWorkspace::getInstance();
  auto present = [](NDArray* a) { return a != nullptr && !a->isEmpty(); };
  // Every intermediate is a persistent workspace buffer (capture safety); the view objects in
  // `views` never own storage, so freeing them cannot race a kernel.
  std::vector<std::unique_ptr<NDArray>> views;
  auto own = [&](NDArray* view) -> NDArray* {
    views.emplace_back(view);
    return view;
  };
  auto inQueryType = [&](NDArray* src, const char* bufferKey) -> NDArray* {
    std::vector<LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
    if (shape.empty()) shape.push_back(1);
    NDArray* buf = workspace->getBuffer(bufferKey, shape, qType, context);
    buf->assign(src);
    return buf;
  };

  // 0. Rank 3 [batch, seq, features] is single-head attention: [batch, seq, 1, features] views of
  //    the inputs/outputs and [batch, 1, seqQ, seqKV] views of the auxiliary outputs, so rank 3
  //    and rank 4 run the very same kernels.
  NDArray* q4 = query;
  NDArray* k4 = key;
  NDArray* v4 = value;
  NDArray* out4 = output;
  Config config4 = config;
  if (rank == 3) {
    q4 = own(unitAxisView(query, 2));
    k4 = own(unitAxisView(key, 2));
    v4 = own(unitAxisView(value, 2));
    out4 = own(unitAxisView(output, 2));
    if (hasWindow) {
      config4.currentKeyWindow = own(unitAxisView(config.currentKeyWindow, 2));
      config4.currentValueWindow = own(unitAxisView(config.currentValueWindow, 2));
    }
  }
  const LongType batch = q4->sizeAt(0);
  const LongType seqQ = q4->sizeAt(1);
  const LongType numHeads = q4->sizeAt(2);
  const LongType seqKV = k4->sizeAt(1);
  const std::vector<LongType> auxShape = {batch, numHeads, seqQ, seqKV};
  const LongType auxLength = batch * numHeads * seqQ * seqKV;
  auto auxView = [&](NDArray* aux, const char* what) -> NDArray* {
    if (!present(aux)) return nullptr;
    REQUIRE_TRUE(aux->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::forwardMasked: %s has %lld elements, expected [batch, heads, seqQ, seqKV] = "
                 "%lld",
                 what, (long long)aux->lengthOf(), (long long)auxLength);
    if (aux->rankOf() == 3 && rank == 3) return own(unitAxisView(aux, 1));
    return aux;
  };
  NDArray* scores4 = auxView(attentionScores, "attentionScores");
  NDArray* logits4 = auxView(attentionLogits, "attentionLogits");
  NDArray* mask4 = auxView(dropoutMask, "dropoutMask");
  // Copy a [batch, heads, seqQ, seqKV] workspace result into a caller array of the same length
  // (a stride-aware, converting assign).
  auto writeTo = [&](NDArray* dst, NDArray* staged) {
    if (dst->isSameShape(staged)) {
      dst->assign(staged);
      return;
    }
    std::vector<LongType> dstShape(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
    dst->assign(workspaceView(staged, dstShape, views));
  };

  // 1. Key mask -> additive exclusion bias on [batch, head, query, key]; a user bias (rank 2 =
  //    [query, key], rank 3 = [batch, query, key], ONNX [..., key, query] flipped first) is added
  //    to it, so the mask applies on top of the bias, before the causal exclusion and softmax.
  NDArray* bias = present(attentionBias) ? attentionBias : nullptr;
  if (present(valueMask)) {
    NDArray* keyBias4 = keyMaskExclusionBias4D(valueMask, seqKV, qType, "masked_keyMaskBias", context, views);
    if (bias == nullptr) {
      bias = keyBias4;
    } else {
      std::unique_ptr<NDArray> swapped;
      NDArray* userBias = bias;
      const int br = userBias->rankOf();
      REQUIRE_TRUE(br <= 4, 0, "FlashAttentionHelper::forwardMasked: attention bias rank %i > 4", br);
      if (br >= 2 && seqQ != seqKV && userBias->sizeAt(br - 2) == seqKV && userBias->sizeAt(br - 1) == seqQ) {
        std::vector<LongType> perm(static_cast<size_t>(br));
        for (int i = 0; i < br; i++) perm[static_cast<size_t>(i)] = i;
        std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
        swapped.reset(userBias->permute(perm, false, false));
        userBias = swapped.get();
      }
      // forward4D reads only the leading seqKV key entries of a wider bias: combine exactly those.
      std::unique_ptr<NDArray> keyPrefix;
      if (br >= 1 && userBias->sizeAt(br - 1) > seqKV) {
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < br - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(userBias->sizeAt(d));
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(seqKV);
        keyPrefix.reset((*userBias)(sliceIdx, true));
        userBias = keyPrefix.get();
      }
      NDArray* userBiasQ = inQueryType(userBias, "masked_userBias");
      std::vector<LongType> s4 = {1, 1, 1, 1};
      if (br == 4) {
        s4 = {userBias->sizeAt(0), userBias->sizeAt(1), userBias->sizeAt(2), userBias->sizeAt(3)};
      } else if (br == 3) {
        s4 = {userBias->sizeAt(0), 1, userBias->sizeAt(1), userBias->sizeAt(2)};
      } else if (br == 2) {
        s4 = {1, 1, userBias->sizeAt(0), userBias->sizeAt(1)};
      } else if (br == 1) {
        s4 = {1, 1, 1, userBias->sizeAt(0)};
      }
      NDArray* userBias4 = workspaceView(userBiasQ, s4, views);
      std::vector<LongType> combinedShape(4);
      for (int d = 0; d < 4; d++) {
        const LongType a = userBias4->sizeAt(d);
        const LongType b = keyBias4->sizeAt(d);
        REQUIRE_TRUE(a == b || a == 1 || b == 1, 0,
                     "FlashAttentionHelper::forwardMasked: attention bias dim %i (%lld) does not broadcast with the "
                     "value mask (%lld)",
                     d, (long long)a, (long long)b);
        combinedShape[static_cast<size_t>(d)] = a > b ? a : b;
      }
      NDArray* combined = workspace->getBuffer("masked_combinedBias", combinedShape, qType, context);
      userBias4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), keyBias4, combined, false);
      bias = combined;
    }
  }

  // 1b. INT8 caches: the fused quantised decode reads the bias through its strides as
  //     [batch|1, heads|1, 1, key] in the query dtype. A user bias without a key mask has not
  //     been through step 1, so the ONNX [..., key, query] form is flipped here by a permuted view
  //     (no copy), and a bias of another dtype is converted into a persistent workspace buffer.
  std::unique_ptr<NDArray> quantBiasFlip;
  if (quantised != nullptr && bias != nullptr && bias == attentionBias) {
    const int br = bias->rankOf();
    if (br >= 2 && seqQ != seqKV && bias->sizeAt(br - 2) == seqKV && bias->sizeAt(br - 1) == seqQ) {
      std::vector<LongType> perm(static_cast<size_t>(br));
      for (int i = 0; i < br; i++) perm[static_cast<size_t>(i)] = i;
      std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
      quantBiasFlip.reset(bias->permute(perm, false, false));
      bias = quantBiasFlip.get();
    }
    if (bias->dataType() != qType) bias = inQueryType(bias, "masked_quantBias");
  }

  // 2. Attention through the shared 4D kernels. With training dropout the undropped weights land
  //    in a workspace buffer; the caller's scores receive the dropped weights in step 3.
  const bool applyDropout = training && dropout > 0.0;
  NDArray* kernelScores = scores4;
  if (applyDropout) kernelScores = workspace->getBuffer("masked_undropped", auxShape, qType, context);
  if (quantised == nullptr) {
    forward4D(q4, k4, v4, out4, config4, nullptr, kernelScores, logits4, context, bias);
  } else {
    // The fused quantised decode: logits = scale * Q dequant(K)^T + bias (a masked key's -inf
    // bias weighs exactly 0, a fully masked row gives zero weights and a zero output), bounded to
    // the written prefix by the current window, writing the output, the weights and the logits.
    // The scale follows forward4D's rule: config.scale, else 1/sqrt(headDim) in double.
    const double quantScale = config.scale > 0.0f
        ? static_cast<double>(config.scale)
        : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(q4->sizeAt(3)));
#if !(NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
      NOT_EXCLUDED(OP_dot_product_attention_v2))
    THROW_EXCEPTION("FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache helpers are excluded from this build");
#elif defined(__CUDACC__) || defined(SD_CUDA)
    fusedGQADecodeQuantisedCuda(q4, quantised->keyCache, quantised->keyScaleCache, quantised->valueCache,
                                quantised->valueScaleCache, out4, quantScale, context, bias,
                                config4.currentKeyWindow, config4.currentValueWindow, config.currentKvPosition,
                                kernelScores, logits4);
#else
    // Host execution; a non-host device build (Vulkan) syncs the host copies first.
    const std::vector<NDArray*> writes = {out4, kernelScores, logits4};
    const std::vector<NDArray*> reads = {q4, quantised->keyCache, quantised->keyScaleCache, quantised->valueCache,
                                         quantised->valueScaleCache, bias, config4.currentKeyWindow,
                                         config4.currentValueWindow};
    NDArray::preparePrimaryUse(writes, reads);
    ops::helpers::fusedGQADecodeQuantisedCpu(q4, quantised->keyCache, quantised->keyScaleCache,
                                             quantised->valueCache, quantised->valueScaleCache, out4, quantScale,
                                             bias, context, config4.currentKeyWindow, config4.currentValueWindow,
                                             config.currentKvPosition, kernelScores, logits4);
    NDArray::registerPrimaryUse(writes, reads);
#endif
  }

  // 3. Inverted dropout on the weights: keep probability 1 - p, kept weights scaled by 1 / (1 - p)
  //    (an excluded weight is 0 and stays 0), then the output re-summed from the dropped weights
  //    over exactly the forward's bound. ops::dropout fully writes a binary mask and an UNSCALED
  //    output (helpers/dropout.h contract) into these separate workspace buffers. The seed is the
  //    context generator's node state; the generator then advances by one step per draw
  //    (auxLength), which is what the Vulkan recorder's random-state binding replays.
  if (applyDropout) {
    NDArray* dropped = workspace->getBuffer("masked_dropped", auxShape, qType, context);
    NDArray* keepMask = workspace->getBuffer("masked_keepMask", auxShape, qType, context);
#if defined(SD_CUDA)
    // Read the node seed on the device and advance it on this stream: capturing a host
    // IArg would freeze the mask, and reading the latest host state would add a wait.
    ops::helpers::dropOutFunctorFromRng(context, kernelScores, dropped, keepMask, dropoutRng, 1.0 - dropout);
#else
    ops::dropout dropoutOp;
    const auto status = dropoutOp.execute({kernelScores}, {dropped, keepMask}, {1.0 - dropout},
                                          {dropoutRng.nodeState()}, {});
    REQUIRE_TRUE(status == Status::OK, 0, "FlashAttentionHelper::forwardMasked: dropout failed");
    dropoutRng.rewindH(static_cast<uint64_t>(auxLength));
#endif
    dropped->applyScalar(scalar::Multiply, keptWeightScale(dropout), dropped);

    NDArray* v = nullptr;
    if (quantised == nullptr) {
      v = v4->dataType() == qType ? v4 : inQueryType(v4, "masked_valueCast");
    } else {
      // INT8 value cache -> query dtype through the kv_cache_dequantize helper (separate FLOAT32
      // scales or row-inline [..., headDim + 4] rows), so the re-sum reads the same dequantized
      // rows the fused kernel used; the current window rows come from curV as in the kernel.
      const bool inlineScale = quantised->valueScaleCache == nullptr;
      const LongType valueDim = v4->sizeAt(3) - (inlineScale ? 4 : 0);
      const std::vector<LongType> valueShape = {v4->sizeAt(0), v4->sizeAt(1), v4->sizeAt(2), valueDim};
      v = workspace->getBuffer("masked_quantValue", valueShape, qType, context);
#if !(NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
      NOT_EXCLUDED(OP_dot_product_attention_v2))
      THROW_EXCEPTION("FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache helpers are excluded from this build");
#elif defined(__CUDACC__) || defined(SD_CUDA)
      ops::helpers::kvCacheDequantize(quantised->valueCache, quantised->valueScaleCache, v,
                                      static_cast<int>(ops::helpers::KVQuantFormat::INT8), context);
#else
      NDArray::preparePrimaryUse({v}, {quantised->valueCache, quantised->valueScaleCache});
      ops::helpers::kvCacheDequantize(quantised->valueCache, quantised->valueScaleCache, v,
                                      static_cast<int>(ops::helpers::KVQuantFormat::INT8), context);
      NDArray::registerPrimaryUse({v}, {quantised->valueCache, quantised->valueScaleCache});
#endif
    }
    NDArray* curV = nullptr;
    const void* position = nullptr;
    if (hasWindow) {
      curV = config4.currentValueWindow->dataType() == qType
          ? config4.currentValueWindow : inQueryType(config4.currentValueWindow, "masked_curVCast");
      position = config.currentKvPosition;
    }
    // The fused quantised decode has no causal cap (its single query row sits at the last written
    // position), so its bound is the written prefix alone; the float kernels honour isCausal.
    const bool boundCausal = quantised == nullptr && config.isCausal;
    if (cudaBuild) {
      boundedWeightedValueSumCuda(dropped, v, out4, boundCausal, context, curV, position);
    } else {
      std::vector<NDArray*> reads = {dropped, v};
      if (curV != nullptr) reads.push_back(curV);
      NDArray::preparePrimaryUse({out4}, reads);
      BUILD_SINGLE_SELECTOR(qType, cpuBoundedWeightedValueSum4D_, (dropped, v, out4, boundCausal, curV, position),
                            SD_FLOAT_TYPES);
      NDArray::registerPrimaryUse({out4}, reads);
    }
    if (scores4 != nullptr) writeTo(scores4, dropped);
    if (mask4 != nullptr) writeTo(mask4, keepMask);
  } else if (mask4 != nullptr) {
    // Inference (or p == 0): every weight is kept, so the keep mask is the identity.
    double one = 1.0;
    mask4->assign(one);
  }

  // 4. Query mask: scores *= mask over the keys, after the output (it never changes the output).
  //    Accepted: [batch, seqQ], [seqQ] or a scalar, with extra unit dims outside them.
  if (present(queryMask) && scores4 != nullptr) {
    NDArray* qm = inQueryType(queryMask, "masked_queryMask");
    std::vector<LongType> s(qm->shapeOf(), qm->shapeOf() + qm->rankOf());
    while (s.size() > 2 && s.back() == 1) s.pop_back();
    while (s.size() > 2 && s.front() == 1) s.erase(s.begin());
    REQUIRE_TRUE(s.size() <= 2, 0,
                 "FlashAttentionHelper::forwardMasked: the query mask (rank %i) must be [batch, seqQ], [seqQ] or a "
                 "scalar",
                 queryMask->rankOf());
    std::vector<LongType> qShape4 = {1, 1, 1, 1};
    if (s.size() == 2) {
      qShape4 = {s[0], 1, s[1], 1};
    } else if (s.size() == 1) {
      qShape4 = {1, 1, s[0], 1};
    }
    REQUIRE_TRUE((qShape4[0] == 1 || qShape4[0] == batch) && (qShape4[2] == 1 || qShape4[2] == seqQ), 0,
                 "FlashAttentionHelper::forwardMasked: the query mask [%lld, %lld] does not broadcast to [batch %lld, "
                 "seqQ %lld]",
                 (long long)qShape4[0], (long long)qShape4[2], (long long)batch, (long long)seqQ);
    NDArray* qmView = workspaceView(qm, qShape4, views);
    scores4->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), qmView, scores4, false);
  }
}

//////////////////////////////////////////////////////////////////////////////
// 3D Forward Implementation - [batch, seq, dim]
// OPTIMIZED: Uses workspace buffers, minimal allocations
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forward3D(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  // An in-place KV cache call (current window + cache_position) is single-head BSHD attention:
  // run it through forward4D on [batch, seq, 1, dim] views so the written-prefix/causal/window
  // contract is applied by the same kernels as rank 4. The rank-3 scores/logits
  // [batch, seqQ, seqKV] are the [batch, 1, seqQ, seqKV] head view; a rank-3 bias already reads
  // as [batch, query, key] there.
  if (config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr
      || config.currentKvPosition != nullptr) {
    REQUIRE_TRUE(config.currentKeyWindow != nullptr && config.currentValueWindow != nullptr
                     && config.currentKvPosition != nullptr
                     && config.currentKeyWindow->rankOf() == 3 && config.currentValueWindow->rankOf() == 3,
                 0, "FlashAttentionHelper::forward3D: an in-place KV call needs rank-3 current K/V windows "
                    "and cache_position");
    std::unique_ptr<NDArray> q4(unitAxisView(query, 2));
    std::unique_ptr<NDArray> k4(unitAxisView(key, 2));
    std::unique_ptr<NDArray> v4(unitAxisView(value, 2));
    std::unique_ptr<NDArray> out4(unitAxisView(output, 2));
    std::unique_ptr<NDArray> curK4(unitAxisView(config.currentKeyWindow, 2));
    std::unique_ptr<NDArray> curV4(unitAxisView(config.currentValueWindow, 2));
    auto auxView = [](NDArray* aux) -> NDArray* {
      if (aux == nullptr || aux->isEmpty()) return nullptr;
      return aux->rankOf() == 3 ? unitAxisView(aux, 1) : nullptr;
    };
    std::unique_ptr<NDArray> scores4(auxView(attentionScores));
    std::unique_ptr<NDArray> logits4(auxView(attentionLogits));
    REQUIRE_TRUE((attentionScores == nullptr || attentionScores->isEmpty() || scores4 != nullptr)
                     && (attentionLogits == nullptr || attentionLogits->isEmpty() || logits4 != nullptr),
                 0, "FlashAttentionHelper::forward3D: in-place KV scores/logits must be rank 3 [batch, seqQ, seqKV]");
    Config config4 = config;
    config4.currentKeyWindow = curK4.get();
    config4.currentValueWindow = curV4.get();
    forward4D(q4.get(), k4.get(), v4.get(), out4.get(), config4, softmaxLse, scores4.get(), logits4.get(),
              context, attentionBias);
    return;
  }

  auto batch = query->sizeAt(0);
  auto seqLenQ = query->sizeAt(1);
  auto dim = query->sizeAt(2);
  auto seqLenKV = key->sizeAt(1);

  // Compute scale in double to avoid float32 truncation of 1/sqrt(dim).
  // This is critical for DOUBLE inputs: 1/sqrt(3) in float32 loses ~1e-8 relative error.
  // The kernel receives scale as double and applies it as static_cast<T>(scale) inside.
  double scale = config.scale > 0.0f ? static_cast<double>(config.scale) : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(dim));

  if (sd::graph::dspIsCudaBuild()) {
    // Use fused CUDA kernel - now supports attention bias!
    // cuBLAS matmuls are only faster when we need intermediate score results
    bool supportedType = (query->dataType() == DataType::FLOAT32 ||
                          query->dataType() == DataType::DOUBLE ||
                          query->dataType() == DataType::HALF);
    bool needScores = (attentionScores != nullptr && !attentionScores->isEmpty());
    bool needLogits = (attentionLogits != nullptr && !attentionLogits->isEmpty());

    if (supportedType && !needScores && !needLogits) {
      // Use fast fused kernel - handles attention bias internally
      fusedAttentionCuda(query, key, value, output, scale, config.isCausal, context, attentionBias);
      if (softmaxLse != nullptr) {
        softmaxLse->nullify();
      }
      return;
    }
    // Fall through to cuBLAS path when scores are needed
  }

  // Get workspace for scores buffer - REUSED across calls
  auto workspace = AttentionWorkspace::getInstance();
  std::vector<LongType> scoresShape = {batch, seqLenQ, seqLenKV};

  // Determine which array to use for computation
  NDArray* logitsBuffer = nullptr;
  NDArray* workBuffer = nullptr;

  if (attentionLogits != nullptr && !attentionLogits->isEmpty()) {
    logitsBuffer = attentionLogits;
  }

  // The caller's scores array is the Q@K^T matmul destination only when it is PROVEN to be a
  // gap-free c-ordered [batch, seqQ, seqKV] buffer of the query type (never ews()): MmulHelper
  // writes a non-contiguous destination into a private temporary, which would leave the
  // caller's scores unwritten. Any other layout/dtype runs in the reusable workspace buffer and
  // is copied out with a stride-aware assign after the softmax.
  const bool wantScores = attentionScores != nullptr && !attentionScores->isEmpty();
  const bool scoresDirect = wantScores && attentionScores->ordering() == 'c'
      && shape::strideDescendingCAscendingF(attentionScores->shapeInfo())
      && attentionScores->dataType() == query->dataType()
      && attentionScores->rankOf() == 3 && attentionScores->sizeAt(0) == batch
      && attentionScores->sizeAt(1) == seqLenQ && attentionScores->sizeAt(2) == seqLenKV;
  if (scoresDirect) {
    workBuffer = attentionScores;
  } else {
    // Get reusable buffer from workspace - NO ALLOCATION if shape matches previous call
    workBuffer = workspace->getBuffer("forward3d_scores", scoresShape, query->dataType(), context);
  }

  // Batched matmul: Q @ K^T with scale -> [batch, seqQ, seqKV]
  MmulHelper::matmul(query, key, workBuffer, false, true, scale, 0.0);

  if (attentionBias != nullptr && !attentionBias->isEmpty()) {
    NDArray* biasForAdd = attentionBias;
    std::unique_ptr<NDArray> biasPermutedOwner;
    std::unique_ptr<NDArray> biasReshapedOwner;

    // Some ONNX exports provide additive attention bias as [..., seqKV, seqQ]
    // (source,target) instead of [..., seqQ, seqKV]. Normalize by swapping the
    // trailing dimensions when needed.
    if (seqLenQ != seqLenKV &&
        biasForAdd->rankOf() >= 2 &&
        biasForAdd->sizeAt(biasForAdd->rankOf() - 2) == seqLenKV &&
        biasForAdd->sizeAt(biasForAdd->rankOf() - 1) == seqLenQ) {
      std::vector<LongType> perm(static_cast<size_t>(biasForAdd->rankOf()));
      for (int i = 0; i < biasForAdd->rankOf(); i++) perm[static_cast<size_t>(i)] = i;
      std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
      biasPermutedOwner.reset(biasForAdd->permute(perm, false, false));
      biasForAdd = biasPermutedOwner.get();
    }

    // Common ONNX case for 3D attention bias: [batch,1,seqQ,seqKV] -> [batch,seqQ,seqKV]
    // MUST be a no-copy VIEW: this helper's kernels are captured into CUDA graphs and
    // replayed without re-running this host code. A reshape COPY freezes the bias at
    // capture-time content in a buffer that is freed after this call — replays keep
    // reading it while per-step mask updates land in the original buffer, silently
    // diverging decode from the first replayed step.
    if (biasForAdd->rankOf() == 4 && biasForAdd->sizeAt(1) == 1) {
      std::vector<LongType> biasShape3d = {biasForAdd->sizeAt(0), biasForAdd->sizeAt(2), biasForAdd->sizeAt(3)};
      biasReshapedOwner.reset(biasForAdd->reshape('c', biasShape3d, false));
      biasForAdd = biasReshapedOwner.get();
    }

    // A cache-sized key axis (wider than seqKV) is read through its leading seqKV entries, as
    // every other route does; the broadcast below needs the exact key extent. A sub-array VIEW
    // (no copy), for the capture-safety reason above.
    std::unique_ptr<NDArray> biasKeyPrefixOwner;
    const int addRank = biasForAdd->rankOf();
    if (addRank >= 1 && biasForAdd->sizeAt(addRank - 1) > seqLenKV) {
      std::vector<LongType> keyPrefix;
      for (int d = 0; d < addRank - 1; d++) {
        keyPrefix.push_back(0);
        keyPrefix.push_back(biasForAdd->sizeAt(d));
      }
      keyPrefix.push_back(0);
      keyPrefix.push_back(seqLenKV);
      biasKeyPrefixOwner.reset((*biasForAdd)(keyPrefix, true));
      biasForAdd = biasKeyPrefixOwner.get();
    }

    workBuffer->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasForAdd, workBuffer, false);
  }

  // Both row-softmax kernels address every array through its own strides, so the caller's
  // logits are written in place when they share the scores' shape and type; otherwise they are
  // staged in the workspace and assigned (a converting, stride-aware copy).
  const bool stageLogits = logitsBuffer != nullptr
      && (logitsBuffer->dataType() != workBuffer->dataType() || !logitsBuffer->isSameShape(workBuffer));
  NDArray* rowLogits = stageLogits
      ? workspace->getBuffer("forward3d_logits", scoresShape, workBuffer->dataType(), context)
      : logitsBuffer;
  if (sd::graph::dspIsCudaBuild()) {
    // Fused causal mask + softmax (single kernel instead of mask + softmax)
    fusedCausalMaskSoftmaxCuda(workBuffer, workBuffer, rowLogits, config.isCausal, context);
  } else {
    // Host: causal exclusion (-inf, never a finite -1e9), masked logits and the row softmax in
    // one pass with the CUDA kernels' semantics - a fully excluded row gives zero scores.
    BUILD_SINGLE_SELECTOR(workBuffer->dataType(), cpuMaskedRowSoftmax_,
                          (workBuffer, rowLogits, config.isCausal), SD_FLOAT_TYPES);
  }
  if (stageLogits) logitsBuffer->assign(rowLogits);
  if (wantScores && !scoresDirect) attentionScores->assign(workBuffer);

  // Batched matmul: scores @ V -> [batch, seqQ, dim]
  // IMPORTANT: Do NOT write directly to `output`. When the DSP allocator produces
  // a non-contiguous output buffer (e.g. a 1D oversized buffer reshaped in-place),
  // MmulHelper detects the non-contiguous stride layout and silently allocates a
  // fresh temporary array for the result, leaving the actual `output` buffer all-zeros.
  // Use a workspace buffer for the matmul and then assign back to guarantee that the
  // result always lands in the real output buffer regardless of its stride layout.
  // (Same fix pattern as onnx_multi_head_attention.cpp lines 360-383.)
  std::vector<LongType> outShape3d = {batch, seqLenQ, dim};
  NDArray* outBuffer3d = workspace->getBuffer("forward3d_out", outShape3d, query->dataType(), context);
  MmulHelper::matmul(workBuffer, value, outBuffer3d, false, false, 1.0, 0.0);
  output->assign(outBuffer3d);

  if (softmaxLse != nullptr) {
    softmaxLse->nullify();
  }
}

//////////////////////////////////////////////////////////////////////////////
// 4D Forward Implementation - [batch, seq, numHeads, headDim]
// OPTIMIZED: Uses workspace buffers, minimizes permute/reshape
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forward4D(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  auto batch = query->sizeAt(0);
  auto seqLenQ = query->sizeAt(1);
  auto numHeads = query->sizeAt(2);
  auto headDim = query->sizeAt(3);
  auto seqLenKV = key->sizeAt(1);
  auto numKvHeads = key->sizeAt(2);

  // Use double for scale computation — critical for DOUBLE inputs.
  double scale = config.scale > 0.0f ? static_cast<double>(config.scale) : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  bool validGqaLayout = numKvHeads > 0 && numHeads % numKvHeads == 0;
  int headsPerKvHead = validGqaLayout
      ? static_cast<int>(numHeads / numKvHeads)
      : 0;

  auto workspace = AttentionWorkspace::getInstance();
  const DataType qType = query->dataType();
  const bool cudaBuild = sd::graph::dspIsCudaBuild();
  const bool floatQuery = qType == DataType::FLOAT32 || qType == DataType::DOUBLE
                          || qType == DataType::HALF || qType == DataType::BFLOAT16;
  const bool needScores = attentionScores != nullptr && !attentionScores->isEmpty();
  const bool needLogits = attentionLogits != nullptr && !attentionLogits->isEmpty();
  const bool directKernelTypes =
      output->dataType() == qType && key->dataType() == qType && value->dataType() == qType;

  // Query-dtype copies for the direct kernels, which are templated on the query dtype. On CUDA
  // they live in the persistent AttentionWorkspace (CAPTURE SAFETY: a replayed graph keeps
  // reading/writing the address captured here, so a call-local temporary would be freed under
  // it); host copies are call-local because the host path runs eagerly.
  std::vector<std::unique_ptr<NDArray>> hostOwned;
  auto inQueryType = [&](NDArray* arr, const char* workspaceKey) -> NDArray* {
    if (arr == nullptr || arr->dataType() == qType) return arr;
    if (cudaBuild) {
      std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
      NDArray* buf = workspace->getBuffer(workspaceKey, shape, qType, context);
      buf->assign(arr);
      return buf;
    }
    hostOwned.emplace_back(arr->cast(qType));
    return hostOwned.back().get();
  };
  auto stagingBuffer = [&](const char* workspaceKey, std::vector<LongType> shape) -> NDArray* {
    if (cudaBuild) return workspace->getBuffer(workspaceKey, shape, qType, context);
    hostOwned.emplace_back(new NDArray('c', shape, qType, context));
    return hostOwned.back().get();
  };
  // Copy a staged result into the caller's array (a no-op when the kernel wrote it directly).
  // Like the workspace fallback, an auxiliary array of a different element count is left alone.
  auto writeBack = [](NDArray* dst, NDArray* staged) {
    if (dst == nullptr || staged == nullptr || dst == staged) return;
    if (dst->lengthOf() != staged->lengthOf()) return;
    if (dst->isSameShape(staged)) {
      dst->assign(staged);
      return;
    }
    std::vector<LongType> dstShape(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
    std::unique_ptr<NDArray> stagedView(staged->reshape('c', dstShape, false));
    dst->assign(stagedView.get());
  };

  // Additive bias, normalized once for every direct kernel (CUDA decode / with-scores and the
  // host row kernel): the ONNX [..., seqKV, seqQ] ordering is flipped to [..., seqQ, seqKV]
  // through a permuted view (as the workspace fallback does), and the kernels read it through
  // the broadcast-safe [batch, head, query, key] mapping of fusedGQADecodeCuda (rank 0-4, size-1
  // dims at stride 0, the leading seqKV key entries). directBiasReadable says whether that
  // mapping covers this bias; directBiasInQueryType() adds the query-dtype cast on first use.
  NDArray* normBias = (attentionBias != nullptr && !attentionBias->isEmpty()) ? attentionBias : nullptr;
  std::unique_ptr<NDArray> normBiasPermuted;
  if (normBias != nullptr && seqLenQ != seqLenKV && normBias->rankOf() >= 2
      && normBias->sizeAt(normBias->rankOf() - 2) == seqLenKV
      && normBias->sizeAt(normBias->rankOf() - 1) == seqLenQ) {
    std::vector<LongType> perm(static_cast<size_t>(normBias->rankOf()));
    for (int i = 0; i < normBias->rankOf(); i++) perm[static_cast<size_t>(i)] = i;
    std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
    normBiasPermuted.reset(normBias->permute(perm, false, false));
    normBias = normBiasPermuted.get();
  }
  bool directBiasReadable = true;
  if (normBias != nullptr) {
    const int biasRank = normBias->rankOf();
    auto fits = [](LongType size, LongType full) { return size == 1 || size == full; };
    const LongType keyDim = biasRank >= 1 ? normBias->sizeAt(biasRank - 1) : 1;
    const bool keyFits = keyDim == 1 || keyDim >= seqLenKV;
    if (biasRank == 4) {
      directBiasReadable = fits(normBias->sizeAt(0), batch) && fits(normBias->sizeAt(1), numHeads)
                           && fits(normBias->sizeAt(2), seqLenQ) && keyFits;
    } else if (biasRank == 3) {
      directBiasReadable = fits(normBias->sizeAt(0), batch) && fits(normBias->sizeAt(1), seqLenQ) && keyFits;
    } else if (biasRank == 2) {
      directBiasReadable = fits(normBias->sizeAt(0), seqLenQ) && keyFits;
    } else if (biasRank == 1) {
      directBiasReadable = keyFits;
    } else {
      directBiasReadable = normBias->lengthOf() == 1;
    }
  }
  NDArray* directBias = nullptr;
  bool directBiasCast = false;
  auto directBiasInQueryType = [&]() -> NDArray* {
    if (!directBiasCast) {
      directBias = inQueryType(normBias, "forward4d_directBiasCast");
      directBiasCast = true;
    }
    return directBias;
  };

  // The bias as the broadcast routes (the CUDA fused no-GQA path and the workspace fallback)
  // consume it: normBias read through its leading seqKV key entries (a cache-sized key axis
  // cannot broadcast against [.., seqKV]) and, for rank 3 [b|1, seqQ|1, key], with the unit
  // heads axis inserted so the trailing-aligned broadcast never reads its batch axis as heads
  // (a [batch, 1, seqKV] bias would otherwise land on the heads). A bias needing either is
  // materialized once into the persistent "forward4d_biasRead" buffer in the query dtype
  // (CAPTURE SAFETY: never a call-local temporary); any other bias is returned as is.
  std::vector<std::unique_ptr<NDArray>> broadcastBiasViews;
  NDArray* broadcastBias = nullptr;
  bool broadcastBiasReady = false;
  auto broadcastBiasInput = [&]() -> NDArray* {
    if (broadcastBiasReady) return broadcastBias;
    broadcastBiasReady = true;
    broadcastBias = normBias;
    if (normBias == nullptr) return nullptr;
    const int biasRank = normBias->rankOf();
    const bool sliceKey = biasRank >= 1 && normBias->sizeAt(biasRank - 1) > seqLenKV;
    if (!sliceKey && biasRank != 3) return broadcastBias;
    NDArray* logical = normBias;
    if (sliceKey) {
      std::vector<LongType> keyPrefix;
      for (int d = 0; d < biasRank - 1; d++) {
        keyPrefix.push_back(0);
        keyPrefix.push_back(normBias->sizeAt(d));
      }
      keyPrefix.push_back(0);
      keyPrefix.push_back(seqLenKV);
      broadcastBiasViews.emplace_back((*normBias)(keyPrefix, true));
      logical = broadcastBiasViews.back().get();
    }
    std::vector<LongType> logicalShape(logical->shapeOf(), logical->shapeOf() + logical->rankOf());
    NDArray* readBuf = workspace->getBuffer("forward4d_biasRead", logicalShape, qType, context);
    readBuf->assign(logical);
    if (biasRank == 3) {
      std::vector<LongType> withHeads = {logicalShape[0], 1, logicalShape[1], logicalShape[2]};
      broadcastBias = workspaceView(readBuf, withHeads, broadcastBiasViews);
    } else {
      broadcastBias = readBuf;
    }
    return broadcastBias;
  };

  // Host execution of the row kernel; a non-host device build (Vulkan) syncs the host copies.
  auto runHostRows = [&](NDArray* q, NDArray* k, NDArray* v, NDArray* out, NDArray* bias,
                         NDArray* scores, NDArray* logits, NDArray* curK, NDArray* curV,
                         const void* position) {
    std::vector<NDArray*> writes = {out};
    if (scores != nullptr) writes.push_back(scores);
    if (logits != nullptr) writes.push_back(logits);
    std::vector<NDArray*> reads = {q, k, v};
    if (bias != nullptr) reads.push_back(bias);
    if (curK != nullptr) reads.push_back(curK);
    if (curV != nullptr) reads.push_back(curV);
    NDArray::preparePrimaryUse(writes, reads);
    BUILD_SINGLE_SELECTOR(qType, cpuDecode4D_,
                          (q, k, v, out, scale, config.isCausal, bias, scores, logits, curK, curV, position),
                          SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse(writes, reads);
  };

  // In-place KV cache call: the op wrote this step's K/V rows into the caches at the
  // device-resident cache_position and hands the producer rows as the current window. Every such
  // call - decode or multi-row, GQA or not, with or without scores/logits - runs on the direct
  // kernels, which attend only the written prefix [0, min(cache_position + currentSeq, seqKV))
  // (capped at cache_position + row + 1 when causal) and read the window rows from the window.
  // No other route applies that bound, so nothing here falls through to the workspace path.
  const bool hasCurrentWindow =
      config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr
      || config.currentKvPosition != nullptr;
  if (hasCurrentWindow) {
    NDArray* curK = config.currentKeyWindow;
    NDArray* curV = config.currentValueWindow;
    const bool windowLayout =
        curK != nullptr && curV != nullptr && config.currentKvPosition != nullptr
        && curK->rankOf() == 4 && curV->rankOf() == 4
        && curK->sizeAt(0) == batch && curK->sizeAt(1) >= 1
        && curK->sizeAt(2) == numKvHeads && curK->sizeAt(3) == headDim
        && curV->sizeAt(0) == batch && curV->sizeAt(1) == curK->sizeAt(1)
        && curV->sizeAt(2) == numKvHeads && curV->sizeAt(3) == headDim;
    REQUIRE_TRUE(windowLayout, 0,
                 "FlashAttentionHelper::forward4D: an in-place KV call needs both current K/V windows "
                 "[batch, currentSeq, kvHeads, headDim] and cache_position");
    REQUIRE_TRUE(validGqaLayout && floatQuery, 0,
                 "FlashAttentionHelper::forward4D: in-place KV attention needs a floating-point query and "
                 "numHeads %lld divisible by kvHeads %lld",
                 (long long)numHeads, (long long)numKvHeads);
    REQUIRE_TRUE(directBiasReadable, 0,
                 "FlashAttentionHelper::forward4D: in-place KV attention bias of rank %i does not broadcast to "
                 "[batch, heads, %lld, %lld]",
                 normBias != nullptr ? normBias->rankOf() : -1, (long long)seqLenQ, (long long)seqLenKV);

    // Window rows of another dtype are cast on the device (workspace) so the kernels read them in
    // the query dtype, like the cache they were scattered into.
    NDArray* k = inQueryType(key, "forward4d_windowKeyCast");
    NDArray* v = inQueryType(value, "forward4d_windowValueCast");
    curK = inQueryType(curK, "forward4d_curKCast");
    curV = inQueryType(curV, "forward4d_curVCast");
    NDArray* bias = directBiasInQueryType();
    std::vector<LongType> outShape(output->shapeOf(), output->shapeOf() + output->rankOf());
    NDArray* out = output->dataType() == qType ? output : stagingBuffer("forward4d_windowOut", outShape);
    std::vector<LongType> auxShape = {batch, numHeads, seqLenQ, seqLenKV};
    auto directAux = [&](NDArray* aux) {
      return aux->rankOf() == 4 && aux->dataType() == qType && aux->isSameShape(auxShape);
    };
    NDArray* scores = needScores
        ? (directAux(attentionScores) ? attentionScores : stagingBuffer("forward4d_windowScores", auxShape))
        : nullptr;
    NDArray* logits = needLogits
        ? (directAux(attentionLogits) ? attentionLogits : stagingBuffer("forward4d_windowLogits", auxShape))
        : nullptr;

    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "fa4d_window qSeq=%lld kvSeq=%lld curSeq=%lld qHeads=%lld kvHeads=%lld hpk=%d scores=%d logits=%d "
               "bias=%d cuda=%d",
               (long long)seqLenQ, (long long)seqLenKV, (long long)curK->sizeAt(1),
               (long long)numHeads, (long long)numKvHeads, headsPerKvHead,
               needScores ? 1 : 0, needLogits ? 1 : 0, bias != nullptr ? 1 : 0, cudaBuild ? 1 : 0);
    }

    if (cudaBuild) {
      if (scores != nullptr || logits != nullptr) {
        // The with-scores kernel skips an unrequested (null) aux output on a uniform flag: no
        // scratch rows, no extra launch.
        fusedGQAAttentionCudaWithScores(query, k, v, out, logits, scores, scale, config.isCausal,
                                        context, bias, curK, curV, config.currentKvPosition);
      } else {
        fusedGQADecodeCuda(query, k, v, out, scale, config.isCausal, context, bias, curK, curV,
                           config.currentKvPosition);
      }
    } else {
      runHostRows(query, k, v, out, bias, scores, logits, curK, curV, config.currentKvPosition);
    }
    writeBack(output, out);
    if (needScores) writeBack(attentionScores, scores);
    if (needLogits) writeBack(attentionLogits, logits);
    if (softmaxLse != nullptr) softmaxLse->nullify();
    return;
  }

  if (cudaBuild) {
    // Use fused CUDA kernel - supports attention bias in the kernel itself
    // BFLOAT16 (sd::DataType code 17) is admitted alongside HALF: the fused GQA
    // kernels and fusedCausalMaskSoftmax are instantiated for every SD_FLOAT_TYPES
    // member (BUILD_SINGLE_TEMPLATE in FlashAttentionHelper.cu), FlashAccType
    // promotes BF16 to FP32 in-register, and the GQA readers use the declared
    // strides only.
    bool supportedType = floatQuery;
    bool noGQA = (headsPerKvHead == 1);
    bool hasAttentionBias = normBias != nullptr;

    // Rank-4 GQA prefill fast path with requested auxiliary outputs: the kernel writes them
    // directly and keeps Q/K/V in BSHD. Either one may be absent (the kernel skips it on a
    // uniform flag, no scratch), so a scores-only or logits-only call stays on this path.
    // Unusual auxiliary or bias layouts fall through to the general workspace path.
    auto directAuxShape = [&](NDArray* aux) {
      return aux->rankOf() == 4 && aux->sizeAt(0) == batch && aux->sizeAt(1) == numHeads
             && aux->sizeAt(2) == seqLenQ && aux->sizeAt(3) == seqLenKV && aux->dataType() == qType;
    };
    bool directAuxLayout =
        (needScores || needLogits)
        && (!needScores || directAuxShape(attentionScores))
        && (!needLogits || directAuxShape(attentionLogits))
        && directKernelTypes;

    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "fa4d_gqa_path qSeq=%lld kvSeq=%lld qHeads=%lld kvHeads=%lld hpk=%d "
               "supported=%d scores=%d logits=%d aux=%d bias=%d kernelTypes=%d",
               (long long)seqLenQ, (long long)seqLenKV,
               (long long)numHeads, (long long)numKvHeads, headsPerKvHead,
               supportedType ? 1 : 0, needScores ? 1 : 0, needLogits ? 1 : 0,
               directAuxLayout ? 1 : 0, directBiasReadable ? 1 : 0, directKernelTypes ? 1 : 0);
    }

    // Keep scalar decode and multi-row target verification on one reduction path.
    // A distinct scalar fallback introduces small per-layer deltas that can amplify
    // across a deep recurrent decode and violate speculative losslessness.
    if (supportedType && validGqaLayout && headsPerKvHead > 1
        && directAuxLayout && directBiasReadable) {
      fusedGQAAttentionCudaWithScores(
          query, key, value, output, needLogits ? attentionLogits : nullptr,
          needScores ? attentionScores : nullptr, scale, config.isCausal, context, directBiasInQueryType());
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }

    // Direct online-softmax path: one block per (batch, q-head, query-row).
    // Decode remains on its output-only kernel, while multi-row GQA uses the same
    // reduction order without materializing repeated K/V heads. The kernel reads K/V
    // as the query dtype and the bias through the normalized broadcast mapping, so
    // both are required here (the bias is cast; a transposed bias was flipped above).
    bool isDecode = (seqLenQ == 1);
    bool directGqaRows = seqLenQ > 1 && headsPerKvHead > 1;
    if (supportedType && validGqaLayout && directKernelTypes && directBiasReadable
        && (isDecode || directGqaRows) && !needScores && !needLogits) {
      fusedGQADecodeCuda(
          query, key, value, output, scale, config.isCausal,
          context, directBiasInQueryType());
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }

    // Use fused kernel when no scores needed - cuBLAS is only faster when we need intermediate results
    // The fused kernel now handles attention bias internally for maximum performance.
    // fusedAttentionCuda reads K/V as the query dtype, so it needs query-dtype K/V.
    if (supportedType && noGQA && directKernelTypes && !needScores && !needLogits) {
      // Use workspace for permuted arrays -  this eliminates malloc/free per call
      std::vector<LongType> qPermShape = {batch, numHeads, seqLenQ, headDim};
      std::vector<LongType> kvPermShape = {batch, numKvHeads, seqLenKV, headDim};
      std::vector<LongType> permOrder = {0, 2, 1, 3};

      NDArray* qPermBuffer = workspace->getBuffer("forward4d_qPerm", qPermShape, query->dataType(), context);
      NDArray* kPermBuffer = workspace->getBuffer("forward4d_kPerm", kvPermShape, key->dataType(), context);
      NDArray* vPermBuffer = workspace->getBuffer("forward4d_vPerm", kvPermShape, value->dataType(), context);

      // Permute into workspace buffers using permute() which returns a view
      auto qPerm = query->permute(permOrder, false, false);
      auto kPerm = key->permute(permOrder, false, false);
      auto vPerm = value->permute(permOrder, false, false);
      qPermBuffer->assign(qPerm);
      kPermBuffer->assign(kPerm);
      vPermBuffer->assign(vPerm);
      delete qPerm;
      delete kPerm;
      delete vPerm;

      // Reshape to 3D: [batch*heads, seq, dim]
      std::vector<LongType> shape3D_Q = {batch * numHeads, seqLenQ, headDim};
      std::vector<LongType> shape3D_KV = {batch * numKvHeads, seqLenKV, headDim};

      qPermBuffer->reshapei(shape3D_Q);
      kPermBuffer->reshapei(shape3D_KV);
      vPermBuffer->reshapei(shape3D_KV);

      // Get output buffer from workspace and zero it — the fused kernel may not write
      // all positions (e.g., causal mask), and stale data from a previous call would leak.
      NDArray* outFlat = workspace->getBuffer("forward4d_outFlat", shape3D_Q, query->dataType(), context);
      outFlat->nullify();

      // Prepare attention bias if present - broadcast+reshape to [batch*heads, seqQ, seqKV]
      //  The fused CUDA kernel templates on query dtype (float32/float64/half).
      // If the bias is a different dtype (e.g. LONG from ONNX mask), we MUST cast it
      // to match the query type, otherwise the kernel reads raw bytes as wrong type.
      //
      // CAPTURE SAFETY: the cast/broadcast intermediates MUST live in the persistent
      // AttentionWorkspace, never in call-local temporaries. This helper's kernels are
      // captured into CUDA graphs during warmup and replayed every decode step WITHOUT
      // re-running this host code — a call-local temp is freed after capture while the
      // captured broadcast + attention kernels keep reading/writing its address on every
      // replay. As the freed block gets reused, the effective bias decays to garbage and
      // masked columns leak into attention (progressive logits corruption from the first
      // replayed step). Workspace buffers keep a stable address across steps by design.
      NDArray* biasFlat = nullptr;
      std::unique_ptr<NDArray> biasReshapedOwner;
      if (hasAttentionBias) {
        // Key prefix + unit heads axis for rank 3 (broadcastBiasInput, already materialized in
        // the query dtype when it needed either).
        NDArray* biasToUse = broadcastBiasInput();

        // Cast bias to query dtype if mismatched (LONG->FLOAT32 is common for ONNX masks).
        // A flipped ONNX [..., seqKV, seqQ] bias is a permuted view: materialize it the same
        // way, so the reshapes below stay views of a persistent buffer.
        if (biasToUse->dataType() != query->dataType() || biasToUse == normBiasPermuted.get()) {
          std::vector<LongType> biasShapeVec(
              biasToUse->shapeOf(), biasToUse->shapeOf() + biasToUse->rankOf());
          NDArray* biasCastBuf = workspace->getBuffer(
              "forward4d_biasCast", biasShapeVec, query->dataType(), context);
          biasCastBuf->assign(biasToUse);
          biasToUse = biasCastBuf;
        }

        auto biasElements = biasToUse->lengthOf();
        auto targetElements = batch * numHeads * seqLenQ * seqLenKV;

        // fusedAttentionCuda flattens (batch, head) into one block index and gives size-1
        // bias dims a zero stride, so a bias shared by every batch and head (all dims before
        // the trailing [seqQ, seqKV] pair are 1) is read in place. Materializing it instead
        // costs batch*numHeads*seqQ*seqKV elements - 3 GB per device for a 32-head
        // 4608x5120 SmolVLM prefill.
        const int biasRank = biasToUse->rankOf();
        bool biasSharedByBatchAndHeads = biasRank >= 1 && biasRank <= 4;
        for (int d = 0; biasSharedByBatchAndHeads && d < biasRank - 2; d++) {
          biasSharedByBatchAndHeads = biasToUse->sizeAt(d) == 1;
        }
        if (biasSharedByBatchAndHeads) {
          const LongType biasRows = biasRank >= 2 ? biasToUse->sizeAt(biasRank - 2) : 1;
          const LongType biasCols = biasToUse->sizeAt(biasRank - 1);
          biasSharedByBatchAndHeads = (biasRows == 1 || biasRows == seqLenQ)
                                      && (biasCols == 1 || biasCols == seqLenKV);
        }

        if (biasElements == targetElements) {
          // Direct reshape: [batch, numHeads, seqQ, seqKV] -> [batch*numHeads, seqQ, seqKV]
          // (view of the live bias buffer — the view object is call-local but the
          // captured kernels hold the underlying buffer address, which stays live)
          std::vector<LongType> biasShape3D = {batch * numHeads, seqLenQ, seqLenKV};
          biasReshapedOwner.reset(biasToUse->reshape('c', biasShape3D, false));
          biasFlat = biasReshapedOwner.get();
        } else if (biasSharedByBatchAndHeads) {
          // The live bias (op input or the persistent cast buffer) is capture-safe as-is.
          biasFlat = biasToUse;
        } else {
          // The bias varies along batch or heads (e.g. [batch,1,seqQ,seqKV] or
          // [1,numHeads,1,seqKV]), which one block-index stride cannot express.
          std::vector<LongType> targetShape4D = {batch, numHeads, seqLenQ, seqLenKV};
          NDArray* biasBcastBuf = workspace->getBuffer(
              "forward4d_biasBcast", targetShape4D, query->dataType(), context);
          // A rank-3 bias already carries the unit heads axis (broadcastBiasInput), so the
          // trailing-aligned broadcast cannot read its batch axis as heads.
          NDArray* biasSource = biasToUse;
          // CopyPws yields its second operand, so the destination is `this` and the bias is
          // the broadcast operand. The reversed call copied the buffer onto itself and left
          // the bias all zeros, silently dropping every attention mask on this path.
          biasBcastBuf->applyTrueBroadcast(BroadcastOpsTuple::Assign(), biasSource,
                                           biasBcastBuf, false);
          std::vector<LongType> biasShape3D = {batch * numHeads, seqLenQ, seqLenKV};
          biasReshapedOwner.reset(biasBcastBuf->reshape('c', biasShape3D, false));
          biasFlat = biasReshapedOwner.get();
        }
      }

      // Fast path: fused kernel with optional bias
      fusedAttentionCuda(qPermBuffer, kPermBuffer, vPermBuffer, outFlat, scale, config.isCausal, context, biasFlat);

      // Reshape back to 4D: [batch, heads, seq, dim]
      std::vector<LongType> shape4D = {batch, numHeads, seqLenQ, headDim};
      outFlat->reshapei(shape4D);

      // Permute back and assign to output: [batch, heads, seq, dim] -> [batch, seq, heads, dim]
      auto outPerm = outFlat->permute(permOrder, false, false);
      output->assign(outPerm);
      delete outPerm;

      // Restore workspace buffer shapes for next call.
      // Keeping the original shape avoids workspace reallocation for the same key
      // in later attention ops captured into the same CUDA graph segment.
      outFlat->reshapei(shape3D_Q);
      qPermBuffer->reshapei(qPermShape);
      kPermBuffer->reshapei(kvPermShape);
      vPermBuffer->reshapei(kvPermShape);

      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }
  }

  // Host per-row decode: scalar decode takes the same row kernel as every in-place KV call
  // above, with the bias normalized and cast exactly as for the CUDA direct kernels. Calls it
  // cannot read directly (mismatched K/V/output dtypes, non-BHQK aux outputs,
  // non-broadcastable bias) keep the workspace fallback below.
  if (sd::graph::dspIsHostBuild() && validGqaLayout) {
    auto auxReadable = [&](NDArray* aux) {
      return aux == nullptr || aux->isEmpty()
             || (aux->rankOf() == 4 && aux->dataType() == qType
                 && aux->sizeAt(0) == batch && aux->sizeAt(1) == numHeads
                 && aux->sizeAt(2) == seqLenQ && aux->sizeAt(3) == seqLenKV);
    };
    const bool hostRowPath =
        seqLenQ == 1 && floatQuery && directKernelTypes
        && auxReadable(attentionScores) && auxReadable(attentionLogits) && directBiasReadable;
    if (hostRowPath) {
      runHostRows(query, key, value, output, directBiasInQueryType(),
                  needScores ? attentionScores : nullptr, needLogits ? attentionLogits : nullptr,
                  nullptr, nullptr, nullptr);
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }
  }

  // Fallback path with workspace optimization
  std::vector<LongType> permOrder = {0, 2, 1, 3};

  // Workspace buffers for permuted tensors
  std::vector<LongType> qPermShape = {batch, numHeads, seqLenQ, headDim};
  std::vector<LongType> kvPermShape = {batch, numKvHeads, seqLenKV, headDim};

  NDArray* qPermBuffer = workspace->getBuffer("forward4d_qPerm", qPermShape, query->dataType(), context);
  NDArray* kPermBuffer = workspace->getBuffer("forward4d_kPerm", kvPermShape, key->dataType(), context);
  NDArray* vPermBuffer = workspace->getBuffer("forward4d_vPerm", kvPermShape, value->dataType(), context);

  // Permute Q, K, V into workspace
  auto qPerm = query->permute(permOrder, false, false);
  auto kPerm = key->permute(permOrder, false, false);
  auto vPerm = value->permute(permOrder, false, false);
  qPermBuffer->assign(qPerm);
  kPermBuffer->assign(kPerm);
  vPermBuffer->assign(vPerm);
  delete qPerm;
  delete kPerm;
  delete vPerm;

  // Handle GQA: expand KV heads if needed
  NDArray* kExpanded = kPermBuffer;
  NDArray* vExpanded = vPermBuffer;

  std::vector<LongType> tiledShape;
  if (headsPerKvHead > 1) {
    // Tile KV heads using workspace buffer
    std::vector<LongType> expandedShape = {batch, numHeads, seqLenKV, headDim};
    // Get workspace buffers with tiled shape for direct write
    tiledShape = {batch, numKvHeads, static_cast<LongType>(headsPerKvHead), seqLenKV, headDim};
    NDArray* kTiledBuf = workspace->getBuffer("forward4d_kTiled", tiledShape, key->dataType(), context);
    NDArray* vTiledBuf = workspace->getBuffer("forward4d_vTiled", tiledShape, value->dataType(), context);

    // Reshape for tiling: [batch, numKvHeads, 1, seq, dim]
    std::vector<LongType> reshapeForTile = {batch, numKvHeads, 1, seqLenKV, headDim};
    kPermBuffer->reshapei(reshapeForTile);
    vPermBuffer->reshapei(reshapeForTile);

    // Tile directly into workspace buffers (no allocation)
    std::vector<LongType> reps = {1, 1, static_cast<LongType>(headsPerKvHead), 1, 1};
    kPermBuffer->tile(reps, *kTiledBuf);
    vPermBuffer->tile(reps, *vTiledBuf);

    // Reshape tiled buffers to expanded shape
    kTiledBuf->reshapei(expandedShape);
    vTiledBuf->reshapei(expandedShape);

    kExpanded = kTiledBuf;
    vExpanded = vTiledBuf;

    // Restore kPermBuffer shape
    kPermBuffer->reshapei(kvPermShape);
    vPermBuffer->reshapei(kvPermShape);
  }

  // Reshape for batched matmul: [batch * numHeads, seq, dim]
  std::vector<LongType> qShape = {batch * numHeads, seqLenQ, headDim};
  std::vector<LongType> kvShape = {batch * numHeads, seqLenKV, headDim};
  std::vector<LongType> scoresShape = {batch * numHeads, seqLenQ, seqLenKV};

  qPermBuffer->reshapei(qShape);
  kExpanded->reshapei(kvShape);
  vExpanded->reshapei(kvShape);

  // Use persistent workspace buffers for intermediates.
  // CUDA graph replay captures raw buffer addresses; stack-local NDArrays are
  // destroyed after capture and leave stale addresses for replay.
  NDArray* workBuffer = workspace->getBuffer("forward4d_scores", scoresShape, query->dataType(), context);

  // Batched matmul: Q @ K^T with scale
  MmulHelper::matmul(qPermBuffer, kExpanded, workBuffer, false, true, scale, 0.0);

  if (normBias != nullptr) {
    // ONNX [..., seqKV, seqQ] already flipped (normBias); the key prefix and a rank-3 bias's
    // unit heads axis come from broadcastBiasInput, the same bias the CUDA fused path reads.
    // A bias still in another dtype is added in the query dtype (inQueryType).
    NDArray* biasForAdd = inQueryType(broadcastBiasInput(), "forward4d_biasAddCast");
    std::vector<LongType> scores4dShape = {batch, numHeads, seqLenQ, seqLenKV};

    workBuffer->reshapei(scores4dShape);
    workBuffer->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasForAdd, workBuffer, false);
    workBuffer->reshapei(scoresShape);
  }

  // Logits buffer for pre-softmax scores
  NDArray* logitsBuffer = nullptr;
  bool wantLogits = (attentionLogits != nullptr && !attentionLogits->isEmpty());
  if (wantLogits) {
    logitsBuffer = workspace->getBuffer("forward4d_logits", scoresShape, query->dataType(), context);
  }

  std::vector<LongType> outShape = {batch * numHeads, seqLenQ, headDim};
  NDArray* outReshaped = nullptr;
  if (sd::graph::dspIsCudaBuild()) {
    fusedCausalMaskSoftmaxCuda(workBuffer, workBuffer, logitsBuffer, config.isCausal, context);
    outReshaped = workspace->getBuffer("forward4d_outReshaped", outShape, query->dataType(), context);
    MmulHelper::matmul(workBuffer, vExpanded, outReshaped, false, false, 1.0, 0.0);
  } else {
    BUILD_SINGLE_SELECTOR(workBuffer->dataType(), cpuAttentionFromLogits_,
                          (workBuffer, vExpanded, outReshaped, logitsBuffer, config.isCausal,
                           needScores, workspace, context), SD_FLOAT_TYPES);
  }

  // Reshape and permute back to output
  std::vector<LongType> outPermShape = {batch, numHeads, seqLenQ, headDim};
  outReshaped->reshapei(outPermShape);
  auto outPerm = outReshaped->permute(permOrder, false, false);
  output->assign(outPerm);
  delete outPerm;

  // Copy results to output buffers (4D shape expected by caller)
  std::vector<LongType> scores4dShape = {batch, numHeads, seqLenQ, seqLenKV};
  if (attentionScores != nullptr && !attentionScores->isEmpty() &&
      attentionScores->lengthOf() == batch * numHeads * seqLenQ * seqLenKV) {
    workBuffer->reshapei(scores4dShape);
    attentionScores->assign(workBuffer);
    workBuffer->reshapei(scoresShape);
  }
  if (wantLogits && logitsBuffer != nullptr &&
      attentionLogits->lengthOf() == batch * numHeads * seqLenQ * seqLenKV) {
    logitsBuffer->reshapei(scores4dShape);
    attentionLogits->assign(logitsBuffer);
    logitsBuffer->reshapei(scoresShape);
  }

  // Restore output intermediate shape for workspace reuse
  outReshaped->reshapei(outShape);

  // Restore workspace buffer shapes for next call (qPerm/kPerm/vPerm only)
  qPermBuffer->reshapei(qPermShape);
  if (headsPerKvHead == 1) {
    kExpanded->reshapei(kvPermShape);
    vExpanded->reshapei(kvPermShape);
  } else {
    // Restore tiled workspace buffers to requested shape for deterministic reuse
    // across multiple attention ops in captured CUDA graph segments.
    kExpanded->reshapei(tiledShape);
    vExpanded->reshapei(tiledShape);
  }

  if (softmaxLse != nullptr) {
    softmaxLse->nullify();
  }
}

//////////////////////////////////////////////////////////////////////////////
// Decode-Optimized Forward Path (seqQ=1) - Uses cuBLAS Batched GEMV
//////////////////////////////////////////////////////////////////////////////
void FlashAttentionHelper::forward4DDecode(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, float scale, bool isCausal,
    LaunchContext* context, NDArray* attentionBias,
    NDArray* softmaxLse) {
  // Decode phase: seqQ=1, using cuBLAS batched GEMV for TensorCore utilization.
  // Q: [batch, 1, numHeads, dim], K: [batch, seqKV, numKvHeads, dim], V: same
  // For M=1, Q@K^T is a GEMV: [1,dim] × [seqKV,dim]^T → [1,seqKV] per head
  
  auto batch = query->sizeAt(0);
  auto numHeads = query->sizeAt(2);
  auto headDim = query->sizeAt(3);
  auto seqKV = key->sizeAt(1);
  auto numKvHeads = key->sizeAt(2);
  int headsPerKvHead = numHeads / numKvHeads;
  
  auto workspace = AttentionWorkspace::getInstance();
  
  if (sd::graph::dspIsCudaBuild()) {
    // Permute Q, K, V to [batch*heads, seq, dim] layout for cuBLAS
    std::vector<LongType> permOrder = {0, 2, 1, 3};
    std::vector<LongType> qShape = {batch * numHeads, 1, headDim};
    std::vector<LongType> kvShape = {batch * numKvHeads, seqKV, headDim};
    std::vector<LongType> scoresShape = {batch * numHeads, 1, seqKV};

    NDArray* qPerm = workspace->getBuffer("decode_qPerm", qShape, query->dataType(), context);
    NDArray* kPerm = workspace->getBuffer("decode_kPerm", kvShape, key->dataType(), context);
    NDArray* vPerm = workspace->getBuffer("decode_vPerm", kvShape, value->dataType(), context);

    // Permute and assign
    auto qView = query->permute(permOrder, false, false);
    auto kView = key->permute(permOrder, false, false);
    auto vView = value->permute(permOrder, false, false);
    qPerm->assign(qView);
    kPerm->assign(kView);
    vPerm->assign(vView);
    delete qView;
    delete kView;
    delete vView;

    // Handle GQA: expand KV heads if needed
    NDArray* kExpanded = kPerm;
    NDArray* vExpanded = vPerm;

    if (headsPerKvHead > 1) {
      std::vector<LongType> expandedShape = {batch * numHeads, seqKV, headDim};
      NDArray* kExpBuf = workspace->getBuffer("decode_kExp", expandedShape, key->dataType(), context);
      NDArray* vExpBuf = workspace->getBuffer("decode_vExp", expandedShape, value->dataType(), context);

      // Tile KV heads
      std::vector<LongType> tileShape = {batch, numKvHeads, 1, seqKV, headDim};
      kPerm->reshapei(tileShape);
      vPerm->reshapei(tileShape);
      std::vector<LongType> reps = {1, 1, static_cast<LongType>(headsPerKvHead), 1, 1};
      kPerm->tile(reps, *kExpBuf);
      vPerm->tile(reps, *vExpBuf);
      kPerm->reshapei(kvShape);
      vPerm->reshapei(kvShape);

      kExpBuf->reshapei(expandedShape);
      vExpBuf->reshapei(expandedShape);
      kExpanded = kExpBuf;
      vExpanded = vExpBuf;
    }

    // Workspace for scores [batch*heads, 1, seqKV]
    NDArray* scores = workspace->getBuffer("decode_scores", scoresShape, query->dataType(), context);

    // Q @ K^T: [batch*heads, 1, dim] × [batch*heads, dim, seqKV] → [batch*heads, 1, seqKV]
    // For seqQ=1, this is batched GEMV, not GEMM
    MmulHelper::matmul(qPerm, kExpanded, scores, false, true, scale, 0.0);

    // Add attention bias if present
    if (attentionBias != nullptr && !attentionBias->isEmpty()) {
      // Bias shape: [batch, seqQ, seqKV] or [batch, numHeads, seqQ, seqKV]
      if (attentionBias->rankOf() == 3) {
        // [batch, 1, seqKV]: add it through a [batch,numHeads,1,seqKV] view of scores with a
        // unit heads axis on the bias, so the trailing-aligned broadcast cannot read its
        // batch axis as the flattened batch*heads axis.
        std::vector<LongType> scores4D = {batch, numHeads, 1, seqKV};
        std::vector<LongType> bias4D = {attentionBias->sizeAt(0), 1, attentionBias->sizeAt(1),
                                        attentionBias->sizeAt(2)};
        NDArray* scoresView = scores->reshape('c', scores4D, false);
        NDArray* biasView = attentionBias->reshape('c', bias4D, false);
        scoresView->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasView, scoresView, false);
        delete biasView;
        delete scoresView;
      } else if (attentionBias->rankOf() == 4) {
        // Bias may be [batch, numHeads, seqQ, seqKV] (full) or broadcastable
        // (e.g. [1, 1, 1, seqKV]). Broadcast to full shape first, then reshape.
        auto biasElements = attentionBias->lengthOf();
        auto targetElements = batch * numHeads * 1 * seqKV;
        std::vector<LongType> biasShape3D = {batch * numHeads, 1, seqKV};
        if (biasElements == targetElements) {
          NDArray* biasFlat = attentionBias->reshape('c', biasShape3D, false);
          scores->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasFlat, scores, false);
          delete biasFlat;
        } else {
          // Broadcastable bias (e.g. [1,1,1,seqKV]): add it through a [batch,numHeads,1,seqKV]
          // view of scores. The former call-local full-size copy was filled by a reversed
          // Assign broadcast (a self-copy), so the bias was dropped.
          std::vector<LongType> scores4D = {batch, numHeads, 1, seqKV};
          NDArray* scoresView = scores->reshape('c', scores4D, false);
          scoresView->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), attentionBias, scoresView, false);
          delete scoresView;
        }
      }
    }

    // NOTE: Causal mask is NOT needed for decode (seqQ=1).
    // During decode, we attend to all past tokens (positions 0..cachePos),
    // and there are no "future" positions to mask out.
    // Causal masking only applies during prefill (seqQ > 1).

    // Fused softmax with warp-shuffle reductions — more efficient than generic softmax
    // for decode shape [batch*numHeads, 1, seqKV]. isCausal=false since seqQ=1 has nothing to mask.
    fusedCausalMaskSoftmaxCuda(scores, scores, nullptr, false, context);

    // attn @ V: [batch*heads, 1, seqKV] × [batch*heads, seqKV, dim] → [batch*heads, 1, dim]
    NDArray* outFlat = workspace->getBuffer("decode_out", qShape, query->dataType(), context);
    MmulHelper::matmul(scores, vExpanded, outFlat, false, false, 1.0, 0.0);

    // Permute back to [batch, 1, numHeads, dim] -> [batch, 1, numHeads, dim]
    outFlat->reshapei({batch, numHeads, 1, headDim});
    auto outPerm = outFlat->permute(permOrder, false, false);
    output->assign(outPerm);
    delete outPerm;

    // Restore workspace shapes
    qPerm->reshapei(qShape);
    kPerm->reshapei(kvShape);
    if (headsPerKvHead > 1) {
      kExpanded->reshapei({batch * numHeads, seqKV, headDim});
    }
  } else {
    // CPU fallback - use standard forward4D path
    Config config;
    config.scale = scale;
    config.isCausal = isCausal;
    forward4D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, attentionBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Flash Attention Backward - Supports both 3D and 4D inputs
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {

  auto rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::backward: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank && gradOutput->rankOf() == rank
                   && gradQuery->rankOf() == rank && gradKey->rankOf() == rank && gradValue->rankOf() == rank,
               0, "FlashAttentionHelper::backward: query, key, value, gradOutput and the gradients must all be rank %i",
               rank);
  REQUIRE_TRUE(config.dropout >= 0.0 && config.dropout <= 1.0, 0,
               "FlashAttentionHelper::backward: the dropout (drop) probability must be in [0, 1], got %f",
               config.dropout);

  if (rank == 3) {
    backward3D(gradOutput, query, key, value, output, softmaxLse,
               gradQuery, gradKey, gradValue, config, context, forwardLogits, dropoutKeepMask, valueMask,
               attentionBias, gradBias);
  } else {
    backward4D(gradOutput, query, key, value, output, softmaxLse,
               gradQuery, gradKey, gradValue, config, context, forwardLogits, dropoutKeepMask, valueMask,
               attentionBias, gradBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// 3D Backward - [batch, seq, dim] is single-head attention: [batch, seq, 1, dim] views of every
// tensor and [batch, 1, seqQ, seqKV] views of the forward logits / keep mask run through
// backward4D, so rank 3 and rank 4 share one gradient definition (as forwardMasked does).
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward3D(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {
  std::unique_ptr<NDArray> go4(unitAxisView(gradOutput, 2));
  std::unique_ptr<NDArray> q4(unitAxisView(query, 2));
  std::unique_ptr<NDArray> k4(unitAxisView(key, 2));
  std::unique_ptr<NDArray> v4(unitAxisView(value, 2));
  std::unique_ptr<NDArray> gq4(unitAxisView(gradQuery, 2));
  std::unique_ptr<NDArray> gk4(unitAxisView(gradKey, 2));
  std::unique_ptr<NDArray> gv4(unitAxisView(gradValue, 2));
  auto auxView = [](NDArray* aux) -> NDArray* {
    if (aux == nullptr || aux->isEmpty()) return nullptr;
    return aux->rankOf() == 3 ? unitAxisView(aux, 1) : nullptr;
  };
  std::unique_ptr<NDArray> logits4(auxView(forwardLogits));
  std::unique_ptr<NDArray> keep4(auxView(dropoutKeepMask));
  // Rank-3 logits/mask are [batch, seqQ, seqKV]; any other rank keeps its own layout and is
  // matched to [batch, 1, seqQ, seqKV] by element count in backward4D.
  NDArray* logitsArg = logits4 != nullptr ? logits4.get() : forwardLogits;
  NDArray* keepArg = keep4 != nullptr ? keep4.get() : dropoutKeepMask;
  Config config4 = config;
  config4.numHeads = 1;
  config4.numKvHeads = 1;
  // The bias and its gradient keep their own shapes: backward4D reads rank 3 [batch, seqQ, seqKV]
  // as [batch, 1, seqQ, seqKV] and rank 2 [seqQ, seqKV] as [1, 1, seqQ, seqKV], the single head.
  backward4D(go4.get(), q4.get(), k4.get(), v4.get(), nullptr, softmaxLse, gq4.get(), gk4.get(), gv4.get(),
             config4, context, logitsArg, keepArg, valueMask, attentionBias, gradBias);
}

//////////////////////////////////////////////////////////////////////////////
// 4D Backward Implementation - [batch, seq, numHeads, headDim]
// OPTIMIZED: Uses workspace buffers
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward4D(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {

  const LongType batch = query->sizeAt(0);
  const LongType seqLenQ = query->sizeAt(1);
  const LongType numHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  const LongType seqLenKV = key->sizeAt(1);
  const LongType numKvHeads = key->sizeAt(2);
  const LongType valueDim = value->sizeAt(3);
  const DataType qType = query->dataType();
  REQUIRE_TRUE(DataTypeUtils::isR(qType), 0, "FlashAttentionHelper::backward: the query must be floating point");
  REQUIRE_TRUE(numKvHeads > 0 && numHeads % numKvHeads == 0, 0,
               "FlashAttentionHelper::backward: numHeads %lld must be a multiple of kvHeads %lld",
               (long long)numHeads, (long long)numKvHeads);
  REQUIRE_TRUE(key->sizeAt(0) == batch && key->sizeAt(3) == headDim && value->sizeAt(0) == batch
                   && value->sizeAt(1) == seqLenKV && value->sizeAt(2) == numKvHeads,
               0, "FlashAttentionHelper::backward: key/value must be [batch, seqKV, kvHeads, dim] matching the query");
  REQUIRE_TRUE(gradOutput->sizeAt(0) == batch && gradOutput->sizeAt(1) == seqLenQ
                   && gradOutput->sizeAt(2) == numHeads && gradOutput->sizeAt(3) == valueDim,
               0, "FlashAttentionHelper::backward: gradOutput must be [batch, seqQ, heads, valueDim]");

  // Scale in double, exactly as the forward computes it (a float 1/sqrt(dim) is off by ~1e-8
  // relative, visible in DOUBLE gradient checks).
  const double scale = config.scale > 0.0f
      ? static_cast<double>(config.scale)
      : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  const LongType headsPerKvHead = numHeads / numKvHeads;
  const double dropProbability = config.dropout;
  const bool hasDropout = dropProbability > 0.0;
  const LongType rows = batch * numHeads;
  const LongType auxLength = rows * seqLenQ * seqLenKV;
  auto present = [](NDArray* a) { return a != nullptr && !a->isEmpty(); };

  auto workspace = AttentionWorkspace::getInstance();
  const bool cudaBuild = sd::graph::dspIsCudaBuild();
  std::vector<LongType> permOrder = {0, 2, 1, 3};
  // Views of persistent (contiguous) workspace buffers only; MmulHelper never sees a caller
  // array (a non-contiguous destination would be written into a private temporary), and every
  // caller gradient is written with one stride-aware assign at the end.
  std::vector<std::unique_ptr<NDArray>> views;
  auto own = [&](NDArray* view) -> NDArray* {
    views.emplace_back(view);
    return view;
  };
  // [batch, seq, heads, dim] -> contiguous [batch, heads, seq, dim] workspace copy in the query
  // dtype (assign converts), the head-major layout the batched matmuls read.
  auto headMajor = [&](NDArray* src, const char* bufferKey) -> NDArray* {
    std::vector<LongType> shape = {src->sizeAt(0), src->sizeAt(2), src->sizeAt(1), src->sizeAt(3)};
    NDArray* buf = workspace->getBuffer(bufferKey, shape, qType, context);
    std::unique_ptr<NDArray> permuted(src->permute(permOrder, false, false));
    buf->assign(permuted.get());
    return buf;
  };
  NDArray* qPerm = headMajor(query, "backward4d_qPerm");      // [b, h, sq, d]
  NDArray* kPerm = headMajor(key, "backward4d_kPerm");        // [b, kvh, skv, d]
  NDArray* vPerm = headMajor(value, "backward4d_vPerm");      // [b, kvh, skv, dv]
  NDArray* goPerm = headMajor(gradOutput, "backward4d_goPerm");  // [b, h, sq, dv]

  // GQA: every query head reads its kv head, so K/V are tiled to [b, kvh, hpk, skv, dim]
  // (= [b, h, skv, dim] in head order h = kvh * hpk + j).
  NDArray* kExpanded = kPerm;
  NDArray* vExpanded = vPerm;
  if (headsPerKvHead > 1) {
    const std::vector<LongType> reps = {1, 1, headsPerKvHead, 1, 1};
    NDArray* kTiled = workspace->getBuffer("backward4d_kTiled", {batch, numKvHeads, headsPerKvHead, seqLenKV, headDim},
                                           qType, context);
    NDArray* vTiled = workspace->getBuffer("backward4d_vTiled", {batch, numKvHeads, headsPerKvHead, seqLenKV, valueDim},
                                           qType, context);
    workspaceView(kPerm, {batch, numKvHeads, 1, seqLenKV, headDim}, views)->tile(reps, *kTiled);
    workspaceView(vPerm, {batch, numKvHeads, 1, seqLenKV, valueDim}, views)->tile(reps, *vTiled);
    kExpanded = kTiled;
    vExpanded = vTiled;
  }
  NDArray* q3 = workspaceView(qPerm, {rows, seqLenQ, headDim}, views);
  NDArray* k3 = workspaceView(kExpanded, {rows, seqLenKV, headDim}, views);
  NDArray* v3 = workspaceView(vExpanded, {rows, seqLenKV, valueDim}, views);
  NDArray* go3 = workspaceView(goPerm, {rows, seqLenQ, valueDim}, views);

  // Logits -> P. With the forward's logits (scale, bias, key mask and causal/prefix exclusion
  // already applied as -inf) P is softmax(logits) exactly as the forward computed it, so the
  // softmax adds no causal exclusion of its own. Without them the logits are recomputed as
  // scale * Q K^T + exclusion(valueMask) and the softmax applies the right-aligned causal mask.
  const std::vector<LongType> scoresShape = {rows, seqLenQ, seqLenKV};
  const std::vector<LongType> scores4Shape = {batch, numHeads, seqLenQ, seqLenKV};
  NDArray* scores = workspace->getBuffer("backward4d_scores", scoresShape, qType, context);
  NDArray* scores4 = workspaceView(scores, scores4Shape, views);
  // A [batch, heads, seqQ, seqKV] workspace view in the caller array's own shape (same length).
  auto asCallerShape = [&](NDArray* contiguous, NDArray* caller) -> NDArray* {
    std::vector<LongType> shape(caller->shapeOf(), caller->shapeOf() + caller->rankOf());
    return workspaceView(contiguous, shape, views);
  };

  // Additive bias, read exactly as the forward's kernels read it (forward4D's normalized bias):
  // the ONNX [..., seqKV, seqQ] form is flipped to [..., seqQ, seqKV] by a permuted view; rank 4
  // is [batch|1, heads|1, seqQ|1, key], rank 3 [batch|1, seqQ|1, key], rank 2 [seqQ|1, key],
  // rank 1 [key], rank 0 a scalar; key is 1 or >= seqKV (only the leading seqKV entries are
  // read). biasShape4 is its [batch, heads, seqQ, seqKV] broadcast shape, biasReadShape the
  // flipped bias shape restricted to the entries the forward reads.
  NDArray* biasArg = present(attentionBias) ? attentionBias : nullptr;
  const bool wantBiasGrad = present(gradBias);
  REQUIRE_TRUE(!wantBiasGrad || biasArg != nullptr, 0,
               "FlashAttentionHelper::backward: the bias gradient needs the forward's attention bias");
  std::unique_ptr<NDArray> biasFlipped;
  std::unique_ptr<NDArray> biasRead;
  std::vector<LongType> biasPerm;
  std::vector<LongType> biasShape4 = {1, 1, 1, 1};
  std::vector<LongType> biasReadShape;
  bool biasWider = false;
  if (biasArg != nullptr) {
    NDArray* logicalBias = biasArg;
    const int br = biasArg->rankOf();
    REQUIRE_TRUE(br <= 4, 0, "FlashAttentionHelper::backward: attention bias rank %i > 4", br);
    if (br >= 2 && seqLenQ != seqLenKV && biasArg->sizeAt(br - 2) == seqLenKV && biasArg->sizeAt(br - 1) == seqLenQ) {
      biasPerm.resize(static_cast<size_t>(br));
      for (int i = 0; i < br; i++) biasPerm[static_cast<size_t>(i)] = i;
      std::swap(biasPerm[biasPerm.size() - 2], biasPerm[biasPerm.size() - 1]);
      biasFlipped.reset(biasArg->permute(biasPerm, false, false));
      logicalBias = biasFlipped.get();
    }
    biasReadShape.assign(logicalBias->shapeOf(), logicalBias->shapeOf() + br);
    if (br >= 1) {
      const LongType keyDim = biasReadShape.back();
      REQUIRE_TRUE(keyDim == 1 || keyDim >= seqLenKV, 0,
                   "FlashAttentionHelper::backward: the attention bias key dim %lld must be 1 or >= seqKV %lld",
                   (long long)keyDim, (long long)seqLenKV);
      if (keyDim > seqLenKV) {
        biasWider = true;
        biasReadShape.back() = seqLenKV;
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < br - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(biasReadShape[static_cast<size_t>(d)]);
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(seqLenKV);
        biasRead.reset((*logicalBias)(sliceIdx, true));
        logicalBias = biasRead.get();
      }
    }
    if (br == 4) {
      biasShape4 = biasReadShape;
    } else if (br == 3) {
      biasShape4 = {biasReadShape[0], 1, biasReadShape[1], biasReadShape[2]};
    } else if (br == 2) {
      biasShape4 = {1, 1, biasReadShape[0], biasReadShape[1]};
    } else if (br == 1) {
      biasShape4 = {1, 1, 1, biasReadShape[0]};
    }
    for (int d = 0; d < 4; d++) {
      REQUIRE_TRUE(biasShape4[static_cast<size_t>(d)] == 1 || biasShape4[static_cast<size_t>(d)] == scores4Shape[static_cast<size_t>(d)],
                   0,
                   "FlashAttentionHelper::backward: attention bias dim %i (%lld) does not broadcast to [batch, heads, "
                   "seqQ, seqKV] (%lld)",
                   d, (long long)biasShape4[static_cast<size_t>(d)], (long long)scores4Shape[static_cast<size_t>(d)]);
    }
    if (!present(forwardLogits)) {
      // The recompute path adds it; the forward logits already carry it.
      NDArray* biasQ = workspace->getBuffer("backward4d_bias", br > 0 ? biasReadShape : biasShape4, qType, context);
      if (br > 0) {
        biasQ->assign(logicalBias);
      } else {
        double biasValue = biasArg->e<double>(0);
        biasQ->assign(biasValue);
      }
      biasArg = workspaceView(biasQ, biasShape4, views);
    }
  }

  bool softmaxCausal = config.isCausal;
  if (present(forwardLogits)) {
    REQUIRE_TRUE(forwardLogits->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::backward: the forward logits have %lld elements, expected [batch, heads, seqQ, "
                 "seqKV] = %lld",
                 (long long)forwardLogits->lengthOf(), (long long)auxLength);
    asCallerShape(scores, forwardLogits)->assign(forwardLogits);
    softmaxCausal = false;
  } else {
    MmulHelper::matmul(q3, k3, scores, false, true, scale, 0.0);
    if (biasArg != nullptr) scores4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasArg, scores4, false);
    if (present(valueMask)) {
      NDArray* keyBias4 = keyMaskExclusionBias4D(valueMask, seqLenKV, qType, "backward4d_keyMaskBias", context, views);
      scores4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), keyBias4, scores4, false);
    }
  }

  // Masked row softmax (the forward's kernels): an excluded key weighs exactly 0 and a fully
  // excluded row has P = 0, so dS = P * (dP - rowsum(dP * P)) = 0 there - no gradient, no NaN.
  // CUDA writes a separate weights buffer (the kernel's pointers are restrict); the host softmax
  // runs in place on the logits it no longer needs.
  NDArray* attnWeights = scores;
  if (cudaBuild) {
    attnWeights = workspace->getBuffer("backward4d_attnWeights", scoresShape, qType, context);
    fusedCausalMaskSoftmaxCuda(scores, attnWeights, nullptr, softmaxCausal, context);
  } else {
    NDArray::preparePrimaryUse({scores}, {scores});
    BUILD_SINGLE_SELECTOR(qType, cpuMaskedRowSoftmax_, (scores, nullptr, softmaxCausal), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({scores}, {scores});
  }

  // Dropout: the forward used Pd = P * M / (1 - p) with the binary keep mask M, so
  // dV = Pd^T dO and dP = (dO V^T) * M / (1 - p) - the forward's mask, the forward's scale
  // (0 for p = 1, where every weight was dropped).
  NDArray* keepScaled = nullptr;
  NDArray* droppedWeights = attnWeights;
  if (hasDropout) {
    REQUIRE_TRUE(present(dropoutKeepMask) && dropoutKeepMask->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::backward: dropout p = %f needs the forward's keep mask with [batch, heads, "
                 "seqQ, seqKV] = %lld elements",
                 dropProbability, (long long)auxLength);
    keepScaled = workspace->getBuffer("backward4d_keepScaled", scoresShape, qType, context);
    asCallerShape(keepScaled, dropoutKeepMask)->assign(dropoutKeepMask);
    keepScaled->applyScalar(scalar::Multiply, keptWeightScale(dropProbability), keepScaled);
    droppedWeights = workspace->getBuffer("backward4d_droppedWeights", scoresShape, qType, context);
    attnWeights->applyPairwiseTransform(pairwise::Multiply, keepScaled, droppedWeights);
  }

  // dV (per query head) = Pd^T @ dO -> [b*h, skv, dv]
  NDArray* gvHeads = workspace->getBuffer("backward4d_gvHeads", {rows, seqLenKV, valueDim}, qType, context);
  MmulHelper::matmul(droppedWeights, go3, gvHeads, true, false, 1.0, 0.0);

  // dP = dO @ V^T (times the scaled keep mask under dropout)
  NDArray* dAttn = workspace->getBuffer("backward4d_dAttn", scoresShape, qType, context);
  MmulHelper::matmul(go3, v3, dAttn, false, true, 1.0, 0.0);
  if (hasDropout) dAttn->applyPairwiseTransform(pairwise::Multiply, keepScaled, dAttn);

  // Softmax backward: dS = P * (dP - rowsum(dP * P)) * scale
  NDArray* dAttnTimesP = workspace->getBuffer("backward4d_dAttnTimesP", scoresShape, qType, context);
  dAttn->applyPairwiseTransform(pairwise::Multiply, attnWeights, dAttnTimesP);
  std::vector<LongType> sumDims = {2};
  NDArray* rowSums = workspace->getBuffer("backward4d_rowSums", {rows, seqLenQ, 1}, qType, context);
  dAttnTimesP->reduceAlongDimension(reduce::Sum, rowSums, &sumDims, true);
  dAttn->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), rowSums, dAttn, false);
  dAttn->applyPairwiseTransform(pairwise::Multiply, attnWeights, dAttn);

  // dL/dBias: the bias is added to the logits unscaled, so its gradient is dL/dlogits =
  // P * (dP - rowsum(dP * P)) (dS before the scale), summed over the dims the bias broadcasts
  // along, written back through the flip into the caller's layout. Entries past seqKV of a wider
  // bias are never read by the forward: zero gradient.
  if (wantBiasGrad) {
    REQUIRE_TRUE(gradBias->isSameShape(attentionBias), 0,
                 "FlashAttentionHelper::backward: the bias gradient must have the attention bias's shape");
    NDArray* dLogits4 = workspaceView(dAttn, scores4Shape, views);
    std::vector<LongType> biasReduceDims;
    for (int d = 0; d < 4; d++) {
      if (biasShape4[static_cast<size_t>(d)] == 1 && scores4Shape[static_cast<size_t>(d)] != 1) biasReduceDims.push_back(d);
    }
    NDArray* reduced = dLogits4;
    if (!biasReduceDims.empty()) {
      reduced = workspace->getBuffer("backward4d_biasGrad", biasShape4, qType, context);
      dLogits4->reduceAlongDimension(reduce::Sum, reduced, &biasReduceDims, true);
    }
    if (attentionBias->rankOf() == 0) {
      double gradValue = reduced->e<double>(0);
      gradBias->assign(gradValue);
    } else {
      std::unique_ptr<NDArray> gradFlipped;
      std::unique_ptr<NDArray> gradRead;
      NDArray* target = gradBias;
      if (!biasPerm.empty()) {
        gradFlipped.reset(gradBias->permute(biasPerm, false, false));
        target = gradFlipped.get();
      }
      if (biasWider) {
        gradBias->nullify();
        std::vector<LongType> sliceIdx;
        for (size_t d = 0; d < biasReadShape.size(); d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(biasReadShape[d]);
        }
        gradRead.reset((*target)(sliceIdx, true));
        target = gradRead.get();
      }
      target->assign(workspaceView(reduced, biasReadShape, views));
    }
  }

  dAttn->applyScalar(scalar::Multiply, scale, dAttn);

  // dQ = dS @ K -> [b*h, sq, d]; dK (per query head) = dS^T @ Q -> [b*h, skv, d]
  NDArray* gqHeads = workspace->getBuffer("backward4d_gqHeads", {rows, seqLenQ, headDim}, qType, context);
  MmulHelper::matmul(dAttn, k3, gqHeads, false, false, 1.0, 0.0);
  NDArray* gkHeads = workspace->getBuffer("backward4d_gkHeads", {rows, seqLenKV, headDim}, qType, context);
  MmulHelper::matmul(dAttn, q3, gkHeads, true, false, 1.0, 0.0);

  // Back to [batch, seq, heads, dim]; GQA sums the query heads that share a kv head.
  auto writeBSHD = [&](NDArray* headMajorContiguous, std::vector<LongType> bhsd, NDArray* dst) {
    NDArray* view = workspaceView(headMajorContiguous, bhsd, views);
    std::unique_ptr<NDArray> permuted(view->permute(permOrder, false, false));
    dst->assign(permuted.get());
  };
  writeBSHD(gqHeads, {batch, numHeads, seqLenQ, headDim}, gradQuery);
  if (headsPerKvHead > 1) {
    std::vector<LongType> reduceDims = {2};
    NDArray* gkReduced = workspace->getBuffer("backward4d_gkReduced", {batch, numKvHeads, seqLenKV, headDim}, qType,
                                              context);
    NDArray* gvReduced = workspace->getBuffer("backward4d_gvReduced", {batch, numKvHeads, seqLenKV, valueDim}, qType,
                                              context);
    workspaceView(gkHeads, {batch, numKvHeads, headsPerKvHead, seqLenKV, headDim}, views)
        ->reduceAlongDimension(reduce::Sum, gkReduced, &reduceDims, false);
    workspaceView(gvHeads, {batch, numKvHeads, headsPerKvHead, seqLenKV, valueDim}, views)
        ->reduceAlongDimension(reduce::Sum, gvReduced, &reduceDims, false);
    writeBSHD(gkReduced, {batch, numKvHeads, seqLenKV, headDim}, gradKey);
    writeBSHD(gvReduced, {batch, numKvHeads, seqLenKV, valueDim}, gradValue);
  } else {
    writeBSHD(gkHeads, {batch, numKvHeads, seqLenKV, headDim}, gradKey);
    writeBSHD(gvHeads, {batch, numKvHeads, seqLenKV, valueDim}, gradValue);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Utility functions
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::standardAttention(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* attentionWeights, LaunchContext* context) {
  forward(query, key, value, output, config, nullptr, attentionWeights, nullptr, context);
}

void FlashAttentionHelper::repeatKVHeads(NDArray* kv, int numHeads, NDArray* output) {
  auto batch = kv->sizeAt(0);
  auto seqLen = kv->sizeAt(1);
  auto numKvHeads = kv->sizeAt(2);
  auto headDim = kv->sizeAt(3);
  int headsPerKvHead = numHeads / numKvHeads;

  if (headsPerKvHead == 1) {
    output->assign(kv);
    return;
  }

  // Use workspace buffers for intermediates
  auto workspace = AttentionWorkspace::getInstance();
  std::vector<LongType> reshapeForTile = {batch, seqLen, numKvHeads, 1, headDim};
  NDArray* kvReshaped = workspace->getBuffer("repeatKV_reshaped", reshapeForTile, kv->dataType());

  kvReshaped->assign(kv);
  kvReshaped->reshapei(reshapeForTile);

  // Tile directly into workspace buffer (no allocation)
  std::vector<LongType> reps = {1, 1, 1, static_cast<LongType>(headsPerKvHead), 1};
  std::vector<LongType> tiledShape = {batch, seqLen, numKvHeads, static_cast<LongType>(headsPerKvHead), headDim};
  NDArray* kvTiledBuf = workspace->getBuffer("repeatKV_tiled", tiledShape, kv->dataType());
  kvReshaped->tile(reps, *kvTiledBuf);

  std::vector<LongType> outShape = {batch, seqLen, static_cast<LongType>(numHeads), headDim};
  kvTiledBuf->reshapei(outShape);
  output->assign(kvTiledBuf);

  // Restore shapes for next call
  kvReshaped->reshapei({batch, seqLen, numKvHeads, headDim});
  kvTiledBuf->reshapei(tiledShape);
}

void FlashAttentionHelper::forwardWithKVCache(
    NDArray* query, KVCache* kvCache,
    NDArray* newKey, NDArray* newValue,
    NDArray* output, LongType position,
    const Config& config, LaunchContext* context) {

  kvCache->update(newKey, newValue, position);
  auto cachedKeys = kvCache->getKeys();
  auto cachedValues = kvCache->getValues();
  forward(query, cachedKeys, cachedValues, output, config, nullptr, nullptr, nullptr, context);
  if (cachedKeys != kvCache->getKeyCache()) delete cachedKeys;
  if (cachedValues != kvCache->getValueCache()) delete cachedValues;
}

//////////////////////////////////////////////////////////////////////////////
// Online Softmax State Update (FlashAttention v4 style)
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::updateSoftmaxState(SoftmaxState& state, float newMax, float newSum,
                                              float threshold) {
  if (state.sumExp == 0.0f) {
    state.maxVal = newMax;
    state.sumExp = newSum;
    state.correction = 1.0f;
    state.needsRescale = false;
    return;
  }

  float maxDiff = newMax - state.maxVal;

  if (maxDiff > threshold) {
    float rescaleFactor = sd::math::sd_exp<float, float>(state.maxVal - newMax);
    state.correction = rescaleFactor;
    state.sumExp = state.sumExp * rescaleFactor + newSum;
    state.maxVal = newMax;
    state.needsRescale = true;
  } else if (maxDiff < -threshold) {
    float rescaleFactor = sd::math::sd_exp<float, float>(newMax - state.maxVal);
    state.sumExp = state.sumExp + newSum * rescaleFactor;
    state.correction = 1.0f;
    state.needsRescale = false;
  } else {
    float maxOfMax = std::max(state.maxVal, newMax);
    state.sumExp = state.sumExp * sd::math::sd_exp<float, float>(state.maxVal - maxOfMax) +
                   newSum * sd::math::sd_exp<float, float>(newMax - maxOfMax);
    state.maxVal = maxOfMax;
    state.correction = sd::math::sd_exp<float, float>(state.maxVal - maxOfMax);
    state.needsRescale = true;
  }
}

//////////////////////////////////////////////////////////////////////////////
// Tiled Flash Attention Forward
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forwardTiled(NDArray* query, NDArray* key, NDArray* value,
                                         NDArray* output, const Config& config,
                                         NDArray* softmaxLse,
                                         LaunchContext* context) {
  auto rank = query->rankOf();
  if (rank == 3) {
    forward3D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, nullptr);
  } else {
    forward4D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, nullptr);
  }
}

void FlashAttentionHelper::forwardBatched(NDArray* query, NDArray* key, NDArray* value,
                                           NDArray* output, const Config& config,
                                           NDArray* softmaxLse,
                                           LaunchContext* context) {
  forward(query, key, value, output, config, softmaxLse, nullptr, nullptr, context);
}

void FlashAttentionHelper::computeTile(const float* queryTile, const float* keyTile,
                                        const float* valueTile, float* outputTile,
                                        SoftmaxState* states, int tileQ, int tileKV,
                                        int headDim, float scale, bool isCausal,
                                        int queryOffset, int keyOffset) {
  for (int q = 0; q < tileQ; ++q) {
    for (int k = 0; k < tileKV; ++k) {
      if (isCausal && (keyOffset + k) > (queryOffset + q)) {
        continue;
      }

      float score = 0.0f;
      for (int d = 0; d < headDim; ++d) {
        score += queryTile[q * headDim + d] * keyTile[k * headDim + d];
      }
      score *= scale;

      float expScore = sd::math::sd_exp<float, float>(score - states[q].maxVal);
      if (score > states[q].maxVal) {
        float rescale = sd::math::sd_exp<float, float>(states[q].maxVal - score);
        states[q].sumExp = states[q].sumExp * rescale + expScore;
        states[q].maxVal = score;

        for (int d = 0; d < headDim; ++d) {
          outputTile[q * headDim + d] *= rescale;
        }
      } else {
        states[q].sumExp += expScore;
      }

      float weight = expScore / states[q].sumExp;
      for (int d = 0; d < headDim; ++d) {
        outputTile[q * headDim + d] += weight * valueTile[k * headDim + d];
      }
    }
  }
}

}  // namespace sd
