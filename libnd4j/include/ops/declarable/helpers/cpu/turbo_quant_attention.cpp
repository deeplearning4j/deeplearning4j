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
#include <execution/Threads.h>
#include <array/NDArrayFactory.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_turbo_quant_attention)

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void tqaRunSpinOrParallel_(LongType totalWork, LongType workOps, Fn&& fn) {
  if (totalWork <= 1 || workOps <= 4096) {
    if (totalWork > 0) fn(0, totalWork);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalWork;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalWork / c->numTasks;
    const LongType rem = c->totalWork % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (workOps <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalWork, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalWork, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalWork, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalWork, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalWork, 1, std::min<LongType>(totalWork, physMax));
}
}  // namespace

template <typename T>
static void turboQuantAttentionForward_(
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

  // The dot products, the QJL projection, the softmax statistics and the P.V sum run in AccT (FLOAT for
  // HALF/BFLOAT16, T otherwise): the accumulator the CUDA kernel uses (AccType<T>). The former T-typed sums
  // lost precision in HALF/BFLOAT16, and the former float-only exp narrowed a DOUBLE run back to float.
  using AccT = typename simdOps::AggregateType<T>::type;

  // Extract dimensions
  const sd::LongType batch = query->sizeAt(0);
  const sd::LongType numHeads = query->sizeAt(1);
  const sd::LongType seqQ = query->sizeAt(2);
  const sd::LongType headDim = query->sizeAt(3);
  const sd::LongType seqK = kMse->sizeAt(2);

  // A present attention mask is added to every score, so it must be addressable: a rank other than 4 used to
  // be skipped silently (the scores were left unmasked). The generic op validates the shape; a direct
  // helper caller gets the same failure instead of an unmasked softmax.
  const bool hasMask = attentionMask != nullptr && attentionMask->lengthOf() > 0;
  if (hasMask && attentionMask->rankOf() != 4) {
    THROW_EXCEPTION("turbo_quant_attention: the attention mask must be rank 4 [B, 1, 1, Sk]");
  }

  AccT scale = static_cast<AccT>(config.scale);
  if (config.scale <= 0.0) {
    scale = static_cast<AccT>(1.0) / sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(headDim));
  }

  // QJL correction factor: sqrt(π/2) / m
  const AccT qjlCorrectionScale = sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(M_PI / 2.0)) / static_cast<AccT>(headDim);

  // Direct stride-derived pointers (view-safe, avoids per-element NDArray::e<T>/p<T> dispatch inside loops).
  const T* qPtr = query->bufferAsT<T>();
  const sd::LongType qS0 = query->strideAt(0), qS1 = query->strideAt(1), qS2 = query->strideAt(2), qS3 = query->strideAt(3);
  const T* kPtr = kMse->bufferAsT<T>();
  const sd::LongType kS0 = kMse->strideAt(0), kS1 = kMse->strideAt(1), kS2 = kMse->strideAt(2), kS3 = kMse->strideAt(3);
  const int8_t* signPtr = qjlSigns->bufferAsT<int8_t>();
  const sd::LongType sS0 = qjlSigns->strideAt(0), sS1 = qjlSigns->strideAt(1), sS2 = qjlSigns->strideAt(2), sS3 = qjlSigns->strideAt(3);
  const T* normPtr = residualNorms->bufferAsT<T>();
  const sd::LongType nS0 = residualNorms->strideAt(0), nS1 = residualNorms->strideAt(1), nS2 = residualNorms->strideAt(2);
  const T* qjlPtr = qjlMatrix->bufferAsT<T>();
  const sd::LongType mS0 = qjlMatrix->strideAt(0), mS1 = qjlMatrix->strideAt(1);
  const T* vPtr = values->bufferAsT<T>();
  const sd::LongType vS0 = values->strideAt(0), vS1 = values->strideAt(1), vS2 = values->strideAt(2), vS3 = values->strideAt(3);
  T* outPtr = output->bufferAsT<T>();
  const sd::LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);

  const T* maskPtr = hasMask ? attentionMask->bufferAsT<T>() : nullptr;
  const sd::LongType maskMaxB = hasMask ? (attentionMask->sizeAt(0) - 1) : 0;
  const sd::LongType maskMaxK = hasMask ? (attentionMask->sizeAt(3) - 1) : 0;
  const sd::LongType maskS0 = hasMask ? attentionMask->strideAt(0) : 0;
  const sd::LongType maskS3 = hasMask ? attentionMask->strideAt(3) : 0;

  const sd::LongType totalHeads = batch * numHeads;
  const sd::LongType workOps = totalHeads * seqQ * (seqK * headDim + headDim * headDim);

  // Process each batch and head independently
  tqaRunSpinOrParallel_(totalHeads, workOps, [&](sd::LongType start, sd::LongType stop) {
    std::vector<AccT> qVec(static_cast<size_t>(headDim));
    std::vector<AccT> qProj(static_cast<size_t>(headDim));
    std::vector<AccT> scores(static_cast<size_t>(seqK));
    std::vector<AccT> weights(static_cast<size_t>(seqK));

    for (sd::LongType bh = start; bh < stop; ++bh) {
      const sd::LongType b = bh / numHeads;
      const sd::LongType h = bh % numHeads;
      const T* qBH = qPtr + b * qS0 + h * qS1;
      const T* kBH = kPtr + b * kS0 + h * kS1;
      const int8_t* signBH = signPtr + b * sS0 + h * sS1;
      const T* normBH = normPtr + b * nS0 + h * nS1;
      const T* vBH = vPtr + b * vS0 + h * vS1;
      T* outBH = outPtr + b * oS0 + h * oS1;
      const T* maskB = hasMask ? (maskPtr + std::min(b, maskMaxB) * maskS0) : nullptr;

      for (sd::LongType sq = 0; sq < seqQ; sq++) {
        const T* qRow = qBH + sq * qS2;
        for (sd::LongType d = 0; d < headDim; ++d) {
          qVec[static_cast<size_t>(d)] = static_cast<AccT>(qRow[d * qS3]);
        }

        // Hoist QJL query projection q_proj = q @ S^T once per query position (independent of sk):
        // preserves exact per-d dot product arithmetic order while eliminating O(seqK * headDim^2) redundant work.
        for (sd::LongType d = 0; d < headDim; ++d) {
          const T* sRow = qjlPtr + d * mS0;
          AccT qProjD = static_cast<AccT>(0);
          for (sd::LongType j = 0; j < headDim; ++j) {
            qProjD += qVec[static_cast<size_t>(j)] * static_cast<AccT>(sRow[j * mS1]);
          }
          qProj[static_cast<size_t>(d)] = qProjD;
        }

        // First pass: compute scores and find max for numerical stability
        AccT maxScore = -std::numeric_limits<AccT>::infinity();
        for (sd::LongType sk = 0; sk < seqK; sk++) {
          const T* kRow = kBH + sk * kS2;
          AccT term1 = static_cast<AccT>(0);
          for (sd::LongType d = 0; d < headDim; d++) {
            term1 += qVec[static_cast<size_t>(d)] * static_cast<AccT>(kRow[d * kS3]);
          }

          const int8_t* signRow = signBH + sk * sS2;
          AccT qjlIp = static_cast<AccT>(0);
          for (sd::LongType d = 0; d < headDim; d++) {
            qjlIp += qProj[static_cast<size_t>(d)] * static_cast<AccT>(signRow[d * sS3]);
          }

          const AccT residualNorm = static_cast<AccT>(normBH[sk * nS2]);
          const AccT term2 = residualNorm * qjlCorrectionScale * qjlIp;
          AccT score = (term1 + term2) * scale;

          if (hasMask) {
            const sd::LongType msk = std::min(sk, maskMaxK);
            score += static_cast<AccT>(maskB[msk * maskS3]);
          }

          scores[static_cast<size_t>(sk)] = score;
          if (score > maxScore) maxScore = score;
        }

        // ---- Step 2: Softmax ----
        AccT sumExp = static_cast<AccT>(0);
        for (sd::LongType sk = 0; sk < seqK; sk++) {
          weights[static_cast<size_t>(sk)] = sd::math::sd_exp<AccT, AccT>(scores[static_cast<size_t>(sk)] - maxScore);
          sumExp += weights[static_cast<size_t>(sk)];
        }
        if (sumExp > static_cast<AccT>(0)) {
          for (sd::LongType sk = 0; sk < seqK; sk++) {
            weights[static_cast<size_t>(sk)] /= sumExp;
          }
        }

        // ---- Step 3: Weighted sum of values ----
        T* outRow = outBH + sq * oS2;
        for (sd::LongType d = 0; d < headDim; d++) {
          AccT acc = static_cast<AccT>(0);
          const T* vCol = vBH + d * vS3;
          for (sd::LongType sk = 0; sk < seqK; sk++) {
            acc += weights[static_cast<size_t>(sk)] * static_cast<AccT>(vCol[sk * vS2]);
          }
          outRow[d * oS3] = static_cast<T>(acc);
        }
      }
    }
  });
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

  BUILD_SINGLE_SELECTOR(query->dataType(), turboQuantAttentionForward_,
                        (query, kMse, qjlSigns, residualNorms, qjlMatrix, values,
                         attentionMask, output, config, context),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_turbo_quant_attention)
