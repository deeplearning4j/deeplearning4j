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
#include <system/op_boilerplate.h>
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#if NOT_EXCLUDED(OP_turbo_quant_attention)

namespace sd {
namespace ops {
namespace helpers {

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
  auto batch = query->sizeAt(0);
  auto numHeads = query->sizeAt(1);
  auto seqQ = query->sizeAt(2);
  auto headDim = query->sizeAt(3);
  auto seqK = kMse->sizeAt(2);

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

  // Process each batch and head independently
  auto heads = PRAGMA_THREADS_FOR_2D {
  for (sd::LongType b = start_x; b < stop_x; b++) {
    for (sd::LongType h = start_y; h < stop_y; h++) {
      for (sd::LongType sq = 0; sq < seqQ; sq++) {

        // ---- Step 1: Compute asymmetric attention scores for all key positions ----
        // For each key position sk:
        //   term1 = dot(q, k_mse)
        //   q_proj = q @ S^T   (project query through QJL matrix)
        //   qjl_ip = dot(q_proj, signs_sk)
        //   term2 = ||r_sk|| * sqrt(π/2)/m * qjl_ip
        //   score = (term1 + term2) * scale + mask

        // Get query vector for this position
        // q: [headDim]

        // First pass: compute scores and find max for numerical stability
        AccT maxScore = -std::numeric_limits<AccT>::infinity();
        std::vector<AccT> scores(seqK);

        for (sd::LongType sk = 0; sk < seqK; sk++) {
          // Term 1: dot(q, k_mse)
          AccT term1 = static_cast<AccT>(0);
          for (sd::LongType d = 0; d < headDim; d++) {
            const AccT qVal = static_cast<AccT>(query->e<T>(b, h, sq, d));
            const AccT kVal = static_cast<AccT>(kMse->e<T>(b, h, sk, d));
            term1 += qVal * kVal;
          }

          // Term 2: QJL correction
          // Project query: q_proj = q @ S^T
          // Then dot with signs
          AccT qjlIp = static_cast<AccT>(0);
          for (sd::LongType d = 0; d < headDim; d++) {
            // q_proj[d] = sum_j q[j] * S[d][j]  (S is [D, D])
            AccT qProjD = static_cast<AccT>(0);
            for (sd::LongType j = 0; j < headDim; j++) {
              qProjD += static_cast<AccT>(query->e<T>(b, h, sq, j)) * static_cast<AccT>(qjlMatrix->e<T>(d, j));
            }
            const AccT signVal = static_cast<AccT>(qjlSigns->e<int8_t>(b, h, sk, d));
            qjlIp += qProjD * signVal;
          }

          const AccT residualNorm = static_cast<AccT>(residualNorms->e<T>(b, h, sk));
          const AccT term2 = residualNorm * qjlCorrectionScale * qjlIp;

          AccT score = (term1 + term2) * scale;

          // Apply attention mask (rank 4 [B, 1, 1, Sk], checked above; a size-1 batch / key extent broadcasts)
          if (hasMask) {
            auto mb = std::min(b, attentionMask->sizeAt(0) - 1);
            auto mh = std::min((sd::LongType)0, attentionMask->sizeAt(1) - 1);
            auto msq = std::min((sd::LongType)0, attentionMask->sizeAt(2) - 1);
            auto msk = std::min(sk, attentionMask->sizeAt(3) - 1);
            score += static_cast<AccT>(attentionMask->e<T>(mb, mh, msq, msk));
          }

          scores[sk] = score;
          if (score > maxScore) maxScore = score;
        }

        // ---- Step 2: Softmax ----
        AccT sumExp = static_cast<AccT>(0);
        std::vector<AccT> weights(seqK);
        for (sd::LongType sk = 0; sk < seqK; sk++) {
          weights[sk] = sd::math::sd_exp<AccT, AccT>(scores[sk] - maxScore);
          sumExp += weights[sk];
        }
        if (sumExp > static_cast<AccT>(0)) {
          for (sd::LongType sk = 0; sk < seqK; sk++) {
            weights[sk] /= sumExp;
          }
        }

        // ---- Step 3: Weighted sum of values ----
        for (sd::LongType d = 0; d < headDim; d++) {
          AccT acc = static_cast<AccT>(0);
          for (sd::LongType sk = 0; sk < seqK; sk++) {
            acc += weights[sk] * static_cast<AccT>(values->e<T>(b, h, sk, d));
          }
          output->p<T>(b, h, sq, d, static_cast<T>(acc));
        }
      }
    }
  }
  };
  samediff::Threads::parallel_for(heads, 0, batch, 1, 0, numHeads, 1);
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
