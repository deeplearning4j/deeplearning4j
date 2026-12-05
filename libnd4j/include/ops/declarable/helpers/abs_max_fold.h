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
// The absolute-maximum fold of every quantize scale: fp8_quantize (per token and per group), kv_cache_quantize
// (INT8, FP8, INT4) and dot_product_attention_v2's in-place quantised KV write, on the CPU and the CUDA helpers.
//
// ADR-0182 NaN-first (user ruling 2026-11-26, INC-513fe7ccf87b; no named exception for quantize scales): the fold is
// reduce::AMax's own order, not a restatement of it. A partial is an IndexValue holding simdOps::storedMagnitude(x)
// (|x| with only the sign cleared, the payload kept) and the element's position in the row; a candidate replaces it
// through simdOps::positionalMagnitudeMaxReplaces (ops.h), the comparator DECLARE_POSITIONAL_EXTREMUM_REDUCE_OP(AMax)
// folds and merges with. So over a row in logical order:
//   - the FIRST NaN wins, with its payload;
//   - otherwise the strictly larger magnitude, a tie keeping the lower position;
//   - identity 0: an empty or all-zero row folds to 0 (the scale helpers map 0 to 1).
// The merge is the index form (commutative and associative), so the result is the same for every chunking and thread
// split: an ascending scan calls offer, a CUDA reduction merges per-thread partials (cuda/positional_reduce.cuh).
//

#ifndef LIBND4J_HELPERS_ABS_MAX_FOLD_H
#define LIBND4J_HELPERS_ABS_MAX_FOLD_H

#include <array/DataTypeUtils.h>
#include <ops/ops.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

template <typename AccT>
struct AbsMaxFold {
  // The empty partial: reduce::AMax's identity at a position past every element, so any element beats or ties it.
  ::functions::indexreduce::IndexValue<AccT> best{static_cast<AccT>(0), DataTypeUtils::max<LongType>()};

  // Element x (already converted to AccT) at `position` in its row.
  SD_INLINE SD_HOST_DEVICE void offer(AccT x, LongType position) {
    merge(::functions::indexreduce::IndexValue<AccT>(simdOps::storedMagnitude<AccT>(x), position));
  }

  // Another partial of the same row (any order).
  SD_INLINE SD_HOST_DEVICE void merge(const ::functions::indexreduce::IndexValue<AccT>& other) {
    if (simdOps::positionalMagnitudeMaxReplaces<AccT>(best, other)) best = other;
  }

  SD_INLINE SD_HOST_DEVICE AccT value() const { return best.value; }
};

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_ABS_MAX_FOLD_H
