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
//  @author sgazeos@gmail.com
//
#ifndef __TOP_K_HELPERS__
#define __TOP_K_HELPERS__
#include <array/NDArray.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// top_k cross-backend contract (CPU helpers/cpu/top_k.cpp, CUDA helpers/cuda/top_k.cu, Vulkan
// TopKToSpirv, MPS platform helper) — identical values AND indices on every backend:
//
//   * Rank: along the last dimension, element (a, ia) ranks ahead of (b, ib) iff a > b, or a and b
//     are equal and ia < ib (ties: LOWER index first, TensorFlow's documented tie rule). NaN ranks
//     above every non-NaN value (including +inf); NaNs are equal to each other, so they are ordered
//     by index too. This is a strict total order, so the selected set is unique.
//   * Selection: the k highest-ranked elements of each row.
//   * sorted = true  (default): output in rank order (descending value, ties by ascending index).
//   * sorted = false: the SAME selected set, output in ascending index order.
//
// in_top_k uses the same order, so it agrees with top_k on every backend: out[r] is true iff
// target t = targets[r] is in [0, width) and fewer than k elements of row r rank before
// (pred[r, t], t) under topKRanksBefore — exactly "t is among top_k(pred[r], k) indices". An
// out-of-range target is false; k <= 0 gives false.
namespace detail {

// Branchless signed-magnitude integer key for IEEE-754 binary16 / bfloat16 sorting
// (TVM PR #21362): replaces up to 4 software float32 decodes per comparison with integer
// bit operations on CPUs lacking scalar FP16 arithmetic (e.g., Raspberry Pi 4B Cortex-A72,
// x86-64). Both -0.0 and +0.0 map to 0; every NaN maps to the single sentinel 0x10000
// strictly above +inf, matching topKRanksBefore / legacySortComesBefore / legacySortExchangeGreater
// bit-for-bit across all 65,536 bit patterns.
SD_INLINE SD_HOST_DEVICE int32_t float16SortKey(const float16 v) {
  const uint16_t bits = static_cast<uint16_t>(v.data.getX());
  const uint16_t mag = bits & 0x7FFFu;
  if (mag > 0x7C00u) return 0x10000;
  const int32_t signMask = -static_cast<int32_t>(bits >> 15);
  return (static_cast<int32_t>(mag) ^ signMask) - signMask;
}

SD_INLINE SD_HOST_DEVICE int32_t bfloat16SortKey(const bfloat16 v) {
  const uint16_t bits = v._data;
  const uint16_t mag = bits & 0x7FFFu;
  if (mag > 0x7F80u) return 0x10000;
  const int32_t signMask = -static_cast<int32_t>(bits >> 15);
  return (static_cast<int32_t>(mag) ^ signMask) - signMask;
}

}  // namespace detail

template <typename T>
SD_INLINE SD_HOST_DEVICE bool topKRanksBefore(const T a, const LongType ia, const T b, const LongType ib) {
  const bool aNaN = !(a == a);
  const bool bNaN = !(b == b);
  if (aNaN || bNaN) {
    if (aNaN && bNaN) return ia < ib;
    return aNaN;
  }
  if (a > b) return true;
  if (b > a) return false;
  return ia < ib;
}

template <>
SD_INLINE SD_HOST_DEVICE bool topKRanksBefore<float16>(const float16 a, const LongType ia, const float16 b,
                                                       const LongType ib) {
  const int32_t ka = detail::float16SortKey(a);
  const int32_t kb = detail::float16SortKey(b);
  return (ka != kb) ? (ka > kb) : (ia < ib);
}

template <>
SD_INLINE SD_HOST_DEVICE bool topKRanksBefore<bfloat16>(const bfloat16 a, const LongType ia, const bfloat16 b,
                                                        const LongType ib) {
  const int32_t ka = detail::bfloat16SortKey(a);
  const int32_t kb = detail::bfloat16SortKey(b);
  return (ka != kb) ? (ka > kb) : (ia < ib);
}

// legacy_sort[_tad]/legacy_sort_by_key/by_value[_tad] cross-backend stability contract (ADR-0141
// ORDER token, ADR-0128), the directional sibling of topKRanksBefore above: unlike top_k (always
// "biggest first", no direction), legacy_sort carries a `descending` flag, so NaN placement and
// the key comparison both flip with it -- NaN behaves like +infinity under ordinary magnitude
// comparison, ranking after every non-NaN key in ascending order and before every non-NaN key in
// descending order, exactly where an ordinary large value would land. The original-index
// tie-break (including NaN tied with NaN) is ALWAYS ascending, in BOTH directions -- stability
// must never reverse with `descending`. graph/kernelspec/BitonicNetwork.h's STABILITY note states
// this same policy for every EXPAND lane; this is the one native definition of it.
//
// Two shapes exist for the one policy, not two policies: `legacySortComesBefore` is a direct
// "is (a, ia) strictly before (b, ib) in the final output" comparator for a CPU-style
// std::sort-shaped caller, where ties resolve straight to ascending index. `legacySortExchangeGreater`
// is for CUDA's bitonic/odd-even networks (loops/cuda/specials/bitonicSortStep.cu,
// bitonicArbitraryStep.cu, oesTad.cu), whose own pre-existing exchange formulas uniformly flip
// whatever boolean they are given by `descending` (the shape `descending ? !G : G`, equivalently
// EQ(!descending, G)); feeding that formula a direction-FIXED tie-break would let its own ambient
// flip invert the tie-break's observed direction under `descending=true`. The tie branch below is
// pre-counter-rotated (`descending ? (ia < ib) : (ia > ib)`) specifically so that after the
// caller's own flip is applied, the OBSERVED tie order comes out ascending-index either way --
// this still forms a valid strict total order for a fixed `descending`, so the bitonic/odd-even
// network's own compare-exchange correctness (which holds for any such order, not just numeric
// magnitude) carries the same stability guarantee through every call site.
template <typename T>
SD_INLINE SD_HOST_DEVICE bool legacySortComesBefore(const T a, const LongType ia, const T b, const LongType ib,
                                                     const bool descending) {
  const bool aNaN = !(a == a);
  const bool bNaN = !(b == b);
  if (aNaN != bNaN) {
    return descending ? aNaN : bNaN;
  }
  if (!aNaN && a != b) {
    return descending ? (a > b) : (a < b);
  }
  // Tie (equal keys, or both NaN): the original index always sorts ascending, independent of
  // `descending` -- direction flips the key comparison only, never the tie-break.
  return ia < ib;
}

template <>
SD_INLINE SD_HOST_DEVICE bool legacySortComesBefore<float16>(const float16 a, const LongType ia, const float16 b,
                                                             const LongType ib, const bool descending) {
  const int32_t ka = detail::float16SortKey(a);
  const int32_t kb = detail::float16SortKey(b);
  if (ka != kb) return descending ? (ka > kb) : (ka < kb);
  return ia < ib;
}

template <>
SD_INLINE SD_HOST_DEVICE bool legacySortComesBefore<bfloat16>(const bfloat16 a, const LongType ia, const bfloat16 b,
                                                              const LongType ib, const bool descending) {
  const int32_t ka = detail::bfloat16SortKey(a);
  const int32_t kb = detail::bfloat16SortKey(b);
  if (ka != kb) return descending ? (ka > kb) : (ka < kb);
  return ia < ib;
}

template <typename T>
SD_INLINE SD_HOST_DEVICE bool legacySortExchangeGreater(const T a, const LongType ia, const T b, const LongType ib,
                                                         const bool descending) {
  const bool aNaN = !(a == a);
  const bool bNaN = !(b == b);
  if (aNaN != bNaN) {
    // NaN is the "raw greatest" magnitude here, direction-independent on its own: the caller's
    // own EQ(!descending, Greater)-shaped exchange formula flips this the same way it flips any
    // ordinary large value, landing NaN last in ascending order and first in descending order --
    // exactly legacySortComesBefore's NaN policy.
    return aNaN;
  }
  if (!aNaN && a != b) return a > b;
  // Tie (equal keys, or both NaN): pre-counter-rotated against the caller's own direction flip,
  // see the doc comment above, so the OBSERVED result is always ascending original index in BOTH
  // directions.
  return descending ? (ia < ib) : (ia > ib);
}

template <>
SD_INLINE SD_HOST_DEVICE bool legacySortExchangeGreater<float16>(const float16 a, const LongType ia, const float16 b,
                                                                 const LongType ib, const bool descending) {
  const int32_t ka = detail::float16SortKey(a);
  const int32_t kb = detail::float16SortKey(b);
  if (ka != kb) return ka > kb;
  return descending ? (ia < ib) : (ia > ib);
}

template <>
SD_INLINE SD_HOST_DEVICE bool legacySortExchangeGreater<bfloat16>(const bfloat16 a, const LongType ia, const bfloat16 b,
                                                                  const LongType ib, const bool descending) {
  const int32_t ka = detail::bfloat16SortKey(a);
  const int32_t kb = detail::bfloat16SortKey(b);
  if (ka != kb) return ka > kb;
  return descending ? (ia < ib) : (ia > ib);
}

SD_LIB_HIDDEN Status topKFunctor(LaunchContext* context, NDArray* input, NDArray* values,
                                     NDArray* indices, const LongType k, bool needSort);

SD_LIB_HIDDEN Status inTopKFunctor(LaunchContext* context, NDArray* predictions, NDArray* targets,
                                       NDArray* output, const LongType k);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
