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
#ifndef __IMAGE_SUPPRESSION_H_HELPERS__
#define __IMAGE_SUPPRESSION_H_HELPERS__
#include <array/NDArray.h>
#include <array/ShapeList.h>
#include <graph/Context.h>
#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_non_max_suppression) || NOT_EXCLUDED(OP_non_max_suppression_v3) || \
    NOT_EXCLUDED(OP_non_max_suppression_overlaps)
namespace sd {
namespace ops {
namespace helpers {

/**
 * Selection contract shared by non_max_suppression (V2), non_max_suppression_v3 (V3) and
 * non_max_suppression_overlaps (OVERLAPS) on every backend:
 *  - NaN scores are never candidates. V2 keeps score >= scoreThreshold; V3 and OVERLAPS keep
 *    score > scoreThreshold.
 *  - Candidates are visited by descending score; equal scores (including -0.0 and 0.0) visit
 *    the lower index first.
 *  - A candidate is compared only with already selected boxes. V2 suppresses when the
 *    similarity > overlapThreshold; V3 and OVERLAPS when similarity >= overlapThreshold.
 *  - V2 and V3 similarity is the IoU of boxes [y1, x1, y2, x2] after min/max normalization of
 *    each box's corners; a box with area <= 0 has IoU 0 with every box. OVERLAPS reads
 *    overlaps[candidate][selected].
 *  - At most capacity = min(maxOut, N) indices are selected.
 * Scores, thresholds and similarities are compared in NmsAccType of the input dtype.
 */
enum class NmsVariant : int { V2 = 0, V3 = 1, OVERLAPS = 2 };

template <typename T>
struct NmsAccType {
  using type = float;
};
template <>
struct NmsAccType<double> {
  using type = double;
};

// NaN compares false either way, so a NaN score is never a candidate.
template <typename A>
SD_HOST_DEVICE SD_INLINE bool nmsIsCandidate(NmsVariant variant, A score, A scoreThreshold) {
  return variant == NmsVariant::V2 ? score >= scoreThreshold : score > scoreThreshold;
}

template <typename A>
SD_HOST_DEVICE SD_INLINE bool nmsSuppresses(NmsVariant variant, A similarity, A overlapThreshold) {
  return variant == NmsVariant::V2 ? similarity > overlapThreshold : similarity >= overlapThreshold;
}

// Strict visiting order of two candidates: higher score first, then lower index.
template <typename A>
SD_HOST_DEVICE SD_INLINE bool nmsVisitsBefore(A scoreA, LongType a, A scoreB, LongType b) {
  return scoreA > scoreB || (scoreA == scoreB && a < b);
}

template <typename A>
SD_HOST_DEVICE SD_INLINE A nmsIou(A ay1, A ax1, A ay2, A ax2, A by1, A bx1, A by2, A bx2) {
  const A zero = static_cast<A>(0);
  const A aYMin = ay1 < ay2 ? ay1 : ay2, aYMax = ay1 < ay2 ? ay2 : ay1;
  const A aXMin = ax1 < ax2 ? ax1 : ax2, aXMax = ax1 < ax2 ? ax2 : ax1;
  const A bYMin = by1 < by2 ? by1 : by2, bYMax = by1 < by2 ? by2 : by1;
  const A bXMin = bx1 < bx2 ? bx1 : bx2, bXMax = bx1 < bx2 ? bx2 : bx1;
  const A areaA = (aYMax - aYMin) * (aXMax - aXMin);
  const A areaB = (bYMax - bYMin) * (bXMax - bXMin);
  if (areaA <= zero || areaB <= zero) return zero;
  const A interY = (aYMax < bYMax ? aYMax : bYMax) - (aYMin > bYMin ? aYMin : bYMin);
  const A interX = (aXMax < bXMax ? aXMax : bXMax) - (aXMin > bXMin ? aXMin : bXMin);
  const A inter = (interY > zero ? interY : zero) * (interX > zero ? interX : zero);
  return inter / (areaA + areaB - inter);
}

// Similarity of `candidate` against the already selected `chosen`. `data` points at the
// [N, 4] boxes (V2, V3) or the [N, N] overlaps matrix (OVERLAPS) with strides s0, s1.
template <typename A, typename T>
SD_HOST_DEVICE SD_INLINE A nmsSimilarity(NmsVariant variant, const T* data, LongType s0, LongType s1,
                                         LongType candidate, LongType chosen) {
  if (variant == NmsVariant::OVERLAPS) return static_cast<A>(data[candidate * s0 + chosen * s1]);
  const T* a = data + candidate * s0;
  const T* b = data + chosen * s0;
  return nmsIou<A>(static_cast<A>(a[0]), static_cast<A>(a[s1]), static_cast<A>(a[2 * s1]),
                   static_cast<A>(a[3 * s1]), static_cast<A>(b[0]), static_cast<A>(b[s1]),
                   static_cast<A>(b[2 * s1]), static_cast<A>(b[3 * s1]));
}

/**
 * Backend selection. `output` is the INT32 capacity vector (length >= 1, stride 1 when
 * longer than one element); `count` is an INT64 scalar. Writes the selected indices to
 * output[0, count) in visiting order, zeroes output[count, capacity) and writes the count
 * on the device. Boxes and scores share one floating dtype.
 */
SD_LIB_HIDDEN void nonMaxSuppression(LaunchContext* context, NmsVariant variant, NDArray* boxes, NDArray* scores,
                                     double overlapThreshold, double scoreThreshold, NDArray* output,
                                     NDArray* count);

/**
 * Op body shared by the three ops: reads maxOut (input 2 or integer argument 0) and the
 * thresholds (inputs 3 and 4, else floating arguments 0 and 1), validates, runs the backend
 * selection and narrows `output` from the capacity to [count] (an empty INT32 vector when
 * nothing is selected). The data buffer keeps its capacity.
 */
SD_LIB_HIDDEN Status nonMaxSuppressionOp(graph::Context& block, NmsVariant variant, NDArray* output,
                                         const char* opName);

/**
 * Shape function shared by the three ops: the INT32 capacity vector [min(maxOut, N)], an
 * empty INT32 vector when the capacity is 0. Reads maxOut but no box or score values.
 */
SD_LIB_HIDDEN ShapeList* nonMaxSuppressionShape(ShapeList* inputShape, graph::Context& block, const char* opName);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
#endif
