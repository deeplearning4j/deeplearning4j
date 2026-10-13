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

SD_LIB_HIDDEN Status topKFunctor(LaunchContext* context, NDArray* input, NDArray* values,
                                     NDArray* indices, const LongType k, bool needSort);

SD_LIB_HIDDEN Status inTopKFunctor(LaunchContext* context, NDArray* predictions, NDArray* targets,
                                       NDArray* output, const LongType k);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
