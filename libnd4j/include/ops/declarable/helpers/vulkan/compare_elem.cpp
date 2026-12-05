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
// Vulkan implementation of is_non_decreasing/is_strictly_increasing's shared
// helper. CPU threads adjacent-pair comparisons with PRAGMA_REDUCE_LONG
// (helpers/cpu/compare_elem.cpp) and CUDA runs a bespoke reduction kernel
// (helpers/cuda/compare_elem.cu). Vulkan has no such kernel, but needs none:
// the same adjacent-pair-compare-then-reduce shape decomposes exactly onto
// two legacy op surfaces Vulkan already executes on-device for every dtype --
// NativeOpExecutioner::execPairwiseBoolTransform (PAIRWISE_BOOL family,
// legacy/vulkan/NativeOpExecutioner_pairwise.cpp) for the per-pair compare,
// and NativeOpExecutioner::execReduceBoolScalar (REDUCE_BOOL family,
// legacy/vulkan/NativeOpExecutioner_reduce.cpp) for the all-true fold. Only
// the orchestration (flatten, window the two adjacent views, read back the
// one final scalar through the ordinary NDArray coherence path) runs on the
// host, exactly like check_numerics.cpp's existing
// input->reduceNumber(reduce::BoolOps::IsFinite) call.
#include <array/NDArrayFactory.h>
#include <ops/declarable/helpers/compare_elem.h>

namespace sd {
namespace ops {
namespace helpers {

void compare_elem(LaunchContext* context, NDArray* input, bool isStrictlyIncreasing, bool& output) {
  const sd::LongType length = input->lengthOf();
  // length < 2 means there is no adjacent pair to violate the condition:
  // vacuously non-decreasing/strictly-increasing, matching the CPU/CUDA loop
  // bound of [0, length - 1).
  if (length < 2) {
    output = true;
    return;
  }

  // A real contiguous copy -- the same data every backend's own
  // _compare_elem touches, just materialized once instead of indexed
  // per-element -- so the two adjacent-element views below are plain
  // interval subarrays of a flat, contiguous buffer regardless of the
  // original array's shape/strides/order.
  NDArray* flat = input->dup(input->ordering());
  if (!flat->reshapei(flat->ordering(), {length})) {
    delete flat;
    THROW_EXCEPTION("compare_elem (Vulkan): failed to flatten a freshly duplicated contiguous array");
  }

  NDArray* earlier = (*flat)({0, length - 1});
  NDArray* later = (*flat)({1, length});

  NDArray* satisfied = NDArrayFactory::create(DataType::BOOL, flat->ordering(), {length - 1}, context);
  // later[i] OP earlier[i] for every adjacent pair i: GreaterThanOrEqual for
  // non-decreasing, GreaterThan for strictly-increasing -- the same direction
  // CPU/CUDA's val1 (op) val0 comparison uses (val1 is the later element).
  later->applyPairwiseTransform(
      isStrictlyIncreasing ? pairwise::GreaterThan : pairwise::GreaterThanOrEqual, earlier, satisfied, nullptr);

  NDArray* allSatisfied = satisfied->reduceNumber(reduce::BoolOps::All);
  output = allSatisfied->e<bool>(0);

  delete allSatisfied;
  delete satisfied;
  delete later;
  delete earlier;
  delete flat;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
