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
// Warp and block merges of a positional fold (abs_max_fold.h): every thread folds its own elements, then the threads
// exchange (value, position) partials. ADR-0182's merge contract: a warp shuffle is an UNORDERED site, so the partials
// carry the element position and merge through the index form, which is commutative and associative. Every lane and
// thread therefore ends with the same winner, whatever the pairing order.
//
// CUDA-only (warp shuffles): include only from .cu files. Full-warp masks: blockDim.x must be a multiple of 32, as
// for device_primitives.cuh.
//

#ifndef LIBND4J_POSITIONAL_REDUCE_CUH
#define LIBND4J_POSITIONAL_REDUCE_CUH

#include <ops/declarable/helpers/abs_max_fold.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

constexpr int POSITIONAL_REDUCE_WARP_SIZE = 32;
// A block holds at most 1024 threads, so a block merge has at most 32 warp partials.
constexpr int POSITIONAL_REDUCE_MAX_WARPS = 1024 / POSITIONAL_REDUCE_WARP_SIZE;

// Merges the partials of a full warp; every lane returns holding the warp's fold (xor butterfly).
template <typename AccT>
SD_DEVICE SD_INLINE void warpAllMergeAbsMaxFold(AbsMaxFold<AccT>& fold) {
  for (int mask = POSITIONAL_REDUCE_WARP_SIZE / 2; mask > 0; mask /= 2) {
    const AccT otherValue = __shfl_xor_sync(0xffffffff, fold.best.value, mask);
    const LongType otherIndex = __shfl_xor_sync(0xffffffff, fold.best.index, mask);
    fold.merge(::functions::indexreduce::IndexValue<AccT>(otherValue, otherIndex));
  }
}

// Merges the partials of the whole block and returns the row's value on EVERY thread. `scratch` holds one partial per
// warp (POSITIONAL_REDUCE_MAX_WARPS entries); every thread reads all of them (broadcast reads), and the merge ends with
// a barrier, so the caller may reuse the scratch at once (for the next row of a block-stride loop).
template <typename AccT>
SD_DEVICE SD_INLINE AccT blockAllMergeAbsMaxFold(AbsMaxFold<AccT> fold,
                                                 ::functions::indexreduce::IndexValue<AccT>* scratch) {
  const int lane = threadIdx.x % POSITIONAL_REDUCE_WARP_SIZE;
  const int warp = threadIdx.x / POSITIONAL_REDUCE_WARP_SIZE;
  const int numWarps = (blockDim.x + POSITIONAL_REDUCE_WARP_SIZE - 1) / POSITIONAL_REDUCE_WARP_SIZE;

  warpAllMergeAbsMaxFold<AccT>(fold);
  if (lane == 0) scratch[warp] = fold.best;
  __syncthreads();

  AbsMaxFold<AccT> block;
  for (int w = 0; w < numWarps; ++w) block.merge(scratch[w]);
  __syncthreads();
  return block.value();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_POSITIONAL_REDUCE_CUH
