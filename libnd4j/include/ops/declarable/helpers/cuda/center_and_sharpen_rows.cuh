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
// The CUDA lane of center_and_sharpen's row (helpers/center_and_sharpen.h): the block-cooperative fold of a row's
// softmax max and floored sum, shared by the forward kernel (center_and_sharpen.cu) and the backward kernels
// (center_and_sharpen_bp.cu). The math is kernelspec/RowSoftmaxTemplates.h's; only the walk and the block reductions
// are CUDA's.
//

#ifndef LIBND4J_HELPERS_CUDA_CENTER_AND_SHARPEN_ROWS_CUH
#define LIBND4J_HELPERS_CUDA_CENTER_AND_SHARPEN_ROWS_CUH

#include <execution/cuda/LaunchDims.h>
#include <ops/declarable/helpers/center_and_sharpen.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Named launch dims of the center_and_sharpen and center_and_sharpen_bp kernels: registry key "center_and_sharpen". GRID = cap on
// the blocks (the row kernels run one block per row and grid-stride over the rows; the bp column kernel grid-strides over the
// columns), BLOCK = cap on the threads per block (the row kernels use min(centerAndSharpenThreads(dim), BLOCK), a warp
// multiple, because their block reductions use full-warp shuffles; the bp column kernel uses BLOCK itself), SHARED = dynamic
// shared bytes (the kernels use only static shared). Validated before a public entry allocates scratch or opens its bracket.
SD_INLINE dim3 centerAndSharpenDims() {
  const dim3 dims = getLaunchDims("center_and_sharpen");
  if (dims.x < 1 || dims.y < 32 || dims.y > 1024 || dims.y % 32 != 0 || dims.z > 48 * 1024) {
    THROW_EXCEPTION("center_and_sharpen: GRID_SIZE >= 1, BLOCK_SIZE a multiple of 32 in [32, 1024], SHARED_MEM_SIZE <= 48 KiB required");
  }
  return dims;
}

// A block of a whole number of warps (the block reductions use full-warp shuffles), at most 256 threads.
SD_INLINE int centerAndSharpenThreads(LongType dim) {
  constexpr int kWarp = 32;
  if (dim >= 256) return 256;
  const int threads = static_cast<int>((dim + kWarp - 1) / kWarp) * kWarp;
  return threads < kWarp ? kWarp : threads;
}

// Row b's softmax max and floored sum; every thread of the block calls it and receives both. scratch holds one AccT
// per warp of the block (32 covers 1024 threads).
template <typename T>
SD_DEVICE void centerAndSharpenRowStats(const CenterAndSharpenRows<T>& rows,
                                        const typename CenterAndSharpenRows<T>::Lane& lane, LongType b,
                                        typename CenterAndSharpenRows<T>::AccT& rowMax,
                                        typename CenterAndSharpenRows<T>::AccT& flooredSum,
                                        typename CenterAndSharpenRows<T>::AccT* scratch) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  AccT folded = lane.negativeInfinity();
  for (LongType d = threadIdx.x; d < rows.dim; d += blockDim.x)
    folded = kernelspec::rowSoftmaxMaxCombine(lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, rows.logit(lane, b, d)));
  // The reduction pads missing warps with -max<AccT>, not -inf: that reaches the max only for a row without a finite
  // logit, whose exponentials never read it.
  rowMax = kernelspec::rowSoftmaxMax(lane, sd::device::blockAllReduceMax<AccT>(folded, scratch));
  AccT sum = static_cast<AccT>(0);
  for (LongType d = threadIdx.x; d < rows.dim; d += blockDim.x)
    sum += kernelspec::rowSoftmaxExponential(lane, rows.logit(lane, b, d), rowMax);
  flooredSum = kernelspec::rowSoftmaxSumFloor(lane, sd::device::blockAllReduceSum<AccT>(sum, scratch));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_CENTER_AND_SHARPEN_ROWS_CUH
