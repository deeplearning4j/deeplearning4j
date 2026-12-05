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
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/image_suppression.h>

#include "execution/cuda/LaunchDims.h"

#if NOT_EXCLUDED(OP_non_max_suppression) || NOT_EXCLUDED(OP_non_max_suppression_v3) || \
    NOT_EXCLUDED(OP_non_max_suppression_overlaps)
namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Visiting order without a sort: candidate i lands at the number of candidates that visit before
// it; non-candidate i lands after every candidate, at its index among the non-candidates, and
// marks its slot -1. Every slot of `order` is written exactly once, so no initialization is needed.
template <typename T>
static SD_KERNEL void nmsRankKernel(NmsVariant variant, const T* score, LongType scoreStride, LongType numBoxes,
                                    double scoreThreshold, int* order) {
  using A = typename NmsAccType<T>::type;
  const A threshold = static_cast<A>(scoreThreshold);
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < numBoxes; i += step) {
    const A si = static_cast<A>(score[i * scoreStride]);
    const bool candidate = nmsIsCandidate(variant, si, threshold);
    LongType rank = 0;
    for (LongType j = 0; j < numBoxes; j++) {
      const A sj = static_cast<A>(score[j * scoreStride]);
      const bool jCandidate = nmsIsCandidate(variant, sj, threshold);
      if (candidate)
        rank += (jCandidate && nmsVisitsBefore(sj, j, si, i)) ? 1 : 0;
      else
        rank += (jCandidate || j < i) ? 1 : 0;
    }
    order[rank] = candidate ? static_cast<int>(i) : -1;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Greedy selection in one block: each candidate is compared with the selected boxes in parallel,
// thread 0 appends it when no thread suppresses it. Fills output[0, capacity) and writes the count.
template <typename T>
static SD_KERNEL void nmsSelectKernel(NmsVariant variant, const T* data, LongType s0, LongType s1, const int* order,
                                      LongType numBoxes, double overlapThreshold, int* output, LongType capacity,
                                      LongType* count) {
  using A = typename NmsAccType<T>::type;
  const A overlap = static_cast<A>(overlapThreshold);
  __shared__ LongType selected;
  if (threadIdx.x == 0) selected = 0;
  __syncthreads();

  for (LongType p = 0; p < numBoxes; p++) {
    const int candidate = order[p];
    // Uniform across the block: `order` is read-only here and `selected` was published by the
    // barrier that ended the previous iteration.
    if (candidate < 0 || selected >= capacity) break;
    bool suppressed = false;
    for (LongType k = threadIdx.x; k < selected && !suppressed; k += blockDim.x)
      suppressed = nmsSuppresses(variant, nmsSimilarity<A>(variant, data, s0, s1, candidate, output[k]), overlap);
    if (!__syncthreads_or(suppressed) && threadIdx.x == 0) {
      output[selected] = candidate;
      selected++;
    }
    __syncthreads();
  }

  for (LongType k = selected + threadIdx.x; k < capacity; k += blockDim.x) output[k] = 0;
  if (threadIdx.x == 0) *count = selected;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void nonMaxSuppression_(LaunchContext* context, NmsVariant variant, NDArray* boxes, NDArray* scores,
                               double overlapThreshold, double scoreThreshold, NDArray* output, NDArray* count) {
  auto stream = context->getCudaStream();
  const LongType numBoxes = boxes->sizeAt(0);
  const LongType capacity = output->lengthOf();

  const dim3 rankDims = getLaunchDims("image_suppress_scores");
  const dim3 selectDims = getLaunchDims("image_suppress_select");
  if (rankDims.x < 1 || rankDims.y < 1 || rankDims.y > 1024 || selectDims.x != 1 || selectDims.y < 1 ||
      selectDims.y > 1024)
    THROW_EXCEPTION("helpers::nonMaxSuppression: image_suppress_scores needs a grid of at least one block, the greedy "
                    "image_suppress_select runs in exactly one block, and both need 1..1024 threads per block");

  PointersManager manager(context, "helpers::nonMaxSuppression");
  auto order = reinterpret_cast<int*>(manager.allocateDevMem(numBoxes * sizeof(int)));
  if (order == nullptr) THROW_EXCEPTION("helpers::nonMaxSuppression: cannot allocate the visiting order");

  const LongType blocksNeeded = (numBoxes + rankDims.y - 1) / rankDims.y;
  const unsigned int rankBlocks =
      static_cast<unsigned int>(blocksNeeded < static_cast<LongType>(rankDims.x) ? blocksNeeded : rankDims.x);
  nmsRankKernel<T><<<rankBlocks, rankDims.y, 0, *stream>>>(variant, reinterpret_cast<const T*>(scores->specialBuffer()),
                                                           scores->strideAt(0), numBoxes, scoreThreshold, order);
  DebugHelper::checkErrorCode(stream, "helpers::nonMaxSuppression: nmsRankKernel failed");

  nmsSelectKernel<T><<<selectDims.x, selectDims.y, 0, *stream>>>(
      variant, reinterpret_cast<const T*>(boxes->specialBuffer()), boxes->strideAt(0), boxes->strideAt(1), order,
      numBoxes, overlapThreshold, reinterpret_cast<int*>(output->specialBuffer()), capacity,
      reinterpret_cast<LongType*>(count->specialBuffer()));
  DebugHelper::checkErrorCode(stream, "helpers::nonMaxSuppression: nmsSelectKernel failed");
}

void nonMaxSuppression(LaunchContext* context, NmsVariant variant, NDArray* boxes, NDArray* scores,
                       double overlapThreshold, double scoreThreshold, NDArray* output, NDArray* count) {
  if (boxes->sizeAt(0) < 1 || output->lengthOf() < 1 || output->lengthOf() > boxes->sizeAt(0))
    THROW_EXCEPTION("helpers::nonMaxSuppression: the selection needs at least one box and a capacity in [1, N]");
  // Stage 1 of runtime-sized outputs: the op reads the device-written count on the host after
  // these launches, which a CUDA graph cannot record.
  if (DebugHelper::streamIsBeingCaptured(context->getCudaStream()))
    THROW_EXCEPTION("helpers::nonMaxSuppression: the selected count is read on the host and cannot be produced "
                    "under CUDA graph capture");

  NDArray::prepareSpecialUse({output, count}, {boxes, scores});

  BUILD_SINGLE_SELECTOR(boxes->dataType(), nonMaxSuppression_,
                        (context, variant, boxes, scores, overlapThreshold, scoreThreshold, output, count),
                        SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({output, count}, {boxes, scores});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
