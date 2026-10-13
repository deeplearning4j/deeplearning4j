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
#include <ops/declarable/helpers/image_suppression.h>

#include <algorithm>
#include <vector>

#if NOT_EXCLUDED(OP_non_max_suppression) || NOT_EXCLUDED(OP_non_max_suppression_v3) || \
    NOT_EXCLUDED(OP_non_max_suppression_overlaps)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void nonMaxSuppression_(NmsVariant variant, NDArray* boxes, NDArray* scores, double overlapThreshold,
                               double scoreThreshold, NDArray* output, NDArray* count) {
  using A = typename NmsAccType<T>::type;
  const T* data = boxes->bufferAsT<T>();
  const T* score = scores->bufferAsT<T>();
  int* selected = output->bufferAsT<int>();
  const LongType s0 = boxes->strideAt(0);
  const LongType s1 = boxes->strideAt(1);
  const LongType scoreStride = scores->strideAt(0);
  const LongType numBoxes = boxes->sizeAt(0);
  const LongType capacity = output->lengthOf();
  const A overlap = static_cast<A>(overlapThreshold);
  const A threshold = static_cast<A>(scoreThreshold);

  std::vector<LongType> candidates;
  candidates.reserve(numBoxes);
  for (LongType i = 0; i < numBoxes; i++)
    if (nmsIsCandidate(variant, static_cast<A>(score[i * scoreStride]), threshold)) candidates.push_back(i);

  // NaN scores are not candidates, so the visiting order is a strict total order.
  std::sort(candidates.begin(), candidates.end(), [score, scoreStride](LongType a, LongType b) {
    return nmsVisitsBefore(static_cast<A>(score[a * scoreStride]), a, static_cast<A>(score[b * scoreStride]), b);
  });

  LongType numSelected = 0;
  for (const LongType candidate : candidates) {
    if (numSelected >= capacity) break;
    bool keep = true;
    for (LongType k = 0; k < numSelected && keep; k++)
      keep = !nmsSuppresses(variant, nmsSimilarity<A>(variant, data, s0, s1, candidate, selected[k]), overlap);
    if (keep) selected[numSelected++] = static_cast<int>(candidate);
  }
  std::fill(selected + numSelected, selected + capacity, 0);
  count->bufferAsT<LongType>()[0] = numSelected;
}

void nonMaxSuppression(LaunchContext* context, NmsVariant variant, NDArray* boxes, NDArray* scores,
                       double overlapThreshold, double scoreThreshold, NDArray* output, NDArray* count) {
  NDArray::preparePrimaryUse({output, count}, {boxes, scores});

  BUILD_SINGLE_SELECTOR(boxes->dataType(), nonMaxSuppression_,
                        (variant, boxes, scores, overlapThreshold, scoreThreshold, output, count), SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({output, count}, {boxes, scores});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
