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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_knn_mindistance)

#include <ops/declarable/helpers/knn.h>

namespace sd {
namespace ops {
namespace helpers {
void knn_mindistance(NDArray& input, NDArray& lowest, NDArray& highest, NDArray& output) {
  // Distance to the axis-aligned box is the norm of x - clamp(x, low, high).
  // Logical reshapes preserve equal-length inputs with different shapes and strided views.
  std::vector<LongType> flatShape = {input.lengthOf()};
  auto x = input.reshape('c', flatShape);
  auto low = lowest.reshape('c', flatShape);
  auto high = highest.reshape('c', flatShape);
  auto delta = x->ulike();
  x->applyPairwiseTransform(pairwise::MaxPairwise, low, delta, nullptr);
  delta->applyPairwiseTransform(pairwise::MinPairwise, high, delta, nullptr);
  x->applyPairwiseTransform(pairwise::Subtract, delta, delta, nullptr);
  auto norm = delta->reduceNumber(reduce::Norm2);
  output.assign(norm);
  delete norm;
  delete delta;
  delete high;
  delete low;
  delete x;
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif