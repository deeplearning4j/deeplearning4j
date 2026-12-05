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

#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/activations.h>

namespace sd {
namespace ops {
namespace helpers {

std::string preluAlphaShape(const std::vector<LongType>& inputShape, const std::vector<LongType>& sharedAxes,
                            LongType alphaLength, std::vector<LongType>& alphaShape) {
  const LongType rank = static_cast<LongType>(inputShape.size());
  if (rank < 1)
    return "the input's rank must be at least 1, but it is " + std::to_string(rank);
  // A rank-1 input is the [1, N] batch-of-one view: alpha then holds one value per element, the
  // same right-aligned contract rank>=2 inputs follow for their trailing dimensions.
  if (rank == 1) {
    alphaShape.assign(1, inputShape[0]);
    for (size_t i = 0; i < sharedAxes.size(); ++i) {
      const LongType axis = sharedAxes[i] <= 0 ? sharedAxes[i] + 1 : sharedAxes[i];
      if (axis != 1)
        return "shared axis " + std::to_string(sharedAxes[i]) + " at position " + std::to_string(i) +
               " is outside [1, 1]";
      alphaShape[0] = 1;
    }
    LongType length1 = 1;
    for (const auto dim : alphaShape) length1 *= dim;
    if (length1 != alphaLength)
      return "alpha must hold " + std::to_string(length1) + " values for the shape " +
             ShapeUtils::shapeAsString(alphaShape) + ", but holds " + std::to_string(alphaLength);
    return "";
  }
  alphaShape.assign(inputShape.begin() + 1, inputShape.end());
  for (size_t i = 0; i < sharedAxes.size(); ++i) {
    const LongType axis = sharedAxes[i] <= 0 ? sharedAxes[i] + rank - 1 : sharedAxes[i];
    if (axis < 1 || axis > rank - 1)
      return "shared axis " + std::to_string(sharedAxes[i]) + " at position " + std::to_string(i) +
             " is outside [1, " + std::to_string(rank - 1) + "]";
    alphaShape[axis - 1] = 1;
  }
  LongType length = 1;
  for (const auto dim : alphaShape) length *= dim;
  if (length != alphaLength)
    return "alpha must hold " + std::to_string(length) + " values for the shape " +
           ShapeUtils::shapeAsString(alphaShape) + ", but holds " + std::to_string(alphaLength);
  return "";
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
