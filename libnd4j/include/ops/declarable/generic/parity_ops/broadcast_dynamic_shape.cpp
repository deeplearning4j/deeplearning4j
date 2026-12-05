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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_broadcast_dynamic_shape)

#include <ops/declarable/headers/parity_ops.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(broadcast_dynamic_shape, 2, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(x->rankOf() == 1, 0,
               "BROADCAST_DYNAMIC_SHAPE OP: the first input array must have rank = 1, but got %i instead!",
               x->rankOf());
  REQUIRE_TRUE(y->rankOf() == 1, 0,
               "BROADCAST_DYNAMIC_SHAPE OP: the second input array must have rank = 1, but got %i instead!",
               y->rankOf());
  // The shape vectors are read through e<LongType> and the result written through p<LongType>, so x and y need not
  // share an integer type: the output has their join (the shape function), wide enough for every extent of either.

  // contract shapeInfos, neglect and don't fill strides, ews, order
  // shapes are of interest only
  std::vector<sd::LongType> xShapeInfo(shape::shapeInfoLength(x->lengthOf()));
  std::vector<sd::LongType> yShapeInfo(shape::shapeInfoLength(y->lengthOf()));

  // fill rank and data type
  xShapeInfo[0] = x->lengthOf();
  yShapeInfo[0] = y->lengthOf();
  ArrayOptions::setDataType(
      xShapeInfo.data(),
      sd::DataType::INT64);  // fill with some data type, it doesn't matter what type exactly to choose
  ArrayOptions::setDataType(yShapeInfo.data(), sd::DataType::INT64);

  // Set order field (last element of shape info) to 'c' (99)
  xShapeInfo[xShapeInfo.size() - 1] = 'c';
  yShapeInfo[yShapeInfo.size() - 1] = 'c';

  for (sd::LongType i = 0; i < x->lengthOf(); ++i) xShapeInfo[i + 1] = x->e<sd::LongType>(i);

  for (sd::LongType i = 0; i < y->lengthOf(); ++i) yShapeInfo[i + 1] = y->e<sd::LongType>(i);

   sd::LongType* poinerOnOutShapeInfo = nullptr;

  const bool isBroadcastPossible = ShapeUtils::evalBroadcastShapeInfo(
      xShapeInfo.data(), yShapeInfo.data(), true, poinerOnOutShapeInfo, block.launchContext()->getWorkspace());

  REQUIRE_TRUE(
      isBroadcastPossible, 0,
      "BROADCAST_DYNAMIC_SHAPE OP: the shapes of two input arrays %s and %s are not suitable for broadcast operation !",
      ShapeUtils::shapeAsString(xShapeInfo.data()).c_str(), ShapeUtils::shapeAsString(yShapeInfo.data()).c_str());

  for (sd::LongType i = 0; i < z->lengthOf(); ++i) z->p<sd::LongType>(i, poinerOnOutShapeInfo[i + 1]);

  return sd::Status::OK;
}

DECLARE_TYPES(broadcast_dynamic_shape) {
  // Shape-vector VALUES are read on the host even when their lengths stay fixed.
  // Constant inputs can still freeze; live controls require per-step host execution.
  getOpDescriptor()->addTraits(OP_TRAIT_SHAPE_ONLY_OUTPUT | OP_TRAIT_CONSTANT_GENERATION |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_HOST_READBACK);
  getOpDescriptor()->setAllowedOutputTypes({ALL_INTS})->setAllowedInputTypes({ALL_INTS});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(broadcast_dynamic_shape) {
  const int xRank = shape::length(inputShape->at(0));
  const int yRank = shape::length(inputShape->at(1));

  const int maxRank = xRank > yRank ? xRank : yRank;

  // The integer join of the two shape vectors' types, so an extent of the wider one is never truncated into the
  // narrower one's type.
  const DataType outType = DataTypeUtils::pickPairwiseResultType(ArrayOptions::dataType(inputShape->at(0)),
                                                                 ArrayOptions::dataType(inputShape->at(1)));
  auto outputShapeInfo = ConstantShapeHelper::getInstance().vectorShapeInfo(maxRank, outType);

  return SHAPELIST(outputShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
