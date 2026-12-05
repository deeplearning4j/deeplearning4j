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

#include <system/common.h>
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_broadcastgradientargs)

#include <array/DataTypeUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/parity_ops.h>

#include <cmath>
#include <vector>

namespace sd {
namespace ops {

namespace {

// The reduction axes of TensorFlow's BCast (bcast.h BCastList::grad_reduce_idx_, which BCastGradArgsOp returns):
// the shapes are aligned at their trailing axes and 1-extended to the larger rank; on each aligned axis d an operand
// whose extent is 1 is reduced over d (on an axis where both are 1, both are). Unequal extents that are both not 1
// cannot broadcast. Walking d upward yields each list ascending.
struct BroadcastGradientAxes {
  std::vector<LongType> axes0;
  std::vector<LongType> axes1;
};

void bgaRequireShapeVector(NDArray* shape, int input) {
  REQUIRE_TRUE(shape->rankOf() == 1 || shape->isEmpty(), 0,
               "broadcastgradientargs: input %i must be a vector of extents, but has rank %i", input,
               shape->rankOf());
  REQUIRE_TRUE(!DataTypeUtils::isS(shape->dataType()), 0,
               "broadcastgradientargs: input %i holds strings, not extents", input);
}

// Extent i of a shape vector. An integer or bool vector holds it directly; a floating one must hold an integral value.
LongType bgaReadExtent(NDArray* shape, int input, LongType i) {
  LongType extent;
  if (DataTypeUtils::isR(shape->dataType())) {
    const double value = shape->e<double>(i);
    REQUIRE_TRUE(std::floor(value) == value, 0,
                 "broadcastgradientargs: extent %lld of input %i is %f, not an integer", static_cast<long long>(i),
                 input, value);
    extent = static_cast<LongType>(value);
  } else {
    extent = shape->e<LongType>(i);
  }
  REQUIRE_TRUE(extent >= 0, 0, "broadcastgradientargs: extent %lld of input %i is negative (%lld)",
               static_cast<long long>(i), input, static_cast<long long>(extent));
  return extent;
}

BroadcastGradientAxes broadcastGradientAxes(NDArray* s0, NDArray* s1) {
  bgaRequireShapeVector(s0, 0);
  bgaRequireShapeVector(s1, 1);
  const LongType rank0 = s0->lengthOf();
  const LongType rank1 = s1->lengthOf();
  const LongType rank = rank0 > rank1 ? rank0 : rank1;
  BroadcastGradientAxes result;
  for (LongType d = 0; d < rank; ++d) {
    const LongType e0 = d < rank - rank0 ? 1 : bgaReadExtent(s0, 0, d - (rank - rank0));
    const LongType e1 = d < rank - rank1 ? 1 : bgaReadExtent(s1, 1, d - (rank - rank1));
    REQUIRE_TRUE(e0 == 1 || e1 == 1 || e0 == e1, 0,
                 "broadcastgradientargs: the shapes cannot broadcast: extent %lld against %lld on aligned axis %lld",
                 static_cast<long long>(e0), static_cast<long long>(e1), static_cast<long long>(d));
    if (e0 == 1) result.axes0.push_back(d);
    if (e1 == 1) result.axes1.push_back(d);
  }
  return result;
}

// The outputs' type: the join of two integer shape types (never narrower than either); INT64 otherwise.
DataType broadcastGradientAxesType(DataType s0, DataType s1) {
  return DataTypeUtils::isZ(s0) && DataTypeUtils::isZ(s1) ? DataTypeUtils::pickPairwiseResultType(s0, s1) : INT64;
}

void bgaWriteAxes(NDArray* out, const std::vector<LongType>& axes, int output) {
  REQUIRE_TRUE(out->lengthOf() == static_cast<LongType>(axes.size()), 0,
               "broadcastgradientargs: output %i holds %lld elements, but %lld axes are reduced", output,
               static_cast<long long>(out->lengthOf()), static_cast<long long>(axes.size()));
  for (size_t i = 0; i < axes.size(); ++i) out->p<LongType>(static_cast<LongType>(i), axes[i]);
}

LongType* bgaAxesShapeInfo(size_t count, DataType type) {
  if (count == 0) {
    std::vector<LongType> emptyShape = {0};
    return ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(type, emptyShape);
  }
  return ConstantShapeHelper::getInstance().vectorShapeInfo(static_cast<LongType>(count), type);
}

}  // namespace

CUSTOM_OP_IMPL(broadcastgradientargs, 2, 2, false, 0, 0) {
  const BroadcastGradientAxes axes = broadcastGradientAxes(INPUT_VARIABLE(0), INPUT_VARIABLE(1));
  bgaWriteAxes(OUTPUT_VARIABLE(0), axes.axes0, 0);
  bgaWriteAxes(OUTPUT_VARIABLE(1), axes.axes1, 1);
  return Status::OK;
}
DECLARE_SYN(BroadcastGradientArgs, broadcastgradientargs);

DECLARE_SHAPE_FN(broadcastgradientargs) {
  const BroadcastGradientAxes axes = broadcastGradientAxes(INPUT_VARIABLE(0), INPUT_VARIABLE(1));
  const DataType type =
      broadcastGradientAxesType(ArrayOptions::dataType(inputShape->at(0)), ArrayOptions::dataType(inputShape->at(1)));
  return SHAPELIST(bgaAxesShapeInfo(axes.axes0.size(), type), bgaAxesShapeInfo(axes.axes1.size(), type));
}

DECLARE_TYPES(broadcastgradientargs) {
  // The extents are read on the host, as broadcast_dynamic_shape reads its shape vectors.
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_SHAPE_ONLY_OUTPUT | OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_HOST_READBACK);
  // The output lengths are the reduced-axis counts: the shape function reads both inputs' values.
  getOpDescriptor()->setShapeValueInputs({0, 1});
}
}  // namespace ops
}  // namespace sd

#endif
