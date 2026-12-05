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
// Created by raver119 on 02.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_expand_dims)

#include <helpers/shape.h>
#include <helpers/reshapeNoCopy.h>
#include <ops/declarable/headers/shape.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(expand_dims, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  // Shape-fn UB audit: axis used to be read unconditionally from
  // INPUT_VARIABLE(1) whenever no IArg was supplied, with no check that a
  // second input actually exists -- an out-of-range operand read for the
  // 1-input/0-IArg call shape. Required either form explicitly.
  REQUIRE_TRUE(block.numI() > 0 || block.width() > 1, 0,
               "ExpandDims: axis is required either as IArg(0) or as input(1), but neither was provided");
  LongType axis = block.numI() > 0 ? INT_ARG(0) : INPUT_VARIABLE(1)->e<LongType>(0);

  if (axis < 0) axis += input->rankOf() + 1;
  if(!input->isEmpty() && !input->isScalar())
  REQUIRE_TRUE(axis >= 0 && axis <= input->rankOf(), 0,
               "ExpandDims: axis should be in range of 0...%i in this case, but got %i instead", input->rankOf() + 1,
               axis);


  if(input->isEmpty()) {
    return Status::OK;
  }

  // Fast path: if same buffer, this is just a view change - nothing to copy
  if (input->dataBuffer() == output->dataBuffer()) {
    return Status::OK;
  }

  NDArray::copyDataForAssign(input,output,output->shapeInfo(),true);
  return Status::OK;
}

DECLARE_TYPES(expand_dims) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);

  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_UNIT_AXIS_RESHAPE | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axis) values when no iArg is wired;
  // natural numInputs gating excludes it for the iArg-only invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(expand_dims) {
  auto inShape = inputShape->at(0);
  auto rank = shape::rank(inShape);
  // 0D scalar edge case
  if (shape::isScalar(inShape)) {
    if(rank < 1) {
      LongType x = 1;
      auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), 'c', 1, &x, -1);
      return SHAPELIST(newShape);
    } else {
      std::vector<LongType> x = {1, 1};
      auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), 'c', 2, x.data(), -1);
      return SHAPELIST(newShape);
    }

  }

  if(shape::isEmpty(inShape) && shape::rank(inShape) < 1) {
    auto newShape = ConstantShapeHelper::getInstance().emptyShapeInfo(ArrayOptions::dataType(inShape));
    return SHAPELIST(newShape);
  }


  auto x_rank = shape::rank(inShape);
  char order = shape::order(inShape);

  // Shape-fn UB audit: same unconditional-read fix as the body
  // above -- required either an IArg or a real second input before reading
  // INPUT_VARIABLE(1).
  REQUIRE_TRUE(block.numI() > 0 || block.width() > 1, 0,
               "ExpandDims: axis is required either as IArg(0) or as input(1), but neither was provided");
  LongType axis = block.numI() > 0 ? INT_ARG(0) : INPUT_VARIABLE(1)->e<LongType>(0);
  if (axis < 0) axis += x_rank + 1;

  REQUIRE_TRUE(axis >= 0 && axis <= x_rank, 0,
               "ExpandDims: axis should be in range of 0...%i in this case, but got %i instead", x_rank + 1,
               axis);

  std::vector<LongType> shape;
  for (LongType e = 0; e < x_rank; e++) shape.emplace_back(shape::shapeOf(inShape)[e]);

  shape.insert(shape.begin() + axis, 1);

  if (shape::isEmpty(inShape)) {
    auto newShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(inShape), shape);
    return SHAPELIST(newShape);
  }

  // `inShape` may itself be a non-contiguous view (e.g. the output of permute/
  // transpose installed as a zero-copy DSP view). createShapeInfo(dtype, order,
  // shape) built a brand-new DENSE shapeInfo from `shape` alone, discarding inShape's
  // real per-axis strides -- the same bug class fixed in reshape.cpp's
  // DECLARE_SHAPE_FN. Inserting a single size-1 axis never requires a copy, so use
  // the same authoritative no-copy-view test (helpers::reshapeNoAlloc)
  // reshape_no_copy.cpp already relies on to compute the real view strides,
  // including a consistent stride for the inserted unit axis.
  sd::LongType candidateLen = shape::shapeInfoLength(shape.size());
  sd::LongType* candidateShapeInfo = new sd::LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
  candidateShapeInfo[0] = shape.size();
  shape::setShape(candidateShapeInfo, shape.data());
  shape::setOrder(candidateShapeInfo, order);
  bool canAliasInput = helpers::reshapeNoAlloc(inShape, shape, order, candidateShapeInfo);
  LongType* newShape = nullptr;
  if (canAliasInput) {
    ArrayOptions::resetFlags(candidateShapeInfo);
    ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
    ArrayOptions::setDataType(candidateShapeInfo, ArrayOptions::dataType(inShape));
    newShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
    delete[] candidateShapeInfo;
  } else {
    delete[] candidateShapeInfo;
    auto denseShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), order, shape);
    newShape = ConstantShapeHelper::getInstance().bufferForShapeInfoWithNeedsCopy(denseShape)->primary();
  }
  return SHAPELIST(newShape);
}
}  // namespace ops
}  // namespace sd

#endif
