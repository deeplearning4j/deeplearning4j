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
// Created by raver119 on 29/10/17.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_reshapeas)

#include <helpers/shape.h>
#include <helpers/reshapeCopy.h>
#include <helpers/reshapeNoCopy.h>
#include <ops/declarable/headers/shape.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reshapeas, 2, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(x->lengthOf() == y->lengthOf(), 0,
               "reshape_as: input length %lld must equal the shape template's length %lld",
               x->lengthOf(), y->lengthOf());
  // z is x's own memory (the view the shape function described) or a dense buffer that
  // receives x's elements in y's order. x itself is never reshaped in place.
  helpers::writeReshapedElements(x, z, y->ordering());
  return Status::OK;
}
DECLARE_SYN(reshape_as, reshapeas);

DECLARE_SHAPE_FN(reshapeas) {
  // Target dims/order come from y (the shape template); the view/copy decision and
  // every stride must be derived from x's own (possibly non-contiguous) layout.
  // Blindly copying y's shapeInfo (as this used to do) carries y's strides onto a
  // buffer that is really x's -- exactly the bug class this op shares with
  // reshape/squeeze/expand_dims/strided_slice/flatten_2d.
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  REQUIRE_TRUE(x->lengthOf() == y->lengthOf(), 0,
               "reshape_as: input length %lld must equal the shape template's length %lld",
               x->lengthOf(), y->lengthOf());

  std::vector<LongType> targetShape(y->shapeOf(), y->shapeOf() + y->rankOf());
  char order = y->ordering();

  LongType candidateLen = shape::shapeInfoLength(static_cast<int>(targetShape.size()));
  LongType* candidateShapeInfo = new LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
  candidateShapeInfo[0] = targetShape.size();
  shape::setShape(candidateShapeInfo, targetShape.data());
  shape::setOrder(candidateShapeInfo, order);

  bool canAliasInput = helpers::reshapeNoAlloc(x->shapeInfo(), targetShape, order, candidateShapeInfo);

  LongType* newShape = nullptr;
  if (canAliasInput) {
    ArrayOptions::resetFlags(candidateShapeInfo);
    ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
    ArrayOptions::setDataType(candidateShapeInfo, x->dataType());
    newShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
    delete[] candidateShapeInfo;
  } else {
    delete[] candidateShapeInfo;
    // A string copy is dense 'c' storage (ADR 0198); writeReshapedElements fills it in y's traversal.
    auto denseShape = ConstantShapeHelper::getInstance().createShapeInfo(
        x->dataType(), DataTypeUtils::isS(x->dataType()) ? 'c' : order, targetShape);
    newShape = ConstantShapeHelper::getInstance().bufferForShapeInfoWithNeedsCopy(denseShape)->primary();
  }
  return SHAPELIST(newShape);
}

DECLARE_TYPES(reshapeas) {
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  // Shape fn reads y's shape/order (not its values) to pick target dims, then derives
  // the view (or dense+ARRAY_NEEDS_COPY fallback) from x's own real strides.
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()->setShapeValueInputs({});
}
}  // namespace ops
}  // namespace sd

#endif
