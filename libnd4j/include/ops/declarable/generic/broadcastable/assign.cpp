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
// Created by raver119 on 24.11.17.
//

#include <system/op_boilerplate.h>
#include <helpers/StringUtils.h>
#if NOT_EXCLUDED(OP_assign)

#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>

#include <algorithm>
#include <vector>

namespace sd {
namespace ops {
// Whether `z` has the shape x and y broadcast to: aligned from the last axis, each axis pair equal or one of them 1.
static bool holdsBroadcastShape(NDArray* x, NDArray* y, NDArray* z) {
  const int rank = std::max(x->rankOf(), y->rankOf());
  if (z->rankOf() != rank) return false;
  for (int d = 0; d < rank; ++d) {
    const int xd = d - (rank - x->rankOf());
    const int yd = d - (rank - y->rankOf());
    const LongType xe = xd >= 0 ? x->sizeAt(xd) : 1;
    const LongType ye = yd >= 0 ? y->sizeAt(yd) : 1;
    if (xe != ye && xe != 1 && ye != 1) return false;
    if (z->sizeAt(d) != (xe == 1 ? ye : xe)) return false;
  }
  return true;
}

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
static bool isFp8(DataType dtype) { return dtype == FLOAT8 || dtype == FLOAT8_E5M2; }

// A one-byte UINT8 view of the array's own storage: same buffer, offset, shape and strides.
static NDArray* storageBytes(NDArray* array) {
  return new NDArray(array->dataBuffer(), ConstantShapeHelper::getInstance().castToDataType(array->shapeInfo(), UINT8),
                     array->getContext(), array->offset());
}
#endif

BROADCASTABLE_OP_IMPL(assign, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = block.width() < 2 ? x: INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  // assign is CopyPws: z = y broadcast to z's shape, x only shaping the output. A string y or z is a host string copy
  // re-encoded in z's string dtype; strings and numbers do not convert into each other.
  if (y->isS() || z->isS()) {
    REQUIRE_TRUE(y->isS() && z->isS(), 0,
                 "ASSIGN OP: a string assign copies a string y into a string output, got %s into %s",
                 DataTypeUtils::asString(y->dataType()).c_str(), DataTypeUtils::asString(z->dataType()).c_str());
    REQUIRE_TRUE(holdsBroadcastShape(x, y, z), 0,
                 "ASSIGN OP: a string assign needs an output of the broadcast shape of %s and %s, got %s",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                 ShapeUtils::shapeAsString(z).c_str());
    StringUtils::broadcastStringAssign(y, z);
    return Status::OK;
  }
  // A string x with numeric y and z (two inputs) only shapes the output, whose shape z holds: copy y over z itself.
  if (x->isS()) {
    REQUIRE_TRUE(holdsBroadcastShape(x, y, z), 0,
                 "ASSIGN OP: assign needs an output of the broadcast shape of %s and %s, got %s",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
                 ShapeUtils::shapeAsString(z).c_str());
    x = z;
  }

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  // FP8 has no arithmetic kernels in the pairwise/scalar/broadcast type lists, so an assign into an
  // FP8 output is a storage copy between arrays of that one FP8 dtype. It runs over UINT8 views of
  // the same storage, which copies every encoding (NaN, -0) bit for bit. An operand of another dtype
  // first converts into the output's FP8 type (NDArray::cast: TransformAny's Assign, float8's own
  // rounding conversion), so every operand of the copy has that dtype. An FP8 input with a
  // common-type output takes the cast below instead, whose TransformAny FP8 pairs convert it.
  if (isFp8(z->dataType())) {
    if (x->isEmpty() || y->isEmpty()) return Status::OK;

    NDArray* xIn = x->dataType() == z->dataType() ? x : x->cast(z->dataType());
    NDArray* yIn = y == x ? xIn : y->dataType() == z->dataType() ? y : y->cast(z->dataType());
    NDArray* xBytes = storageBytes(xIn);
    NDArray* yBytes = storageBytes(yIn);
    NDArray* zBytes = storageBytes(z);
    auto result = BroadcastHelper::broadcastApply(BroadcastOpsTuple::Assign(), xBytes, yBytes, zBytes);
    // Any other non-null result is a new byte array of y's shape (scalar x, larger y, z of another shape).
    const bool wroteOutput = result == zBytes;
    if (result != nullptr && !wroteOutput) delete result;
    delete xBytes;
    delete yBytes;
    delete zBytes;
    if (yIn != y && yIn != xIn) delete yIn;
    if (xIn != x) delete xIn;
    if (result == nullptr) return Status::KERNEL_FAILURE;
    REQUIRE_TRUE(wroteOutput, 0, "ASSIGN OP: FP8 assign needs an output of the broadcast shape %s, got %s",
                 ShapeUtils::shapeAsString(y).c_str(), ShapeUtils::shapeAsString(z).c_str());
    return Status::OK;
  }
#endif

  NDArray *castedX = x->dataType() == z->dataType() ? x : x->cast(z->dataType());
  NDArray *castedY = y->dataType() == z->dataType() ? y : y->cast(z->dataType());

  ArrayOptions::validateSingleDataType(ArrayOptions::dataType(castedX->shapeInfo()));
  ArrayOptions::validateSingleDataType(ArrayOptions::extra(castedY->shapeInfo()));
  ArrayOptions::validateSingleDataType(ArrayOptions::extra(z->shapeInfo()));

  auto tZ = BroadcastHelper::broadcastApply(BroadcastOpsTuple::Assign(), castedX, castedY, z);

  if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  // Cleanup casted arrays if they were allocated
  if (castedX != x) delete castedX;
  if (castedY != y) delete castedY;

  return Status::OK;
}
DECLARE_SYN(set, assign);
DECLARE_SYN(copy, assign);

// BroadcastableOp's broadcast shape. Its dtype is the type join of x and y (pickPairwiseResultType, operands ordered
// by length), which covers numbers only: outside it the join returns its first operand, so a string operand decided
// z's dtype by operand order and length. assign copies y (CopyPws), so whenever a string takes part z takes y's
// dtype; numeric pairs keep the join.
DECLARE_SHAPE_FN(assign) {
  auto shapes = BroadcastableOp::calculateOutputShape(inputShape, block);
  if (inputShape->size() < 2 || shapes->size() != 1) return shapes;
  const DataType xType = ArrayOptions::dataType(inputShape->at(0));
  const DataType yType = ArrayOptions::dataType(inputShape->at(1));
  if (!DataTypeUtils::isS(xType) && !DataTypeUtils::isS(yType)) return shapes;
  if (ArrayOptions::dataType(shapes->at(0)) == yType) return shapes;
  auto retyped = ConstantShapeHelper::getInstance().castToDataType(shapes->at(0), yType);
  delete shapes;
  return SHAPELIST(retyped);
}

DECLARE_TYPES(assign) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS,ALL_FLOATS,ALL_STRINGS,BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS,ALL_FLOATS,ALL_STRINGS,BOOL})
      ->setAllowedOutputTypes(0, {ALL_INTS,ALL_FLOATS,ALL_STRINGS,BOOL});
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  // ALL_FLOATS excludes the FP8 storage types. An FP8 output is a storage copy, which is what dup('f')
  // and view layout on FP8 need, after an operand of another dtype converts into the output's FP8
  // type; an FP8 input converts into a common-type output.
  for (auto fp8 : {FLOAT8, FLOAT8_E5M2}) {
    getOpDescriptor()->setAllowedInputTypes(0, fp8)->setAllowedInputTypes(1, fp8)->setAllowedOutputTypes(0, fp8);
  }
#endif
  getOpDescriptor()->addInputRole(InputRole::SHAPE, {0}, 2, 2);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(assign_bp) {
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_INTS,ALL_FLOATS,ALL_STRINGS});
  // Same-position gradients of x (zero) and y (the incoming gradient, summed over y's broadcast axes).
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

CUSTOM_OP_IMPL(assign_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = block.width() < 2 ? x->dup(x->ordering(), false) : INPUT_VARIABLE(1);  // dup() already returns NDArray*
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);

  float zero = 0.0f;
  gradX->assign(zero);

  if (x->isSameShape(y)) {
    gradY->assign(epsNext);
  } else if (y->isScalar()) {
    auto sum = epsNext->reduceNumber(reduce::Sum);
    gradY->assign(sum);
    delete sum;
  } else {
    // broadcastable
    auto axisY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), epsNext->shapeInfo());

    if (axisY.size() > 0) {
      auto sum = epsNext->reduceAlongDimension(reduce::Sum, &axisY);
      gradY->assign(sum);
      delete sum;
    } else
      gradY->assign(epsNext);
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(assign_bp) {
  auto x = inputShape->at(0);
  auto y = inputShape->at(1);
  auto e = inputShape->at(2);

  // eps always has shape of x
  // grad always has shape of y
  auto shapeList = SHAPELIST(CONSTANT(x), CONSTANT(y));

  return shapeList;
}
}  // namespace ops
}  // namespace sd

#endif
