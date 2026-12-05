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
// Created by raver119 on 17.10.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_col2im)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/im2col.h>

#include <cmath>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(col2im, 1, 1, false, 0, 9) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_NULLIFIED(0);

  REQUIRE_TRUE(x->rankOf() == 6, 0, "col2im input should be 6D, but got %i instead", x->rankOf());
  REQUIRE_TRUE(z->rankOf() == 4, 0, "col2im output should be 4D, but got %i instead", z->rankOf());

  LongType strideY = INT_ARG(0);
  LongType strideX = INT_ARG(1);
  LongType padHeight = INT_ARG(2);
  LongType padWidth = INT_ARG(3);
  LongType imgHeight = INT_ARG(4);
  LongType imgWidth = INT_ARG(5);
  LongType dY = INT_ARG(6);  // Dilation in height/y dimension
  LongType dX = INT_ARG(7);  // Dilation in width/x dimension

  LaunchContext* ctx = block.launchContext();
  helpers::col2im(*ctx, x, z, strideY, strideX, padHeight, padWidth, imgHeight, imgWidth, dY, dX);

  return Status::OK;
}
DECLARE_SHAPE_FN(col2im) {
  auto inShape = inputShape->at(0);

  LongType bS = shape::shapeOf(inShape)[0];
  LongType iD = shape::shapeOf(inShape)[1];

  LongType sY = INT_ARG(0);
  LongType sX = INT_ARG(1);
  LongType pY = INT_ARG(2);
  LongType pX = INT_ARG(3);
  LongType inY = INT_ARG(4);
  LongType inX = INT_ARG(5);
  LongType dY = INT_ARG(6);  // Dilation, height/y dimension
  LongType dX = INT_ARG(7);  // Dilation, width/x dimension
  bool isSameMode = INT_ARG(8) > 0;

  LongType* zShape;
  ALLOCATE(zShape, block.getWorkspace(), shape::shapeInfoLength(4), sd::LongType);

  zShape[0] = 4;
  zShape[1] = bS;
  zShape[2] = iD;
  zShape[3] = inY;
  zShape[4] = inX;

  zShape[shape::shapeInfoLength(zShape) - 2] = 1;
  zShape[shape::shapeInfoLength(zShape) - 1] = 99;

  ShapeUtils::updateStridesAndType(zShape, inShape, 'c');

  auto zShapeInfo = CONSTANT(zShape);
  RELEASE(zShape, block.getWorkspace());
  return SHAPELIST(zShapeInfo);
}

DECLARE_TYPES(col2im) {
  // An FP8 call sums overlapping columns: FP8 operands compute in FLOAT32 and round once.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->setSameMode(true);
}

// col2im's adjoint: columns (input 0, read only for its shape -- sizeAt(2)/sizeAt(3) give the patch
// kernel height/width that col2im's own int args do not carry, since col2im repurposes kH/kW as the
// output image height/width) and gradAtImage (input 1, 4D, shaped like col2im's own output) produce
// dL/dcolumns via helpers::im2col -- the exact same adjoint relationship im2col_bp already uses in
// the opposite direction (see im2col.cpp CUSTOM_OP_IMPL(im2col_bp), which calls helpers::col2im).
CUSTOM_OP_IMPL(col2im_bp, 2, 1, false, 0, 9) {
  auto columns = INPUT_VARIABLE(0);
  auto gradAtImage = INPUT_VARIABLE(1);
  auto z = OUTPUT_NULLIFIED(0);

  REQUIRE_TRUE(columns->rankOf() == 6, 0, "col2im_bp columns (input idx 0) should be 6D, but got %i instead",
               columns->rankOf());
  REQUIRE_TRUE(gradAtImage->rankOf() == 4, 0,
               "col2im_bp gradient at image (input idx 1) should be 4D, but got %i instead", gradAtImage->rankOf());
  REQUIRE_TRUE(z->rankOf() == 6, 0, "col2im_bp output (grad at columns) should be 6D, but got %i instead",
               z->rankOf());

  LongType kernelHeight = columns->sizeAt(2);
  LongType kernelWidth = columns->sizeAt(3);
  LongType strideY = INT_ARG(0);
  LongType strideX = INT_ARG(1);
  LongType padHeight = INT_ARG(2);
  LongType padWidth = INT_ARG(3);
  // INT_ARG(4)/INT_ARG(5) are col2im's own imgHeight/imgWidth config -- unused here since
  // gradAtImage already carries that exact shape.
  LongType dY = INT_ARG(6);
  LongType dX = INT_ARG(7);
  double zeroPadVal = 0.0;
  if (block.getTArguments()->size() > 0) zeroPadVal = T_ARG(0);

  LaunchContext* ctx = block.launchContext();
  NDArray* zero = NDArrayFactory::create(zeroPadVal, block.launchContext());
  sd::ops::helpers::im2col(*ctx, *gradAtImage, *z, kernelHeight, kernelWidth, strideY, strideX, padHeight, padWidth,
                           dY, dX, *zero);
  delete zero;

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(col2im_bp) {
  // dL/dcolumns always has exactly columns' own shape.
  return SHAPELIST(CONSTANT(inputShape->at(0)));
}

// FP8 legalization policy for col2im_bp, im2col's rule (im2col.cpp im2colFp8Legalization): helpers::im2col copies the
// image gradient into columns and fills the padding with T_ARG(0). A +0.0 fill with one dtype throughout is a
// bit-exact storage copy; any other call widens FP8 operands to FLOAT32 and rounds an FP8 output once.
static Fp8Legalization col2imBpFp8Legalization(const std::vector<DataType>& inputTypes,
                                               const std::vector<DataType>& outputTypes,
                                               const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                               const std::vector<bool>& bArgs) {
  if (!tArgs.empty() && (tArgs[0] != 0.0 || std::signbit(tArgs[0]))) return Fp8Legalization::WIDEN_COMPUTE;
  if (inputTypes.empty()) return Fp8Legalization::STORAGE_COPY;
  for (DataType type : inputTypes)
    if (type != inputTypes[0]) return Fp8Legalization::WIDEN_COMPUTE;
  for (DataType type : outputTypes)
    if (type != inputTypes[0]) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(col2im_bp) {
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          col2imBpFp8Legalization);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, DataType::INHERIT)
      ->setSameMode(true)
      ->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
}  // namespace ops
}  // namespace sd

#endif
