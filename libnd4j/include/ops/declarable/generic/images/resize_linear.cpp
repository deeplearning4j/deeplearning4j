/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
//  @author sgazeos@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_resize_bilinear)

#include <ops/declarable/headers/images.h>
#include <ops/declarable/helpers/image_resize.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(resize_bilinear, 1, 1, false, 0, -2) {
  NDArray* image = INPUT_VARIABLE(0);
  NDArray* output = OUTPUT_VARIABLE(0);
  int width;
  int height;
  bool alignCorners = false;  // - default value
  auto inRank = image->rankOf();
  if (output->isEmpty()) return Status::OK;

  REQUIRE_TRUE(inRank == 4 || inRank == 3, 0,
               "resize_bilinear: input image should be 4D "
               "tensor, but input has rank %i",
               image->rankOf());
  REQUIRE_TRUE(inRank == output->rankOf(), 0,
               "resize_bilinear: Input and output ranks should be equals, but %i and %i occured.", inRank,
               output->rankOf());
  std::vector<sd::LongType> imageShape1(image->shapeOf(), image->shapeOf() + inRank);
  std::vector<sd::LongType> imageShape2 = {1, image->sizeAt(0), image->sizeAt(1), image->sizeAt(2)};

  auto source =
      inRank == 4
          ? image->reshape(image->ordering(),imageShape1)
          : image->reshape(image->ordering(), imageShape2);


  std::vector<sd::LongType> outputShape1(output->shapeOf(), output->shapeOf() + inRank);
  std::vector<sd::LongType> outputShape2 = {1, output->sizeAt(0), output->sizeAt(1), output->sizeAt(2)};

  auto target =
      inRank == 4
          ? output->reshape(output->ordering(),
                            outputShape1, false)
          : output->reshape(output->ordering(), outputShape2, false);

  if (block.width() > 1) {
    auto newImageSize = INPUT_VARIABLE(1);
    REQUIRE_TRUE(newImageSize->lengthOf() == 2, 0, "resize_bilinear: Resize params is a pair of values, not %i.",
                 newImageSize->lengthOf());
    REQUIRE_TRUE(block.numI() <= 1, 0,
                 "resize_bilinear: Resize params already given by the second param. Int params are expensive.");
    height = newImageSize->e<int>(0);
    width = newImageSize->e<int>(1);
  } else {
    REQUIRE_TRUE(block.numI() > 1, 0, "resize_bilinear: Neither resize width nor height are provided.");
    height = INT_ARG(0);
    width = INT_ARG(1);
  }

  if (block.numB() > 0) alignCorners = B_ARG(0);
  bool halfPixelCenter = false;

  if (block.numB() > 1) halfPixelCenter = B_ARG(1);

  REQUIRE_TRUE(!halfPixelCenter || (halfPixelCenter && !alignCorners), 0,
               "resize_bilinear: `half_pixel_centers' should be false or true only when `align_corners' is false");

  auto ret =  helpers::resizeBilinearFunctor(block.launchContext(), inRank == 4 ? image : source, width, height,
                                        alignCorners, halfPixelCenter, inRank == 4 ? output : target);
  delete source;
  delete target;
  return ret;
}

DECLARE_SHAPE_FN(resize_bilinear) {
  auto shapeList = SHAPELIST();
  auto in = inputShape->at(0);

  LongType* outputShape;
  auto inRank = shape::rank(in);
  REQUIRE_TRUE(inRank == 4 || inRank == 3, 0,
               "resize_bilinear: input image should be 4D "
               "tensor, but input has rank %i",
               inRank);

  int width;
  int height;
  if (block.width() > 1) {
    auto newImageSize = INPUT_VARIABLE(1);
    REQUIRE_TRUE(shape::length(inputShape->at(1)) == 2, 0, "resize_bilinear: Resize params is a pair of values, not %i.",
                 shape::length(inputShape->at(1)));
    REQUIRE_TRUE(block.numI() <= 1, 0,
                 "resize_bilinear: Resize params already given by the second param. Int params are expensive.");
    height = newImageSize->e<int>(0);
    width = newImageSize->e<int>(1);
  } else {
    REQUIRE_TRUE(block.numI() == 2, 0, "resize_bilinear: Neither resize width nor height are provided.");
    height = INT_ARG(0);
    width = INT_ARG(1);
  }

  ALLOCATE(outputShape, block.getWorkspace(), shape::shapeInfoLength(inRank), sd::LongType);
  outputShape[0] = inRank;
  if (inRank == 4) {
    outputShape[1] = in[1];
    outputShape[2] = height;
    outputShape[3] = width;
    outputShape[4] = in[4];
  } else {  // input shape is 3D, so result also should be 3D
    outputShape[1] = height;
    outputShape[2] = width;
    outputShape[3] = in[3];
  }
  ShapeUtils::updateStridesAndType(outputShape, helpers::imageResizeOutputType(ArrayOptions::dataType(in)),
                                  shape::order(in));

  auto outputShapeInfo = CONSTANT(outputShape);
  RELEASE(outputShape, block.getWorkspace());
  shapeList->push_back(outputShapeInfo);
  return shapeList;
}
DECLARE_TYPES(resize_bilinear) {
  // Size is EITHER INPUT_VARIABLE(1) (value-dependent) OR iArgs {height, width}.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE |
                               OP_TRAIT_OPTIONAL_SHAPE_TENSOR);
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})->setAllowedOutputTypes({ALL_FLOATS});
  // The only value-bearing shape control is the optional size tensor at
  // INPUT_VARIABLE(1). When the two {height, width} iArgs are frozen instead,
  // the shape function reads shapes + iArgs only, never input values. Without
  // this, NativeDynamicShapePlan::fromSerializedPlan()'s generic
  // hasShapeValueInputs() re-derivation (which supersedes per-trait special
  // cases like the old ARGUMENT_SHAPED_OPTIONAL_TENSOR branch) falls back to
  // its conservative default of "value-dependent" for any op that never calls
  // setShapeValueInputs(), leaving outputShapeDependsOnInputValues=true for
  // the iArgs-only invocation. The width==1 shape prepass then finds no tensor
  // input to serve as a materialized shape control and fails every live slot
  // ("no bounded materialized shape control was available") under backends
  // that require a successful prepass (Vulkan, oneDNN) — see onehot's
  // identical setShapeValueInputs({1}, 2) pattern.
  getOpDescriptor()->setShapeValueInputs({1}, 2);
}

}  // namespace ops
}  // namespace sd

#endif
