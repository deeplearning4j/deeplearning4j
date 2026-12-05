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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_resize_images)

#include <ops/declarable/headers/images.h>
#include <ops/declarable/helpers/image_resize.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(resize_images, 1, 1, false, 0, 0) {
  auto image = INPUT_VARIABLE(0);

  auto output = OUTPUT_VARIABLE(0);
  const int spatialAxis = output->rankOf() == 4 ? 1 : 0;
  int width = output->sizeAt(spatialAxis + 1);
  int height = output->sizeAt(spatialAxis);
  int method = helpers::ImageResizeMethods::kResizeBilinear;
  if (block.width() > 1) {
    auto size = INPUT_VARIABLE(1);
    REQUIRE_TRUE(size->lengthOf() == 2, 0, "resize_images: Resize params is a pair of values, not %lld.",
                 size->lengthOf());
    //                width = size->e<int>(1);
    //                height = size->e<int>(0);
    if (block.width() > 2) {
      auto methodT = INPUT_VARIABLE(2);

      REQUIRE_TRUE(methodT->isZ() && methodT->isScalar(), 0,
                   "resize_images: Method tensor should be integer scalar, but rank of %i tensor given.",
                   methodT->rankOf());
      method = methodT->e<int>(0);
    } else if (block.numI() == 1) {
      method = I_ARG(0);
    }
  } else {
    REQUIRE_TRUE(block.numI() > 1 && block.numI() < 4, 0, "resize_images: Method and size should be given properly.");
    if (block.numI() == 3) {  // full stack of args
                              //                    height = I_ARG(0);
                              //                    width = I_ARG(1);
      method = I_ARG(2);
    } else if (block.numI() == 2) {
      //                    height = I_ARG(0);
      //                    width = I_ARG(1);
    }
  }
  bool alignCorners = false;
  if (block.numB()) {
    alignCorners = B_ARG(0);
  }
  REQUIRE_TRUE(
      method >= helpers::ImageResizeMethods::kResizeFirst && method <= helpers::ImageResizeMethods::kResizeOldLast, 0,
      "resize_images: Resize method should be between %i and %i, but %i was given.",
      (int)helpers::ImageResizeMethods::kResizeFirst, (int)helpers::ImageResizeMethods::kResizeOldLast, (int)method);
  // The method may be a value input (INPUT_VARIABLE(2)), so the shape function keeps the FLOAT32 default for an
  // integer image; a caller's integer output is admitted for nearest.
  REQUIRE_TRUE(helpers::imageResizeTypesValid(image, output, method == helpers::ImageResizeMethods::kResizeNearest), 0,
               "resize_images: a numeric image resizes into a floating output; nearest also resizes an integer image "
               "into an integer output");

  auto inRank = image->rankOf();
  REQUIRE_TRUE(inRank >= 3 && inRank <= 4, 0, "image_resize: Input rank should be 4 or 3, but %i given.", inRank);
  std::vector<sd::LongType> imageShape1(image->shapeOf(), image->shapeOf() + inRank);
  std::vector<sd::LongType> imageShape2 = {1, image->sizeAt(0), image->sizeAt(1), image->sizeAt(2)};

  auto source =
      inRank == 4
          ? image->reshape(image->ordering(), imageShape1)
          : image->reshape(image->ordering(), imageShape2);



  std::vector<sd::LongType> outputShape1(output->shapeOf(), output->shapeOf() + inRank);
  std::vector<sd::LongType> outputShape2 = {1, output->sizeAt(0), output->sizeAt(1), output->sizeAt(2)};

  auto target =
      inRank == 4
          ? output->reshape(output->ordering(),
                            outputShape1, false)
          : output->reshape(output->ordering(), outputShape2, false);

  auto ret =  resizeImagesFunctor(block.launchContext(), source, width, height,
                                      (helpers::ImageResizeMethods)method, alignCorners, target);
  delete source;
  delete target;
  return ret;
}

DECLARE_SHAPE_FN(resize_images) {
  auto in = inputShape->at(0);

  LongType* outputShape;

  int width;
  int height;
  if (block.width() > 1) {
    auto size = INPUT_VARIABLE(1);
    REQUIRE_TRUE(shape::length(inputShape->at(1)) == 2, 0, "resize_images: Resize params is a pair of values, not %lld.",
                 shape::length(inputShape->at(1)));
    width = size->e<int>(1);
    height = size->e<int>(0);
  } else {
    REQUIRE_TRUE(block.numI() > 1 && block.numI() < 4, 0, "resize_images: Method and size should be given properly.");
    if (block.numI() == 3) {  // full stack of args
      height = I_ARG(0);
      width = I_ARG(1);
    } else if (block.numI() == 2) {
      height = I_ARG(0);
      width = I_ARG(1);
    }
  }

  const LongType spatialAxis = shape::rank(in) == 4 ? 1 : 0;
  double ratio = shape::sizeAt(in, spatialAxis) / (0.0 + shape::sizeAt(in, spatialAxis + 1));
  if (block.numB() > 1) {
    if (B_ARG(1)) {
      width = math::sd_ceil<double, int>(height / ratio);
    }
  }

  std::vector<LongType> shape;
  if (shape::rank(in) == 4)
    shape = {in[1], height, width, in[4]};
  else if (shape::rank(in) == 3)
    shape = {height, width, in[3]};

  auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(helpers::imageResizeOutputType(ArrayOptions::dataType(in)), shape::order(in), shape);
  return SHAPELIST(outShape);
}
DECLARE_TYPES(resize_images) {
  // Size is EITHER INPUT_VARIABLE(1) (value-dependent) OR iArgs {height, width[, method]}.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE |
                               OP_TRAIT_OPTIONAL_SHAPE_TENSOR);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  // Shape fn reads width/height from INPUT_VARIABLE(1) when block.width() > 1; otherwise iArgs.
  getOpDescriptor()->setShapeValueInputs({1});
  // The method (input 2 of the three-input form) is read as a number (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
}

}  // namespace ops
}  // namespace sd

#endif
