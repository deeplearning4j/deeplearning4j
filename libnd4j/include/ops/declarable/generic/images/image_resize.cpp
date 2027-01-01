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
#if NOT_EXCLUDED(OP_image_resize)
#include <ops/declarable/headers/images.h>
#include <ops/declarable/helpers/image_resize.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(image_resize, 2, 1, false, -2, -2) {
  auto image = INPUT_VARIABLE(0);
  auto size = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  int width;
  int height;
  bool antialias = false;
  REQUIRE_TRUE(size->lengthOf() == 2, 0, "image_resize: Resize params is a pair of values, not %lld.",
               size->lengthOf());
  width = size->e<int>(1);
  height = size->e<int>(0);
  if (block.numB() >= 2) {
    antialias = B_ARG(1);
  }
  bool exclude_outside = true;
  double bicubicCoefficient = helpers::KeysCubicKernelFunc<double>::KEYS_CUBIC_COEF;
  auto method = helpers::ImageResizeMethods::kResizeBilinear;
  helpers::CoordinateTransformationMode coorMode = helpers::CoordinateTransformationMode::HALF_PIXEL;

  if (block.numB() >= 3) {
    exclude_outside = B_ARG(2);
  }
  double explicitHeightScale = 0.0;
  double explicitWidthScale = 0.0;
  if (block.numT() > 0) {
    bicubicCoefficient = T_ARG(0);
  }
  if (block.numT() >= 3) {
    explicitHeightScale = T_ARG(1);
    explicitWidthScale = T_ARG(2);
  }
  if (block.numI() >= 1) {
    method = (helpers::ImageResizeMethods)INT_ARG(0);
  }
  if (block.numI() >= 2) {
    coorMode = static_cast<helpers::CoordinateTransformationMode>(INT_ARG(1));
    REQUIRE_TRUE(coorMode >= helpers::CoordinateTransformationMode::ASYMMETRIC &&
                     coorMode <= helpers::CoordinateTransformationMode::PYTORCH_HALF_PIXEL,
                 0, "image_resize: coordinate transformation mode out of range: %i", (int)coorMode);
  } else if (method == helpers::ImageResizeMethods::kResizeNearest) {
    // retain old behavour
    coorMode = helpers::CoordinateTransformationMode::HALF_PIXEL_NN;
  }
  helpers::NearestMode nearestMode = helpers::NearestMode::FLOOR;
  if (method == helpers::ImageResizeMethods::kResizeNearest && block.numI() == 3) {
    nearestMode = static_cast<helpers::NearestMode>(INT_ARG(2));
    REQUIRE_TRUE(nearestMode >= helpers::NearestMode::FLOOR && nearestMode <= helpers::NearestMode::CEIL, 0,
                 "image_resize: nearest Mode should be between %i and %i, but %i was given.",
                 (int)helpers::NearestMode::FLOOR, (int)helpers::NearestMode::CEIL, (int)nearestMode);
  }
  REQUIRE_TRUE(helpers::imageResizeTypesValid(image, output, method == helpers::ImageResizeMethods::kResizeNearest), 0,
               "image_resize: a numeric image resizes into a floating output; nearest also resizes an integer image "
               "into an integer output");
  REQUIRE_TRUE(
      method >= helpers::ImageResizeMethods::kResizeFirst && method <= helpers::ImageResizeMethods::kResizeLast, 0,
      "image_resize: Resize method should be between %i and %i, but %i was given.",
      (int)helpers::ImageResizeMethods::kResizeFirst, (int)helpers::ImageResizeMethods::kResizeLast, (int)method);
  auto inRank = image->rankOf();
  REQUIRE_TRUE(inRank >= 3 && inRank <= 4, 0, "image_resize: Input rank should be 4 or 3, but %i given.",
               image->rankOf());
  // inform the user about the current state of the implementation
  const bool halfPixelLike = (coorMode == helpers::CoordinateTransformationMode::HALF_PIXEL ||
                              coorMode == helpers::CoordinateTransformationMode::PYTORCH_HALF_PIXEL);
  if (antialias && method != helpers::ImageResizeMethods::kResizeNearest) {
    REQUIRE_TRUE(halfPixelLike && exclude_outside, 0,
                 "antialiasing is effective only with HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside being set true");
  }
  // Bilinear without antialiasing supports HALF_PIXEL, PYTORCH_HALF_PIXEL, and ASYMMETRIC (ONNX linear Resize).
  if (method == helpers::ImageResizeMethods::kResizeBilinear && !antialias) {
    REQUIRE_TRUE((halfPixelLike || coorMode == helpers::CoordinateTransformationMode::ASYMMETRIC) && exclude_outside, 0,
                 "bilinear resize supports HALF_PIXEL, PYTORCH_HALF_PIXEL, or ASYMMETRIC with exclude_outside");
  } else if (method != helpers::ImageResizeMethods::kResizeBicubic &&
             method != helpers::ImageResizeMethods::kResizeNearest) {
    REQUIRE_TRUE(halfPixelLike && exclude_outside, 0,
                 "this method supports only HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside being set true");
  }

#if !defined(__CUDACC__) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Wave 113 CPU: every CPU image_resize helper uses explicit strideAt(0..3) and handles views/arbitrary
  // layouts safely (resizeArea explicitly stages non-dense outputs). Passing rank-4 image & output directly
  // avoids 4 std::vector allocs, 2 reshape() NDArray allocs, ConstantShapeHelper locks, and full-buffer
  // strided copies of permuted NCHW->NHWC views on every ONNX Resize call.
  if (inRank == 4 && output->rankOf() == 4) {
    width = output->sizeAt(2);
    height = output->sizeAt(1);
    return resizeFunctor(block.launchContext(), image, width, height, method, coorMode, exclude_outside,
                         nearestMode, bicubicCoefficient, antialias, output, explicitHeightScale, explicitWidthScale);
  }
#endif

  std::vector<sd::LongType> imageShape1(image->shapeOf(), image->shapeOf() + inRank);
  std::vector<sd::LongType> imageShape2 = {1, image->sizeAt(0), image->sizeAt(1), image->sizeAt(2)};
  auto source =
      inRank == 4
          ? image->reshape(image->ordering(), imageShape1, false)
          : image->reshape(image->ordering(), imageShape2, false);

  std::vector<sd::LongType> outputShape1(output->shapeOf(), output->shapeOf() + inRank);
  std::vector<sd::LongType> outputShape2 = {1, output->sizeAt(0), output->sizeAt(1), output->sizeAt(2)};

  auto target =
      inRank == 4
          ? output->reshape(output->ordering(),
                            outputShape1, false)
          : output->reshape(output->ordering(), outputShape2, false);

  width = target->sizeAt(2);
  height = target->sizeAt(1);
  auto ret = resizeFunctor(block.launchContext(), source, width, height, method, coorMode, exclude_outside,
                           nearestMode, bicubicCoefficient, antialias, target, explicitHeightScale, explicitWidthScale);
  delete source;
  delete target;
  return ret;
}

DECLARE_SHAPE_FN(image_resize) {
  auto in = inputShape->at(0);

  int width;
  int height;
  const LongType spatialAxis = shape::rank(in) == 4 ? 1 : 0;
  double ratio = shape::sizeAt(in, spatialAxis) / (0.0 + shape::sizeAt(in, spatialAxis + 1));
  auto newImageSize = INPUT_VARIABLE(1);
  REQUIRE_TRUE(shape::length(inputShape->at(1)) == 2, 0, "resize_bilinear: Resize params is a pair of values, not %i.",
               shape::length(inputShape->at(1)));

  width = newImageSize->e<int>(1);
  height = newImageSize->e<int>(0);
  if (block.numB() > 0) {
    if (B_ARG(0)) {
      width = math::sd_ceil<double, int>(height / ratio);
    }
  }
  // The op body's method: INT_ARG(0), bilinear when absent.
  const bool nearest = block.numI() >= 1 && INT_ARG(0) == helpers::ImageResizeMethods::kResizeNearest;
  auto dtype = helpers::imageResizeOutputType(ArrayOptions::dataType(in), nearest);
  auto shape = ConstantShapeHelper::getInstance().createShapeInfo(
      dtype, 'c',
      shape::rank(in) == 4 ? std::vector<LongType>{in[1], height, width, in[4]}
                           : std::vector<LongType>{height, width, in[3]});

  return SHAPELIST(shape);
}
DECLARE_TYPES(image_resize) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  // Shape fn always reads height/width from INPUT_VARIABLE(1).
  getOpDescriptor()->setShapeValueInputs({1});
}

}  // namespace ops
}  // namespace sd

#endif
