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

// The resize ops' semantics shared by the native helpers (image_resize.h) and
// the KernelSpec resize program (graph/kernelspec/ResizeTemplates.h): the
// storage pairs, the method / nearest-rounding / coordinate-transform codes
// and the resize scale. No array or kernel state.

#ifndef LIBND4J_IMAGE_RESIZE_SEMANTICS_H
#define LIBND4J_IMAGE_RESIZE_SEMANTICS_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// The output type every resize shape function allocates: floating storage is preserved and an integer image gives
// FLOAT32 (ADR-0134). It is the default output only, never a constraint on a caller's output.
SD_INLINE DataType imageResizeOutputType(DataType inputType) {
  return DataTypeUtils::isR(inputType) ? inputType : DataType::FLOAT32;
}

// The (image, output) storage pairs every resize kernel computes: the two are independent template parameters
// (SD_NUMERIC_TYPES x SD_FLOAT_TYPES, ADR-0134) and each descriptor admits every floating output, so any numeric image
// with any floating output. The work type follows the output storage (ResizeWorkType<Z>), so a caller's wider output
// computes in its own precision. The native helpers and the KernelSpec resize program share this one predicate.
SD_INLINE bool imageResizeTypesValid(DataType input, DataType output) {
  return (DataTypeUtils::isR(input) || DataTypeUtils::isZ(input)) && DataTypeUtils::isR(output);
}

// Nearest-neighbor resizing copies source values (resizeNeighborImpl / resizeNeighborKernel: static_cast<Z>(pixel)),
// so an integer image resizes exactly into integer storage: its own type is the default output, and any integer
// output is a computed pair beside every floating one.
SD_INLINE DataType imageResizeOutputType(DataType inputType, bool nearest) {
  return nearest && DataTypeUtils::isZ(inputType) ? inputType : imageResizeOutputType(inputType);
}

SD_INLINE bool imageResizeTypesValid(DataType input, DataType output, bool nearest) {
  return imageResizeTypesValid(input, output) ||
         (nearest && DataTypeUtils::isZ(input) && DataTypeUtils::isZ(output));
}

/**
 * ResizeBilinear: Bilinear interpolation. If 'antialias' is true, becomes a hat/tent filter function with radius 1 when
 * downsampling. ResizeLanczos5: Lanczos kernel with radius 5. Very-high-quality filter but may have stronger ringing.
 * ResizeBicubic: Cubic interpolant of Keys. Equivalent to Catmull-Rom kernel. Reasonably good quality and faster than
 * Lanczos3Kernel, particularly when upsampling. ResizeGaussian: Gaussian kernel with radius 3, sigma = 1.5 / 3.0.
 * ResizeNearest: Nearest neighbor interpolation. 'antialias' has no effect when used with nearest neighbor
 * interpolation. ResizeArea: Anti-aliased resampling with area interpolation. 'antialias' has no effect when used with
 * area interpolation; it always anti-aliases. ResizeMitchellcubic: Mitchell-Netravali Cubic non-interpolating filter.
 * For synthetic images (especially those lacking proper prefiltering), less ringing than Keys cubic kernel but less
 * sharp.
 */
enum ImageResizeMethods {
  kResizeBilinear = 0,
  kResizeNearest = 1,
  kResizeBicubic = 2,
  kResizeArea = 3,
  kResizeGaussian = 4,
  kResizeLanczos3 = 5,
  kResizeLanczos5 = 6,
  kResizeMitchellcubic = 7,
  kResizeFirst = kResizeBilinear,
  kResizeLast = kResizeMitchellcubic,
  kResizeOldLast = kResizeArea
};

/**
 * Effective only for the ResizeNearest interpolation.
 * Indicates how to get "nearest" pixel in NDArray from original coordinate
 * FLOOR = the largest integer value not greater than
 * ROUND_PREFER_FLOOR = round half down
 * ROUND_PREFER_CEIL = round half up
 * CEIL =  nearest integer not less than
 */
enum NearestMode {
  FLOOR = 0,
  ROUND_PREFER_FLOOR = 1,
  ROUND_PREFER_CEIL = 2,
  CEIL = 3,
};

/**
 * Transformation function of the coordinate in the resized NdArray to the coordinate in the original NdArray
 * ASYMMETRIC original = resized * inv_scale
 * HALF_PIXEL original = (resized + 0.5) * inv_scale - 0.5
 * HALF_PIXEL_NN original = (resized + 0.5) * inv_scale  It is used to retain old behaviour in ResizeNearest
 * PYTORCH_HALF_PIXEL original = outSize > 1 ? (resized + 0.5) * inv_scale - 0.5 : 0
 */
enum CoordinateTransformationMode {
  ASYMMETRIC = 0,  // LegacyScaler
  HALF_PIXEL = 1,
  HALF_PIXEL_NN = 2,
  PYTORCH_HALF_PIXEL = 3
};

// The F scaling factor from inSize to outSize: when alignCorners is false and an explicit positive forward ONNX scale
// is supplied (e.g. fractional scale=2.5 where outSize=floor(inSize*scale)), returns 1/explicitScale so coordinates
// match ONNX Runtime without floored-size drift; otherwise (in - 1) / (out - 1) with aligned corners and more than one
// output element, else in / out. ImageResizerStateCommon::calculateResizeScale is this function.
template <typename F, typename I>
SD_HOST_DEVICE inline F imageResizeScale(I inSize, I outSize, bool alignCorners, double explicitScale = 0.0) {
  if (!alignCorners && explicitScale > 0.0) {
    return static_cast<F>(1.0) / static_cast<F>(explicitScale);
  }
  return (alignCorners && outSize > 1) ? (inSize - 1) / static_cast<F>(outSize - 1) : inSize / static_cast<F>(outSize);
}

// Keys (1981) cubic convolution coefficients: -0.5 is image_resize's default (and the half-pixel bicubic
// resize's), -0.75 the legacy resize_bicubic's. KeysCubicKernelFunc's KEYS_CUBIC_COEF / ORDINARY_COEF are these.
constexpr double kKeysCubicCoefficient = -0.5;
constexpr double kOrdinaryCubicCoefficient = -0.75;

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_IMAGE_RESIZE_SEMANTICS_H
