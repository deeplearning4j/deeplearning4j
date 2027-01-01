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
#ifndef __IMAGE_RESIZE_HELPERS__
#define __IMAGE_RESIZE_HELPERS__
#include <array/NDArray.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/op_boilerplate.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/image_resize_semantics.h>
#include <ops/declarable/helpers/reproducible_math.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// imageResizeOutputType, imageResizeTypesValid(DataType, DataType), ImageResizeMethods, NearestMode and
// CoordinateTransformationMode are shared with the KernelSpec resize program: image_resize_semantics.h.
SD_INLINE bool imageResizeTypesValid(NDArray* input, NDArray* output) {
  return imageResizeTypesValid(input->dataType(), output->dataType());
}
SD_INLINE bool imageResizeTypesValid(NDArray* input, NDArray* output, bool nearest) {
  return imageResizeTypesValid(input->dataType(), output->dataType(), nearest);
}

#if !defined(__CUDACC__)
// An interface for integrated scale functors.
template <typename T = float>
struct IKernelFunc {
  virtual T operator()(T x) const = 0;
  virtual T radius() const = 0;
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~IKernelFunc() = default;
};
#endif

template <typename T = float>
struct KeysCubicKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<T>
#endif
{
  // http://ieeexplore.ieee.org/document/1163711/
  // R. G. Keys. Cubic convolution interpolation for digital image
  // processing. IEEE Transactions on Acoustics, Speech, and Signal
  // Processing, 29(6):1153–1160, 1981.

  static constexpr T KEYS_CUBIC_COEF = static_cast<T>(kKeysCubicCoefficient);
  static constexpr T ORDINARY_COEF = static_cast<T>(kOrdinaryCubicCoefficient);

  SD_HOST_DEVICE KeysCubicKernelFunc() : _coef(KEYS_CUBIC_COEF) {}

  SD_HOST_DEVICE KeysCubicKernelFunc(T coef) : _coef(coef) {}

  SD_INLINE SD_HOST_DEVICE T calc_less2pt0(T x) const {
    // original: coef*|s|^3-5*coef*|s|^2+8*coef*|s| - 4coef
    // => ( (coef*|s|-5*coef)*|s|)+8*coef)*|s| - 4coef
    // Table construction must preserve the same rounding boundaries as interpolation.
    T value = reproducible::subtract<T>(reproducible::multiply<T>(_coef, x),
                                        reproducible::multiply<T>(T(5), _coef));
    value = reproducible::add<T>(reproducible::multiply<T>(value, x),
                                 reproducible::multiply<T>(T(8), _coef));
    return reproducible::subtract<T>(reproducible::multiply<T>(value, x),
                                     reproducible::multiply<T>(T(4), _coef));
  }

  SD_INLINE SD_HOST_DEVICE T calc_less1pt0(T x) const {
    // original: (coef+2)*|s|^3-(coef+3)*|s|^2 + 1
    // =>((coef + 2) * |s| - (coef + 3)) * |s| * |s| + 1
    T value = reproducible::subtract<T>(
        reproducible::multiply<T>(reproducible::add<T>(_coef, T(2)), x),
        reproducible::add<T>(_coef, T(3)));
    value = reproducible::multiply<T>(value, x);
    return reproducible::add<T>(reproducible::multiply<T>(value, x), T(1));
  }

  SD_HOST_DEVICE T operator()(T s) const {
    auto abs_s = math::sd_abs<T,T>(s);
    if (abs_s >= T(2)) {
      return T(0.0);
    } else if (abs_s >= T(1)) {
      return calc_less2pt0(abs_s);
    } else {
      return calc_less1pt0(abs_s);
    }
  }

  SD_HOST_DEVICE T radius() const { return T(2); }

  T _coef = KEYS_CUBIC_COEF;
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
#if defined(__CUDACC__)
  SD_HOST_DEVICE ~KeysCubicKernelFunc() = default;
#else
  ~KeysCubicKernelFunc() override = default;
#endif
};

template <typename C = float>
struct LanczosKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<C>
#endif
{
  // Pass 1 for Lanczos1 kernel, 3 for Lanczos3 etc.
  explicit LanczosKernelFunc(C const radius) : _radius(radius) {}
  SD_HOST_DEVICE C operator()(C x) const {
    C const kPI = 3.141592653589793;
    x = math::sd_abs<C,C>(x);
    if (x > _radius) return 0.;
    // Need to special case the limit case of sin(x) / x when x is zero.
    if (x <= C(1.e-3)) {
      return 1.;
    }
    return _radius * math::sd_sin<C, C>(kPI * x) * math::sd_sin<C, C>(kPI * x / _radius) / (kPI * kPI * x * x);
  }
  SD_HOST_DEVICE C radius() const { return _radius; }
  const C _radius;
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~LanczosKernelFunc() = default;
};

template <typename C = float>
struct GaussianKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<C>
#endif
{
  static constexpr C kRadiusMultiplier = 3.0;
  // https://en.wikipedia.org/wiki/Gaussian_function
  // We use sigma = 0.5, as suggested on p. 4 of Ken Turkowski's "Filters
  // for Common Resampling Tasks" for kernels with a support of 3 pixels:
  // www.realitypixels.com/turk/computergraphics/ResamplingFilters.pdf
  // This implies a radius of 1.5,
  explicit GaussianKernelFunc(C radius = 1.5) : _radius(radius), _sigma(radius / kRadiusMultiplier) {}
  SD_HOST_DEVICE C operator()(C x) const {
    x = math::sd_abs<C,C>(x);
    if (x >= _radius) return 0.0;
    return sd::math::sd_exp<C, C>(-x * x / (C(2) * _sigma * _sigma));
  }
  SD_HOST_DEVICE C radius() const { return _radius; }
  const C _radius;
  const C _sigma;  // Gaussian standard deviation
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~GaussianKernelFunc() = default;
};

template <typename C = float>
struct BoxKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<C>
#endif
{
  SD_HOST_DEVICE C operator()(C x) const {
    x = math::sd_abs<C,C>(x);
    return x < C(0.5) ? C(1) : x == C(0.5) ? C(0.5) : C(0);
  }
  SD_HOST_DEVICE C radius() const { return 1.; }

  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~BoxKernelFunc() = default;
};

template <typename C = float>
struct TriangleKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<C>
#endif
{
  // https://en.wikipedia.org/wiki/Triangle_function
  SD_HOST_DEVICE C operator()(C x) const {
    x = math::sd_abs<C,C>(x);
    return x < C(1) ? C(1) - x : C(0);
  }
  SD_HOST_DEVICE C radius() const { return 1.; }

  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~TriangleKernelFunc() = default;
};

template <typename C = float>
struct MitchellCubicKernelFunc
#if !defined(__CUDACC__)
    : public IKernelFunc<C>
#endif
{
  // https://doi.org/10.1145/378456.378514
  // D. P. Mitchell and A. N. Netravali. Reconstruction filters in computer
  // graphics.  Computer Graphics (Proceedings of ACM SIGGRAPH 1988),
  // 22(4):221–228, 1988.
  SD_HOST_DEVICE C operator()(C x) const {
    x = math::sd_abs<C,C>(x);
    if (x >= C(2)) {
      return 0.;
    } else if (x >= C(1)) {
      return (((C(-7) / C(18)) * x + C(2)) * x - C(10) / C(3)) * x + C(16) / C(9);
    } else {
      return (((C(7) / C(6)) * x - C(2)) * x) * x + C(8) / C(9);
    }
  }
  SD_HOST_DEVICE C radius() const { return 2.; }
};

// A pre-computed span of pixels along a single dimension.
// The output pixel will be the weighted sum of pixels starting from start.
struct Spans {
  Spans() : _spanSize(0), _starts(nullptr), _weights(nullptr) {} // The maximum span size of any output pixel.
  int _spanSize;
  // int32 tensor with shape {outputSize}.
  NDArray *_starts;

  // Work-type tensor (FLOAT32 or DOUBLE) of size {outputSize, spanSize}.
  // The output pixel at x is computed as:
  //   dot_product(input[starts[x]:starts[x]+span_size], weights[x]).
  NDArray *_weights;
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  ~Spans()  {
      delete _starts;
      delete _weights;
  };

};

template <typename I, typename F>
struct ImageResizerStateCommon {
  explicit SD_HOST_DEVICE ImageResizerStateCommon(bool alignCorners, bool halfPixelCenters)
      : _alignCorners(alignCorners), _halfPixelCenters(halfPixelCenters) {}

#if defined(__CUDACC__)
  explicit SD_HOST_DEVICE ImageResizerStateCommon(bool alignCorners, bool halfPixelCenters, cudaStream_t* cudaStream)
      : _alignCorners(alignCorners), _halfPixelCenters(halfPixelCenters), stream(cudaStream){};
#endif

  // calculateResizeScale determines the F scaling factor (imageResizeScale, image_resize_semantics.h).
  static SD_HOST_DEVICE inline F calculateResizeScale(I inSize, I outSize, bool alignCorners,
                                                      double explicitScale = 0.0) {
    return imageResizeScale<F, I>(inSize, outSize, alignCorners, explicitScale);
  }

  // ValidateAndCalculateOutputSize checks the bounds on the input tensors
  // and requested size, sets up some of the resizing state such as the
  // heightScale and widthScale, and calculates the output size.
  // If any of these operations fails, it sets an error status in
  // the context, which the caller must check.
  Status validateAndCalculateOutputSize(NDArray * input, int const width, int const height,
                                        double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
    if (input->rankOf() != 4 || width <= 0 || height <= 0)
      return Logger::logStatusMsg(Status::BAD_INPUT, "resize: expected rank-four images and positive target dimensions");
    if (input->sizeAt(1) <= 0 || input->sizeAt(2) <= 0)
      return Logger::logStatusMsg(Status::BAD_INPUT, "resize: input spatial dimensions must be positive");
    batchSize = input->sizeAt(0);  //.dim_size(0);
    outHeight = static_cast<I>(height);
    outWidth = static_cast<I>(width);  // internal::SubtleMustCopy(Svec(1));
    inHeight = static_cast<I>(input->sizeAt(1));
    inWidth = static_cast<I>(input->sizeAt(2));
    channels = input->sizeAt(3);  //.dim_size(3);
    heightScale = calculateResizeScale(inHeight, outHeight, _alignCorners, explicitHeightScale);
    widthScale = calculateResizeScale(inWidth, outWidth, _alignCorners, explicitWidthScale);
    bStride = input->strideAt(0);
    hStride = input->strideAt(1);
    wStride = input->strideAt(2);
    cStride = input->strideAt(3);
    // Guard against overflows
    if (math::sd_ceil<F, F>((outHeight - 1) * heightScale) > static_cast<F>(DataTypeUtils::max<int>())) {
      return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: Upper overflow occurs for resize height");
    }
    if (math::sd_ceil<F, F>((outWidth - 1) * widthScale) > static_cast<F>(DataTypeUtils::max<int>())) {
      return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: Upper overflow occurs for resize width");
    }

    return Status::OK;
  }

  // Calculates all the required variables, and allocates the output.
  Status validateAndCreateOutput(NDArray * input, int const width, int const height,
                                 double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
    return validateAndCalculateOutputSize(input, width, height, explicitHeightScale, explicitWidthScale);
  }

  I batchSize;
  I outHeight;
  I outWidth;
  I inHeight;
  I inWidth;
  I channels;
  I bStride;
  I hStride;
  I wStride;
  I cStride;
  F heightScale;
  F widthScale;
  NDArray* output = nullptr;
#if defined(__CUDACC__)
  cudaStream_t* stream;
#endif
 private:
  bool _alignCorners;
  bool _halfPixelCenters;
};

// The DOUBLE_OR_FLOAT32 accumulator policy: WIDEN_HALF_BF16 after integer images become FLOAT32.
template <typename Z>
using ResizeWorkType = kernelspec::DoubleOrFloat32AccT<Z>;
template <typename C>
using ImageResizerStateT = ImageResizerStateCommon<LongType, C>;
using ImageResizerState = ImageResizerStateT<float>;

struct BilinearInterpolationData {
  LongType bottomIndex;  // Lower source index used in the interpolation
  LongType topIndex;     // Upper source index used in the interpolation
  // 1-D linear iterpolation scale (see:
  // https://en.wikipedia.org/wiki/Bilinear_interpolation)
  double interpolarValue;
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  virtual ~BilinearInterpolationData() = default;

};

// Ordered scalar arithmetic: round every operation in the computation type, never contract a product into an add.
// Resize work widens HALF/BFLOAT16 to FLOAT32 and preserves DOUBLE; crop follows image/box precision.
template <typename PosT>
SD_INLINE SD_HOST_DEVICE PosT imageResizeLerp(PosT left, PosT right, PosT weight) {
  return reproducible::add<PosT>(left, reproducible::multiply<PosT>(
      reproducible::subtract<PosT>(right, left), weight));
}

template <typename PosT>
SD_INLINE SD_HOST_DEVICE PosT cropResizeScale(PosT start, PosT end, LongType imageSize, LongType cropSize) {
  return cropSize > 1 ? reproducible::divide<PosT>(
      reproducible::multiply<PosT>(reproducible::subtract<PosT>(end, start), static_cast<PosT>(imageSize - 1)),
      static_cast<PosT>(cropSize - 1)) : static_cast<PosT>(0);
}

template <typename PosT>
SD_INLINE SD_HOST_DEVICE PosT cropResizeCoordinate(PosT start, PosT end, LongType imageSize, LongType cropSize,
                                                  LongType position, PosT scale) {
  const PosT extent = static_cast<PosT>(imageSize - 1);
  return cropSize > 1 ? reproducible::add<PosT>(reproducible::multiply<PosT>(start, extent),
                                              reproducible::multiply<PosT>(static_cast<PosT>(position), scale))
                      : reproducible::multiply<PosT>(reproducible::multiply<PosT>(static_cast<PosT>(0.5),
                                              reproducible::add<PosT>(start, end)), extent);
}

template <typename C>
SD_INLINE SD_HOST_DEVICE C legacy_scaler(const int x, const C scale) {
  return reproducible::multiply<C>(static_cast<C>(x), scale);
}

// Older incorrect scaling method that causes all resizes to have a slight
// translation leading to inconsistent results. For example, a flip then a
// resize gives different results then a resize then a flip.
struct LegacyScaler {
  SD_HOST_DEVICE LegacyScaler(){};
  template <typename C>
  SD_INLINE SD_HOST_DEVICE C operator()(const int x, const C scale, const LongType /*outSize*/ = 2) const {
    return legacy_scaler(x, scale);
  }

  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  SD_HOST_DEVICE ~LegacyScaler() = default;
};

// Half pixel scaler scales assuming that the pixel centers are at 0.5, i.e. the
// floating point coordinates of the top,left pixel is 0.5,0.5.
struct HalfPixelScaler {
  SD_HOST_DEVICE HalfPixelScaler(){};
  template <typename C>
  SD_INLINE SD_HOST_DEVICE C operator()(const int x, const C scale, const LongType /*outSize*/ = 2) const {
    // Note that we subtract 0.5 from the return value, as the existing bilinear
    // sampling code etc assumes pixels are in the old coordinate system.
    return reproducible::subtract<C>(reproducible::multiply<C>(
        reproducible::add<C>(static_cast<C>(x), 0.5), scale), 0.5);
  }

  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  SD_HOST_DEVICE ~HalfPixelScaler() = default;
};

// Half pixel scaler scales assuming that the pixel centers are at 0.5, i.e. the
// floating point coordinates of the top,left pixel is 0.5,0.5.
struct HalfPixelScalerNN {
  SD_HOST_DEVICE HalfPixelScalerNN(){};
  template <typename C>
  SD_INLINE SD_HOST_DEVICE C operator()(const int x, const C scale, const LongType /*outSize*/ = 2) const {
    // Note that we subtract 0.5 from the return value, as the existing bilinear
    // sampling code etc assumes pixels are in the old coordinate system.
    return reproducible::multiply<C>(reproducible::add<C>(static_cast<C>(x), 0.5), scale);
  }

  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  SD_HOST_DEVICE ~HalfPixelScalerNN() = default;
};

// ONNX pytorch_half_pixel: length_resized > 1 ? (x + 0.5) * inv_scale - 0.5 : 0.
struct PyTorchHalfPixelScaler {
  SD_HOST_DEVICE PyTorchHalfPixelScaler(){};
  template <typename C>
  SD_INLINE SD_HOST_DEVICE C operator()(const int x, const C scale, const LongType outSize = 2) const {
    if (outSize <= 1) return static_cast<C>(0);
    return reproducible::subtract<C>(reproducible::multiply<C>(
        reproducible::add<C>(static_cast<C>(x), 0.5), scale), 0.5);
  }

  SD_HOST_DEVICE ~PyTorchHalfPixelScaler() = default;
};

constexpr LongType kTableSize = (1 << 10);

template <typename C>
struct WeightsAndIndicesT {
  C _weight0;
  C _weight1;
  C _weight2;
  C _weight3;
  LongType _index0;
  LongType _index1;
  LongType _index2;
  LongType _index3;

  int _advance;  // advance value.
  // see: https://stackoverflow.com/questions/41552966/getting-new-delete-type-mismatch-from-asan
  SD_HOST_DEVICE ~WeightsAndIndicesT() = default;
};

SD_INLINE SD_HOST_DEVICE LongType bound(LongType val, LongType limit) {
  return math::sd_min(limit - 1ll, math::sd_max(LongType{0}, val));
}

template <typename T, typename C>
SD_INLINE SD_HOST_DEVICE C interpolate1D(const C weight0, const C weight1, const C weight2,
                                             const C weight3, const T value0, const T value1, const T value2,
                                             const T value3) {
  const C product0 = reproducible::multiply<C>(static_cast<C>(value0), weight0);
  const C product1 = reproducible::multiply<C>(static_cast<C>(value1), weight1);
  const C product2 = reproducible::multiply<C>(static_cast<C>(value2), weight2);
  const C product3 = reproducible::multiply<C>(static_cast<C>(value3), weight3);
  return reproducible::add<C>(reproducible::add<C>(
      reproducible::add<C>(product0, product1), product2), product3);
}

// Compute the 1D interpolation for a given X index using the y_weights
template <typename C>
static SD_HOST_DEVICE C compute(C values[4], const C xW0, const C xW1, const C xW2,
                                    const C xW3) {
  return interpolate1D(xW0, xW1, xW2, xW3, values[0], values[1], values[2], values[3]);
}

template <typename T, typename C>
static SD_INLINE SD_HOST_DEVICE C computeYInterpolation(int which, LongType channelNum, const WeightsAndIndicesT<C>& yWai,
                                                            const T* pY0, const T* pY1, const T* pY2, const T* pY3,
                                                            const WeightsAndIndicesT<C>& xWai) {
  LongType xIndex;
  switch (which) {
    case 0:
      xIndex = xWai._index0;
      break;
    case 1:
      xIndex = xWai._index1;
      break;
    case 2:
      xIndex = xWai._index2;
      break;
    default:
      xIndex = xWai._index3;
      break;
  }
  const LongType pt_index = xIndex + channelNum;

  return interpolate1D<T>(yWai._weight0, yWai._weight1, yWai._weight2, yWai._weight3, pY0[pt_index], pY1[pt_index],
                          pY2[pt_index], pY3[pt_index]);
}

template <typename Scaler, typename C>
SD_INLINE SD_HOST_DEVICE void getWeightsAndIndices(const C* coeffs_table, const C scale, const LongType out_loc,
                                                   const LongType limit,
                                                   WeightsAndIndicesT<C>* out, bool exclude_outside,
                                                   const LongType outSize = 2) {
  const Scaler scaler;
  const C in_loc_f = scaler(out_loc, scale, outSize);
  const LongType in_loc = math::sd_floor<C, LongType>(in_loc_f);
  const C delta = in_loc_f - in_loc;
  // the nearest table entry, ties to even (TF's lrintf); sd_round would move every tie away from zero
  const LongType offset = sd::sd_cast<C, LongType>(math::sd_rint<C, C>(delta * kTableSize));

  if (exclude_outside) {
    // The legacy code placed more weight on the edge pixels, since bounding
    // the set of inputs to sample could cause an edge pixel to be repeated.
    // Here we change the behavior at borders to match that used by the
    // scale_and_translate_op, where sampling locations outside the image have
    // their weight set to 0, and the weights are renormalized so that their sum
    // is 1.0.
    out->_index0 = bound(in_loc - 1, limit);
    out->_weight0 = (out->_index0 == in_loc - 1 ? coeffs_table[offset * 2 + 1] : 0.0);
    out->_index1 = bound(in_loc, limit);
    out->_weight1 = (out->_index1 == in_loc ? coeffs_table[offset * 2] : 0.0);
    out->_index2 = bound(in_loc + 1, limit);
    out->_weight2 = (out->_index2 == in_loc + 1 ? coeffs_table[(kTableSize - offset) * 2] : 0.0);
    out->_index3 = bound(in_loc + 2, limit);
    out->_weight3 = (out->_index3 == in_loc + 2 ? coeffs_table[(kTableSize - offset) * 2 + 1] : 0.0);

    const C weight_sum = reproducible::add<C>(reproducible::add<C>(
        reproducible::add<C>(out->_weight0, out->_weight1), out->_weight2), out->_weight3);
    if (math::sd_abs<C,C>(weight_sum) >= C(1000) * DataTypeUtils::min<C>()) {
      const C one_over_weight_sum = reproducible::divide<C>(1.0, weight_sum);
      out->_weight0 = reproducible::multiply<C>(out->_weight0, one_over_weight_sum);
      out->_weight1 = reproducible::multiply<C>(out->_weight1, one_over_weight_sum);
      out->_weight2 = reproducible::multiply<C>(out->_weight2, one_over_weight_sum);
      out->_weight3 = reproducible::multiply<C>(out->_weight3, one_over_weight_sum);
    }
  } else {
    out->_weight0 = coeffs_table[offset * 2 + 1];
    out->_weight1 = coeffs_table[offset * 2];
    out->_weight2 = coeffs_table[(kTableSize - offset) * 2];
    out->_weight3 = coeffs_table[(kTableSize - offset) * 2 + 1];
    out->_index0 = bound(in_loc - 1, limit);
    out->_index1 = bound(in_loc, limit);
    out->_index2 = bound(in_loc + 1, limit);
    out->_index3 = bound(in_loc + 2, limit);
  }
}

class CachedInterpolationCalculator {
 public:
  SD_HOST_DEVICE CachedInterpolationCalculator() : _indexes{-1, -1, -1, -1} {}

  // Advances iteration. Returns the number of values that should be copied from
  // the current point to the next point. The copying should always be done by
  // copying the last <retval> values from the old point to the first <retval>
  // values of the new point.
  SD_INLINE SD_HOST_DEVICE int Advance(const LongType x0, const LongType x1, const LongType x2, const LongType x3) {
    // We use 2 hands and walk through, copying from one to another where
    // we already have values.
    // Invariant, new_indicies_hand <= cached_values_hand
    const LongType new_x_indices[4] = {x0, x1, x2, x3};
    int cachedValuesHand = 0;
    int newIndiciesHand = 0;

    while (cachedValuesHand < 4) {
      if (_indexes[cachedValuesHand] == new_x_indices[newIndiciesHand]) {
        if (newIndiciesHand < cachedValuesHand) {
          _indexes[newIndiciesHand] = _indexes[cachedValuesHand];
        }
        newIndiciesHand++;
      }
      cachedValuesHand++;
    }
    switch (newIndiciesHand) {
      case 0:
        _indexes[0] = x0;
      case 1:
        _indexes[1] = x1;
      case 2:
        _indexes[2] = x2;
      case 3:
        _indexes[3] = x3;
        break;
    }
    return newIndiciesHand;
  }

 private:
  LongType _indexes[4];
};

template <typename F, typename I>
struct CachedInterpolationT {
  I start;
  I end;
  F startScale;
  F endMinusOneScale;
  bool needsBounding;
};

using CachedInterpolation = CachedInterpolationT<float, LongType>;
// ResizeArea
template <typename T, typename C = ResizeWorkType<T>>
struct ScaleCache {
  C yScale;
  T const* yPtr;
  using workType = C;
};

// Computes the sum of all x values defined by <x_interp> taken across
// the y offsets and scales defined by y_ptrs and y_scales, for channel c.
//
// Note that <NeedsXBounding> is a template parameter to avoid a performance
// penalty from dynamically checking it.
template <typename F, typename I, typename Z, typename T = typename ScaleCache<F>::workType>
SD_HOST_DEVICE void computePatchSumOf3Channels(T scale, const ImageResizerStateT<T>& st, const ScaleCache<F, T>* yScaleCache,
                                               I ptrsLen, const CachedInterpolationT<T, I>& xCache, Z* outputPtr) {
  bool const needsXBounding = xCache.needsBounding;

  auto boundIfNeeded = [needsXBounding](LongType x, LongType y) -> LongType {
    return (needsXBounding ? bound(x, y) : (x));
  };

  // every product and every sum next to a product rounds on its own (no multiply-add contraction), as in
  // computePatchSum: the result does not depend on the build's FMA flags or on the backend
  T sum_0 = T(0);
  T sum_1 = T(0);
  T sum_2 = T(0);
  auto cStride = st.cStride;
  auto cStrideX2 = st.cStride + st.cStride;
  for (int i = 0; i < ptrsLen; ++i) {
    const F* ptr = yScaleCache[i].yPtr;
    T scaleX = xCache.startScale;
    auto offset = st.wStride * boundIfNeeded(xCache.start, st.inWidth);
    T sum_y_0 = reproducible::multiply<T>(static_cast<T>(ptr[offset]), scaleX);
    T sum_y_1 = reproducible::multiply<T>(static_cast<T>(ptr[offset + cStride]), scaleX);
    T sum_y_2 = reproducible::multiply<T>(static_cast<T>(ptr[offset + cStrideX2]), scaleX);

    if (xCache.start + 1 != xCache.end) {
      for (auto x = xCache.start + 1; x < xCache.end - 1; ++x) {
        auto offset = st.wStride * boundIfNeeded(x, st.inWidth);
        sum_y_0 += static_cast<T>(ptr[offset]);
        sum_y_1 += static_cast<T>(ptr[offset + cStride]);
        sum_y_2 += static_cast<T>(ptr[offset + cStrideX2]);
      }
      scaleX = xCache.endMinusOneScale;
      offset = st.wStride * boundIfNeeded(xCache.end - 1, st.inWidth);
      sum_y_0 = reproducible::add<T>(sum_y_0, reproducible::multiply<T>(static_cast<T>(ptr[offset]), scaleX));
      sum_y_1 = reproducible::add<T>(sum_y_1, reproducible::multiply<T>(static_cast<T>(ptr[offset + cStride]), scaleX));
      sum_y_2 =
          reproducible::add<T>(sum_y_2, reproducible::multiply<T>(static_cast<T>(ptr[offset + cStrideX2]), scaleX));
    }
    sum_0 = reproducible::add<T>(sum_0, reproducible::multiply<T>(sum_y_0, yScaleCache[i].yScale));
    sum_1 = reproducible::add<T>(sum_1, reproducible::multiply<T>(sum_y_1, yScaleCache[i].yScale));
    sum_2 = reproducible::add<T>(sum_2, reproducible::multiply<T>(sum_y_2, yScaleCache[i].yScale));
  }

  outputPtr[0] = sum_0 * scale;
  outputPtr[1] = sum_1 * scale;
  outputPtr[2] = sum_2 * scale;
}

// Computes the sum of all x values defined by <x_interp> taken across
// the y offsets and scales defined by y_ptrs and y_scales, for channel c.
//
// Note that <NeedsXBounding> is a template parameter to avoid a performance
// penalty from dynamically checking it.
template <typename F, typename I, typename Z, typename T = typename ScaleCache<F>::workType>
SD_HOST_DEVICE void computePatchSum(T scale, const ImageResizerStateT<T>& st, const ScaleCache<F, T>* yScaleCache, I ptrsLen,
                                    const CachedInterpolationT<T, I>& xCache, Z* outputPtr) {
  bool const needsXBounding = xCache.needsBounding;

  auto boundIfNeeded = [needsXBounding](LongType x, LongType y) -> LongType {
    return (needsXBounding ? bound(x, y) : (x));
  };

  // every product and every sum next to a product rounds on its own (no multiply-add contraction): the CPU builds
  // with and without FMA and the CUDA kernel give the same bits, those of TensorFlow's separately rounded loop
  const auto numChannels = st.channels;
  for (LongType c = 0; c < numChannels; ++c) {
    T sum = T(0);
    for (int i = 0; i < ptrsLen; ++i) {
      F const* ptr = yScaleCache[i].yPtr;
      T scaleX = xCache.startScale;
      T sumY = reproducible::multiply<T>(
          static_cast<T>(ptr[st.wStride * boundIfNeeded(xCache.start, st.inWidth) + c * st.cStride]), scaleX);
      if (xCache.start + 1 != xCache.end) {
        for (LongType x = xCache.start + 1; x < xCache.end - 1; ++x) {
          sumY += static_cast<T>(ptr[st.wStride * boundIfNeeded(x, st.inWidth) + c * st.cStride]);
        }
        scaleX = xCache.endMinusOneScale;
        sumY = reproducible::add<T>(
            sumY, reproducible::multiply<T>(
                      static_cast<T>(ptr[st.wStride * boundIfNeeded(xCache.end - 1, st.inWidth) + c * st.cStride]),
                      scaleX));
      }
      sum = reproducible::add<T>(sum, reproducible::multiply<T>(sumY, yScaleCache[i].yScale));
    }
    outputPtr[c] = sum * scale;
  }
}

// ------------------------------------------------------------------------------------------------------------------ //
// Shared axis math for resize_bilinear, resize_nearest and resize_area: the formulas below are the single source
// for what used to be a private copy in both helpers/cpu/image_resize.cpp and helpers/cuda/image_resize.cu (a host
// loop and a device kernel each re-deriving the same per-axis coordinate transform/clamp). SD_HOST_DEVICE means the
// CPU translation unit and the CUDA translation unit both instantiate the one definition here; only the
// parallel-dispatch shell (PRAGMA_THREADS_FOR vs a grid-stride SD_KERNEL) stays backend-specific.
// ------------------------------------------------------------------------------------------------------------------ //

// resize_bilinear's per-axis tap (ASYMMETRIC/HALF_PIXEL/HALF_PIXEL_NN, via `Scaler`): the raw (unstrided) bottom/top
// index and fractional weight for one output position. Was duplicated as cpu/image_resize.cpp's
// `computeInterpolationWeights` host loop body and cuda/image_resize.cu's `computeInterpolationWeights` kernel body
// (which additionally folds a caller-chosen stride into the two indices -- callers that need that still apply it
// themselves, so this keeps the CPU side's raw-index contract exactly).
template <class Scaler, typename C, typename W>
SD_INLINE SD_HOST_DEVICE void computeBilinearAxisTap(LongType i, C scale, LongType inSize,
                                                     LongType& bottomIndex, LongType& topIndex,
                                                     W& interpolarValue) {
  const Scaler scaler;
  C const in = scaler(static_cast<int>(i), static_cast<C>(scale));
  C const in_f = math::sd_floor<C, C>(in);
  C const in_c = math::sd_ceil<C, C>(in);
  bottomIndex = math::sd_max(static_cast<LongType>(in_f), (LongType)0LL);
  topIndex = math::sd_min(static_cast<LongType>(in_c), inSize - 1);
  interpolarValue = in - in_f;
}

// resize_nearest's per-axis index (FLOOR/ROUND_PREFER_FLOOR/ROUND_PREFER_CEIL/CEIL, via `NearestMode`, and
// ASYMMETRIC/HALF_PIXEL/HALF_PIXEL_NN, via `Scaler`): the single source index for one output position. Was
// duplicated as cpu/image_resize.cpp's `resizeNeighborImpl` inline switch and cuda/image_resize.cu's
// `nearestSourceIndex` (SD_DEVICE-only, so the CPU side could never have called it).
template <class Scaler, typename C>
SD_INLINE SD_HOST_DEVICE LongType resizeNearestAxisIndex(LongType outIndex, C scale, NearestMode nearestMode,
                                                         LongType inSize, LongType outSize = 2) {
  constexpr bool halfPixelCenter = std::is_same<Scaler, HalfPixelScaler>::value ||
                                   std::is_same<Scaler, HalfPixelScalerNN>::value ||
                                   std::is_same<Scaler, PyTorchHalfPixelScaler>::value;
  const Scaler scaler;
  const C source = scaler(static_cast<int>(outIndex), scale, outSize);
  C rounded;
  switch (nearestMode) {
    case ROUND_PREFER_FLOOR:
      rounded = math::p_round_prefer_floor<C>(source);
      break;
    case ROUND_PREFER_CEIL:
      rounded = math::p_round_prefer_ceil<C>(source);
      break;
    case CEIL:
      rounded = math::p_ceil<C>(source);
      break;
    case FLOOR:
    default:
      rounded = math::p_floor<C>(source);
      break;
  }
  LongType index = math::sd_min(static_cast<LongType>(rounded), inSize - 1);
  if (halfPixelCenter) {
    index = math::sd_max(0LL, index);
  }
  return index;
}

// resize_area's per-axis span cache: the input pixel range [start, end) that contributes to output position `x`
// along one axis, with the fractional overlap weight at each boundary. Was duplicated as cpu/image_resize.cpp's
// `cachingProcedure` loop body and cuda/image_resize.cu's `fillInterpolationCache` kernel body.
template <typename C>
SD_INLINE SD_HOST_DEVICE CachedInterpolationT<C, LongType> resizeAreaAxisCache(LongType x, C axisScale, LongType axisInSize) {
  CachedInterpolationT<C, LongType> xCache;
  const C inX = x * axisScale;
  const C inX1 = (x + 1) * axisScale;

  LongType v = math::sd_floor<C, LongType>(inX);
  xCache.start = v;
  xCache.startScale = v < inX ? (v + 1 > inX1 ? axisScale : v + 1 - inX) : (v + 1 > inX1 ? inX1 - v : 1.);
  v = math::sd_ceil<C, LongType>(inX1);
  xCache.end = v--;
  xCache.endMinusOneScale = v < inX ? (v + 1 > inX1 ? axisScale : v + 1 - inX) : (v + 1 > inX1 ? inX1 - v : 1.);
  xCache.needsBounding =
      bound(xCache.start, axisInSize) != xCache.start || bound(xCache.end - 1, axisInSize) != (xCache.end - 1);
  return xCache;
}

// resize_area's per-axis row/column span bounds: how many input positions [spanStart, spanEnd) contribute to
// output position `pos`. Was duplicated as the start of cpu/image_resize.cpp's `batchProcess` y-loop body and the
// start of cuda/image_resize.cu's `resizeAreaKernel` y-loop body.
template <typename C>
SD_INLINE SD_HOST_DEVICE void resizeAreaAxisSpan(LongType pos, C axisScale, LongType& spanStart,
                                                 LongType& spanEnd) {
  const C inCoord = pos * axisScale;
  const C inCoord1 = (pos + 1) * axisScale;
  spanStart = math::sd_floor<C, LongType>(inCoord);
  spanEnd = math::sd_ceil<C, LongType>(inCoord1);
}

// One position's overlap weight within that span (resize_area): `i` is an absolute input index in
// [spanStart, spanEnd); the caller resolves the pointer with the already-shared `bound()` clamp. Was duplicated as
// the per-`i` branch inside the same two loops `resizeAreaAxisSpan` replaces the header of.
template <typename C>
SD_INLINE SD_HOST_DEVICE C resizeAreaSpanWeight(LongType i, C axisScale, C coordStart, C coordEnd) {
  if (i < coordStart) {
    return (i + 1 > coordEnd ? axisScale : i + 1 - coordStart);
  }
  return (i + 1 > coordEnd ? coordEnd - i : 1.0);
}

template <typename X, typename Z>
SD_HOST_DEVICE void gatherRows(int const spanSize, int const* starts, Z const* weights, X const* imagePtr,
                               LongType const inputHeight, LongType const inputWidth, LongType const outputHeight,
                               LongType const outputWidth, LongType const channels, Z* outputPtr,
                               LongType inRowStride, LongType wStride, LongType cStride) {
  auto outRowSize = outputWidth * channels;

  auto addScaledVector = [](const X* inVector, int inputWidth, int channels, const LongType wStride,
                            const LongType cStride, Z weight, Z* outVector) {
    const X* inVec = inVector;
    for (int i = 0; i < inputWidth; i++) {
      for (int c = 0; c < channels; c++) {
        *outVector += weight * static_cast<Z>(inVec[c * cStride]);
        ++outVector;
      }
      inVec += wStride;
    }
  };

  for (int y = 0; y < outputHeight; ++y) {
    Z* outRowData = outputPtr + outRowSize * y;
    memset(outRowData, '\0', outRowSize * sizeof(Z));
    int inRow = starts[y];
    auto inRowData = imagePtr + inRowStride * inRow;
    auto weightsStart = weights + y * spanSize;
    auto realSpanSize = math::sd_min(starts[y] + spanSize, static_cast<int>(inputHeight)) - starts[y];
    auto weightsEnd = weightsStart + realSpanSize;
    for (auto weightPtr = weightsStart; weightPtr != weightsEnd; ++weightPtr) {
      addScaledVector(inRowData, inputWidth, channels, wStride, cStride, *weightPtr, outRowData);
      inRowData += inRowStride;
    }
  }
}

template <typename Z, typename C>
SD_HOST_DEVICE void gatherColumns(int const spanSize, int const* starts, C const* weights, C const* imagesPtr,
                                  LongType const inputHeight, LongType const inputWidth, LongType const outputHeight,
                                  LongType const outputWidth, LongType channels, Z* outputPtr,
                                  LongType outRowStride, LongType outColumnStride, LongType outChannelStride) {
  auto inRowSize = inputWidth * channels;

  for (auto y = 0LL; y < outputHeight; ++y) {
    auto inputRowStart = imagesPtr + inRowSize * y;
    auto outPixels = outputPtr + outRowStride * y;
    for (auto x = 0LL; x < outputWidth; ++x, outPixels += outColumnStride) {
      auto inPixels = inputRowStart + starts[x] * channels;
      auto weightsStart = weights + x * spanSize;
      auto realSpanSize = math::sd_min(starts[x] + spanSize, static_cast<int>(inputWidth)) - starts[x];
      auto weightsEnd = weightsStart + realSpanSize;
      for (LongType c = 0; c < channels; ++c) {
        C sum = 0.0;
        const C* pixel = inPixels + c;
        for (auto weightPtr = weightsStart; weightPtr != weightsEnd; ++weightPtr, pixel += channels) {
          sum += *weightPtr * *pixel;
        }
        outPixels[c * outChannelStride] = static_cast<Z>(sum);
      }
    }
  }
}

SD_LIB_HIDDEN Status resizeBilinearFunctor(LaunchContext* context, NDArray * image, int const width,
                                           int const height, bool const alignCorners, bool const halfPixelCenter,
                                           NDArray* output);
SD_LIB_HIDDEN Status resizeNeighborFunctor(LaunchContext* context, NDArray * images, int const width,
                                           int const height, CoordinateTransformationMode coorMode,
                                           NearestMode nearestMode, bool alignCorner, NDArray* output,
                                           double explicitHeightScale = 0.0, double explicitWidthScale = 0.0);
SD_LIB_HIDDEN Status resizeBicubicFunctor(LaunchContext* context, NDArray * image, int const width,
                                          int const height, bool preserveAspectRatio, bool antialias,
                                          NDArray* output);
SD_LIB_HIDDEN Status resizeBicubicFunctorA(LaunchContext* context, NDArray * image, int const width,
                                           int const height, bool const alignCorners,
                                           CoordinateTransformationMode coorMode, bool exclude_outside,
                                           double coefficient, NDArray* output,
                                           double explicitHeightScale = 0.0, double explicitWidthScale = 0.0);
SD_LIB_HIDDEN Status resizeAreaFunctor(LaunchContext* context, NDArray * image, int const width,
                                       int const height, bool const alignCorners, NDArray* output);

SD_LIB_HIDDEN Status resizeFunctor(LaunchContext* context, NDArray * image, int const width,
                                   int const height, ImageResizeMethods method,
                                   CoordinateTransformationMode coorMode, bool exclude_outside,
                                   NearestMode nearestMode, double coefficient, bool antialias, NDArray* output,
                                   double explicitHeightScale = 0.0, double explicitWidthScale = 0.0);

SD_LIB_HIDDEN Status resizeImagesFunctor(LaunchContext* context, NDArray * image, int const width,
                                         int const height, ImageResizeMethods method, bool alignCorners,
                                         NDArray* output);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
