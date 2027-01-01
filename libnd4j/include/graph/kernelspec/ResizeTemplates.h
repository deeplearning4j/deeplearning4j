/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_RESIZETEMPLATES_H
#define LIBND4J_KERNELSPEC_RESIZETEMPLATES_H

#include <graph/kernelspec/WindowProgram.h>
#include <graph/kernelspec/MatmulContract.h>
#include <ops/declarable/helpers/image_resize_semantics.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace sd {
namespace kernelspec {

// Identity is resolved centrally from the row's own declared program kind
// (KernelSpec::resizeExpansion, set on the two resize rows in
// KernelSpecOpTable.cpp), never by a lane and never by an op-name switch.
// These two public ops expose asymmetric / half-pixel coordinates and
// (nearest only) aligned-corner round-prefer-ceil; neither exposes antialias.
// BICUBIC additionally exposes exclude_outside and the Keys-cubic
// coefficient, both driven by the same halfPixelCenters bArg
// (resize_bicubic.cpp: halfPixelAlign selects HALF_PIXEL + exclude_outside +
// KEYS_CUBIC_COEF together; its absence selects ASYMMETRIC + no exclusion +
// ORDINARY_COEF).
// SPAN is image_resize's separable span gather (image_resize_v2.cu /
// cpu/image_resize.cpp resizeKernel: computeSpans per axis, then gatherRows and
// gatherColumns); it is never a row's static resizeExpansion, only a per-call
// IMAGE_RESIZE method (describeWindowInvocation).
enum class ResizeProgramKind : uint8_t { NONE, BILINEAR, NEAREST, BICUBIC, AREA, SPAN };
// The span gather's kernel function (image_resize.h's TriangleKernelFunc,
// KeysCubicKernelFunc, MitchellCubicKernelFunc, LanczosKernelFunc,
// GaussianKernelFunc), chosen by image_resize's method.
enum class ResizeSpanKernel : uint8_t { TRIANGLE, KEYS_CUBIC, MITCHELL, LANCZOS3, LANCZOS5, GAUSSIAN };
static_assert(static_cast<ResizeProgramKind>(0) == ResizeProgramKind::NONE,
              "ResizeProgramKind tracks KernelSpec::ResizeExpansion's NONE = 0");
static_assert(static_cast<ResizeExpansion>(ResizeProgramKind::BILINEAR) == ResizeExpansion::BILINEAR &&
                  static_cast<ResizeExpansion>(ResizeProgramKind::NEAREST) == ResizeExpansion::NEAREST &&
                  static_cast<ResizeExpansion>(ResizeProgramKind::BICUBIC) == ResizeExpansion::BICUBIC &&
                  static_cast<ResizeExpansion>(ResizeProgramKind::AREA) == ResizeExpansion::AREA,
              "ResizeProgramKind tracks KernelSpec::ResizeExpansion's ordinals");
inline ResizeProgramKind resizeProgramKind(const KernelSpec* row) {
  if (row == nullptr) return ResizeProgramKind::NONE;
  return static_cast<ResizeProgramKind>(row->resizeExpansion);
}
// resize_images / image_resize (KernelSpec::resizeMethodIArgIndex): their
// ImageResizeMethods value is a per-call iArg, not a fixed row identity, so
// describeWindowInvocation resolves this instead of resizeProgramKind().
// BILINEAR/NEAREST/BICUBIC/AREA are the window programs this file
// implements; every other native method (GAUSSIAN, LANCZOS3/5,
// MITCHELLCUBIC) resolves to NONE, which ResizeProgram::rejection() already
// declines via "row has no resize program" -- no separate rejection path
// needed.
// (resizeImagesFunctor's routing: ResizeArgConvention::RESIZE_IMAGES.
// image_resize's resizeFunctor routes differently; WindowInvocation.h's
// describeImageResize maps its methods.)
inline ResizeProgramKind resizeMethodToProgramKind(int method) {
  switch (method) {
    case 0: return ResizeProgramKind::BILINEAR;
    case 1: return ResizeProgramKind::NEAREST;
    case 2: return ResizeProgramKind::BICUBIC;
    case 3: return ResizeProgramKind::AREA;
    default: return ResizeProgramKind::NONE;
  }
}
struct ResizeProgram {
  ResizeProgramKind kind = ResizeProgramKind::NONE;
  // NHWC, with the leading batch axis inserted for a rank-three image.
  std::vector<LongType> inputShape, outputShape;
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  bool alignCorners = false, halfPixelCenters = false;
  // image_resize's own argument contract (ResizeArgConvention::IMAGE_RESIZE):
  // the coordinate transform, nearest rounding, bicubic exclusion and
  // coefficient come from these, never from alignCorners/halfPixelCenters
  // (image_resize's bArgs 0/1 are preserveAspectRatio/antialias).
  bool imageResizeContract = false;
  ops::helpers::CoordinateTransformationMode coordMode = ops::helpers::HALF_PIXEL;
  ops::helpers::NearestMode nearestMode = ops::helpers::FLOOR;
  bool excludeOutsideArg = true;
  double coefficientArg = -0.5;
  double explicitHeightScale = 0.0;
  double explicitWidthScale = 0.0;
  // SPAN only: the kernel function and image_resize's antialias bArg.
  ResizeSpanKernel spanKernel = ResizeSpanKernel::TRIANGLE;
  bool antialias = false;
  bool nearest() const { return kind == ResizeProgramKind::NEAREST; }
  bool bicubic() const { return kind == ResizeProgramKind::BICUBIC; }
  bool area() const { return kind == ResizeProgramKind::AREA; }
  bool span() const { return kind == ResizeProgramKind::SPAN; }
  // resize_bicubic.cpp: halfPixelAlign (this->halfPixelCenters) selects
  // HALF_PIXEL + exclude_outside=true + KEYS_CUBIC_COEF(-0.5) together; its
  // absence selects ASYMMETRIC + exclude_outside=false + ORDINARY_COEF(-0.75).
  // image_resize passes its own exclude_outside bArg and coefficient tArg.
  bool excludeOutside() const { return imageResizeContract ? excludeOutsideArg : halfPixelCenters; }
  // The coefficient as the native kernel holds it: KeysCubicKernelFunc<C>
  // stores static_cast<C>(coefficient), so a FLOAT32 work type rounds it once.
  double cubicCoef() const {
    if (!imageResizeContract) return halfPixelCenters ? -0.5f : -0.75f;
    return computeType() == DataType::DOUBLE ? coefficientArg
                                             : static_cast<double>(static_cast<float>(coefficientArg));
  }
  // The coordinate transform the bicubic and nearest taps use: the op's own
  // mode under image_resize, else resize_bicubic/resize_images' halfPixelCenters
  // flag (HalfPixelScaler or LegacyScaler).
  ops::helpers::CoordinateTransformationMode coordinateMode() const {
    if (imageResizeContract) return coordMode;
    return halfPixelCenters ? ops::helpers::HALF_PIXEL : ops::helpers::ASYMMETRIC;
  }
  std::string rejection() const {
    if (kind == ResizeProgramKind::NONE) return "row has no resize program";
    if (span() && (spanKernel == ResizeSpanKernel::LANCZOS3 || spanKernel == ResizeSpanKernel::LANCZOS5 ||
                   spanKernel == ResizeSpanKernel::GAUSSIAN))
      return "image_resize's Lanczos/Gaussian span weights are host sin/exp values (computeSpans); no device "
             "program reproduces that libm bit-for-bit";
    if (inputShape.size() != 4 || outputShape.size() != 4) return "resize expects NHWC images";
    if (inputShape[0] != outputShape[0] || inputShape[3] != outputShape[3])
      return "resize must preserve batch and channels";
    if (inputShape[1] < 1 || inputShape[2] < 1 || outputShape[1] < 1 || outputShape[2] < 1)
      return "resize requires positive spatial extents";
    if (alignCorners && halfPixelCenters) return "aligned corners and half-pixel centers are mutually exclusive";
    // The call's own storage pair, as the native kernels admit it (helpers::imageResizeTypesValid): the program
    // derives its work type from the real output (computeType), never a restated default output rule.
    if (!ops::helpers::imageResizeTypesValid(inputType, outputType, nearest()))
      return "resize computes a numeric image into a floating output (nearest also an integer image into an "
             "integer output)";
    return {};
  }
  // ResizeWorkType<Z> = DoubleOrFloat32AccT<Z>: FLOAT32 for an integer or narrow-float output (incl. FP8).
  DataType computeType() const {
    return floatAccumulatorOf(outputType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  }
  // Bilinear's one contract on every artifact and lane (ADR-0134): its scales, positions, weights and sample
  // cascade are DOUBLE for every storage type, as cpu/ and cuda/image_resize's resizeBilinearFunctor_ compute
  // them. A lane without float64 declines the program's DOUBLE nodes at admission.
  static constexpr DataType bilinearType() { return DataType::DOUBLE; }
  double explicitScaleForAxis(int d) const {
    return d == 1 ? explicitHeightScale : (d == 2 ? explicitWidthScale : 0.0);
  }
  double bilinearScale(int d) const {
    return ops::helpers::imageResizeScale<double, LongType>(inputShape[d], outputShape[d], alignCorners,
                                                            explicitScaleForAxis(d));
  }
  double scale(int d) const {
    const auto in = inputShape[d], out = outputShape[d];
    const double expScale = explicitScaleForAxis(d);
    return computeType() == DataType::DOUBLE
        ? ops::helpers::imageResizeScale<double, LongType>(in, out, alignCorners, expScale)
        : ops::helpers::imageResizeScale<float, LongType>(in, out, alignCorners, expScale);
  }
  double areaNormalizer() const {
    return computeType() == DataType::DOUBLE ? 1.0 / (scale(1) * scale(2))
        : 1.0f / (static_cast<float>(scale(1)) * static_cast<float>(scale(2)));
  }
};
inline KernelStages resizeStagesOf(const ResizeProgram& p) {
  KernelStages stages;
  stages.staged = true;
  stages.rejection = p.rejection();
  if (!stages.ok()) return stages;
  KernelStage stage;
  stage.rows = window_program::elements(p.outputShape);
  stages.stages.push_back(stage);
  return stages;
}

// A table-free reproduction of initCoeffsTable/getWeightsAndIndices
// (image_resize.h/.cpp): KeysCubicKernelFunc<workType>::calc_less1pt0 (the
// table's even column) and calc_less2pt0 (the odd column), evaluated
// directly at each tap's own fixed distance from the RINT-quantized delta
// (offset = rint(delta*1024); the table's own construction evaluates these
// same two polynomials at i/1024 and i/1024+1 for every row i, so this
// reproduces its contents without building one). Every tap's role --
// therefore which polynomial piece it uses -- is fixed by tap position, not
// data-dependent, so this never needs KeysCubicKernelFunc::operator()'s |s|
// branch. Association order matches the native comment exactly.
template <typename Lane>
typename Lane::Value cubicInner(window_program::Ops<Lane>& e, typename Lane::Value x, double coef, DataType computeType) {
  // ((coef+2)*x - (coef+3))*x*x + 1  (calc_less1pt0, x in [0,1])
  using V = typename Lane::Value;
  const V coefPlus2 = e.number(static_cast<double>(coef) + 2.0, computeType);
  const V coefPlus3 = e.number(static_cast<double>(coef) + 3.0, computeType);
  V v = e.sub(e.mul(x, coefPlus2), coefPlus3);
  v = e.mul(e.mul(v, x), x);
  return e.add(v, e.number(1.0, computeType));
}
template <typename Lane>
typename Lane::Value cubicOuter(window_program::Ops<Lane>& e, typename Lane::Value x, double coef, DataType computeType) {
  // ((coef*x - 5*coef)*x + 8*coef)*x - 4*coef  (calc_less2pt0, x in [1,2])
  using V = typename Lane::Value;
  const V coefV = e.number(static_cast<double>(coef), computeType);
  const V coef5 = e.number(static_cast<double>(coef) * 5.0, computeType);
  const V coef8 = e.number(static_cast<double>(coef) * 8.0, computeType);
  const V coef4 = e.number(static_cast<double>(coef) * 4.0, computeType);
  V v = e.sub(e.mul(x, coefV), coef5);
  v = e.add(e.mul(v, x), coef8);
  return e.sub(e.mul(v, x), coef4);
}
// interpolate1D (image_resize.h): ((v0*w0 + v1*w1) + v2*w2) + v3*w3 in the resolved work type,
// rounded into output storage only after both interpolation passes.
template <typename Lane>
typename Lane::Value interpolate4(window_program::Ops<Lane>& e, typename Lane::Value w0, typename Lane::Value w1,
                                  typename Lane::Value w2, typename Lane::Value w3, typename Lane::Value v0,
                                  typename Lane::Value v1, typename Lane::Value v2, typename Lane::Value v3) {
  return e.add(e.add(e.add(e.mul(v0, w0), e.mul(v1, w1)), e.mul(v2, w2)), e.mul(v3, w3));
}
// image_resize.h's LegacyScaler / HalfPixelScaler / HalfPixelScalerNN / PyTorchHalfPixelScaler: the
// source coordinate of one output position, each step separately rounded in
// the work type (reproducible::add/multiply/subtract).
template <typename Lane>
typename Lane::Value scaledSource(window_program::Ops<Lane>& e, typename Lane::Value outCoord,
                                  ops::helpers::CoordinateTransformationMode mode, double scale,
                                  DataType computeType, LongType outSize = 2) {
  using V = typename Lane::Value;
  if (mode == ops::helpers::PYTORCH_HALF_PIXEL && outSize <= 1) {
    return e.number(0.0, computeType);
  }
  V position = e.cast(outCoord, computeType);
  const bool halfPixel = mode == ops::helpers::HALF_PIXEL || mode == ops::helpers::HALF_PIXEL_NN ||
                         mode == ops::helpers::PYTORCH_HALF_PIXEL;
  if (halfPixel) position = e.add(position, e.number(0.5, computeType));
  position = e.mul(position, e.number(scale, computeType));
  if (mode == ops::helpers::HALF_PIXEL || mode == ops::helpers::PYTORCH_HALF_PIXEL)
    position = e.sub(position, e.number(0.5, computeType));
  return position;
}
template <typename Lane>
struct CubicAxis {
  typename Lane::Value index[4];
  typename Lane::Value weight[4];
};
// One axis's four Keys-cubic weights and four bounded source indices
// (WeightsAndIndices/getWeightsAndIndices): in_loc = floor(position); delta
// = position - in_loc, quantized the same way the table's own offset is;
// taps at in_loc-1..in_loc+2, each bound()-clamped to [0, limit). exclude_
// outside zeros a tap's weight when clamping moved its index, then
// renormalizes by 1/sum -- skipped (by multiplying by 1 instead of 1/sum)
// when |sum| is too small, mathematically the same branch since multiplying
// by exactly 1.0 changes no bit.
template <typename Lane>
CubicAxis<Lane> cubicAxis(window_program::Ops<Lane>& e, typename Lane::Value outCoord, const ResizeProgram& p,
                          int axis) {
  using V = typename Lane::Value;
  const auto computeType = p.computeType();
  const V position = scaledSource(e, outCoord, p.coordinateMode(), p.scale(axis), computeType,
                                  p.outputShape[static_cast<size_t>(axis)]);
  const V inLocF = e.unary(ExprOp::FLOOR, position);
  const V inLoc = e.cast(inLocF, DataType::INT64);
  const V delta = e.sub(position, inLocF);
  const V offset = e.unary(ExprOp::RINT, e.mul(delta, e.number(1024.0, computeType)));
  const V deltaQ = e.div(offset, e.number(1024.0, computeType));
  const double coef = p.cubicCoef();
  const V one = e.number(1.0, computeType);
  const V two = e.number(2.0, computeType);
  V w[4] = {cubicOuter(e, e.add(one, deltaQ), coef, computeType), cubicInner(e, deltaQ, coef, computeType),
            cubicInner(e, e.sub(one, deltaQ), coef, computeType), cubicOuter(e, e.sub(two, deltaQ), coef, computeType)};
  const LongType limit = p.inputShape[static_cast<size_t>(axis)];
  V rawIndex[4] = {e.sub(inLoc, e.integer(1)), inLoc, e.add(inLoc, e.integer(1)), e.add(inLoc, e.integer(2))};
  V idx[4];
  for (int k = 0; k < 4; ++k) idx[k] = e.max(e.integer(0), e.min(e.integer(limit - 1), rawIndex[k]));
  if (p.excludeOutside()) {
    for (int k = 0; k < 4; ++k) w[k] = e.choose(e.eq(idx[k], rawIndex[k]), w[k], e.number(0.0, computeType));
    const V sum = e.add(e.add(e.add(w[0], w[1]), w[2]), w[3]);
    // Match the shared native work-type normalization threshold.
    const double minimum = computeType == DataType::DOUBLE ? std::numeric_limits<double>::min()
                                                           : std::numeric_limits<float>::min();
    const V epsilon = e.number(1000.0 * minimum, computeType);
    const V rescale = e.choose(e.binary(ExprOp::CMP_GE, e.unary(ExprOp::ABS, sum), epsilon),
                               e.div(e.number(1.0, computeType), sum), e.number(1.0, computeType));
    for (int k = 0; k < 4; ++k) w[k] = e.mul(w[k], rescale);
  }
  CubicAxis<Lane> result;
  for (int k = 0; k < 4; ++k) {
    result.index[k] = idx[k];
    result.weight[k] = w[k];
  }
  return result;
}
// bicubicInterpolateWithCaching (cpu/image_resize.cpp): Y-interpolation
// first, once per X tap (computeYInterpolation), then X-interpolation over
// the four resulting columns (compute/interpolate1D) -- the exact pass
// order and per-pass association this reproduces.
template <typename Lane>
typename Lane::Value emitBicubicStage(Lane& lane, const ResizeProgram& p, typename Lane::Value item,
                                      typename Lane::Value mask) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  const auto computeType = p.computeType();
  const auto out = e.coordinates(item, p.outputShape);
  const CubicAxis<Lane> yAxis = cubicAxis(e, out[1], p, 1);
  const CubicAxis<Lane> xAxis = cubicAxis(e, out[2], p, 2);
  auto takeAt = [&](V y, V x) {
    std::vector<V> coord = out;
    coord[1] = y;
    coord[2] = x;
    return e.cast(lane.take(0, e.linear(coord, p.inputShape), mask, p.inputType), computeType);
  };
  V columns[4];
  for (int k = 0; k < 4; ++k) {
    const V v0 = takeAt(yAxis.index[0], xAxis.index[k]);
    const V v1 = takeAt(yAxis.index[1], xAxis.index[k]);
    const V v2 = takeAt(yAxis.index[2], xAxis.index[k]);
    const V v3 = takeAt(yAxis.index[3], xAxis.index[k]);
    columns[k] = interpolate4(e, yAxis.weight[0], yAxis.weight[1], yAxis.weight[2], yAxis.weight[3], v0, v1, v2, v3);
  }
  const V result = interpolate4(e, xAxis.weight[0], xAxis.weight[1], xAxis.weight[2], xAxis.weight[3], columns[0],
                                columns[1], columns[2], columns[3]);
  return e.cast(result, p.outputType);
}

// resize_area (cpu/image_resize.cpp's computePatchSum / cuda/image_resize.cu's
// resizeAreaKernel): a separable box filter. Per axis, resizeAreaAxisSpan's
// [floor(pos*scale), ceil((pos+1)*scale)) is the span of input positions
// contributing to output position `pos`, each weighted by
// resizeAreaSpanWeight's overlap length; the span is describe-time bounded
// (inputShape/outputShape, hence scale, are already known at describe time)
// to at most ceil(scale) + 1 taps for any call, so a describe-time loop over
// that many taps, each a MAP statement, reproduces the per-call (dynamic)
// span without a runtime loop: a tap whose index has reached or passed the
// position's own ceil((pos+1)*scale) is beyond its true (possibly narrower)
// span and is masked to a zero-weight contribution instead of shrinking the
// describe-time tap count -- the same fixed-taps/masked-tail shape BICUBIC's
// exclude_outside uses above. A tap still inside the span but outside
// [0, limit) (double rounding can put ceil((outSize)*scale) one past inSize)
// keeps its computed weight and bound()-clamps only the read index, exactly
// as CachedInterpolation::needsBounding's boundIfNeeded does natively.
// Every read converts to the resolved accumulator before arithmetic, as in
// computePatchSum's ScaleCache work type; the inner (x) sum folds first into a zero-seeded accumulator, is
// then multiplied once by that row's y weight and added into the outer (y)
// sum (also zero-seeded) -- associating identically to native's own
// first-tap-by-assignment shortcut, since adding to an exact 0.0 changes no
// bit -- and the fully-folded sum is scaled once by
// 1 / (heightScale * widthScale), computed in the same resolved precision
// native's own `scale` local does, before the single store-rounding cast to
// outputType.
template <typename Lane>
typename Lane::Value emitAreaStage(Lane& lane, const ResizeProgram& p,
                                   typename Lane::Value item, typename Lane::Value mask) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  const auto computeType = p.computeType();
  const auto out = e.coordinates(item, p.outputShape);
  const double heightScale = p.scale(1);
  const double widthScale = p.scale(2);
  const int yTaps = static_cast<int>(std::ceil(static_cast<double>(heightScale))) + 1;
  const int xTaps = static_cast<int>(std::ceil(static_cast<double>(widthScale))) + 1;
  auto axisTaps = [&](V outCoord, double scale, int taps, LongType limit) {
    const V position = e.cast(outCoord, computeType);
    const V scaleV = e.number(static_cast<double>(scale), computeType);
    const V one = e.number(1.0, computeType);
    // inX / inX1 (resizeAreaAxisCache): two independent multiplies, never
    // coordStart + scaleV -- (pos + 1) * scale is not bit-identical to
    // pos * scale + scale.
    const V coordStart = e.mul(position, scaleV);
    const V coordEnd = e.mul(e.cast(e.add(outCoord, e.integer(1)), computeType), scaleV);
    const V spanStart = e.cast(e.unary(ExprOp::FLOOR, coordStart), DataType::INT64);
    const V spanEnd = e.cast(e.unary(ExprOp::CEIL, coordEnd), DataType::INT64);
    struct AxisTaps {
      std::vector<V> index, weight, inside;
    };
    AxisTaps axis{std::vector<V>(static_cast<size_t>(taps)), std::vector<V>(static_cast<size_t>(taps)),
                  std::vector<V>(static_cast<size_t>(taps))};
    for (int k = 0; k < taps; ++k) {
      const V i64 = e.add(spanStart, e.integer(k));
      const V iF = e.cast(i64, computeType);
      // resizeAreaSpanWeight(i, scale, coordStart, coordEnd), i = spanStart + k.
      const V beyondEnd = e.gt(e.add(iF, one), coordEnd);
      const V belowStart = e.lt(iF, coordStart);
      const V leftWeight = e.choose(beyondEnd, scaleV, e.sub(e.add(iF, one), coordStart));
      const V rightWeight = e.choose(beyondEnd, e.sub(coordEnd, iF), one);
      V w = e.choose(belowStart, leftWeight, rightWeight);
      const V withinSpan = e.lt(i64, spanEnd);
      axis.weight[static_cast<size_t>(k)] = e.choose(withinSpan, w, e.number(0.0, computeType));
      axis.index[static_cast<size_t>(k)] = e.max(e.integer(0), e.min(e.integer(limit - 1), i64));
      axis.inside[static_cast<size_t>(k)] = withinSpan;
    }
    return axis;
  };
  const auto yAxis = axisTaps(out[1], heightScale, yTaps, p.inputShape[1]);
  const auto xAxis = axisTaps(out[2], widthScale, xTaps, p.inputShape[2]);
  V sum = e.number(0.0, computeType);
  for (int ty = 0; ty < yTaps; ++ty) {
    V rowSum = e.number(0.0, computeType);
    for (int tx = 0; tx < xTaps; ++tx) {
      std::vector<V> coord = out;
      coord[1] = yAxis.index[static_cast<size_t>(ty)];
      coord[2] = xAxis.index[static_cast<size_t>(tx)];
      const V pixel = e.cast(lane.take(0, e.linear(coord, p.inputShape), mask, p.inputType), computeType);
      // Native area loops do not visit taps beyond spanEnd: zero times NaN/Inf is not a skipped tap.
      const V contribution = e.mul(pixel, xAxis.weight[static_cast<size_t>(tx)]);
      rowSum = e.add(rowSum, e.choose(xAxis.inside[static_cast<size_t>(tx)], contribution,
                                      e.number(0.0, computeType)));
    }
    const V contribution = e.mul(rowSum, yAxis.weight[static_cast<size_t>(ty)]);
    sum = e.add(sum, e.choose(yAxis.inside[static_cast<size_t>(ty)], contribution,
                               e.number(0.0, computeType)));
  }
  const double normalizer = p.areaNormalizer();
  const V normalized = e.mul(sum, e.number(static_cast<double>(normalizer), computeType));
  return e.cast(normalized, p.outputType);
}

// image_resize's separable span gather (image_resize_v2.cu / cpu/image_resize.cpp
// resizeKernel), reproduced per output element. computeSpans is a host loop over
// static extents, so every quantity it derives from extents alone is a
// describe-time constant here, computed in the work type C exactly as the host
// does; what depends on the output position (the sample point, span start and
// end, the kernel weights, their sum and normalization) is the same sequence of
// separately rounded C operations evaluated per element. The gather then reads
// realSpan = min(start + spanSize, inSize) - start taps per axis -- zero-weight
// padded taps included, as gatherRows/gatherColumns do, so 0 * Inf/NaN stays
// NaN -- each into a +0.0-seeded accumulator, row pass (over y) inside, column
// pass (over x) outside, rounded to output storage once.
struct SpanAxisConstants {
  double invScale = 0, invTranslate = 0, radiusScaled = 0, invKernelScale = 0, normThreshold = 0;
  int spanSize = 0;
};
template <typename C>
SpanAxisConstants spanAxisConstantsIn(LongType inSize, LongType outSize, bool antialias, C radius,
                                      double explicitScale = 0.0) {
  SpanAxisConstants k;
  const C scale = explicitScale > 0.0 ? static_cast<C>(explicitScale)
                                      : static_cast<C>(outSize) / inSize;  // resizeKernel's rowScale / columnScale
  const C invScale = 1.f / scale;
  const C invTranslate = -invScale * C(0);
  const C kernelScale = antialias ? (invScale > C(1.f) ? invScale : C(1.f)) : C(1.f);
  const C radiusScaled = radius * kernelScale;
  k.spanSize = std::min(2 * static_cast<int>(std::ceil(radiusScaled)) + 1, static_cast<int>(inSize));
  k.invScale = invScale;
  k.invTranslate = invTranslate;
  k.radiusScaled = radiusScaled;
  k.invKernelScale = static_cast<C>(1.f / kernelScale);
  k.normThreshold = static_cast<C>(1000.f * std::numeric_limits<C>::min());
  return k;
}
inline double spanKernelRadius(ResizeSpanKernel kernel) {
  switch (kernel) {
    case ResizeSpanKernel::TRIANGLE: return 1.0;
    case ResizeSpanKernel::KEYS_CUBIC:
    case ResizeSpanKernel::MITCHELL: return 2.0;
    case ResizeSpanKernel::LANCZOS3: return 3.0;
    case ResizeSpanKernel::LANCZOS5: return 5.0;
    case ResizeSpanKernel::GAUSSIAN: return 1.5;
  }
  return 1.0;
}
inline SpanAxisConstants spanAxisConstants(const ResizeProgram& p, int axis) {
  const LongType in = p.inputShape[static_cast<size_t>(axis)], out = p.outputShape[static_cast<size_t>(axis)];
  const double radius = spanKernelRadius(p.spanKernel);
  const double expScale = p.explicitScaleForAxis(axis);
  return p.computeType() == DataType::DOUBLE
             ? spanAxisConstantsIn<double>(in, out, p.antialias, radius, expScale)
             : spanAxisConstantsIn<float>(in, out, p.antialias, static_cast<float>(radius), expScale);
}
// The kernel function at s (already scaled by invKernelScale), in the work type.
template <typename Lane>
typename Lane::Value spanKernelWeight(window_program::Ops<Lane>& e, const ResizeProgram& p, typename Lane::Value s) {
  using V = typename Lane::Value;
  const auto computeType = p.computeType();
  const bool isDouble = computeType == DataType::DOUBLE;
  // A C-precision constant: the host evaluates these in C (C(-7) / C(18), ...).
  auto quotient = [&](double numerator, double denominator) {
    return e.number(isDouble ? numerator / denominator
                             : static_cast<double>(static_cast<float>(numerator) / static_cast<float>(denominator)),
                    computeType);
  };
  const V a = e.unary(ExprOp::ABS, s);
  const V zero = e.number(0.0, computeType);
  const V one = e.number(1.0, computeType);
  const V two = e.number(2.0, computeType);
  switch (p.spanKernel) {
    case ResizeSpanKernel::TRIANGLE:
      // TriangleKernelFunc: x < 1 ? 1 - x : 0.
      return e.choose(e.lt(a, one), e.sub(one, a), zero);
    case ResizeSpanKernel::KEYS_CUBIC: {
      // KeysCubicKernelFunc: |s| >= 2 -> 0, >= 1 -> calc_less2pt0, else calc_less1pt0.
      const double coef = p.cubicCoef();
      const V outer = cubicOuter(e, a, coef, computeType);
      const V inner = cubicInner(e, a, coef, computeType);
      return e.choose(e.binary(ExprOp::CMP_GE, a, two), zero,
                      e.choose(e.binary(ExprOp::CMP_GE, a, one), outer, inner));
    }
    case ResizeSpanKernel::MITCHELL: {
      // MitchellCubicKernelFunc, its own association.
      const V outer = e.add(
          e.mul(e.sub(e.mul(e.add(e.mul(quotient(-7, 18), a), two), a), quotient(10, 3)), a), quotient(16, 9));
      const V inner = e.add(e.mul(e.mul(e.sub(e.mul(quotient(7, 6), a), two), a), a), quotient(8, 9));
      return e.choose(e.binary(ExprOp::CMP_GE, a, two), zero,
                      e.choose(e.binary(ExprOp::CMP_GE, a, one), outer, inner));
    }
    default:
      // Lanczos/Gaussian never reach emission: ResizeProgram::rejection() declines them.
      return zero;
  }
}
template <typename Lane>
struct SpanAxis {
  std::vector<typename Lane::Value> index, weight, included;
};
// One axis of computeSpans plus the gather's realSpan bound, for output position outCoord.
template <typename Lane>
SpanAxis<Lane> spanAxis(window_program::Ops<Lane>& e, const ResizeProgram& p, typename Lane::Value outCoord,
                        int axis) {
  using V = typename Lane::Value;
  const auto computeType = p.computeType();
  const SpanAxisConstants k = spanAxisConstants(p, axis);
  const LongType inSize = p.inputShape[static_cast<size_t>(axis)];
  const LongType outSize = p.outputShape[static_cast<size_t>(axis)];
  const V zero = e.number(0.0, computeType);
  const V half = e.number(0.5, computeType);
  V sample;
  if (p.coordMode == ops::helpers::PYTORCH_HALF_PIXEL && outSize <= 1) {
    sample = half;
  } else if (p.coordMode == ops::helpers::ASYMMETRIC) {
    const V xOrig = e.mul(e.cast(outCoord, computeType), e.number(k.invScale, computeType));
    const V clamped = e.max(zero, e.min(e.number(static_cast<double>(inSize - 1), computeType), xOrig));
    sample = e.add(clamped, half);
  } else {
    // columnFloat = x + 0.5f; sampleFloat = columnFloat * invScale + invTranslate.
    const V column = e.add(e.cast(outCoord, computeType), half);
    sample = e.add(e.mul(column, e.number(k.invScale, computeType)), e.number(k.invTranslate, computeType));
  }
  // Outside the source image: an empty span (start 0, every weight 0).
  const V outside = e.either(e.lt(sample, zero), e.gt(sample, e.number(static_cast<double>(inSize), computeType)));
  const V radius = e.number(k.radiusScaled, computeType);
  const V startRaw = e.cast(e.unary(ExprOp::CEIL, e.sub(e.sub(sample, radius), half)), DataType::INT64);
  const V endRaw = e.cast(e.unary(ExprOp::FLOOR, e.sub(e.add(sample, radius), half)), DataType::INT64);
  const V last = e.integer(inSize - 1);
  const V start = e.max(e.integer(0), e.min(last, startRaw));
  const V end = e.add(e.max(e.integer(0), e.min(last, endRaw)), e.integer(1));
  const V count = e.sub(end, start);
  const size_t taps = static_cast<size_t>(k.spanSize);
  std::vector<V> raw(taps), live(taps);
  V total = zero;
  for (size_t t = 0; t < taps; ++t) {
    const V tap = e.integer(static_cast<LongType>(t));
    live[t] = e.lt(tap, count);
    // kernelPos = static_cast<C>(source) + 0.5f - sampleFloat; weight = kernel(kernelPos * invKernelScale).
    const V kernelPos = e.sub(e.add(e.cast(e.add(start, tap), computeType), half), sample);
    raw[t] = spanKernelWeight(e, p, e.mul(kernelPos, e.number(k.invKernelScale, computeType)));
    total = e.choose(live[t], e.add(total, raw[t]), total);
  }
  // Normalized by 1 / sum only when |sum| >= 1000 * min<C>; otherwise the span's weights stay zero.
  const V normalizes = e.binary(ExprOp::CMP_GE, e.unary(ExprOp::ABS, total), e.number(k.normThreshold, computeType));
  const V inverse = e.div(e.number(1.0, computeType), total);
  const V effectiveStart = e.choose(outside, e.integer(0), start);
  const V realSpan = e.sub(e.min(e.add(effectiveStart, e.integer(k.spanSize)), e.integer(inSize)), effectiveStart);
  SpanAxis<Lane> result;
  for (size_t t = 0; t < taps; ++t) {
    const V tap = e.integer(static_cast<LongType>(t));
    const V weighted = e.choose(e.both(live[t], normalizes), e.mul(raw[t], inverse), zero);
    result.weight.push_back(e.choose(outside, zero, weighted));
    result.included.push_back(e.lt(tap, realSpan));
    result.index.push_back(e.min(last, e.add(effectiveStart, tap)));
  }
  return result;
}
template <typename Lane>
typename Lane::Value emitSpanStage(Lane& lane, const ResizeProgram& p, typename Lane::Value item,
                                   typename Lane::Value mask) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  const auto computeType = p.computeType();
  const auto out = e.coordinates(item, p.outputShape);
  const SpanAxis<Lane> yAxis = spanAxis(e, p, out[1], 1);
  const SpanAxis<Lane> xAxis = spanAxis(e, p, out[2], 2);
  V acc = e.number(0.0, computeType);
  for (size_t tx = 0; tx < xAxis.index.size(); ++tx) {
    // gatherRows: one intermediate value per (output row, input column), +0.0-seeded.
    V row = e.number(0.0, computeType);
    for (size_t ty = 0; ty < yAxis.index.size(); ++ty) {
      std::vector<V> coord = out;
      coord[1] = yAxis.index[ty];
      coord[2] = xAxis.index[tx];
      const V pixel = e.cast(lane.take(0, e.linear(coord, p.inputShape), mask, p.inputType), computeType);
      row = e.choose(yAxis.included[ty], e.add(row, e.mul(yAxis.weight[ty], pixel)), row);
    }
    // gatherColumns over the intermediate values.
    acc = e.choose(xAxis.included[tx], e.add(acc, e.mul(xAxis.weight[tx], row)), acc);
  }
  return e.cast(acc, p.outputType);
}

// image_resize's nearest source index (resizeNearestAxisIndex): the op's own
// coordinate transform, then its NearestMode rounding (p_floor, p_ceil,
// p_round_prefer_ceil = roundf, p_round_prefer_floor = floor on an exact .5
// above the truncation, else roundf), clamped to inSize - 1 and, for the
// half-pixel transforms, to 0.
template <typename Lane>
typename Lane::Value imageResizeNearestIndex(window_program::Ops<Lane>& e, const ResizeProgram& p,
                                             typename Lane::Value outCoord, int axis) {
  using V = typename Lane::Value;
  const auto computeType = p.computeType();
  const V source = scaledSource(e, outCoord, p.coordMode, p.scale(axis), computeType,
                                p.outputShape[static_cast<size_t>(axis)]);
  const V zero = e.number(0.0, computeType);
  const V negative = e.lt(source, zero);
  const V truncated = e.choose(negative, e.unary(ExprOp::CEIL, source), e.unary(ExprOp::FLOOR, source));
  // roundf: half away from zero, from the exact remainder (no x + 0.5 double rounding).
  const V away = e.binary(ExprOp::CMP_GE, e.unary(ExprOp::ABS, e.sub(source, truncated)), e.number(0.5, computeType));
  const V roundedAway = e.choose(away, e.add(truncated, e.choose(negative, e.number(-1.0, computeType),
                                                                  e.number(1.0, computeType))),
                                 truncated);
  V rounded;
  switch (p.nearestMode) {
    case ops::helpers::ROUND_PREFER_CEIL: rounded = roundedAway; break;
    case ops::helpers::ROUND_PREFER_FLOOR:
      rounded = e.choose(e.eq(source, e.add(truncated, e.number(0.5, computeType))),
                         e.unary(ExprOp::FLOOR, source), roundedAway);
      break;
    case ops::helpers::CEIL: rounded = e.unary(ExprOp::CEIL, source); break;
    case ops::helpers::FLOOR:
    default: rounded = e.unary(ExprOp::FLOOR, source); break;
  }
  V index = e.min(e.integer(p.inputShape[static_cast<size_t>(axis)] - 1), e.cast(rounded, DataType::INT64));
  if (p.coordMode == ops::helpers::HALF_PIXEL || p.coordMode == ops::helpers::HALF_PIXEL_NN ||
      p.coordMode == ops::helpers::PYTORCH_HALF_PIXEL)
    index = e.max(e.integer(0), index);
  return index;
}

template <typename Lane>
typename Lane::Value emitResizeStage(Lane& lane, const ResizeProgram& p,
                                     typename Lane::Value item, typename Lane::Value mask) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  const auto computeType = p.computeType();
  // Bicubic runs the full table lookup and cascade, including same-shape calls.
  if (p.bicubic()) return emitBicubicStage(lane, p, item, mask);
  // Area always runs the box filter and final normalization, including same-shape calls.
  if (p.area()) return emitAreaStage(lane, p, item, mask);
  // image_resize's span gather has no same-shape shortcut either (resizeKernel).
  if (p.span()) return emitSpanStage(lane, p, item, mask);
  const auto out = e.coordinates(item, p.outputShape);
  // resizeBilinearFunctor_ and resizeNeighborFunctor_'s no-op copy.
  if (p.inputShape[1] == p.outputShape[1] && p.inputShape[2] == p.outputShape[2])
    return e.cast(lane.take(0, item, mask, p.inputType), p.outputType);
  std::vector<V> low = out, high = out;
  std::vector<V> weights;
  for (int d = 1; d <= 2; ++d) {
    if (p.nearest() && p.imageResizeContract) {
      low[d] = imageResizeNearestIndex(e, p, out[d], d);
      continue;
    }
    // Nearest's coordinates use the storage-dependent work type (resizeNeighborFunctor_); bilinear's use its
    // DOUBLE contract (ResizeProgram::bilinearType).
    const DataType positionType = p.nearest() ? computeType : ResizeProgram::bilinearType();
    const double scale = p.nearest() ? p.scale(d) : p.bilinearScale(d);
    V position = e.cast(out[d], positionType);
    if (p.halfPixelCenters) position = e.add(position, e.number(0.5, positionType));
    position = e.mul(position, e.number(scale, positionType));
    if (p.halfPixelCenters && !p.nearest()) position = e.sub(position, e.number(0.5, positionType));
    if (p.nearest()) {
      if (p.alignCorners) position = e.add(position, e.number(0.5, positionType));
      const auto index = e.cast(e.unary(ExprOp::FLOOR, position), DataType::INT64);
      low[d] = e.max(e.integer(0), e.min(e.integer(p.inputShape[d] - 1), index));
    } else {
      position = e.cast(position, positionType);
      const auto floor = e.unary(ExprOp::FLOOR, position);
      low[d] = e.max(e.integer(0), e.cast(floor, DataType::INT64));
      high[d] = e.min(e.integer(p.inputShape[d] - 1), e.cast(e.unary(ExprOp::CEIL, position), DataType::INT64));
      weights.push_back(e.sub(position, floor));
    }
  }
  auto take = [&](const std::vector<V>& coord) {
    return lane.take(0, e.linear(coord, p.inputShape), mask, p.inputType);
  };
  if (p.nearest()) return e.cast(take(low), p.outputType);
  std::vector<V> upperRight = low, lowerLeft = low;
  upperRight[2] = high[2];
  lowerLeft[1] = high[1];
  const V a = e.cast(take(low), ResizeProgram::bilinearType());
  const V b = e.cast(take(upperRight), ResizeProgram::bilinearType());
  const V c = e.cast(take(lowerLeft), ResizeProgram::bilinearType());
  const V d = e.cast(take(high), ResizeProgram::bilinearType());
  // Native computeBilinear's exact separately-rounded association, in DOUBLE (ADR-0134).
  const V top = e.add(a, e.mul(e.sub(b, a), weights[1]));
  const V bottom = e.add(c, e.mul(e.sub(d, c), weights[1]));
  return e.cast(e.add(top, e.mul(e.sub(bottom, top), weights[0])), p.outputType);
}

}  // namespace kernelspec
}  // namespace sd
#endif
