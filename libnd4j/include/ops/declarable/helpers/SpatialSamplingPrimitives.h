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
// ADR-0134: the shared grid_sample sampling primitive -- unnormalize, floor, a padding-mode index resolution
// (zeros/border/reflection, each with an align_corners variant), then a weighted-tap gather (1 nearest, 4 bilinear,
// 8 trilinear, 16 bicubic). grid_sample's CPU and CUDA helpers call it, and deformable_conv2d's CPU and CUDA helpers
// share its four-tap bilinear sum (sdBilinearTapSum, through sdDeformableBilinearSample). The compiled KernelExpr
// lane bodies (SpatialTransformStageHooks.h) re-express this same unnormalize/pad/interpolate math as an ExprGraph
// rather than calling these templates directly, since a lane's own Value type is not this header's `T`. There is
// no roi_align op anywhere in this codebase. resize_bilinear/resize_nearest/resize_bicubic/crop_and_resize
// (image_resize.h) are a different primitive family: a fixed per-axis scale/offset (ASYMMETRIC/HALF_PIXEL/
// HALF_PIXEL_NN, derived once from the input/output size ratio) rather than grid_sample's per-element [-1, 1]
// normalized coordinate read from a data tensor, so they do not share this file's unnormalize formula.
//
// SD_HOST_DEVICE/SD_INLINE throughout: the CPU helper (.cpp) and the CUDA helper (.cu) both instantiate this header
// directly, so the one algorithm compiles into both a host loop and a device kernel body with no duplicated source.
//

#ifndef LIBND4J_HELPERS_SPATIAL_SAMPLING_PRIMITIVES_H
#define LIBND4J_HELPERS_SPATIAL_SAMPLING_PRIMITIVES_H

#include <math/templatemath.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// grid_sample's own denormalize step (PyTorch/ONNX GridSample semantics): a coordinate in [-1, 1] becomes a
// continuous source-pixel coordinate over an axis of length `extent`. Every interpolation mode and every padding
// mode act on this result; neither keeps its own copy of the formula.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sdGridSampleUnnormalize(T coord, sd::LongType extent, bool alignCorners) {
  if (alignCorners) {
    return extent > 1 ? static_cast<T>((coord + 1) * (extent - 1) / 2) : static_cast<T>(0);
  }
  return static_cast<T>(((coord + 1) * extent - 1) / 2);
}

// One padding-mode resolution of a single integer tap index against an axis of length `extent`, applied AFTER
// floor (the brief's own pipeline order: unnormalize, floor, padding modes, then weighted taps) -- each of the
// 1/4/8/16 taps is resolved independently here, exactly as the weights (computed from the unresolved continuous
// coordinate before this call) already assume. Returns false only for zeros padding on an out-of-range index: the
// caller must contribute 0 for that tap instead of reading `index`, which is left unmodified in that case. border
// clamps to [0, extent-1]. reflection reflects repeatedly off both edges, with the align_corners-sensitive period
// grid_sample defines: about the outermost sample centers (period 2*(extent-1)) when aligned, about the outermost
// half-pixel edges (period 2*extent) otherwise. This reflection period is grid_sample's own border convention --
// resize_bilinear/resize_bicubic/crop_and_resize never call this function (see the file comment above: they are a
// different primitive family and do not share this header's formulas).
SD_HOST_DEVICE SD_INLINE bool sdResolvePaddedIndex(sd::LongType& index, sd::LongType extent, int paddingMode,
                                                    bool alignCorners) {
  if (extent <= 0) return false;
  if (extent == 1) {
    index = 0;
    return true;
  }
  if (paddingMode == 0) {  // zeros
    if (index < 0 || index >= extent) return false;
    return true;
  }
  if (paddingMode == 1) {  // border
    index = index < 0 ? 0 : (index >= extent ? extent - 1 : index);
    return true;
  }
  // reflection
  const sd::LongType period = alignCorners ? 2 * (extent - 1) : 2 * extent;
  sd::LongType i = index % period;
  if (i < 0) i += period;
  if (i >= extent) i = alignCorners ? (period - i) : (period - i - 1);
  index = i;
  return true;
}

// The tap offsets the samplers below add to a floor index: bilinear and trilinear 0 and 1, bicubic -1 through 2.
constexpr sd::LongType kSdGridSampleTapReach = 2;

// A floor index (sd_cast<T, LongType>(floor(i)), which saturates to INT64_MAX / INT64_MIN for +-inf and every
// |floor(i)| >= 2^63) moved, before any tap offset d in [-1, kSdGridSampleTapReach] is added, to a small integer
// from which every such tap resolves exactly as the exact integer index + d does. Adding d to the saturated index
// itself was signed overflow (index + 1 at INT64_MAX, bicubic's index - 1 at INT64_MIN).
//  - zeros, border: clamp to [low, high] = [-(reach + 1), extent + reach]. An index below low has every index + d <=
//    index + reach < -1, and low + d <= -1: both below the axis (zeros: unresolved; border: 0). An index above high
//    has every index + d >= index - 1 > extent + reach - 1 >= extent, and high + d >= extent + reach - 1 >= extent:
//    both above the axis (zeros: unresolved; border: extent - 1). Between them the index is unchanged.
//  - reflection: the floor modulus by the period. sdResolvePaddedIndex's reflection depends on its index only
//    through the floor modulus ((index % period), plus the period when negative), and floormod(floormod(index) + d)
//    == floormod(index + d) for every integer d. reduced + d lies in [-1, period + reach - 1]: no overflow.
// So sdResolvePaddedIndex(reduced + d) == sdResolvePaddedIndex(index + d) wherever index + d does not overflow
// (bit-identical to resolving the unreduced tap), and at the saturated ends it is the resolution of the exact
// integer index + d (GridSampleIndexDomainCases' contract). The weights keep the unreduced index: i - T(index).
// For extent <= 1 the resolution ignores its index (unresolved, or 0), so any value serves.
SD_HOST_DEVICE SD_INLINE sd::LongType sdReducePaddedIndex(sd::LongType index, sd::LongType extent, int paddingMode,
                                                          bool alignCorners) {
  if (extent <= 1) return 0;
  if (paddingMode == 0 || paddingMode == 1) {
    const sd::LongType low = -(kSdGridSampleTapReach + 1);
    const sd::LongType high = extent + kSdGridSampleTapReach;
    return index < low ? low : (index > high ? high : index);
  }
  const sd::LongType period = alignCorners ? 2 * (extent - 1) : 2 * extent;
  sd::LongType i = index % period;
  if (i < 0) i += period;
  return i;
}

// Keys cubic convolution weight (R. G. Keys, 1981 -- the same kernel ADR-0134's resize_bicubic documents and
// image_resize.h's KeysCubicKernelFunc implements), evaluated directly at the per-element, non-uniform distance
// grid_sample's bicubic mode needs (resize_bicubic's own coefficient TABLE assumes one fixed scale per axis, which
// does not hold for a per-element sampling grid, so this primitive calls the analytic closed form instead of
// indexing that table). `a` is the standard -0.5 Keys coefficient.
template <typename T>
SD_HOST_DEVICE SD_INLINE T sdKeysCubicWeight(T x) {
  const T a = static_cast<T>(-0.5);
  T s = x < static_cast<T>(0) ? -x : x;
  if (s >= static_cast<T>(2)) return static_cast<T>(0);
  if (s >= static_cast<T>(1)) {
    T v = (a * s - static_cast<T>(5) * a) * s + static_cast<T>(8) * a;
    return v * s - static_cast<T>(4) * a;
  }
  T v = (a + static_cast<T>(2)) * s - (a + static_cast<T>(3));
  return v * s * s + static_cast<T>(1);
}

// A gather callback's shape: given a resolved, in-bounds per-axis index tuple it returns the sampled value; the
// caller never sees raw pointers, so the exact same tap/weight construction below works for a dense NCHW/NCDHW
// buffer (the two callers in this change) or any future strided/view source.

// 2D (bilinear/nearest) and 3D (trilinear/nearest) weighted-tap gather share one shape: resolve each axis's
// candidate indices via sdResolvePaddedIndex, accumulate the tensor-product of per-axis weights for every taps
// candidate whose EVERY axis resolves, skip (contribute 0, matching zeros padding) a candidate whose any axis
// does not. `Gather(c /*channel offset already applied by the caller*/, idx0, idx1[, idx2])` reads one element.

// How sdBilinearTapSum treats a corner its resolver leaves unresolved (an index outside the source that the padding
// mode does not map back in).
//   SKIP: the corner contributes nothing and the sum is seeded with 0, then `value += w * sample` per resolved corner
//         (grid_sample's `continue`).
//   ZERO: the corner samples 0 and still contributes its weighted 0, and the sum is the left fold of the four terms
//         seeded with the first, t00 + t01 + t10 + t11 (deformable_conv2d's expression).
// The two differ only in the sign of a zero sum (0 + -0 is +0), which is why both are kept.
enum class SdBilinearUnresolved : int { SKIP = 0, ZERO = 1 };

// The four-tap bilinear sum both samplers share. `W` is the arithmetic type: the weights, the samples and the sum.
// (y0, x0) is the floor corner; wy0/wy1 weight rows y0 and y0 + 1, wx0/wx1 columns x0 and x0 + 1. The taps run in the
// order (y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1). Each tap's weight is the product wy * wx, held as a W,
// and its term that weight times the sample; the terms fold left to right and nothing is reassociated. Native
// contraction is off (-ffp-contract=off, --fmad=false), so no product fuses into its add. `resolve(py, px)` maps a
// corner in place and returns whether it reads the source; `gather(py, px)` reads one resolved corner as a W.
template <SdBilinearUnresolved Unresolved, typename W, typename Resolve, typename Gather>
SD_HOST_DEVICE SD_INLINE W sdBilinearTapSum(sd::LongType y0, sd::LongType x0, W wy0, W wy1, W wx0, W wx1,
                                             Resolve&& resolve, Gather&& gather) {
  const W wy[2] = {wy0, wy1};
  const W wx[2] = {wx0, wx1};
  W value = static_cast<W>(0);
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      sd::LongType py = y0 + dy, px = x0 + dx;
      const bool resolved = resolve(py, px);
      const W weight = wy[dy] * wx[dx];
      if (Unresolved == SdBilinearUnresolved::SKIP) {
        if (!resolved) continue;
        value += weight * gather(py, px);
      } else {
        const W sample = resolved ? static_cast<W>(gather(py, px)) : static_cast<W>(0);
        const W term = weight * sample;
        value = (dy == 0 && dx == 0) ? term : value + term;
      }
    }
  }
  return value;
}

// grid_sample's corner resolution: each axis through sdResolvePaddedIndex, the row before the column (a corner whose
// row does not resolve never resolves its column).
struct SdPaddedCorner {
  sd::LongType inH;
  sd::LongType inW;
  int paddingMode;
  bool alignCorners;
  SD_HOST_DEVICE SD_INLINE bool operator()(sd::LongType& py, sd::LongType& px) const {
    return sdResolvePaddedIndex(py, inH, paddingMode, alignCorners) &&
           sdResolvePaddedIndex(px, inW, paddingMode, alignCorners);
  }
};

// deformable_conv2d's corner resolution: a corner reads the source only inside [0, height) x [0, width).
struct SdInBoundsCorner {
  sd::LongType height;
  sd::LongType width;
  SD_HOST_DEVICE SD_INLINE bool operator()(sd::LongType& py, sd::LongType& px) const {
    return py >= 0 && py < height && px >= 0 && px < width;
  }
};

template <typename T, typename Gather>
SD_HOST_DEVICE SD_INLINE T sdGridSampleBilinear2D(T iy, T ix, sd::LongType inH, sd::LongType inW, int paddingMode,
                                                   bool alignCorners, Gather&& gather) {
  const sd::LongType fy0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(iy));
  const sd::LongType x0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(ix));
  const T wy1 = iy - static_cast<T>(fy0), wy0 = static_cast<T>(1) - wy1;
  const T wx1 = ix - static_cast<T>(x0), wx0 = static_cast<T>(1) - wx1;
  return sdBilinearTapSum<SdBilinearUnresolved::SKIP, T>(sdReducePaddedIndex(fy0, inH, paddingMode, alignCorners),
                                                         sdReducePaddedIndex(x0, inW, paddingMode, alignCorners), wy0,
                                                         wy1, wx0, wx1,
                                                         SdPaddedCorner{inH, inW, paddingMode, alignCorners}, gather);
}

// deformable_conv2d's sample (helpers/{cpu,cuda}/deformable_conv.*) at the double position (y, x) over a
// height x width plane, in the accumulator type AccT (simdOps::AggregateType<T>):
//  - 0 when the position is outside [0, height) x [0, width). A NaN coordinate is not outside: its weights are NaN.
//  - otherwise, the ZERO-corner bilinear sum of the floor corner's four taps. The fractions y - floor(y) and
//    x - floor(x) are formed in double and narrowed to AccT once; hy = 1 - ly and hx = 1 - lx are formed in AccT.
// `gather(py, px)` reads one in-range element as an AccT.
template <typename AccT, typename Gather>
SD_HOST_DEVICE SD_INLINE AccT sdDeformableBilinearSample(double y, double x, sd::LongType height, sd::LongType width,
                                                        Gather&& gather) {
  if (y < 0 || y >= height || x < 0 || x >= width) return static_cast<AccT>(0);
  const sd::LongType y0 = sd::sd_cast<double, sd::LongType>(math::sd_floor<double, double>(y));
  const sd::LongType x0 = sd::sd_cast<double, sd::LongType>(math::sd_floor<double, double>(x));
  const AccT ly = static_cast<AccT>(y - y0);
  const AccT lx = static_cast<AccT>(x - x0);
  const AccT hy = static_cast<AccT>(1.0) - ly;
  const AccT hx = static_cast<AccT>(1.0) - lx;
  return sdBilinearTapSum<SdBilinearUnresolved::ZERO, AccT>(y0, x0, hy, ly, hx, lx, SdInBoundsCorner{height, width},
                                                            gather);
}

template <typename T, typename Gather>
SD_HOST_DEVICE SD_INLINE T sdGridSampleTrilinear3D(T iz, T iy, T ix, sd::LongType inD, sd::LongType inH,
                                                    sd::LongType inW, int paddingMode, bool alignCorners,
                                                    Gather&& gather) {
  const sd::LongType z0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(iz));
  const sd::LongType y0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(iy));
  const sd::LongType x0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(ix));
  const T wz1 = iz - static_cast<T>(z0), wz0 = static_cast<T>(1) - wz1;
  const T wy1 = iy - static_cast<T>(y0), wy0 = static_cast<T>(1) - wy1;
  const T wx1 = ix - static_cast<T>(x0), wx0 = static_cast<T>(1) - wx1;
  const T wz[2] = {wz0, wz1};
  const T wy[2] = {wy0, wy1};
  const T wx[2] = {wx0, wx1};
  const sd::LongType rz0 = sdReducePaddedIndex(z0, inD, paddingMode, alignCorners);
  const sd::LongType ry0 = sdReducePaddedIndex(y0, inH, paddingMode, alignCorners);
  const sd::LongType rx0 = sdReducePaddedIndex(x0, inW, paddingMode, alignCorners);
  const sd::LongType zs[2] = {rz0, rz0 + 1};
  const sd::LongType ys[2] = {ry0, ry0 + 1};
  const sd::LongType xs[2] = {rx0, rx0 + 1};

  T value = static_cast<T>(0);
  for (int dz = 0; dz < 2; ++dz) {
    for (int dy = 0; dy < 2; ++dy) {
      for (int dx = 0; dx < 2; ++dx) {
        sd::LongType pz = zs[dz], py = ys[dy], px = xs[dx];
        if (!sdResolvePaddedIndex(pz, inD, paddingMode, alignCorners)) continue;
        if (!sdResolvePaddedIndex(py, inH, paddingMode, alignCorners)) continue;
        if (!sdResolvePaddedIndex(px, inW, paddingMode, alignCorners)) continue;
        value += wz[dz] * wy[dy] * wx[dx] * gather(pz, py, px);
      }
    }
  }
  return value;
}

// Nearest: round-half-away-from-zero (matching the existing CPU/CUDA nearest branches' std::round / roundf), one
// tap, resolved through the same padding primitive as every other mode.
template <typename T, typename Gather>
SD_HOST_DEVICE SD_INLINE T sdGridSampleNearest2D(T iy, T ix, sd::LongType inH, sd::LongType inW, int paddingMode,
                                                  bool alignCorners, Gather&& gather) {
  sd::LongType py = sd::sd_cast<T, sd::LongType>(math::sd_round<T, T>(iy));
  sd::LongType px = sd::sd_cast<T, sd::LongType>(math::sd_round<T, T>(ix));
  if (!sdResolvePaddedIndex(py, inH, paddingMode, alignCorners)) return static_cast<T>(0);
  if (!sdResolvePaddedIndex(px, inW, paddingMode, alignCorners)) return static_cast<T>(0);
  return gather(py, px);
}

template <typename T, typename Gather>
SD_HOST_DEVICE SD_INLINE T sdGridSampleNearest3D(T iz, T iy, T ix, sd::LongType inD, sd::LongType inH,
                                                  sd::LongType inW, int paddingMode, bool alignCorners,
                                                  Gather&& gather) {
  sd::LongType pz = sd::sd_cast<T, sd::LongType>(math::sd_round<T, T>(iz));
  sd::LongType py = sd::sd_cast<T, sd::LongType>(math::sd_round<T, T>(iy));
  sd::LongType px = sd::sd_cast<T, sd::LongType>(math::sd_round<T, T>(ix));
  if (!sdResolvePaddedIndex(pz, inD, paddingMode, alignCorners)) return static_cast<T>(0);
  if (!sdResolvePaddedIndex(py, inH, paddingMode, alignCorners)) return static_cast<T>(0);
  if (!sdResolvePaddedIndex(px, inW, paddingMode, alignCorners)) return static_cast<T>(0);
  return gather(pz, py, px);
}

// Bicubic (2D only -- grid_sample's own mode vocabulary has no 3D bicubic): the 16-tap 4x4 neighborhood, Keys
// weights per axis, zeros padding only outside this call drops a tap's contribution (sdResolvePaddedIndex still
// resolves border/reflection taps so every paddingMode is honored identically to the other two modes).
template <typename T, typename Gather>
SD_HOST_DEVICE SD_INLINE T sdGridSampleBicubic2D(T iy, T ix, sd::LongType inH, sd::LongType inW, int paddingMode,
                                                  bool alignCorners, Gather&& gather) {
  const sd::LongType y0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(iy));
  const sd::LongType x0 = sd::sd_cast<T, sd::LongType>(math::sd_floor<T, T>(ix));
  const T fy = iy - static_cast<T>(y0);
  const T fx = ix - static_cast<T>(x0);

  T wy[4], wx[4];
  for (int k = -1; k <= 2; ++k) {
    wy[k + 1] = sdKeysCubicWeight<T>(static_cast<T>(k) - fy);
    wx[k + 1] = sdKeysCubicWeight<T>(static_cast<T>(k) - fx);
  }

  const sd::LongType ry0 = sdReducePaddedIndex(y0, inH, paddingMode, alignCorners);
  const sd::LongType rx0 = sdReducePaddedIndex(x0, inW, paddingMode, alignCorners);
  T value = static_cast<T>(0);
  for (int dy = -1; dy <= 2; ++dy) {
    for (int dx = -1; dx <= 2; ++dx) {
      sd::LongType py = ry0 + dy, px = rx0 + dx;
      if (!sdResolvePaddedIndex(py, inH, paddingMode, alignCorners)) continue;
      if (!sdResolvePaddedIndex(px, inW, paddingMode, alignCorners)) continue;
      value += wy[dy + 1] * wx[dx + 1] * gather(py, px);
    }
  }
  return value;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_SPATIAL_SAMPLING_PRIMITIVES_H
