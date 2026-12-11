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

// The FamilyStageDispatch.h hooks of RowProgramKind::SPATIAL_TRANSFORM (affine_grid, grid_sample, deformable_conv2d).
//
// This family's row (KernelSpecOpTable.cpp) states its op through spatialTransformOp /
// .spatialTransformProgram(), which RowDispatchSelect.cpp resolves into d.spatialTransformer
// (a SpatialTransformerContract: kind, alignCorners, mode, paddingMode, spatialRank, the resolved
// input/output spatial extents) BEFORE the category switch that would otherwise route a bodied row
// into describeMap -- a row naming a spatial-transform op never reaches describeMap, so this family's
// hooks, not KernelSpec::body/alignKernelExprOperands, are what the compiled lanes actually run
// through. cuDNN's own SPATIAL_TRANSFORM/1 delegation rows (cudnnSpatialTransformPrimitives.h) read
// the SAME d.spatialTransformer through a separate DelegationBackend.h path and are untouched by
// this file: a lane with no hooks here (or one that declines) simply falls back to native/delegated,
// exactly as before this family had hooks.
//
// Every output element is a position-indexed computation over OUTPUT_COORD (ExprOp::OUTPUT_COORD,
// one leaf per output axis) and INPUT_GATHER (ExprOp::INPUT_GATHER, one leaf per data-dependent tap),
// built fresh per call from d.spatialTransformer's already-resolved rank/mode/paddingMode/alignCorners
// -- never a single static ExprGraph on the row, since IArgParamSpec's own contract is that an IArg
// (here: alignCorners, mode, paddingMode) is never runtime-bound into a body (KernelSpec.h's
// requiredIArgs doc comment). The graph-builder functions below are a direct, one-to-one translation
// of SpatialSamplingPrimitives.h's sdGridSampleUnnormalize / sdResolvePaddedIndex / sdKeysCubicWeight
// and the per-mode weighted-tap gathers, and of affine_grid.cpp's own pixel-to-normalized-coordinate
// formula and theta contraction -- never a reimplementation of the math from scratch.
//
// This header must NOT include RowDispatch.h: it is included from FamilyStageHooks.h, itself included
// from FamilyStageDispatch.h after every RowDispatch.h type and the row_dispatch helpers are already
// visible at namespace scope. admitFamilyStage / emitFamilyStage are templates and stay defined here
// (lanes are anonymous-namespace types); familyStages / familyLaneTypes are plain functions declared
// here and defined in impl/SpatialTransformStageHooks.cpp.

#ifndef LIBND4J_KERNELSPEC_SPATIALTRANSFORMSTAGEHOOKS_H
#define LIBND4J_KERNELSPEC_SPATIALTRANSFORMSTAGEHOOKS_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/RecurrentLayerContract.h>

#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

KernelStages familyStages(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, const RowDispatch& dispatch,
                     const KernelStage& stage, LaneTypes& types);

namespace spatial_transform_hooks {

// ── shared ExprGraph translation of SpatialSamplingPrimitives.h ────────────

// sdGridSampleUnnormalize<T>: a normalized [-1, 1] grid coordinate to a continuous source-pixel
// coordinate over an axis of length `extent`. `extent` is the call's own resolved input spatial
// extent (SpatialTransformerContract::inputSpatial), a compile-time LongType at graph-build time, so
// the alignCorners/extent>1 branches below are plain C++ branches (a different graph per call), never
// a runtime SELECT.
inline Expr gridSampleUnnormalizeExpr(ExprGraph& g, Expr coord, LongType extent, bool alignCorners) {
  if (alignCorners && extent <= 1) return g.c(0.0);
  // sdGridSampleUnnormalize<T> combines coord only with plain int/LongType literals, never T, and
  // float16/bfloat16's cross-type operators (float16.h/bfloat16.h) rank T above every integer type
  // (type_promote.h), so each op narrows back to T immediately -- ComputeT<int>==float is only the
  // transient add/mul/sub/div precision, not what the result holds. storageRound after every step
  // reproduces that per-op narrowing (same idiom as cubeEquation/softSignDerivativeEquation above),
  // and also lifts `coord` -- a raw INPUT_GATHER read, tagged storage T unlike a pre-converted MAP
  // input -- to the ambient compute type the literals below already evaluate at.
  const Expr c = storageRound(coord);
  if (alignCorners) {
    const Expr sum = storageRound(c + g.c(1.0));
    const Expr prod = storageRound(sum * g.c(static_cast<double>(extent - 1)));
    return storageRound(prod / g.c(2.0));
  }
  const Expr sum = storageRound(c + g.c(1.0));
  const Expr prod = storageRound(sum * g.c(static_cast<double>(extent)));
  const Expr diff = storageRound(prod - g.c(1.0));
  return storageRound(diff / g.c(2.0));
}

// affine_grid's own pixel-index to normalized-coordinate formula (cpu/affine_grid.cpp;
// NOT sdGridSampleUnnormalize, which runs the opposite direction and is grid_sample-only).
inline Expr affineGridNormalizeExpr(ExprGraph& g, Expr coord, LongType extent, bool alignCorners) {
  if (alignCorners && extent <= 1) return g.c(0.0);
  // Native computes the coordinate in double, then materializes a T before
  // the theta products. Keep that precision scope in the shared graph.
  const int32_t first = static_cast<int32_t>(g.nodes().size());
  Expr normalized = alignCorners
      ? g.c(2.0) * coord / g.c(static_cast<double>(extent - 1)) - g.c(1.0)
      : (g.c(2.0) * coord + g.c(1.0)) / g.c(static_cast<double>(extent)) - g.c(1.0);
  g.setNodePolicy(coord, DataType::DOUBLE, true);
  const int32_t end = static_cast<int32_t>(g.nodes().size());
  for (int32_t i = first; i < end; ++i) g.setNodePolicy(Expr(&g, i), DataType::DOUBLE, true);
  // storageRound's own job is to materialize T here (the comment above): forcing this node's
  // policy to 64 as well kept its result bound to DOUBLE instead of narrowing it, so multiplying
  // it against theta (T) downstream became exactly the FLOAT-vs-DOUBLE MUL the reference lane's
  // own operand-type-equality guard rejects (reference lane contract violation).
  return storageRound(normalized);
}

// sdKeysCubicWeight<T>: the Keys cubic convolution weight (a = -0.5), as nested SELECTs over the
// piecewise |x| ranges (the branches are data-dependent here, unlike the alignCorners ones above, so
// they must be runtime SELECTs, not C++ ifs).
// Every operator of sdKeysCubicWeight<T> yields a T, so each one rounds to storage here.
inline Expr keysCubicWeightExpr(ExprGraph& g, Expr x) {
  constexpr double a = -0.5;
  const Expr s = abs(x);
  const Expr nearV = storageRound(storageRound(g.c(a + 2.0) * s) - g.c(a + 3.0));
  // Not named `near`: the Windows SDK defines `near` and `far` as empty macros (minwindef.h).
  const Expr nearWeight = storageRound(storageRound(storageRound(nearV * s) * s) + g.c(1.0));
  const Expr midU = storageRound(storageRound(g.c(a) * s) - g.c(5.0 * a));
  const Expr midV = storageRound(storageRound(midU * s) + g.c(8.0 * a));
  const Expr mid = storageRound(storageRound(midV * s) - g.c(4.0 * a));
  return select(s >= g.c(2.0), g.c(0.0), select(s >= g.c(1.0), mid, nearWeight));
}

// sdResolvePaddedIndex's per-axis resolution, minus the Gather callback it guards (the caller wraps
// a tap's own INPUT_GATHER instead). `needsZeroMask` is true only for "zeros" padding, where a tap
// outside [0, extent) must contribute 0 rather than read a (defensively clamped) index -- `inRange`
// is only a valid Expr when `needsZeroMask` is true; border and reflection always resolve to an
// in-range index, exactly like the native primitive, so the caller skips masking entirely for them.
struct ResolvedAxis {
  Expr index;
  bool needsZeroMask = false;
  Expr inRange;
};

// ── the tap index domain ────────────────────────────────────────────────────
//
// Native resolves a tap at the integer index + d: index = sd_cast<T, LongType>(floor(i)) (round(i) for nearest),
// which saturates (NaN to 0; +-inf and every |value| >= 2^63 to INT64_MAX / INT64_MIN), d in [-1, 2].
// sdReducePaddedIndex moves the index before d is added: zeros/border clamp it to [-3, extent + 2], reflection takes
// its floor modulus by the period. The tap is then sdResolvePaddedIndex of reduced + d, equal to the resolution of
// the exact integer index + d. The graph restates that once per axis (gridSamplePaddedAxisExpr) and resolves each tap
// from the reduced base (resolvePaddedTapExpr), in one of two index domains, a pure function of the contract:
//  - float: the walk's own float compute (FLOAT32 for every storage but DOUBLE, DOUBLE for DOUBLE: 24 or 53
//    significant bits), when every index value the axis forms is an integer that type holds. Those are at most
//    extent + 4 in magnitude for zeros and border (high + 2) and below 2 * extent + 2 for reflection (period + 1).
//    floor(i) or round(i) of a T value is an integer-valued T, NaN or +-inf. NaN becomes 0 first. The clamp to
//    [-3, extent + 2] then saturates +-inf and every huge value exactly as sd_cast followed by the clamp does.
//    Reflection forms floormod(sat(F), period) by the Sterbenz ladder (gridSampleFloorModExpr): no FMOD, no DIV and
//    no product, so every lane computes it exactly.
//  - INT64: otherwise. F (NaN taken as 0) converts to INT64, native's saturating cast; the clamp, or the remainder
//    F - (F / period) * period (DIV truncates: C's %) plus the period when negative, and every tap index are INT64
//    nodes. A lane without exact INT64 compute declines the call at admission (the node's scope).
// The reduced base lies in [-3, extent + 2] or [0, period), so base + d never leaves the domain, and reflection's wrap
// is one step each way (base + d lies in [-1, period + 1]).
constexpr LongType kGridSampleTapReach = 2;
constexpr double kGridSampleTwo63 = 9223372036854775808.0;  // 2^63, INT64_MAX's value in every float type

struct GridSampleIndexing {
  int paddingMode = 0;
  bool alignCorners = false;
  int precisionBits = 24;  // the walk's float compute: 24 (FLOAT32) or 53 (DOUBLE)
};

// One axis's reduced base and how its taps resolve.
struct GridSamplePaddedAxis {
  Expr base;
  bool wide = false;  // the INT64 index domain
  LongType extent = 0;
  LongType period = 0;
  int paddingMode = 0;
  bool alignCorners = false;
};

// A node of the axis's index domain: INT64 in the wide domain, the walk's own float compute otherwise.
struct GridSampleIndexScope {
  ExprGraph& g;
  bool wide;
  Expr operator()(Expr e) const {
    if (wide) g.setNodePolicy(e, DataType::INT64, false);
    return e;
  }
  Expr k(LongType v) const { return (*this)(g.c(static_cast<double>(v))); }
};

// Whether every index value an axis forms is an integer of the float compute (2^precisionBits holds every integer up
// to it).
inline bool gridSampleAxisFitsFloat(LongType extent, int paddingMode, int precisionBits) {
  const double bound = paddingMode == 0 || paddingMode == 1
                           ? static_cast<double>(extent) + 2.0 * static_cast<double>(kGridSampleTapReach)
                           : 2.0 * static_cast<double>(extent) + static_cast<double>(kGridSampleTapReach);
  return bound <= std::ldexp(1.0, precisionBits);
}

// floormod(saturated, period) on the host, for the two saturated ends.
inline double gridSampleSaturatedFloorMod(LongType saturated, LongType period) {
  LongType r = saturated % period;
  if (r < 0) r += period;
  return static_cast<double>(r);
}

// floormod(sat(F), period) for an integer-valued float F (NaN already 0), exact in the float compute, by the Sterbenz
// ladder: r = |F|, then for k = top..0 with S_k = period * 2^k, r = r >= S_k ? r - S_k : r. top is the largest k with
// S_k <= 2^63, so |F| < 2^63 < 2 * S_top. Invariant r < 2 * S_k at step k: when r >= S_k, S_k <= r < 2 * S_k and
// r - S_k is exact (Sterbenz), and r < S_k = 2 * S_(k-1) after the step either way; at the end r = |F| mod period.
// Every S_k is exact (the period is an integer the compute holds: gridSampleAxisFitsFloat). The floor modulus of a
// negative F is period - r (r != 0). |F| >= 2^63 is native's saturation, whose floor moduli are host constants (2^63
// itself is INT64_MAX for F > 0 and INT64_MIN for F < 0).
inline Expr gridSampleFloorModExpr(ExprGraph& g, Expr whole, LongType period) {
  const double p = static_cast<double>(period);
  int top = 0;
  while (std::ldexp(p, top + 1) <= kGridSampleTwo63) ++top;
  Expr r = abs(whole);
  for (int k = top; k >= 0; --k) {
    const Expr step = g.c(std::ldexp(p, k));
    r = select(r >= step, r - step, r);
  }
  const Expr signedModulus = select(logicalAnd(whole < g.c(0.0), ne(r, g.c(0.0))), g.c(p) - r, r);
  const Expr atMax = g.c(gridSampleSaturatedFloorMod(std::numeric_limits<LongType>::max(), period));
  const Expr atMin = g.c(gridSampleSaturatedFloorMod(std::numeric_limits<LongType>::min(), period));
  return select(whole >= g.c(kGridSampleTwo63), atMax,
                select(whole <= g.c(-kGridSampleTwo63), atMin, signedModulus));
}

// T(sd_cast<T, LongType>(F)): the index a weight subtracts (i - T(index)). NaN is index 0; |F| >= 2^63 saturates to
// INT64_MAX / INT64_MIN, whose T is +-2^63 (HALF: +-inf, through the storage rounding); every other F is itself.
inline Expr gridSampleStorageIndexExpr(ExprGraph& g, Expr whole) {
  const Expr known = select(ne(whole, whole), g.c(0.0), whole);
  const Expr saturated = select(known > g.c(kGridSampleTwo63), g.c(kGridSampleTwo63),
                                select(known < g.c(-kGridSampleTwo63), g.c(-kGridSampleTwo63), known));
  return storageRound(saturated);
}

// sdReducePaddedIndex of sd_cast<T, LongType>(whole), once per axis.
inline GridSamplePaddedAxis gridSamplePaddedAxisExpr(ExprGraph& g, Expr whole, LongType extent,
                                                     const GridSampleIndexing& indexing) {
  GridSamplePaddedAxis axis;
  axis.extent = extent;
  axis.paddingMode = indexing.paddingMode;
  axis.alignCorners = indexing.alignCorners;
  axis.period = indexing.alignCorners ? 2 * (extent - 1) : 2 * extent;
  if (extent <= 1) {
    axis.base = g.c(0.0);
    return axis;
  }
  const bool clamps = indexing.paddingMode == 0 || indexing.paddingMode == 1;
  axis.wide = !gridSampleAxisFitsFloat(extent, indexing.paddingMode, indexing.precisionBits);
  const GridSampleIndexScope s{g, axis.wide};
  const LongType low = -(kGridSampleTapReach + 1);
  const LongType high = extent + kGridSampleTapReach;
  const Expr known = select(ne(whole, whole), g.c(0.0), whole);
  if (!axis.wide) {
    axis.base = clamps ? select(known < s.k(low), s.k(low), select(known > s.k(high), s.k(high), known))
                       : gridSampleFloorModExpr(g, known, axis.period);
    return axis;
  }
  const Expr index = s(g.convert(known, DataType::INT64));
  if (clamps) {
    axis.base = s(select(s(index < s.k(low)), s.k(low), s(select(s(index > s.k(high)), s.k(high), index))));
    return axis;
  }
  const Expr quotient = s(g.binary(ExprOp::DIV, index, s.k(axis.period)));
  const Expr remainder = s(index - s(quotient * s.k(axis.period)));
  axis.base = s(select(s(remainder < s.k(0)), s(remainder + s.k(axis.period)), remainder));
  return axis;
}

// sdResolvePaddedIndex of the tap base + offset, offset in [-1, kGridSampleTapReach].
inline ResolvedAxis resolvePaddedTapExpr(ExprGraph& g, const GridSamplePaddedAxis& axis, LongType offset) {
  if (axis.extent <= 1) return ResolvedAxis{g.c(0.0), false, Expr()};
  const GridSampleIndexScope s{g, axis.wide};
  const LongType extent = axis.extent;
  const Expr idx = offset == 0 ? axis.base : s(axis.base + s.k(offset));
  if (axis.paddingMode == 0) {  // zeros
    const Expr inRange = logicalAnd(s(idx >= s.k(0)), s(idx < s.k(extent)));
    return ResolvedAxis{s(select(inRange, idx, s.k(0))), true, inRange};
  }
  if (axis.paddingMode == 1) {  // border
    const Expr clamped = s(select(s(idx < s.k(0)), s.k(0), s(select(s(idx >= s.k(extent)), s.k(extent - 1), idx))));
    return ResolvedAxis{clamped, false, Expr()};
  }
  // reflection: idx lies in [-1, period + 1], so the floor modulus is one wrap; then sdResolvePaddedIndex's fold.
  const LongType period = axis.period;
  const Expr wrapped =
      s(select(s(idx < s.k(0)), s(idx + s.k(period)), s(select(s(idx >= s.k(period)), s(idx - s.k(period)), idx))));
  const Expr reflected = axis.alignCorners ? s(s.k(period) - wrapped) : s(s(s.k(period) - wrapped) - s.k(1));
  return ResolvedAxis{s(select(s(wrapped >= s.k(extent)), reflected, wrapped)), false, Expr()};
}

// Applies a resolved axis's zero-mask (if any) to one tap's already-weighted contribution.
inline Expr applyAxisMask(ExprGraph& g, const ResolvedAxis& axis, Expr value) {
  return axis.needsZeroMask ? select(axis.inRange, value, g.c(0.0)) : value;
}

using Gather2 = std::function<Expr(Expr, Expr)>;
using Gather3 = std::function<Expr(Expr, Expr, Expr)>;

// One tap of SpatialSamplingPrimitives.h's `value += weight * gather(...)`: `weight` is the tap's
// finished T weight, the product and the sum each yield a T, and a zeros-padded tap outside the
// source is skipped (native's `continue`), which leaves the running sum exactly as it was.
inline Expr accumulateTap(Expr value, Expr weight, Expr sample, std::initializer_list<const ResolvedAxis*> axes) {
  Expr sum = storageRound(value + storageRound(weight * storageRound(sample)));
  for (const ResolvedAxis* axis : axes)
    if (axis->needsZeroMask) sum = select(axis->inRange, sum, value);
  return sum;
}

// sdGridSampleBilinear2D: 4 taps, tensor-product weights formed before any tap is read. Weights are i - T(index);
// taps resolve from each axis's reduced base.
inline Expr gridSampleBilinear2DExpr(ExprGraph& g, Expr iy, Expr ix, LongType inH, LongType inW,
                                     const GridSampleIndexing& indexing, const Gather2& gather) {
  const Expr y0 = floor(iy), x0 = floor(ix);
  const Expr wy1 = storageRound(iy - gridSampleStorageIndexExpr(g, y0)), wy0 = storageRound(g.c(1.0) - wy1);
  const Expr wx1 = storageRound(ix - gridSampleStorageIndexExpr(g, x0)), wx0 = storageRound(g.c(1.0) - wx1);
  const GridSamplePaddedAxis ay = gridSamplePaddedAxisExpr(g, y0, inH, indexing);
  const GridSamplePaddedAxis ax = gridSamplePaddedAxisExpr(g, x0, inW, indexing);
  const Expr wy[2] = {wy0, wy1};
  const Expr wx[2] = {wx0, wx1};
  Expr value = g.c(0.0);
  for (int dy = 0; dy < 2; ++dy) {
    const ResolvedAxis ry = resolvePaddedTapExpr(g, ay, dy);
    for (int dx = 0; dx < 2; ++dx) {
      const ResolvedAxis rx = resolvePaddedTapExpr(g, ax, dx);
      const Expr weight = storageRound(wy[dy] * wx[dx]);
      value = accumulateTap(value, weight, gather(ry.index, rx.index), {&ry, &rx});
    }
  }
  return value;
}

// sdGridSampleTrilinear3D: 8 taps. Also serves grid_sample's mode == 2 (bicubic) at rank 3, exactly
// as gridSample3D_'s own "else" branch does -- grid_sample has no 3D bicubic form.
inline Expr gridSampleTrilinear3DExpr(ExprGraph& g, Expr iz, Expr iy, Expr ix, LongType inD, LongType inH,
                                      LongType inW, const GridSampleIndexing& indexing, const Gather3& gather) {
  const Expr z0 = floor(iz), y0 = floor(iy), x0 = floor(ix);
  const Expr wz1 = storageRound(iz - gridSampleStorageIndexExpr(g, z0)), wz0 = storageRound(g.c(1.0) - wz1);
  const Expr wy1 = storageRound(iy - gridSampleStorageIndexExpr(g, y0)), wy0 = storageRound(g.c(1.0) - wy1);
  const Expr wx1 = storageRound(ix - gridSampleStorageIndexExpr(g, x0)), wx0 = storageRound(g.c(1.0) - wx1);
  const GridSamplePaddedAxis az = gridSamplePaddedAxisExpr(g, z0, inD, indexing);
  const GridSamplePaddedAxis ay = gridSamplePaddedAxisExpr(g, y0, inH, indexing);
  const GridSamplePaddedAxis ax = gridSamplePaddedAxisExpr(g, x0, inW, indexing);
  const Expr wz[2] = {wz0, wz1};
  const Expr wy[2] = {wy0, wy1};
  const Expr wx[2] = {wx0, wx1};
  Expr value = g.c(0.0);
  for (int dz = 0; dz < 2; ++dz) {
    const ResolvedAxis rz = resolvePaddedTapExpr(g, az, dz);
    for (int dy = 0; dy < 2; ++dy) {
      const ResolvedAxis ry = resolvePaddedTapExpr(g, ay, dy);
      for (int dx = 0; dx < 2; ++dx) {
        const ResolvedAxis rx = resolvePaddedTapExpr(g, ax, dx);
        const Expr weight = storageRound(storageRound(wz[dz] * wy[dy]) * wx[dx]);
        value = accumulateTap(value, weight, gather(rz.index, ry.index, rx.index), {&rz, &ry, &rx});
      }
    }
  }
  return value;
}

// sdGridSampleBicubic2D: 16 taps, Keys weights per axis (2D only -- grid_sample has no 3D bicubic).
inline Expr gridSampleBicubic2DExpr(ExprGraph& g, Expr iy, Expr ix, LongType inH, LongType inW,
                                    const GridSampleIndexing& indexing, const Gather2& gather) {
  const Expr y0 = floor(iy), x0 = floor(ix);
  const Expr fy = storageRound(iy - gridSampleStorageIndexExpr(g, y0));
  const Expr fx = storageRound(ix - gridSampleStorageIndexExpr(g, x0));
  const GridSamplePaddedAxis ay = gridSamplePaddedAxisExpr(g, y0, inH, indexing);
  const GridSamplePaddedAxis ax = gridSamplePaddedAxisExpr(g, x0, inW, indexing);
  Expr wy[4], wx[4];
  for (int k = -1; k <= 2; ++k) {
    wy[k + 1] = keysCubicWeightExpr(g, storageRound(g.c(static_cast<double>(k)) - fy));
    wx[k + 1] = keysCubicWeightExpr(g, storageRound(g.c(static_cast<double>(k)) - fx));
  }
  Expr value = g.c(0.0);
  for (int dy = -1; dy <= 2; ++dy) {
    const ResolvedAxis ry = resolvePaddedTapExpr(g, ay, dy);
    for (int dx = -1; dx <= 2; ++dx) {
      const ResolvedAxis rx = resolvePaddedTapExpr(g, ax, dx);
      const Expr weight = storageRound(wy[dy + 1] * wx[dx + 1]);
      value = accumulateTap(value, weight, gather(ry.index, rx.index), {&ry, &rx});
    }
  }
  return value;
}

// ── affine_grid: one ExprGraph, built fresh per call from the resolved rank/alignCorners/output
// spatial extents. No INPUT_GATHER mask is ever needed (theta is read at a batch axis plus a fixed,
// in-range (row, col) pair, never a data-dependent coordinate), so this is pure OUTPUT_COORD +
// INPUT_GATHER + arithmetic -- affine_grid.cpp never calls SpatialSamplingPrimitives.h at all.

inline ExprGraph affineGridGraph(int spatialRank, bool alignCorners, const std::vector<LongType>& outputSpatial) {
  ExprGraph g;
  const Expr b = g.outputCoord(0);
  const auto thetaAt = [&](int row, int col) {
    return g.inputGather(0, {b, g.c(static_cast<double>(row)), g.c(static_cast<double>(col))});
  };
  const auto transform = [&](int row, const std::vector<Expr>& coords) {
    Expr value = storageRound(thetaAt(row, 0) * coords[0]);
    for (size_t i = 1; i < coords.size(); ++i)
      value = storageRound(value + storageRound(thetaAt(row, static_cast<int>(i)) * coords[i]));
    return storageRound(value + thetaAt(row, static_cast<int>(coords.size())));
  };
  Expr result;
  if (spatialRank == 2) {
    const Expr h = g.outputCoord(1), w = g.outputCoord(2), comp = g.outputCoord(3);
    const Expr y = affineGridNormalizeExpr(g, h, outputSpatial.at(0), alignCorners);
    const Expr x = affineGridNormalizeExpr(g, w, outputSpatial.at(1), alignCorners);
    const Expr outX = transform(0, {x, y});
    const Expr outY = transform(1, {x, y});
    result = select(eq(comp, g.c(0.0)), outX, outY);
  } else {
    const Expr d = g.outputCoord(1), h = g.outputCoord(2), w = g.outputCoord(3), comp = g.outputCoord(4);
    const Expr z = affineGridNormalizeExpr(g, d, outputSpatial.at(0), alignCorners);
    const Expr y = affineGridNormalizeExpr(g, h, outputSpatial.at(1), alignCorners);
    const Expr x = affineGridNormalizeExpr(g, w, outputSpatial.at(2), alignCorners);
    const Expr outX = transform(0, {x, y, z});
    const Expr outY = transform(1, {x, y, z});
    const Expr outZ = transform(2, {x, y, z});
    result = select(eq(comp, g.c(0.0)), outX, select(eq(comp, g.c(1.0)), outY, outZ));
  }
  g.setRoot(result);
  return g;
}

// ── grid_sample: one ExprGraph, built fresh per call from the resolved rank/mode/paddingMode/
// alignCorners/input spatial extents. mode == 2 (bicubic) at rank 3 takes the trilinear path, exactly
// mirroring gridSample3D_'s own fallback (grid_sample has no 3D bicubic form).

inline ExprGraph gridSampleGraph(int spatialRank, int mode, int paddingMode, bool alignCorners,
                                 const std::vector<LongType>& inputSpatial, DataType storage) {
  ExprGraph g;
  GridSampleIndexing indexing;
  indexing.paddingMode = paddingMode;
  indexing.alignCorners = alignCorners;
  indexing.precisionBits = storage == DataType::DOUBLE ? 53 : 24;
  const Expr b = g.outputCoord(0);
  const Expr c = g.outputCoord(1);
  const auto dataAt = [&](std::vector<Expr> spatial) {
    std::vector<Expr> coords{b, c};
    coords.insert(coords.end(), spatial.begin(), spatial.end());
    return g.inputGather(0, coords);
  };
  Expr result;
  if (spatialRank == 2) {
    const Expr ho = g.outputCoord(2), wo = g.outputCoord(3);
    const Expr gx = g.inputGather(1, {b, ho, wo, g.c(0.0)});
    const Expr gy = g.inputGather(1, {b, ho, wo, g.c(1.0)});
    const LongType inH = inputSpatial.at(0), inW = inputSpatial.at(1);
    const Expr ix = gridSampleUnnormalizeExpr(g, gx, inW, alignCorners);
    const Expr iy = gridSampleUnnormalizeExpr(g, gy, inH, alignCorners);
    const Gather2 gather = [&](Expr py, Expr px) { return dataAt({py, px}); };
    if (mode == 1) {  // nearest
      const ResolvedAxis ry = resolvePaddedTapExpr(g, gridSamplePaddedAxisExpr(g, round(iy), inH, indexing), 0);
      const ResolvedAxis rx = resolvePaddedTapExpr(g, gridSamplePaddedAxisExpr(g, round(ix), inW, indexing), 0);
      Expr value = gather(ry.index, rx.index);
      value = applyAxisMask(g, ry, value);
      value = applyAxisMask(g, rx, value);
      result = value;
    } else if (mode == 2) {  // bicubic
      result = gridSampleBicubic2DExpr(g, iy, ix, inH, inW, indexing, gather);
    } else {  // bilinear
      result = gridSampleBilinear2DExpr(g, iy, ix, inH, inW, indexing, gather);
    }
  } else {
    const Expr do_ = g.outputCoord(2), ho = g.outputCoord(3), wo = g.outputCoord(4);
    const Expr gx = g.inputGather(1, {b, do_, ho, wo, g.c(0.0)});
    const Expr gy = g.inputGather(1, {b, do_, ho, wo, g.c(1.0)});
    const Expr gz = g.inputGather(1, {b, do_, ho, wo, g.c(2.0)});
    const LongType inD = inputSpatial.at(0), inH = inputSpatial.at(1), inW = inputSpatial.at(2);
    const Expr ix = gridSampleUnnormalizeExpr(g, gx, inW, alignCorners);
    const Expr iy = gridSampleUnnormalizeExpr(g, gy, inH, alignCorners);
    const Expr iz = gridSampleUnnormalizeExpr(g, gz, inD, alignCorners);
    const Gather3 gather = [&](Expr pz, Expr py, Expr px) { return dataAt({pz, py, px}); };
    if (mode == 1) {  // nearest
      const ResolvedAxis rz = resolvePaddedTapExpr(g, gridSamplePaddedAxisExpr(g, round(iz), inD, indexing), 0);
      const ResolvedAxis ry = resolvePaddedTapExpr(g, gridSamplePaddedAxisExpr(g, round(iy), inH, indexing), 0);
      const ResolvedAxis rx = resolvePaddedTapExpr(g, gridSamplePaddedAxisExpr(g, round(ix), inW, indexing), 0);
      Expr value = gather(rz.index, ry.index, rx.index);
      value = applyAxisMask(g, rz, value);
      value = applyAxisMask(g, ry, value);
      value = applyAxisMask(g, rx, value);
      result = value;
    } else {  // bilinear (trilinear) or bicubic (no 3D form, so it also takes this path)
      result = gridSampleTrilinear3DExpr(g, iz, iy, ix, inD, inH, inW, indexing, gather);
    }
  }
  g.setRoot(result);
  return g;
}

// ── deformable_conv2d: one ExprGraph, built fresh per call from the contract's geometry ──
//
// Native (helpers/cpu/deformable_conv.cpp, helpers/cuda/deformable_conv.cu; the sample is SpatialSamplingPrimitives.h's
// sdDeformableBilinearSample) computes output element (b, oc, oh, ow), g = oc / (oC / groups), as
//   sum = AccT(bias[oc]), or +0 without a bias; then for kh, for kw, for ic in [g * cpg, (g + 1) * cpg):
//     o     = (ic / (C / offsetGroups)) * kH * kW + kh * kW + kw
//     y     = double(oh * sH - pH + kh * dH) + double(offsets[b, 2 * o, oh, ow])      (x: ow, sW, pW, kw, dW, 2 * o + 1)
//     value = sample(y, x)                       0 outside [0, H) x [0, W), else the ZERO-corner bilinear sum in AccT
//     value = value * AccT(mask[b, o, oh, ow])   (when the mask is present)
//     sum   = sum + value * AccT(weights[oc, ic - g * cpg, kh, kw])
//   out = T(sum)
// and the graph restates exactly that:
//  - The fold is one BOUNDED_LOOP of kH * kW * cpg iterations in native's order. It carries the sum and the (ic - g *
//    cpg, kw, kh) counters, which advance with select-carries; ic and o are re-derived each iteration with INT64 DIVs.
//    The geometry is baked as constants (never an ARG_PARAM inside the body).
//  - Every index is INT64-scoped, never rounded through the float compute. The position integer I = oh * sH - pH +
//    kh * dH is formed exactly in INT64 and converted to DOUBLE: exact for |I| < 2^53, which
//    describeSpatialTransformerContract checks.
//  - The position block (I + offset, the bounds gate, floor, y - floor(y)) restates native's double arithmetic in one
//    of two forms, chosen from the contract alone (deformablePositionsEmulated), so admission, emission and a
//    declared table always build the same graph:
//      (a) DOUBLE-scoped with noContraction, exactly as native computes it, for DOUBLE storage (AccT DOUBLE) and for
//          a call with |I| >= 2^41; the fractions narrow to AccT once, and a lane without fp64 declines with a typed
//          reason (admitSpatialTransform's per-node computesIn check);
//      (b) for a FLOAT accumulator (every other storage type) with every |I| < 2^41, an exact FLOAT/INT64 emulation
//          of native's double position (deformableEmulatedAxis), so a lane without fp64 runs the call too.
//  - Every AccT product and sum is a noContraction node: native compiles with contraction off (-ffp-contract=off,
//    --fmad=false), so a lane must not fuse a product into its add.
//  - Every operand read is converted to the output's type, then to AccT, as the op converts its value inputs
//    (ADR-0131) and the helpers read them (AccT(T)).
// A NaN position is not outside the gate: native's weights are then NaN, and so are the graph's, because the
// fractions are formed from the raw position while the corner indices are formed from the gated one (an in-range
// corner either way).

// An INT64 index node: never rounded through the walk's float compute.
inline Expr deformableIndex(ExprGraph& g, Expr node) {
  g.setNodePolicy(node, DataType::INT64, false);
  return node;
}
// A node of the DOUBLE position block.
inline Expr deformablePosition(ExprGraph& g, Expr node) {
  g.setNodePolicy(node, DataType::DOUBLE, true);
  return node;
}
// An AccT product or sum, materialized on its own (native contraction is off).
inline Expr deformableSeparate(ExprGraph& g, Expr node) {
  g.setNodePolicy(node, DataType::UNKNOWN, true);
  return node;
}
// An operand read as native's helpers read it: converted to the output's type T (the op's value-input conversion),
// then widened to `to` (AccT, or DOUBLE for an offset).
inline Expr deformableRead(ExprGraph& g, Expr gathered, DataType storage, DataType to) {
  const Expr stored = g.convert(gathered, storage);
  return to == storage ? stored : g.convert(stored, to);
}

// (b) The FLOAT/INT64 form of native's position y = round_d(double(I) + double(offset)) for a FLOAT accumulator:
// every storage type but DOUBLE, whose offsets (converted to the output's type, then to FLOAT) widen to FLOAT exactly.
//  - Split: n = trunc(offset) and f = offset - n, both exact in FLOAT (the fraction of a float is a float; floor would
//    not do: -2^-60 - floor(-2^-60) = 1 - 2^-60 rounds in FLOAT), |f| < 1. K = I + n is exact in INT64, and the exact
//    sum is S = K + f.
//  - The binade: S lies in [B, B + 1) with B = K - (f < 0). For B >= 1 the double ulp of S is q = 2^(e - 52),
//    e = floor(log2 B), so q = P * 2^-52 with P = 2^e, which a six-step INT64 binary-search ladder forms exactly. For
//    B = 0 (K = 1, f < 0) S = 1 + f lies in (0, 1): when f > -1/2 it lies in [1/2, 1) with q = 2^-53; when f <= -1/2
//    it is exact (Sterbenz) and |f| >= 2^23 q below keeps it so.
//  - Rounding: K is a multiple of q (q < 1, K integral, and K / q even), so round_d(S) = K + r with r = f rounded to a
//    multiple of q, ties to an even multiple. With C = 2^23 q for f >= 0 and C = 2^24 q for f < 0, f + C lies in the
//    float binade [2^23 q, 2^24 q], whose ulp is q and whose tie parity is f's bit at q (C / q is even), so one RNE
//    float add rounds exactly as the double does, and (f + C) - C is exact (Sterbenz). A |f| >= 2^23 q has ulp >= q,
//    so it is already a multiple of q and is not rounded; K = 0 has the exact sum S = f and is not rounded either.
//  - Floor and fraction: floor(y) = K + (r == 1) - (r < 0). The fraction is r for 0 <= r < 1, 0 for r == 1, and
//    fl(1 + r) for r < 0 (1 + r == 0 when r == -1): native's AccT(y - floor(y)) is one RNE of the exact double
//    fraction, which is r itself (a float) or 1 + r, and one float add of 1 and r is that same RNE.
//  - The gate: y < 0 || y >= H is floor(y) < 0 || floor(y) >= H (H integral).
//  - The clamp: |offset| is clamped to 2^42 first, so |K| < 2^43 and q <= 2^-9 (every rounding stays inside the
//    fraction). The clamp leaves native's result unchanged. A float with |offset| >= 2^42 > 2^24 has no fraction bits,
//    so I + offset is an integer with |I + offset| >= 2^42 - |I| > 2^41 > H (|I| < 2^41 in this form; the contract
//    keeps H, W < 2^40). Native's double y is that integer, or +-inf for an infinite offset, and its gate puts it
//    outside whatever its value: y >= H for a positive offset, y < 0 for a negative one. The clamped offset +-2^42 is
//    outside on the same side, so the gate and the zero sample are the same, and an outside sample's corners and
//    fractions are never read.
//  - NaN: a NaN offset is not clamped (both comparisons are false) and not gated (native's comparisons are false too),
//    and its fraction stays NaN, so the bilinear sum is NaN as native's is. Its corner indices come from the gated
//    position (0), as in the DOUBLE form; its n is taken as 0 before the INT64 conversion.
// Every FLOAT node is noContraction: each add and multiply is its own RNE rounding.
constexpr LongType kDeformableEmulatedPositionLimit = LongType{1} << 41;
constexpr double kDeformableEmulatedOffsetClamp = 4398046511104.0;  // 2^42

// A FLOAT node of the emulated position block.
inline Expr deformableEmulated(ExprGraph& g, Expr node) {
  g.setNodePolicy(node, DataType::FLOAT32, true);
  return node;
}

// Whether deformableConv2dGraph forms the positions in form (b): a FLOAT accumulator and every position integer
// below 2^41 in magnitude. A pure function of the contract.
inline bool deformablePositionsEmulated(const SpatialTransformerContract& c) {
  if (c.accumulator != DataType::FLOAT32 || c.outputSpatial.size() != 2) return false;
  return deformablePositionMagnitude(c.outputSpatial.at(0), c.kernelH, c.strideH, c.padH, c.dilationH) <
             kDeformableEmulatedPositionLimit &&
         deformablePositionMagnitude(c.outputSpatial.at(1), c.kernelW, c.strideW, c.padW, c.dilationW) <
             kDeformableEmulatedPositionLimit;
}

// One axis of form (b): the axis's gate flags, native's floor(y) as INT64 and its fraction as FLOAT (AccT).
struct DeformableAxis {
  Expr outside;
  Expr inside;
  Expr floorIndex;
  Expr fraction;
};

// `position` is the INT64 position integer I, `offset` the FLOAT offset, `extent` the axis's input extent.
inline DeformableAxis deformableEmulatedAxis(ExprGraph& g, Expr position, Expr offset, LongType extent) {
  const auto i64 = [&g](Expr e) { return deformableIndex(g, e); };
  const auto f32 = [&g](Expr e) { return deformableEmulated(g, e); };
  const auto k64 = [&g](LongType v) { return deformableIndex(g, g.c(static_cast<double>(v))); };
  const auto kf32 = [&g](double v) { return deformableEmulated(g, g.c(v)); };
  const double clamp = kDeformableEmulatedOffsetClamp;
  const Expr isNaN = f32(ne(offset, offset));
  const Expr high = f32(select(f32(offset > kf32(clamp)), kf32(clamp), offset));
  const Expr clamped = f32(select(f32(high < kf32(-clamp)), kf32(-clamp), high));
  const Expr whole = f32(select(f32(clamped < kf32(0.0)), f32(ceil(clamped)), f32(floor(clamped))));
  const Expr f = f32(clamped - whole);
  const Expr k = i64(position + i64(g.convert(f32(select(isNaN, kf32(0.0), whole)), DataType::INT64)));
  const Expr negative = f32(f < kf32(0.0));
  const Expr base = i64(k - i64(select(negative, k64(1), k64(0))));
  const Expr above = i64(base >= k64(1));
  // P = 2^floor(log2 B) for B in [1, 2^44): each step keeps P <= B, so P * 2^s stays below 2^63.
  const Expr bounded = i64(select(above, base, k64(1)));
  Expr power = k64(1);
  for (const int s : {32, 16, 8, 4, 2, 1}) {
    const Expr raised = i64(power * k64(LongType{1} << s));
    power = i64(select(i64(bounded >= raised), raised, power));
  }
  // granule = 2^23 q: P * 2^-29 for B >= 1, 2^-30 for B = 0.
  const Expr granule = f32(select(above, f32(f32(g.convert(power, DataType::FLOAT32)) * kf32(1.0 / 536870912.0)),
                                  kf32(1.0 / 1073741824.0)));
  const Expr shift = f32(select(negative, f32(granule * kf32(2.0)), granule));
  const Expr rounded = f32(f32(f + shift) - shift);
  const Expr rounds = logicalAnd(f32(f32(abs(f)) < granule), i64(ne(k, k64(0))));
  const Expr r = f32(select(rounds, rounded, f));
  const Expr below = f32(r < kf32(0.0));
  const Expr carry = f32(r >= kf32(1.0));
  DeformableAxis axis;
  axis.floorIndex = i64(i64(k + i64(select(carry, k64(1), k64(0)))) - i64(select(below, k64(1), k64(0))));
  axis.fraction = f32(select(below, f32(kf32(1.0) + r), f32(select(carry, kf32(0.0), r))));
  const Expr notNaN = logicalNot(isNaN);
  axis.outside =
      logicalAnd(notNaN, logicalOr(i64(axis.floorIndex < k64(0)), i64(axis.floorIndex >= k64(extent))));
  axis.inside =
      logicalAnd(notNaN, logicalAnd(i64(axis.floorIndex >= k64(0)), i64(axis.floorIndex < k64(extent))));
  return axis;
}

// The bias of output channel oc is the bias's logical C-order element oc: its coordinates over the bias's own shape.
inline std::vector<Expr> deformableBiasCoordinates(ExprGraph& g, Expr oc, const std::vector<LongType>& shape) {
  std::vector<Expr> coords(shape.size());
  Expr rest = oc;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    LongType inner = 1;
    for (size_t a = axis + 1; a < shape.size(); ++a) inner *= shape[a];
    if (shape[axis] == 1) {
      coords[axis] = deformableIndex(g, g.c(0.0));
    } else if (inner == 1) {
      coords[axis] = rest;
    } else {
      const Expr innerExtent = deformableIndex(g, g.c(static_cast<double>(inner)));
      const Expr q = deformableIndex(g, g.binary(ExprOp::DIV, rest, innerExtent));
      coords[axis] = q;
      rest = deformableIndex(g, rest - deformableIndex(g, q * innerExtent));
    }
  }
  return coords;
}

inline ExprGraph deformableConv2dGraph(const SpatialTransformerContract& c) {
  const DataType storage = c.storage;
  const DataType acc = c.accumulator;
  const LongType inH = c.inputSpatial.at(0), inW = c.inputSpatial.at(1);
  const LongType cpg = c.channels / c.groups;          // input channels per group
  const LongType ocpg = c.outChannels / c.groups;      // output channels per group
  const LongType cpog = c.channels / c.offsetGroups;   // input channels per offset group
  const LongType taps = c.kernelH * c.kernelW;
  const LongType rows = c.kernelH > 0 ? c.kernelH : 0;
  const LongType cols = c.kernelW > 0 ? c.kernelW : 0;
  const LongType iterations = rows * cols * (cpg > 0 ? cpg : 0);
  const int ocAxis = c.channelsFirst ? 1 : 3;
  const int ohAxis = c.channelsFirst ? 2 : 1;
  const int owAxis = c.channelsFirst ? 3 : 2;

  ExprGraph g;
  Expr initialSum = g.c(0.0);
  if (c.biasInput >= 0) {
    const Expr oc = deformableIndex(g, g.outputCoord(ocAxis));
    initialSum = deformableRead(g, g.inputGather(c.biasInput, deformableBiasCoordinates(g, oc, c.biasShape)), storage,
                                acc);
  }
  if (iterations == 0) {
    g.setRoot(initialSum);
    return g;
  }

  ExprGraph body;
  const auto i64 = [&body](Expr e) { return deformableIndex(body, e); };
  const auto f64 = [&body](Expr e) { return deformablePosition(body, e); };
  const auto sep = [&body](Expr e) { return deformableSeparate(body, e); };
  const auto k64 = [&](LongType v) { return i64(body.c(static_cast<double>(v))); };
  const auto kf64 = [&](double v) { return f64(body.c(v)); };
  const auto narrow = [&](Expr fraction) { return acc == DataType::DOUBLE ? fraction : body.convert(fraction, acc); };

  // Carried: 0 the sum (AccT), 1 ic - g * cpg, 2 kw, 3 kh (INT64), 4 the open flag.
  const Expr sum = body.loopCarried(0);
  const Expr icRel = body.loopCarried(1);
  const Expr kw = body.loopCarried(2);
  const Expr kh = body.loopCarried(3);
  const Expr open = body.loopCarried(4, /*isBoolean=*/true);
  const Expr b = i64(body.outputCoord(0));
  const Expr oc = i64(body.outputCoord(ocAxis));
  const Expr oh = i64(body.outputCoord(ohAxis));
  const Expr ow = i64(body.outputCoord(owAxis));
  // kh reaches kH only after the last iteration; the reads stay in range even if a lane evaluates the body once more.
  const Expr khAt = i64(select(open, kh, k64(0)));

  const Expr group = i64(body.binary(ExprOp::DIV, oc, k64(ocpg)));
  const Expr ic = i64(i64(group * k64(cpg)) + icRel);
  const Expr offsetGroup = i64(body.binary(ExprOp::DIV, ic, k64(cpog)));
  const Expr tap = i64(i64(offsetGroup * k64(taps)) + i64(i64(khAt * k64(c.kernelW)) + kw));
  const Expr yChannel = i64(tap * k64(2));
  const Expr xChannel = i64(yChannel + k64(1));
  // I exactly in INT64 (|I| < 2^53, which describeSpatialTransformerContract checks, so its DOUBLE is exact too).
  const Expr iy = i64(i64(i64(oh * k64(c.strideH)) - k64(c.padH)) + i64(khAt * k64(c.dilationH)));
  const Expr ix = i64(i64(i64(ow * k64(c.strideW)) - k64(c.padW)) + i64(kw * k64(c.dilationW)));
  // The gate, the fractions in AccT and the gated floor corner (0 when the sample is not inside), in the form the
  // contract selects.
  Expr outside, inside, ly, lx, y0, x0;
  if (deformablePositionsEmulated(c)) {
    const auto offsetAt = [&](Expr channel) {
      return deformableEmulated(body, deformableRead(body, body.inputGather(c.offsetInput, {b, channel, oh, ow}),
                                                     storage, DataType::FLOAT32));
    };
    const DeformableAxis yAxis = deformableEmulatedAxis(body, iy, offsetAt(yChannel), inH);
    const DeformableAxis xAxis = deformableEmulatedAxis(body, ix, offsetAt(xChannel), inW);
    outside = logicalOr(yAxis.outside, xAxis.outside);
    inside = logicalAnd(yAxis.inside, xAxis.inside);
    ly = yAxis.fraction;
    lx = xAxis.fraction;
    y0 = i64(select(inside, yAxis.floorIndex, k64(0)));
    x0 = i64(select(inside, xAxis.floorIndex, k64(0)));
  } else {
    const Expr offsetY = f64(deformableRead(body, body.inputGather(c.offsetInput, {b, yChannel, oh, ow}), storage,
                                            DataType::DOUBLE));
    const Expr offsetX = f64(deformableRead(body, body.inputGather(c.offsetInput, {b, xChannel, oh, ow}), storage,
                                            DataType::DOUBLE));
    // y = I + offset in double.
    const Expr y = f64(f64(body.convert(iy, DataType::DOUBLE)) + offsetY);
    const Expr x = f64(f64(body.convert(ix, DataType::DOUBLE)) + offsetX);
    outside = logicalOr(logicalOr(f64(y < kf64(0.0)), f64(y >= kf64(static_cast<double>(inH)))),
                        logicalOr(f64(x < kf64(0.0)), f64(x >= kf64(static_cast<double>(inW)))));
    inside = logicalAnd(logicalAnd(f64(y >= kf64(0.0)), f64(y < kf64(static_cast<double>(inH)))),
                        logicalAnd(f64(x >= kf64(0.0)), f64(x < kf64(static_cast<double>(inW)))));
    const Expr yFloor = f64(floor(y));
    const Expr xFloor = f64(floor(x));
    ly = narrow(f64(y - yFloor));
    lx = narrow(f64(x - xFloor));
    y0 = i64(body.convert(f64(select(inside, yFloor, kf64(0.0))), DataType::INT64));
    x0 = i64(body.convert(f64(select(inside, xFloor, kf64(0.0))), DataType::INT64));
  }
  const Expr hy = sep(body.c(1.0) - ly);
  const Expr hx = sep(body.c(1.0) - lx);
  const Expr ys[2] = {y0, i64(y0 + k64(1))};
  const Expr xs[2] = {x0, i64(x0 + k64(1))};
  const Expr wy[2] = {hy, ly};
  const Expr wx[2] = {hx, lx};
  const auto inRange = [&](Expr p, LongType extent) {
    return logicalAnd(i64(p >= k64(0)), i64(p < k64(extent)));
  };
  // sdBilinearTapSum<ZERO>: (wy * wx) * sample per corner, an out-of-range corner sampling 0, folded left to right.
  Expr value;
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      const Expr validY = inRange(ys[dy], inH);
      const Expr validX = inRange(xs[dx], inW);
      const Expr py = i64(select(validY, ys[dy], k64(0)));
      const Expr px = i64(select(validX, xs[dx], k64(0)));
      const Expr read = c.channelsFirst ? body.inputGather(c.dataInput, {b, ic, py, px})
                                        : body.inputGather(c.dataInput, {b, py, px, ic});
      const Expr sample = select(logicalAnd(validY, validX), deformableRead(body, read, storage, acc), body.c(0.0));
      const Expr term = sep(sep(wy[dy] * wx[dx]) * sample);
      value = dy == 0 && dx == 0 ? term : sep(value + term);
    }
  }
  value = select(outside, body.c(0.0), value);
  if (c.maskInput >= 0)
    value = sep(value * deformableRead(body, body.inputGather(c.maskInput, {b, tap, oh, ow}), storage, acc));
  const Expr weight = deformableRead(body, body.inputGather(c.weightInput, {oc, icRel, khAt, kw}), storage, acc);
  const Expr sumNext = select(open, sep(sum + sep(value * weight)), sum);

  // ic advances fastest, then kw, then kh: native's loop nest.
  const Expr icStep = i64(icRel + k64(1));
  const Expr icWrap = i64(icStep >= k64(cpg));
  const Expr icNext = i64(select(icWrap, k64(0), icStep));
  const Expr kwStep = i64(select(icWrap, i64(kw + k64(1)), kw));
  const Expr kwWrap = i64(kwStep >= k64(c.kernelW));
  const Expr kwNext = i64(select(kwWrap, k64(0), kwStep));
  const Expr khNext = i64(select(kwWrap, i64(kh + k64(1)), kh));
  const Expr openNext = logicalAnd(open, i64(khNext < k64(c.kernelH)));
  body.setRoot(sumNext);
  body.addOutput(icNext);
  body.addOutput(kwNext);
  body.addOutput(khNext);
  body.addOutput(openNext);
  body.addOutput(openNext);  // trailing boolean continue flag (BOUNDED_LOOP contract)

  const Expr zero = deformableIndex(g, g.c(0.0));
  // Every element folds the same kH * kW * cpg >= 1 taps, so the loop opens for all of them.
  const Expr opened = deformableIndex(g, zero < deformableIndex(g, g.c(1.0)));
  const Expr loop = g.boundedLoop(iterations, {initialSum, zero, zero, zero, opened}, std::move(body));
  g.setRoot(g.loopResult(loop, 0));
  return g;
}

// The one graph a spatial-transform dispatch asks and emits: affineGridGraph for the AFFINE_GRID kind,
// deformableConv2dGraph for DEFORMABLE_CONV2D, gridSampleGraph for GRID_SAMPLE. Both admitSpatialTransform and
// emitSpatialTransform call it, so a declared table (an ExprLaneTable source) can obtain the same graph from the
// contract.
inline ExprGraph spatialTransformGraphOf(const SpatialTransformerContract& c) {
  if (c.kind == SpatialTransformerKind::AFFINE_GRID) return affineGridGraph(c.spatialRank, c.alignCorners, c.outputSpatial);
  if (c.kind == SpatialTransformerKind::DEFORMABLE_CONV2D) return deformableConv2dGraph(c);
  return gridSampleGraph(c.spatialRank, c.mode, c.paddingMode, c.alignCorners, c.inputSpatial, c.storage);
}

// ── admission / emission ────────────────────────────────────────────────────

// Affine-grid expressions explicitly round T-valued intermediates and typed
// primitives convert gathered storage values into their working precision.
// HALF/BFLOAT16 therefore compute in FLOAT32, with a NARROW at the store;
// grid_sample retains its storage-width arithmetic contract.
// The first scoped node of `graph`, or of a BOUNDED_LOOP body it holds (deformableConv2dGraph's DOUBLE positions and
// INT64 indices live in its loop body), whose compute type `device` (a DeviceProfile) lacks; empty when it computes in
// every one. A template, like the hooks below, so DeviceProfile is looked up where they are instantiated.
template <typename Device>
std::string spatialTransformScopeRejection(const ExprGraph& graph, const Device& device) {
  for (size_t i = 0; i < graph.nodes().size(); ++i) {
    const ExprNode& node = graph.nodes()[i];
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const std::string inner = spatialTransformScopeRejection(graph.loopBody(static_cast<int32_t>(i)).body, device);
      if (!inner.empty()) return inner;
    }
    if (node.computeType == DataType::UNKNOWN || device.computesIn(node.computeType)) continue;
    return "spatial-transform expression needs " + DataTypeUtils::asString(node.computeType) + " compute that " +
           device.deviceId + " lacks";
  }
  return std::string();
}

inline LaneTypes spatialTransformTypes(const RowDispatch& d, const KernelStage& stage, DataType type) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.storage = type;
  types.scalars.clear();
  return types;
}

template <typename Lane>
RouteVerdict admitSpatialTransform(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                  const KernelStage& stage) {
  const SpatialTransformerContract& c = d.spatialTransformer;
  if (!c.supported()) return c.reason;
  // The table's answer (ADR-0151 §7) is NARROW when the lane computes in another type than the storage, else
  // nothing: the one TensorOp this program asks; its graph goes through admitGraph below.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("spatial-transform admission: the program-primitive table states no answer for this dispatch");
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  const LaneTypes types = spatialTransformTypes(d, stage, c.storage);
  if (!device.computesIn(types.compute))
    return "spatial-transform needs " + DataTypeUtils::asString(types.compute) + " compute that " + device.deviceId +
           " lacks";
  for (TensorOp op : answer.tokens) {
    const RouteVerdict illegal = kernel_templates::requireTokens(tables.tensors, {op});
    if (!illegal.empty()) return illegal;
  }
  if (types.compute != types.storage) {
    const RouteVerdict precision = tables.tensors.conversionRejection(TensorOp::NARROW, types.compute, types.storage);
    if (!precision.empty()) return precision;
  }
  // ExprLaneTable::supplyType/suppliesType is an EXCLUSION declaration (RowDispatchTemplates.h's
  // nativeSupplyOf / EagerDispatch.cpp's admittedProbeType both treat suppliesType(t) == true as
  // "this lane answers t from the native kernel, never its own ExprGraph interpreter") -- so a lane
  // that supplies (excludes) the spatial-transform storage type must decline here, not the reverse.
  if (tables.exprs.suppliesType(c.storage))
    return std::string(tables.tensors.laneName()) + " declares " + DataTypeUtils::asString(c.storage) +
           " native-only (ExprLaneTable::supplyType), so it cannot host the spatial-transform ExprGraph";

  const ExprGraph graph = spatialTransformGraphOf(c);
  const std::string unscoped = spatialTransformScopeRejection(graph, device);
  if (!unscoped.empty()) return unscoped;
  RouteVerdict why = bindLaneTypes(lane, spatialTransformTypes(d, stage, c.storage));
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, graph, 0);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
void emitSpatialTransform(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                          DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const SpatialTransformerContract& c = d.spatialTransformer;
  const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
  const kernel_templates::Emitter<Lane> e{lane, tables};

  const ExprGraph graph = spatialTransformGraphOf(c);
  bindLaneTypes(lane, spatialTransformTypes(d, stage, c.storage));
  std::vector<uint8_t> boolOut;
  const std::vector<Value> results = e.mapAll(graph, {}, outputShape, boolOut);
  const LaneTypes types = spatialTransformTypes(d, stage, c.storage);
  const Value result = types.compute == types.storage ? results.at(0)
      : e.narrow(results.at(0), types.storage, types.compute);
  bindLaneTypes(lane, dispatchLaneTypes(d, stage));

  const auto store = [&]() {
    if constexpr (LaneWholeSpace<Lane>::value) io.write(0, {}, result);
    else io.write(0, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), result);
  };
  row_dispatch::storeMemberRegion(stage, io, store, epilogue);
}

}  // namespace spatial_transform_hooks

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return spatial_transform_hooks::admitSpatialTransform(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  spatial_transform_hooks::emitSpatialTransform(lane, tables, d, stages.stages.at(s), io, epilogue);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPATIALTRANSFORMSTAGEHOOKS_H
