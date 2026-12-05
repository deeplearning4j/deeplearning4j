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

#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/IntegralPromotedComputeType.h>
#include <graph/kernelspec/IntegralRangeFold.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/PromotedValueOutputSignature.h>
#include <system/common.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// Every lane asks about every ordinal below kExprOpCount; an op added after
// the last libm entry is simply not libm-backed, never unknown.
constexpr size_t kOpCount = static_cast<size_t>(kExprOpCount);

std::vector<ExprMathFunction> buildMathTable() {
  std::vector<ExprMathFunction> t(kOpCount);
  auto put = [&t](ExprOp op, ExprMathFunction fn) { t[static_cast<size_t>(op)] = fn; };
  put(ExprOp::FLOOR, {"floorf", "floor", 1});
  put(ExprOp::CEIL, {"ceilf", "ceil", 1});
  put(ExprOp::ROUND, {"roundf", "round", 1});
  put(ExprOp::RINT, {"rintf", "rint", 1});
  // platformmath has no p_trunc; native truncates with the C function itself.
  put(ExprOp::TRUNC, {"truncf", "trunc", 1});
  // EXP / TANH at binary32 are the project's own raw leaves (ADR-0196: math/LogarithmCompositions.h's
  // sd_expf_raw / sd_tanhf_raw), so native CPU, native CUDA, SIMD AVX2/MLIR, NVRTC, PTX, Triton and Vulkan
  // return identical bits. Binary64 keeps libm exp / tanh.
  put(ExprOp::EXP, {"sd_expf", "exp", 1});
  // The raw logf: p_log's zero guard is the spec body's sd_log composite.
  put(ExprOp::LOG, {"logf", "log", 1});
  // LOG10 / LOG2 are the project's own raw leaves (ADR-0196: math/LogarithmCompositions.h's sd_log10_raw /
  // sd_log2_raw, no zero guard), never libm or libdevice. The names are the leaf symbols every name-consuming lane
  // binds to that one leaf: CPU-MLIR / Triton-CPU through mlirHostRuntimeSymbols' extern "C" shims
  // (MlirParallelRuntime.cpp), NVRTC / PTX through nvrtc_lane::prelude()'s generated __device__ definitions
  // (graph/gpu/CudaLeafSource.h). Triton GPU composes composeLogarithmInBase in TTIR instead (its libdevice route
  // cannot link a project symbol; TritonKernelExprLane.cpp's seal check rejects routing these there).
  put(ExprOp::LOG10, {"sd_log10f", "sd_log10", 1});
  put(ExprOp::LOG2, {"sd_log2f", "sd_log2", 1});
  put(ExprOp::TANH, {"sd_tanhf", "tanh", 1});
  put(ExprOp::SIN, {"sinf", "sin", 1});
  put(ExprOp::COS, {"cosf", "cos", 1});
  put(ExprOp::TAN, {"tanf", "tan", 1});
  put(ExprOp::ERF, {"erff", "erf", 1});
  put(ExprOp::ERFC, {"erfcf", "erfc", 1});
  put(ExprOp::EXPM1, {"expm1f", "expm1", 1});
  put(ExprOp::LOG1P, {"log1pf", "log1p", 1});
  put(ExprOp::ASIN, {"asinf", "asin", 1});
  put(ExprOp::ACOS, {"acosf", "acos", 1});
  put(ExprOp::ATAN, {"atanf", "atan", 1});
  put(ExprOp::SINH, {"sinhf", "sinh", 1});
  put(ExprOp::COSH, {"coshf", "cosh", 1});
  // platformmath has no p_asinh; templatemath's sd_asinh is the C function.
  put(ExprOp::ASINH, {"asinhf", "asinh", 1});
  put(ExprOp::ACOSH, {"acoshf", "acosh", 1});
  put(ExprOp::ATANH, {"atanhf", "atanh", 1});
  // atan2(a, b): a is the ordinate, as libm's atan2(y, x).
  put(ExprOp::ATAN2, {"atan2f", "atan2", 2});
  put(ExprOp::FMOD, {"fmodf", "fmod", 2});
  // remainderf/remainder: IEEE-754 remainder(x, y), ties-to-even. Every lane
  // that maps this natively gets the libm definition directly; lanes without
  // a native remainder compose it from FMOD (composeRemainderFloat) or supply
  // it as a native slot where even FMOD is unavailable.
  put(ExprOp::REMAINDER, {"remainderf", "remainder", 2});
  put(ExprOp::POW, {"powf", "pow", 2});
  return t;
}

// fdlibm's s_asinhf.c / s_asinh.c (the same thresholds in both widths), over
// the lane's own LOG, LOG1P and SQRT: |x| below 2^-28 is x, above 2^28
// log|x| + ln2, above 2 log(2|x| + 1 / (sqrt(x^2 + 1) + |x|)), otherwise
// log1p(|x| + x^2 / (1 + sqrt(1 + x^2))), signed as x. Infinity and NaN reach
// the arms that return them.
Expr composeAsinh(ExprGraph& g, Expr x, Expr, int) {
  const Expr a = abs(x);
  const Expr x2 = x * x;
  const Expr big = log(a) + g.c(kLn2F64);
  const Expr mid = log(a * 2.0 + g.c(1.0) / (sqrt(x2 + 1.0) + a));
  const Expr small = log1p(a + x2 / (sqrt(x2 + 1.0) + 1.0));
  const Expr w = select(a > g.c(0x1p28), big, select(a > g.c(2.0), mid, small));
  const Expr signedW = select(x < g.c(0.0), -w, w);
  return select(a < g.c(0x1p-28), x, signedW);
}

// fdlibm's e_acoshf.c / e_acosh.c: x below 1 is NaN ((x - x) / (x - x)), from
// 2^28 log x + ln2, above 2 log(2x - 1 / (x + sqrt(x^2 - 1))), otherwise
// log1p(t + sqrt(2t + t^2)) with t = x - 1 (0 at x = 1).
Expr composeAcosh(ExprGraph& g, Expr x, Expr, int) {
  const Expr one = g.c(1.0);
  const Expr big = log(x) + g.c(kLn2F64);
  const Expr mid = log(x * 2.0 - one / (x + sqrt(x * x - one)));
  const Expr t = x - one;
  // 2t and t*t are each their own product: the same ambiguous two-product
  // ADD FmaSumContraction declines without a stated boundary. fdlibm's real
  // C source (and this port's own t*2.0/t*t sub-expressions) evaluates the
  // two multiplies and adds the already-rounded results, never an FMA.
  const Expr small = log1p(t + sqrt(materializedSum(t * 2.0, t * t)));
  const Expr r = select(x >= g.c(0x1p28), big, select(x > g.c(2.0), mid, small));
  const Expr nan = (x - x) / (x - x);
  return select(x < one, nan, r);
}

// fdlibm's e_atanhf.c / e_atanh.c: |x| below 2^-28 is x, below 1/2
// 0.5 log1p(2|x| + 2|x| |x| / (1 - |x|)), otherwise 0.5 log1p(2|x| / (1 - |x|)),
// signed as x; |x| = 1 is the infinity and |x| > 1 the NaN the log1p yields.
Expr composeAtanh(ExprGraph& g, Expr x, Expr, int) {
  const Expr a = abs(x);
  const Expr one = g.c(1.0);
  const Expr twoA = a + a;
  const Expr low = g.c(0.5) * log1p(twoA + twoA * a / (one - a));
  const Expr high = g.c(0.5) * log1p(twoA / (one - a));
  const Expr t = select(a < g.c(0.5), low, high);
  const Expr signedT = select(x < g.c(0.0), -t, t);
  return select(a < g.c(0x1p-28), x, signedT);
}

// Inverse trig keeps the factored radicands used by native-accuracy GPU
// expansions: no 1-x*x cancellation at an endpoint and no pi/2-asin(x)
// cancellation in acos near +1. ATAN remains the lane's accurate primitive.
Expr composeAsin(ExprGraph& g, Expr x, Expr, int) {
  const Expr one = g.c(1.0), ax = abs(x);
  const Expr principal = g.unary(ExprOp::ATAN, x / sqrt((one - x) * (one + x)));
  const Expr halfPi = select(x < g.c(0.0), g.c(-0.5 * kPiF64), g.c(0.5 * kPiF64));
  const Expr invalid = logicalOr(ax > one, ne(x, x));
  return select(invalid, g.c(std::numeric_limits<double>::quiet_NaN()),
                select(eq(ax, one), halfPi, select(eq(x, g.c(0.0)), x, principal)));
}

Expr composeAcos(ExprGraph& g, Expr x, Expr, int) {
  const Expr one = g.c(1.0);
  const Expr principal = g.c(2.0) * g.unary(ExprOp::ATAN, sqrt((one - x) / (one + x)));
  const Expr invalid = logicalOr(abs(x) > one, ne(x, x));
  return select(invalid, g.c(std::numeric_limits<double>::quiet_NaN()),
                select(eq(x, g.c(-1.0)), g.c(kPiF64), principal));
}

// IEEE atan2, including both signed zeros, both infinities and NaN in either
// operand. The old lane equation only tested x>0/y>=0: it lost -0 and
// evaluated inf/inf. Signed zero is observable through an IEEE reciprocal;
// lanes must map DIV with that contract, not fast-math division.
//
// At float width the second-quadrant fold is fdlibm's e_atan2f.c, the function
// native's atan2f is: pi - (z - pi_lo), with pi_lo the part of pi its float
// rounding drops. pi_lo is 0.73 ulp of a result in [pi/2, 2), so pi - z alone
// is one ulp above atan2f for most ordinates steeper than the abscissa (3 / -1
// is 0x3ff23efb against atan2f's 0x3ff23efa). An infinite ordinate over a
// finite abscissa is pi/2 there without the fold. The double fold is unchanged.
Expr composeAtan2(ExprGraph& g, Expr y, Expr x, int width) {
  const Expr zero = g.c(0.0), one = g.c(1.0), pi = g.c(kPiF64), halfPi = g.c(0.5 * kPiF64);
  const Expr ax = abs(x), ay = abs(y), inf = g.c(std::numeric_limits<double>::infinity());
  const Expr xNegative = logicalOr(x < zero, logicalAnd(eq(x, zero), one / x < zero));
  const Expr yNegative = logicalOr(y < zero, logicalAnd(eq(y, zero), one / y < zero));
  const Expr bothInfinite = logicalAnd(eq(ax, inf), eq(ay, inf));
  const Expr angle = g.unary(ExprOp::ATAN, select(bothInfinite, one, ay / ax));
  Expr magnitude = select(xNegative, pi - angle, angle);
  if (width < 64) {
    const Expr piLow = g.c(kPiF64 - static_cast<double>(static_cast<float>(kPiF64)));
    magnitude = select(xNegative, pi - (angle - piLow), angle);
    magnitude = select(logicalAnd(eq(ay, inf), ne(ax, inf)), halfPi, magnitude);
  }
  magnitude = select(eq(x, zero), halfPi, magnitude);
  magnitude = select(eq(y, zero), select(xNegative, pi, zero), magnitude);
  const Expr result = select(yNegative, -magnitude, magnitude);
  return select(logicalOr(ne(x, x), ne(y, y)), x + y, result);
}

// ceil(x) = -floor(-x): exact at every width FLOOR itself is exact at (no
// rounding step beyond FLOOR's own, IEEE-754 roundToIntegralTowardPositive
// over roundToIntegralTowardNegative). -0.0 stays -0.0 (ceil(-0.3) =
// -floor(0.3) = -(0.0) = -0.0, matching libm ceilf/ceil's own negative-zero
// result for every value in (-1, 0]); NaN and +-inf pass through unchanged
// (floor(NaN) = NaN, floor(-inf) = -inf, negated back to the same value).
Expr composeCeil(ExprGraph&, Expr x, Expr, int) { return -floor(-x); }

// floor(x) over the lane's own RINT (round to nearest, ties to even): r = rint(x) lies within one half of x, so
// floor(x) is r when r <= x and r - 1 when r > x. Exact at every width: r > x only for a non-integral x, which lies
// below 2^(p-1), so r - 1 is exact; at and beyond it every value is integral and r == x. rint(-0.0) = -0.0 is not
// above -0.0, so -0.0 stays -0.0; rint(-0.3) = -0.0 is above -0.3, giving -1; NaN fails the compare and keeps
// rint(NaN); +-inf are their own rint. This is the composition a lane runs when it maps RINT and has no FLOOR (oneDNN
// Graph, whose only rounding op is Round). composeRintHalfEven below is the reverse direction, FLOOR into RINT, so a
// lane composes at most one of the two -- the SQRT / SQRT_SEED pairing -- and checkComposedExprCycles rejects a
// lane that composes both.
Expr composeFloorFromRint(ExprGraph& g, Expr x, Expr, int) {
  const Expr r = g.unary(ExprOp::RINT, x);
  return select(r > x, r - g.c(1.0), r);
}

// Round-toward-zero over the lane's own CEIL/FLOOR, exact for every target
// that implements those as the IEEE-754 roundToIntegralTowardZero-adjacent
// primitives (both are exact, no-rounding-error operations): negative values
// truncate toward zero via ceil, non-negative values via floor. Matches
// native truncf/trunc (and its NaN/Inf/-0.0 behavior) bit-exactly because
// comparisons against NaN are false (selecting floor(NaN) = NaN) and -0.0 <
// 0.0 is false (selecting floor(-0.0) = -0.0).
Expr composeTrunc(ExprGraph& g, Expr x, Expr, int) {
  return select(x < g.c(0.0), ceil(x), floor(x));
}

// Round-to-nearest, ties-to-even (IEEE-754 roundToIntegralTiesToEven), exact
// at every width over the lane's own FLOOR alone -- the structure
// composeRoundHalfAway uses, with the tie resolved to the even neighbour.
// Nothing else is reached: a lane that supplies FMOD (ACL, NNAPI) would wall
// any composition reaching it (ExprLaneTable::ensureCompositeOutcome), and
// with it every composition reaching RINT (expCore's width-32 reduction,
// EXP_SCALED, SINH, COSH).
//
// |x| splits into whole = floor(|x|) and the exact fraction |x| - whole
// (Sterbenz: both lie in one binade, or whole is 0), doubled exactly. Below
// one the magnitude rounds down, above one up to whole + 1, and the exact
// tie goes to whichever of whole, whole + 1 is even; whole is even exactly
// when floor(whole / 2) * 2 == whole. A tie only exists below 2^(p-1), where
// whole * 0.5, whole + 1 and the doubled floor are all exact; beyond 2^p the
// value is already integral and the fraction is 0. The sign is restored by
// negation, and a zero result is the signed zero x * 0: rint(-0.3),
// rint(-0.5) and rint(-0.0) are -0.0, as rintf/rint give. NaN fails every
// ordered compare and the even test, so it stays NaN; +-inf have fraction NaN,
// whole even, and stay +-inf.
Expr composeRintHalfEven(ExprGraph& g, Expr x, Expr, int) {
  const Expr magnitude = abs(x);
  const Expr whole = floor(magnitude);
  const Expr twiceFraction = (magnitude - whole) * 2.0;
  const Expr up = whole + 1.0;
  const Expr wholeEven = eq(floor(whole * 0.5) * 2.0, whole);
  const Expr tie = select(wholeEven, whole, up);
  const Expr rounded = select(twiceFraction < g.c(1.0), whole, select(twiceFraction > g.c(1.0), up, tie));
  const Expr signedRounded = select(x < g.c(0.0), -rounded, rounded);
  return select(eq(rounded, g.c(0.0)), x * 0.0, signedRounded);
}

// log1p(x) = log(1 + x), the Kahan/HP compensated form, since this lane has
// no dedicated log1p primitive here: the naive log(1 + x) loses every bit of
// x to cancellation once 1 + x rounds to exactly 1.0 (|x| below the type's
// epsilon) -- precisely the regime ASINH/ACOSH/ATANH's own "small" branches
// route through LOG1P for. y = 1 + x; d = y - 1 recovers the value the
// addition actually added (its rounding error, exactly representable since
// it is the difference of two already-rounded values of similar magnitude):
// d == 0 means x was already too small to move 1, so log1p(x) == x to full
// working precision (the next series term, x^2/2, is below one ULP of x
// itself); otherwise (x / d) * log(y) rescales log(y) by the true x instead
// of the rounded d, cancelling the rounding error to first order (divided
// before multiplied so a huge |x| with d == x gives the harmless x/d == 1
// rather than letting x * log(y) overflow on its own before the /d would
// have brought it back down). x == +inf is guarded explicitly ((inf/inf) *
// log(inf) would otherwise divide inf by inf into NaN instead of the
// correct +inf); every other special value (x <= -1, x == -inf, NaN) reaches
// the correct result through LOG's own domain behavior with no extra guard
// needed (verified by hand: x == -1 gives corrected = ((-1)/(-1))*log(0) =
// 1*(-inf) = -inf, the correct log1p(-1); x < -1 gives log(negative) = NaN,
// propagating to NaN).
Expr composeLog1pCompensated(ExprGraph& g, Expr x, Expr, int) {
  const Expr y = g.c(1.0) + x;
  const Expr d = y - g.c(1.0);
  // (x / d) * log(y), not x * log(y) / d: for |x| large enough that y rounds
  // to x (d == x to working precision), x / d is exactly 1 with no
  // intermediate overflow, whereas x * log(y) can itself overflow the
  // working type well before the division by d would have brought it back
  // down -- log(y) alone is always a modest, in-range magnitude. Both
  // orderings are the same two roundings in real arithmetic; this one adds
  // no accuracy cost in the regime the correction matters (small |x|, d
  // commensurate with x) and removes the spurious overflow in the large-|x|
  // regime. Kahan's own presentation already divides before multiplying for
  // exactly this reason (mirrored by this file's own Poisson PTRS log1p use,
  // which writes log(w) * (d / (w - 1.0))).
  const Expr corrected = (x / d) * log(y);
  const Expr isPosInf = eq(x, g.c(std::numeric_limits<double>::infinity()));
  return select(isPosInf, x, select(eq(d, g.c(0.0)), x, corrected));
}

// cos(x) = sin(x + pi/2): the one portable identity available once SIN
// itself is a trusted dependency (ADMIT()'d behind the same
// approximate-transcendental permission as every lane composing this one
// reaches it through); no lane reaching this implements a dedicated cosine
// primitive of its own. kPiF64 * 0.5 is the nearest double to pi/2; the
// composition carries whatever argument-shift rounding error that one extra
// ADD contributes on top of SIN's own already-undisclosed vendor accuracy --
// every lane that can reach this already makes no ulp-bound claim for SIN at
// all, so this adds no new class of inexactness, only one more node of it.
Expr composeCos(ExprGraph& g, Expr x, Expr, int) { return sin(x + g.c(0.5 * kPiF64)); }

// tan(x) = sin(x) / cos(x): both sides are already-trusted dependencies (SIN
// mapped/ADMIT()'d directly, COS composed immediately above through the
// shared fixpoint expansion every composed body already gets), so this adds
// no primitive of its own beyond one DIV; diverges to +-inf near cos(x) == 0
// exactly as native tanf/tan's own asymptote, through plain IEEE division
// rather than a dedicated pole check.
Expr composeTan(ExprGraph&, Expr x, Expr, int) { return sin(x) / cos(x); }

// TRUTH (ConversionRule::TO_BOOL) as the unordered CMP_NE against zero: NaN is
// true, +-0 false, an integer nonzero. Exact on every lane whose CMP_NE keeps
// subnormals (a flushing comparison reads a subnormal as 0, which native's
// conversion to bool does not): such a lane maps TRUTH to
// ConversionCompositions.h's composeTruth over BITCAST instead of composing.
Expr composeTruthCompare(ExprGraph& g, Expr x, Expr, int) { return ne(x, g.c(0.0)); }

// Native's sd_min / sd_max (templatemath.h's SD_PROMOTE_FUNC ternaries
// `a < b ? a : b` / `a > b ? a : b`) as the comparison and SELECT they are,
// so a lane whose MINIMUM/MAXIMUM primitive carries its own NaN rule still
// reproduces native's position-asymmetric one (sd_max(NaN, 5) == 5,
// sd_max(5, NaN) == NaN) and its signed-zero choice exactly, at every width.
Expr composeMinTernary(ExprGraph&, Expr a, Expr b, int) { return select(a < b, a, b); }
Expr composeMaxTernary(ExprGraph&, Expr a, Expr b, int) { return select(a > b, a, b); }

// High half of the unsigned 2W-bit product of two W-bit operands, built from
// the schoolbook halves decomposition (ADD/MUL wrap mod 2^W under INTEGRAL
// compute's default two's-complement arithmetic, matching the algorithm's
// carry propagation exactly -- no intermediate sum below ever exceeds
// 2^W - 1): split a = aHi:aLo and b = bHi:bLo on the W/2-bit boundary, form
// the three cross/high partial products and thread the W/2-bit carries
// between them. Width-generic over every width the INTEGRAL compute types
// support (8/16/32/64): mask = 2^(W/2) - 1, shift = W/2, both exact as
// doubles for every W <= 64 (the largest literal, 2^32 - 1, is far below
// 2^53, so CONST_F's double payload represents it exactly; the actual
// arithmetic still runs in the lane's native wrapping integer type at
// lowering time, never in double precision). Signed T uses the unsigned
// high half, per this node's own definition (MUL_HI is specified over the
// unsigned interpretation of its operand width regardless of signedness).
// RandomGenerator::philoxBlock's 32 x 32 -> 64 step (ADR-0141 RNG contract)
// remains the only current consumer, driving W = 32, but this body no
// longer assumes that width.
Expr composeMulHi(ExprGraph& g, Expr a, Expr b, int width) {
  double maskValue = 0.0;
  double shiftValue = 0.0;
  switch (width) {
    case 8: maskValue = 15.0; shiftValue = 4.0; break;
    case 16: maskValue = 255.0; shiftValue = 8.0; break;
    case 32: maskValue = 65535.0; shiftValue = 16.0; break;
    case 64: maskValue = 4294967295.0; shiftValue = 32.0; break;
    default: {
      const std::string message =
          std::string("composeMulHi: width must be 8, 16, 32 or 64, got ") + std::to_string(width);
      THROW_EXCEPTION(message.c_str());
      return Expr();
    }
  }
  const Expr mask = g.c(maskValue);
  const Expr halfShift = g.c(shiftValue);
  const Expr aHi = shiftRight(a, halfShift);
  const Expr aLo = bitAnd(a, mask);
  const Expr bHi = shiftRight(b, halfShift);
  const Expr bLo = bitAnd(b, mask);
  const Expr t0 = aLo * bLo;
  const Expr t1 = aHi * bLo + shiftRight(t0, halfShift);
  const Expr t2 = aLo * bHi + bitAnd(t1, mask);
  return aHi * bHi + shiftRight(t1, halfShift) + shiftRight(t2, halfShift);
}

// Integer FMOD: x - (x / y) * y in the wrapping storage type. DIV truncates and
// defines x / 0 = 0 and MIN / -1 = MIN, so x mod 0 = x and MIN mod -1 =
// MIN - MIN * -1 = 0 with no undefined step, as platformmath.h's integer p_fmod.
Expr composeIntegralFmod(ExprGraph&, Expr x, Expr y, int) { return x - (x / y) * y; }

// Integer REMAINDER, exact against platformmath.h's integral p_remainder:
// x - n * y with n = x / y rounded to nearest, ties to EVEN. From DIV's
// truncating q (x / 0 = 0, MIN / -1 = MIN) and r = x - q * y, r moves one |y|
// step once |r| passes |y| - |r|, or equals it with q odd. The magnitudes are
// compared negated so |MIN| is never formed: nr = -|r| and ny = -|y| hold in
// every signed width, and restNeg = ny - nr = -(|y| - |r|) lies in [-|y|, -1].
// Where the move is selected |y| - |r| <= |y| / 2, so the moved value
// (|y| - |r| for negative r, -(|y| - |r|) otherwise) fits. For unsigned T, NEG
// wraps to 2^W - v and the unsigned compares reduce to native's r > y - r,
// with restNeg = r - y (mod 2^W) as its moved value; r == 0 never moves (its
// nr = 0 would compare below no wrapped restNeg). x mod 0 = x as native;
// y = -1 gives r = 0 through DIV's MIN / -1 convention, as native's 0.
Expr composeRemainderIntegral(ExprGraph& g, Expr x, Expr y, int) {
  const Expr zero = g.c(0.0);
  const Expr q = x / y;
  const Expr r = x - q * y;
  const Expr nr = select(r > zero, -r, r);
  const Expr ny = select(y > zero, -y, y);
  const Expr restNeg = ny - nr;
  const Expr moved = select(r < zero, -restNeg, restNeg);
  const Expr tie = select(ne(bitAnd(q, g.c(1.0)), zero), moved, r);
  const Expr nearest = select(nr < restNeg, moved, select(eq(nr, restNeg), tie, r));
  return select(eq(y, zero), x, select(eq(r, zero), r, nearest));
}

// Float REMAINDER: IEEE-754 remainder(x, y), ties resolved to the EVEN
// quotient, composed over FMOD (ExprOp::FMOD, truncating toward zero). r =
// fmod(x, y) and the true quotient x/y differ from the truncated quotient by
// at most 1 in magnitude, so r is already within one y-step of the answer:
//   * |r| >  |y|/2: the nearest multiple is the next one in, bump by y.
//   * |r| <  |y|/2: r is already nearest, no bump.
//   * |r| == |y|/2 (exact tie, Sterbenz-exact since this subtraction is
//     between same-sign values within a factor of 2): resolved to the EVEN
//     quotient. fmod(x, 2y) vs fmod(x, y) differ by exactly one y when
//     floor(x/y) is odd (the 2y period puts x on the "other half"), 0 when
//     even -- recovering the truncated quotient's parity without
//     materializing a possibly-huge quotient value.
// Doubling r (not y) keeps the comparison overflow-safe: if |y| is already
// within a factor of 2 of the type's max, doubling y could overflow to
// infinity and corrupt the comparison, while r is bounded by |y| and doubling
// it can only reach 2|y|, safely representable whenever y/2 is.
Expr composeRemainderFloat(ExprGraph& g, Expr x, Expr y, int) {
  const Expr r = g.binary(ExprOp::FMOD, x, y);
  const Expr absR = abs(r);
  const Expr absY = abs(y);
  const Expr twoAbsR = absR + absR;
  const Expr gt = twoAbsR > absY;
  const Expr eq = g.binary(ExprOp::CMP_EQ, twoAbsR, absY);
  const Expr r2 = g.binary(ExprOp::FMOD, x, y + y);
  const Expr quotientOdd = g.binary(ExprOp::CMP_NE, r2, r);
  const Expr bumped = select(r < g.c(0.0), r + absY, r - absY);
  const Expr tieBump = select(quotientOdd, bumped, r);
  return select(gt, bumped, select(eq, tieBump, r));
}

// Cyclic left rotation, bit-exact against platformmath.h's sdRotateBits<T>:
// the count is read as an unsigned T and masked to [0, width), so ROTL/ROTR
// never see a raw shift amount that is negative or >= width -- the shift
// composition below exists purely to move bits, not to re-derive the mask.
// eff = n & (width-1) is always in [0, width-1]; comp = width - eff is in
// [1, width]. When eff == 0, comp == width: SHL/SHR's own saturating
// semantics (ops.h sdShiftLeft/sdShiftRight) make shiftLeft(a, width) and
// shiftRight(a, width) and shiftLeft(~0, width) all collapse to a single
// well-defined saturated value, and lowMask (built from that exact same
// shiftLeft(~0, eff) call) is then 0, zeroing out whichever saturated value
// rightRaw/leftRaw picked up -- so the eff==0 identity case is correct
// regardless of how SHL/SHR's own saturation resolves a shift-by-width.
Expr composeRotl(ExprGraph& g, Expr a, Expr n, int width) {
  const Expr bits = g.c(static_cast<double>(width));
  const Expr mask = g.c(static_cast<double>(width - 1));
  const Expr eff = bitAnd(n, mask);
  const Expr comp = bits - eff;
  const Expr leftRaw = shiftLeft(a, eff);
  const Expr rightRaw = shiftRight(a, comp);
  // All ones as BIT_NOT(0): a -1 constant is not a value unsigned T holds.
  const Expr lowMask = bitNot(shiftLeft(bitNot(g.c(0.0)), eff));
  const Expr rightMasked = bitAnd(rightRaw, lowMask);
  return bitOr(leftRaw, rightMasked);
}

// Cyclic right rotation: the mirror of composeRotl (left part shifted by the
// complement, right part by the effective count), with the same eff==0
// boundary argument applying symmetrically.
Expr composeRotr(ExprGraph& g, Expr a, Expr n, int width) {
  const Expr bits = g.c(static_cast<double>(width));
  const Expr mask = g.c(static_cast<double>(width - 1));
  const Expr eff = bitAnd(n, mask);
  const Expr comp = bits - eff;
  const Expr leftRaw = shiftLeft(a, comp);
  const Expr rightRaw = shiftRight(a, eff);
  const Expr lowMask = bitNot(shiftLeft(bitNot(g.c(0.0)), comp));
  const Expr rightMasked = bitAnd(rightRaw, lowMask);
  return bitOr(leftRaw, rightMasked);
}

// templatemath.h's sinPiReduced: sin(pi*x) via 2x range reduction
// (n = rint(2x), r = x - n/2, quadrant = n mod 4) so the libm sin/cos calls
// it makes are always on an argument in [-pi/4, pi/4]. |x| >= 2^52 (no
// integer bit left to reduce) returns x - x (0, or NaN/Inf propagated),
// exactly as native's `if (!(sd_abs(x) < 4503599627370496.0)) return x - x;`.
Expr composeSinPiReduced(ExprGraph& g, Expr x) {
  const Expr n = g.unary(ExprOp::RINT, x * 2.0);
  const Expr r = x - n * 0.5;
  const Expr quadrant = n - floor(n * 0.25) * 4.0;
  const Expr angle = r * g.c(kPiF64);
  const Expr sinA = g.unary(ExprOp::SIN, angle);
  const Expr cosA = g.unary(ExprOp::COS, angle);
  const Expr reduced =
      select(eq(quadrant, g.c(0.0)), sinA,
             select(eq(quadrant, g.c(1.0)), cosA, select(eq(quadrant, g.c(2.0)), -sinA, -cosA)));
  return select(abs(x) < g.c(4503599627370496.0), reduced, x - x);
}

// templatemath.h's lgammaPositiveCore (fdlibm e_lgamma_r, tables in KernelMathConstants.h), node for node: the
// same break points, the same three bodies below 2 with the same Horner nesting, the same fall-through product
// recurrence on [2, 8), the same asymptotic series. Every branch is built (this DSL selects, it does not branch)
// and the final select chain picks native's: tiny, exactly 1 or 2, below 2, below 8, below 2^58, beyond. Body 0's
// y p1 + p2 is materializedSum, native's sd_add_materialized. Valid for x >= 0 and +infinity/NaN, whose results
// composeLgammaBody selects away.
Expr composeLgammaPositive(ExprGraph& g, Expr x) {
  namespace mk = math::kernel;
  // c[0] + var * (c[1] + var * (... + var * c[n - 1])): fdlibm's nesting, built innermost first.
  const auto nested = [&g](Expr var, std::initializer_list<double> c) {
    const double* it = c.end() - 1;
    Expr acc = g.c(*it);
    while (it != c.begin()) {
      --it;
      acc = g.c(*it) + var * acc;
    }
    return acc;
  };
  const Expr one = g.c(1.0);
  const Expr logX = log(x);
  const Expr negLogX = -logX;

  // Below 2: fdlibm's high-word tests as the doubles they bound, body index 0, 1 or 2.
  const Expr belowSplit = x < mk::kLgammaBelowOneSplit;
  const Expr geOneUpper = x >= mk::kLgammaBelowOneUpper;
  const Expr geOneLower = x >= mk::kLgammaBelowOneLower;
  const Expr geTwoUpper = x >= mk::kLgammaBelowTwoUpper;
  const Expr geTwoLower = x >= mk::kLgammaBelowTwoLower;
  const Expr yBelowOne = select(geOneUpper, one - x, select(geOneLower, x - g.c(mk::kLgammaTc - 1.0), x));
  const Expr yBelowTwo = select(geTwoUpper, g.c(2.0) - x, select(geTwoLower, x - g.c(mk::kLgammaTc), x - one));
  const Expr y = select(belowSplit, yBelowOne, yBelowTwo);
  const Expr bodyBelowOne = select(geOneUpper, g.c(0.0), select(geOneLower, g.c(1.0), g.c(2.0)));
  const Expr bodyBelowTwo = select(geTwoUpper, g.c(0.0), select(geTwoLower, g.c(1.0), g.c(2.0)));
  const Expr body = select(belowSplit, bodyBelowOne, bodyBelowTwo);
  const Expr z = y * y;
  constexpr auto a = mk::kLgammaFdlibmA;
  const Expr a1 = nested(z, {a[0], a[2], a[4], a[6], a[8], a[10]});
  const Expr a2 = z * nested(z, {a[1], a[3], a[5], a[7], a[9], a[11]});
  const Expr body0 = materializedSum(y * a1, a2) - g.c(0.5) * y;
  constexpr auto t = mk::kLgammaFdlibmT;
  const Expr w = z * y;
  const Expr t1 = nested(w, {t[0], t[3], t[6], t[9], t[12]});
  const Expr t2 = nested(w, {t[1], t[4], t[7], t[10], t[13]});
  const Expr t3 = nested(w, {t[2], t[5], t[8], t[11], t[14]});
  const Expr body1 = g.c(mk::kLgammaTf) + (z * t1 - (g.c(mk::kLgammaTt) - w * (t2 + y * t3)));
  constexpr auto u = mk::kLgammaFdlibmU;
  constexpr auto v = mk::kLgammaFdlibmV;
  const Expr u1 = y * nested(y, {u[0], u[1], u[2], u[3], u[4], u[5]});
  const Expr v1 = one + y * nested(y, {v[0], v[1], v[2], v[3], v[4]});
  const Expr body2 = g.c(-0.5) * y + u1 / v1;
  const Expr belowTwo = select(belowSplit, negLogX, g.c(0.0)) +
                        select(eq(body, g.c(0.0)), body0, select(eq(body, g.c(1.0)), body1, body2));

  // [2, 8): the [2, 3) rational in f = x - floor(x), plus log((f + 2)(f + 3)...) for floor(x) >= 3, largest factor
  // first like native's z *= chain (1 * (f + 6) is exact, so starting from one changes nothing).
  constexpr auto s = mk::kLgammaFdlibmS;
  constexpr auto q = mk::kLgammaFdlibmR;
  const Expr n = floor(x);
  const Expr f = x - n;
  const Expr p = f * nested(f, {s[0], s[1], s[2], s[3], s[4], s[5], s[6]});
  const Expr den = one + f * nested(f, {q[0], q[1], q[2], q[3], q[4], q[5]});
  const Expr rational = g.c(0.5) * f + p / den;
  Expr product = one;
  Expr hasProduct;
  for (int factor = 6; factor >= 2; --factor) {
    const Expr present = n >= static_cast<double>(factor + 1);
    product = select(present, product * (f + g.c(static_cast<double>(factor))), product);
    if (factor == 2) hasProduct = present;
  }
  const Expr recurrence = select(hasProduct, rational + log(product), rational);

  // [8, 2^58): (x - 1/2)(log x - 1) + w(1/x); beyond, x (log x - 1).
  constexpr auto ww = mk::kLgammaFdlibmW;
  const Expr reciprocal = one / x;
  const Expr reciprocalSquared = reciprocal * reciprocal;
  const Expr series = g.c(ww[0]) + reciprocal * nested(reciprocalSquared, {ww[1], ww[2], ww[3], ww[4], ww[5], ww[6]});
  const Expr logMinusOne = logX - one;
  const Expr asymptotic = (x - g.c(0.5)) * logMinusOne + series;
  const Expr huge = x * logMinusOne;

  return select(x < mk::kLgammaTiny, negLogX,
                select(logicalOr(eq(x, one), eq(x, g.c(2.0))), g.c(0.0),
                       select(x < 2.0, belowTwo,
                              select(x < mk::kLgammaRecurrenceEnd, recurrence,
                                     select(x < mk::kLgammaAsymptoticEnd, asymptotic, huge)))));
}

// templatemath.h's lgammaNegativePiece / lgammaNegativePieceValue over KernelMathConstants.h's
// kLgammaNegativePieces. The DSL has no constant table indexed by a computed integer, so each field of the piece x
// lies in is a select chain over the pieces' memberships (disjoint, so the order is immaterial), one select per
// piece whose field is not the chain's fallback: a coefficient slot past a piece's degree is 0, and a pole-free
// piece's poleOffset is infinity (d / infinity is 0, so no lane sees 0 / 0) and its pole 0. Horner runs over all
// kLgammaNegativeMaxDegree slots: the zero slots above a piece's degree leave +-0, and +-0 * d + b_degree is
// b_degree exactly, so every piece's sum is native's to the bit. inAnyPiece is the membership or-chain.
Expr composeLgammaNegativePieces(ExprGraph& g, Expr x, Expr& inAnyPiece) {
  namespace mk = math::kernel;
  using Piece = mk::LgammaNegativePiece;
  constexpr int count = mk::kLgammaNegativePieceCount;
  constexpr int slots = mk::kLgammaNegativeMaxDegree;
  const auto& pieces = mk::kLgammaNegativePieces;
  std::vector<Expr> member;
  member.reserve(count);
  for (int i = 0; i < count; ++i) member.push_back(logicalAnd(x >= pieces[i].low, x <= pieces[i].high));
  inAnyPiece = member[0];
  for (int i = 1; i < count; ++i) inAnyPiece = logicalOr(inAnyPiece, member[i]);
  const auto chain = [&](double fallback, auto field) {
    Expr acc = g.c(fallback);
    for (int i = count - 1; i >= 0; --i) {
      const double value = field(pieces[i]);
      if (value == fallback && std::signbit(value) == std::signbit(fallback)) continue;
      acc = select(member[i], g.c(value), acc);
    }
    return acc;
  };
  const double infinity = std::numeric_limits<double>::infinity();
  const Expr centreHi = chain(0.0, [](const Piece& p) { return p.centreHi; });
  const Expr centreLo = chain(0.0, [](const Piece& p) { return p.centreLo; });
  const Expr poleOffset = chain(infinity, [infinity](const Piece& p) { return p.splitsPole ? p.poleOffset : infinity; });
  const Expr pole = chain(0.0, [](const Piece& p) { return p.splitsPole ? p.pole : 0.0; });
  const Expr valueHi = chain(0.0, [](const Piece& p) { return p.valueHi; });
  const Expr valueLo = chain(0.0, [](const Piece& p) { return p.valueLo; });
  std::vector<Expr> coefficient;
  coefficient.reserve(slots);
  for (int j = 0; j < slots; ++j)
    coefficient.push_back(chain(0.0, [j](const Piece& p) { return j < p.degree ? p.coefficients[j] : 0.0; }));
  const Expr d = (x - centreHi) - centreLo;
  Expr sum = coefficient[slots - 1];
  for (int j = slots - 2; j >= 0; --j) sum = sum * d + coefficient[j];
  const Expr ratio = d / poleOffset;
  const Expr hybrid =
      select(abs(ratio) <= mk::kLgammaNegativePoleNear, log1p(ratio), log((x - pole) / poleOffset));
  // Every pole is a negative integer, so pole != 0 is splitsPole.
  const Expr poleTerm = select(ne(pole, g.c(0.0)), hybrid, g.c(0.0));
  return valueHi + (valueLo + (-poleTerm + sum * d));
}

// sd_lgamma<X,Z> (templatemath.h), branch for branch. lgamma is +infinity at the poles of Gamma, the non-positive
// integers, and at -infinity (C99 Annex F; floor(x) == x there too): the constant 1/0, selected ahead of every
// division, so no lane's lowering of a division by a computed zero decides it. Below 0: |x| < 2^-70 is the positive
// core's own -log|x|; a negative piece's expansion where x lies in one; else the reflection
// log(pi / |x sin(pi x)|) - lgamma(|x|). x - x is 0 for every finite x, so +infinity and NaN return as is. The
// positive core is built once, on |x|, and serves both signs.
Expr composeLgammaBody(ExprGraph& g, Expr x) {
  const Expr infinity = g.c(1.0) / g.c(0.0);
  const Expr magnitude = abs(x);
  const Expr core = composeLgammaPositive(g, magnitude);
  Expr inAnyPiece;
  const Expr piece = composeLgammaNegativePieces(g, x, inAnyPiece);
  const Expr reflected = log(g.c(kPiF64) / abs(x * composeSinPiReduced(g, x))) - core;
  const Expr negative = select(eq(x, floor(x)), infinity,
                               select(magnitude < math::kernel::kLgammaTiny, core, select(inAnyPiece, piece, reflected)));
  const Expr nonNegative = select(eq(x, g.c(0.0)), infinity, select(eq(x - x, g.c(0.0)), core, x));
  return select(x < g.c(0.0), negative, nonNegative);
}

// sd_lgamma evaluates every branch in double and rounds once, to its result
// type, on return -- for every storage dtype, as the igamma prefactor's
// sd_lgamma<double, double> does. So every node this composition builds is
// declared 64-bit: x converts to double exactly at its first use. The return's
// one rounding is composeExprGraphWith's: an interior LGAMMA's root leaves its
// binary64 scope straight to the type the replaced node holds (its own scope,
// else the walk's compute -- narrowComposedRoot), so its consumers compute as
// they would over a lane's mapped LGAMMA (betainc's gammaPart sum is native's
// float sum of three lgammaf values); a root that is the graph's own output is
// left in binary64 and its store rounds it once to the storage type. The scope
// keeps each node's noContraction (body 0's materializedSum), as composePow's does.
Expr composeLgammaCore(ExprGraph& g, Expr x) {
  const size_t first = g.nodes().size();
  const Expr result = composeLgammaBody(g, x);
  for (size_t j = first; j < g.nodes().size(); ++j)
    g.setNodePolicy(Expr(&g, static_cast<int32_t>(j)), DataType::DOUBLE, g.nodes()[j].noContraction);
  return result;
}

Expr composeLgamma(ExprGraph& g, Expr x, Expr, int) { return composeLgammaCore(g, x); }

// diGammaScalar<T>'s "other positive" truncated asymptotic expansion
// (gammaMathFunc.h): exact coeffs[7] plus the x >= 1e16 "only log(x)"
// shortcut. Native picks 1e8 vs 1e16 by sizeof(T); this composition is
// dtype-oblivious (ExprGraph compositions get no per-dtype width signal),
// so it always uses the fp64 threshold 1e16 -- for fp32 inputs the extra few
// polynomial terms evaluated between 1e8 and 1e16 contribute far below
// fp32's ~1e-7 relative precision (each term is O(1/x^2) <= 1e-16), so the
// result is unchanged to the last representable fp32 bit; this is a stated,
// bounded, dtype-driven deviation from native's own branch point, not a
// numerical approximation of the series itself.
Expr composeDigammaAsymptotic(ExprGraph& g, Expr x) {
  constexpr auto coeffs = math::kernel::digammaCoefficients<double>();
  const Expr x2Inv = g.c(1.0) / (x * x);
  Expr poly = g.c(0.0);
  for (int i = 6; i >= 0; --i) poly = (poly + g.c(coeffs[i])) * x2Inv;
  const Expr series = poly + log(x) - g.c(0.5) / x;
  return select(x >= g.c(1e16), log(x), series);
}

// diGammaScalar<T>'s x < 5 recurrence, psi(x) = psi(x+1) - 1/x
// (gammaMathFunc.h). For any x > 0 the recursion depth to reach x + k >= 5 is
// bounded by ceil(5 - x) < 5, so a fixed 5-level C++-recursion (graph-build
// time, not runtime) always reaches the x >= 5 base case; depth == 5 forces
// the asymptotic base case directly, matching the mathematical bound exactly
// rather than approximating it.
Expr composeDigammaPositive(ExprGraph& g, Expr x, int depth) {
  const Expr asymp = composeDigammaAsymptotic(g, x);
  if (depth >= 5) return asymp;
  const Expr recursed = composeDigammaPositive(g, x + 1.0, depth + 1) - g.c(1.0) / x;
  return select(x >= g.c(5.0), asymp, recursed);
}

// diGammaScalar<T>'s positive-domain special cases (gammaMathFunc.h): the
// integer closed form psi(n) = -EulerGamma + sum_{k=1}^{n-1} 1/k and the
// half-integer closed form psi(n+0.5) = -EulerGamma - 2*ln2 + sum_{k=1}^{n}
// 2/(2k-1), both capped at xInt <= 20 (so the sum never runs more than 19/20
// masked terms, a fixed unroll with select(k < xInt, term, 0) exactly
// mirroring native's own "only for n <= 20" cap), else the general recursive
// path. Nested SELECT only (no boolean AND/OR primitive assumed available
// on every lane), but reproduces native's exact if/else-if priority: integer
// first, half-integer second, general recursion/asymptotic last.
Expr composeDigammaPositiveWithSpecialCases(ExprGraph& g, Expr x) {
  constexpr double eulerGamma = math::kernel::kNegativeEulerGamma;
  const Expr xInt = floor(x);
  const Expr isInt = eq(x, xInt);
  const Expr intLE20 = xInt <= g.c(20.0);
  const Expr frac = x - xInt;
  const Expr isHalf = eq(frac, g.c(0.5));

  Expr intSum = g.c(eulerGamma);
  for (int k = 1; k <= 19; ++k)
    intSum = intSum + select(g.c(static_cast<double>(k)) < xInt, g.c(1.0) / g.c(static_cast<double>(k)), g.c(0.0));

  Expr halfSum = g.c(eulerGamma) - g.c(2.0) * log(g.c(2.0));
  for (int k = 1; k <= 20; ++k)
    halfSum = halfSum + select(g.c(static_cast<double>(k)) <= xInt,
                                g.c(2.0) / (g.c(2.0) * g.c(static_cast<double>(k)) - g.c(1.0)), g.c(0.0));

  const Expr positiveGeneral = composeDigammaPositive(g, x, 0);
  const Expr intBranch = select(intLE20, intSum, positiveGeneral);
  const Expr halfBranch = select(intLE20, halfSum, positiveGeneral);
  return select(isInt, intBranch, select(isHalf, halfBranch, positiveGeneral));
}

// diGammaScalar<T> (gammaMathFunc.h), full function over all real x: x <= 0
// is either +infinity (exact integer, including 0) or one reflection
// (psi(x) = psi(1-x) - pi*cot(pi*x), with cot built as cos/... no -- native
// uses pi / tan(pi*x) directly) into the x > 0 path (1 - x > 0 whenever
// x <= 0, so no further recursion); x > 0 goes through the special-cases
// helper above. isInt here uses floor(x) == x, which (unlike native's
// truncation-toward-zero (int)x cast) is exact for integer-ness testing at
// every sign -- floor(x) == x iff x is an exact integer regardless of sign,
// the only property this check needs.
Expr composeDigammaCore(ExprGraph& g, Expr x) {
  // `x - x` is exactly 0 for every finite x, but NaN for x = NaN and for
  // x = +-infinity (inf - inf is NaN by IEEE 754), so `eq(x - x, 0)` is a
  // finiteness test built only from primitives already used elsewhere in
  // this same composition (the same self-difference idiom KernelSpecOpTable.cpp's
  // isFinite/isInfinite use, replicated locally here since those are file-local
  // to that table and not declared for cross-file reuse). isIntAny must exclude
  // non-finite x: floor(x) == x is trivially true for both +infinity and
  // -infinity (floor of an infinity is that same infinity), which would
  // otherwise misroute both signs of infinity into the pole branch below.
  // gammaMathFunc.h's diGammaScalarAcc (the native reference) agrees: it now
  // requires sd_isfin(x) before treating x as a pole for exactly this reason.
  // The two infinities are NOT symmetric here: +infinity legitimately falls
  // through to the positive branch beyond this function (psi(x) ~ log(x)
  // converges to +infinity, correctly handled by composeDigammaPositiveWithSpecialCases'
  // own x >= 1e8-style asymptote), whereas -infinity falls into the `reflected`
  // branch below exactly like native's reflection formula, whose
  // tan(pi * -infinity) term is NaN by the same libm convention native relies
  // on -- digamma has no limit as x -> -infinity (it oscillates through
  // infinitely many poles), so NaN is the mathematically correct answer there,
  // not a defect to paper over.
  const Expr isFiniteX = eq(x - x, g.c(0.0));
  const Expr isIntAny = logicalAnd(eq(x, floor(x)), isFiniteX);
  // gammaMathFunc.h's infOrMax<T>() pole value, made NaN-safe by construction
  // (see below) rather than a bare NaN-independent constant.
  const Expr infinityBase = g.c(1.0) / g.c(0.0);
  // `infinityBase + (x - x)` is `infinityBase` unchanged for every finite x
  // (x - x is exactly 0), but becomes NaN whenever x itself is NaN (NaN - NaN
  // is NaN, and infinity + NaN is NaN), so the pole branch carries a NaN
  // element through arithmetic alone rather than through the comparisons
  // above.
  const Expr infinity = infinityBase + (x - x);
  // native's reflection (diGammaScalarAcc<AccT>, gammaMathFunc.h) is
  // `psi(1 - x) - pi / sd_tan<AccT, AccT>(pi * x)` with pi = static_cast<AccT>(M_PI):
  // the product, tan, the quotient and the difference all evaluate in AccT --
  // float for HALF/BFLOAT16/FLOAT, double for DOUBLE (AggregateType<T>) --
  // which is this body's compute type (KernelComputeType::NATIVE_FLOAT). The
  // nodes below therefore carry no precision policy of their own, and every
  // lane, f32-only ones included, composes the reflection. Native rounds
  // nothing to the storage type T here, and applies no argument reduction
  // (unlike composeLgammaCore's composeSinPiReduced).
  const Expr pi = g.c(kPiF64);
  const Expr piCotTerm = pi / g.unary(ExprOp::TAN, pi * x);
  const Expr reflected = composeDigammaPositiveWithSpecialCases(g, g.c(1.0) - x) - piCotTerm;
  const Expr nonPositiveResult = select(isIntAny, infinity, reflected);
  const Expr positiveResult = composeDigammaPositiveWithSpecialCases(g, x);
  return select(x <= g.c(0.0), nonPositiveResult, positiveResult);
}

Expr composeDigamma(ExprGraph& g, Expr x, Expr, int) { return composeDigammaCore(g, x); }

// zetaScalar<T>(x, q) (zeta.h), Euler-Maclaurin summation for the Hurwitz
// zeta function. First loop: for q > 0 the "i < 9 || a <= 9.0" while
// condition always runs at least 9 times (i < 9 alone keeps it true) and
// a = q + i exceeds 9 once i reaches 9 for any q > 0, so the loop body runs
// exactly 9 times unless the |b/s| < machep convergence check returns early
// -- ported as a fixed 9-term unroll with select-based freeze-on-converge
// masking (`stillOpen`) so a value that converged at term k keeps exactly
// that term's s for the remaining terms, the same early-return semantics as
// native, not an unconditional 9-term sum. Second loop: the tail correction
// is only valid (and only applied by native) when the first loop never
// converged, and is itself another fixed-12-term masked-freeze unroll over
// the exact coeffZeta Bernoulli-derived constants, continuing the same
// stillOpen flag (so a tail-loop convergence also freezes immediately, and
// a value that converged inside the first loop never receives the tail
// correction at all, matching native's early `return s` before the tail
// block is ever reached).
Expr composeZeta(ExprGraph& g, Expr zx, Expr zq) {
  constexpr auto coeffZeta = math::kernel::kZetaCoefficients;
  constexpr double machep = math::kernel::kZetaMachep;

  Expr s = g.binary(ExprOp::POW, zq, -zx);
  Expr a = zq;
  Expr stillOpen = eq(g.c(0.0), g.c(0.0));  // always-true seed boolean
  Expr lastB = Expr();
  Expr lastA = Expr();
  for (int i = 1; i <= 9; ++i) {
    a = a + 1.0;
    const Expr b = g.binary(ExprOp::POW, a, -zx);
    const Expr tentative = s + b;
    const Expr convergeNow = abs(b / tentative) < g.c(machep);
    s = select(stillOpen, tentative, s);
    stillOpen = logicalAnd(stillOpen, logicalNot(convergeNow));
    lastB = b;
    lastA = a;
  }

  // Tail-seed correction (native: `s += b * (w / (x - 1) - 0.5);` with
  // w = a, both from the end of the first loop), applied only while the
  // freeze flag is still open.
  const Expr tailSeed = lastB * (lastA / (zx - 1.0) - 0.5);
  s = select(stillOpen, s + tailSeed, s);

  Expr aAcc = g.c(1.0);
  Expr bAcc = lastB;
  Expr k = g.c(0.0);
  const Expr w = lastA;
  for (int i = 0; i < 12; ++i) {
    aAcc = aAcc * (zx + k);
    bAcc = bAcc / w;
    const Expr t = aAcc * bAcc / g.c(coeffZeta[i]);
    const Expr tentative = s + t;
    const Expr convergeNow = abs(t / tentative) < g.c(machep);
    s = select(stillOpen, tentative, s);
    stillOpen = logicalAnd(stillOpen, logicalNot(convergeNow));
    k = k + 1.0;
    aAcc = aAcc * (zx + k);
    bAcc = bAcc / w;
    k = k + 1.0;
  }
  return s;
}

// polyGammaScalar (gammaMathFunc.h): polygamma(n, x) = (-1)^(n+1) * n! *
// zeta(n+1, x) for an integer order n >= 1, digamma for n == 0 and NaN for
// a fractional order. n is read from the first operand exactly as the
// legacy broadcast IGamma-style (a, x) argument order POLYGAMMA documents
// (KernelExpr.h). n! for the n this op is ever called with (small, named
// polygamma orders) is built as a plain multiply-unroll up to a safe fixed
// cap; sign is (-1)^(n+1) via a parity select on n - 2*floor(n/2).
Expr composePolygamma(ExprGraph& g, Expr n, Expr x, int) {
  const Expr z = composeZeta(g, n + 1.0, x);
  Expr factorial = g.c(1.0);
  Expr term = g.c(1.0);
  for (int k = 1; k <= 32; ++k) {
    term = select(g.c(static_cast<double>(k)) <= n, term * g.c(static_cast<double>(k)), term);
    factorial = term;
  }
  const Expr half = n * 0.5;
  const Expr parityOdd = ne(half, floor(half));  // n odd => (-1)^(n+1) = +1; n even => -1
  const Expr sign = select(parityOdd, g.c(1.0), g.c(-1.0));
  // n == 0's digamma value: a DIGAMMA token, not a direct composeDigammaCore
  // call -- exprComposition(DIGAMMA) is composeDigamma(g,x,_,_){ return
  // composeDigammaCore(g,x); }, the same call with the same (ignored) y/width
  // discarded, so a lane that also composes DIGAMMA reaches the identical
  // arithmetic through this token that a direct call built here before
  // (composeExprGraphToFixpoint expands it, since every current
  // POLYGAMMA-composing lane -- TPU/MLX/Triton/Ptx/Nvrtc -- also composes
  // DIGAMMA; ExprLaneTable::seal()'s cycle check proves that reach is a DAG,
  // never a cycle back into POLYGAMMA).
  const Expr integerOrder = select(eq(n, g.c(0.0)), g.unary(ExprOp::DIGAMMA, x), sign * factorial * z);
  return select(ne(n, floor(n)), g.c(0.0) / g.c(0.0), integerOrder);
}

// IGAMMA/IGAMMAC shared helpers (templatemath.h igamma_detail), built on the
// shared BOUNDED_LOOP construct (KernelExpr.h) instead of a fixed unroll:
// native's series()/continuedFraction() cap at 2000 iterations but converge
// data-dependently (inputs near x ~ a can need hundreds of terms), so no
// small fixed unroll reproduces native for every input -- see KernelExpr.h's
// ExprOp::BOUNDED_LOOP doc comment. Every carried value freezes via the same
// select(stillOpen, next, current) idiom composeZeta/composeDigammaCore use,
// at loop-body scale instead of a fixed C++-unrolled one: each element keeps
// iterating until its own convergence test fires, matching native's break
// bit-for-bit, and a lane's real hardware/IR loop exits once every element's
// stillOpen is false or the cap is reached.
constexpr double kIgammaEpsilon = 2.220446049250313e-16;
constexpr double kIgammaLogUnderflow = -709.782712893384;
constexpr double kIgammaBig = 4.503599627370496e15;
constexpr double kIgammaBigInverse = 2.22044604925031308085e-16;

// native: igamma_detail::prefactor -- exp(a*log(x) - x - logGamma), or 0
// when that exponent underflows (native's own -709.782712893384 guard) or is
// NaN. Both branches are always evaluated (exp() of a very negative or NaN
// argument is numerically safe -- underflow or NaN -- and simply discarded
// by select when the guard fires), the same "compute both, select"
// convention every other composition in this file uses. Native computes the
// whole prefactor in double, so every node here is binary64.
//
// `power` is a plain EXP node (exp(), KernelExpr.h), not a direct call into
// exprComposition(ExprOp::EXP)/expCore: a lane with its own EXP primitive
// (CPU-MLIR/Triton/NVRTC's libm/libdevice/CUDA exp -- exprMathFunction's MAP
// entry) now evaluates this prefactor's exponential exactly as native's own
// sd_exp (glibc exp()) does, instead of unconditionally through the portable
// Cody-Waite polynomial every compiled lane's igamma/igammac previously used
// regardless of whether it had a real exp primitive -- the root cause of
// igamma/igammac's sparse 1-2 ULP mismatches (ADR-0141, r9d). A lane without
// an EXP primitive still EXPANDs this node through composeExpCodyWaite
// exactly as before. MLX's GPU-classified table, the one lane that does NOT
// map EXP to a primitive (a top-level exp is a native whole-slot row there),
// composes IGAMMA/IGAMMAC and so reaches this node through EXPAND's
// Cody-Waite fallback; its CPU-classified table maps EXP to libm and supplies
// IGAMMA/IGAMMAC as native regions (MlxKernelExprLane.cpp). No lane reaches
// this EXP node without either a real primitive or EXPAND's own Cody-Waite
// fallback. The retag loop below still forces every node
// this composition builds, this one included, to computeType DOUBLE.
Expr composeIgammaPrefactor(ExprGraph& g, Expr a, Expr x, Expr logGamma) {
  const size_t first = g.nodes().size();
  const Expr logTerm = a * log(x) - x - logGamma;
  const Expr underflows = logTerm < g.c(kIgammaLogUnderflow);
  const Expr isNan = ne(logTerm, logTerm);
  const Expr power = exp(logTerm);
  const Expr result = select(logicalOr(underflows, isNan), g.c(0.0), power);
  for (size_t j = first; j < g.nodes().size(); ++j)
    g.setNodePolicy(Expr(&g, static_cast<int32_t>(j)), DataType::DOUBLE, g.nodes()[j].noContraction);
  return result;
}

// native: igamma_detail::series. Caller (composeIgamma/composeIgammac via
// lower()/upper()) already excludes a<=0/x<0/NaN before this value can reach
// the final result; this still computes unconditionally (every branch in
// this DSL does) on whatever a/x it is given, same as native's helper would
// if called directly. Carried slots (loopCarried order): 0 r, 1 term, 2 sum,
// 3 x (passthrough -- the loop body is its own ExprGraph and cannot
// reference the outer graph's `x` Expr directly), 4 stillOpen.
Expr composeIgammaSeries(ExprGraph& g, Expr a, Expr x) {
  // logGamma(a+1): an LGAMMA token, not a direct composeLgammaCore call --
  // exprComposition(LGAMMA) is composeLgamma(g,x,_,_){ return
  // composeLgammaCore(g,x); }, the identical call
  // this token reaches via composeExprGraphToFixpoint (every current
  // IGAMMA/IGAMMAC-composing lane -- Triton/Ptx/Nvrtc -- also composes
  // LGAMMA in the same table; ExprLaneTable::seal()'s cycle check proves
  // that reach is a DAG).
  // native's sd_lgamma<double, double>(a + 1.0) (templatemath.h): the token is binary64 whatever scope the IGAMMA
  // node itself carries, so the prefactor reads it unnarrowed (composeExprGraphWith narrows an unscoped interior
  // composition to the walk's compute).
  Expr logGamma = g.unary(ExprOp::LGAMMA, a + 1.0);
  g.setNodePolicy(logGamma, DataType::DOUBLE, false);
  const Expr scale = composeIgammaPrefactor(g, a, x, logGamma);
  ExprGraph b;
  const Expr r = b.loopCarried(0);
  const Expr term = b.loopCarried(1);
  const Expr sum = b.loopCarried(2);
  const Expr bx = b.loopCarried(3);
  const Expr stillOpen = b.loopCarried(4, /*isBoolean=*/true);
  const Expr rNext = r + b.c(1.0);
  // native: `term *= x / r;` divides x/r to a double FIRST, then multiplies
  // by term -- term * (x / r), not (term * x) / r. Those two groupings are
  // not bit-identical in binary64 (the division's rounding happens against
  // a different operand pair), so the parenthesization must mirror native's
  // compound-assignment RHS exactly rather than the left-to-right `a * b / c`
  // grouping plain C++ operator precedence would otherwise give this line.
  const Expr termNext = term * (bx / rNext);
  const Expr sumNext = sum + termNext;
  const Expr convergeNow = termNext <= b.c(kIgammaEpsilon) * sumNext;
  const Expr rOut = select(stillOpen, rNext, r);
  const Expr termOut = select(stillOpen, termNext, term);
  const Expr sumOut = select(stillOpen, sumNext, sum);
  const Expr stillOpenOut = logicalAnd(stillOpen, logicalNot(convergeNow));
  b.setRoot(rOut);
  b.addOutput(termOut);
  b.addOutput(sumOut);
  b.addOutput(bx);
  b.addOutput(stillOpenOut);
  b.addOutput(stillOpenOut);  // trailing boolean continue flag (BOUNDED_LOOP contract)
  const Expr alwaysTrue = eq(g.c(0.0), g.c(0.0));
  // a/x are the composition's own (pre-existing) parameters: every other use
  // of either in this file flows through a fresh arithmetic node first (e.g.
  // composeIgammaPrefactor's `a + 1.0`), which composeExprGraph's node-policy
  // retag (KernelExprMath.cpp's composeExprGraph, [first, size) loop) tags
  // computeType DOUBLE and whose own emission (TritonKernelExprLane.cpp's
  // emitNodePolicy, mirrored by every other composing lane) then casts a/x
  // into before computing -- so their forced-f64 conversion always happens
  // through that fresh node, never by mutating a/x's own (shared, un-tagged)
  // policy in place. BOUNDED_LOOP's initial carried values have no such
  // intervening node: passed bare, a/x keep whatever ambient width is active
  // at this call (f32 for a non-DOUBLE storage row), while the loop body
  // below computes its "next" carried values under kexprBoundedLoop's forced
  // f64 scope -- an initial-vs-next type mismatch (MLIR's arith.select then
  // fails verification: {true_value, false_value, result} must share one
  // type) for every storage dtype except DOUBLE, where ambient already
  // happens to be f64. `* g.c(1.0)` is the same identity-multiply the ADR-
  // 0141 harness itself uses as a producer canary; unlike `+ 0.0`, it is also
  // exact for -0.0 (dead here since x<0 and x==0 already have their own
  // guards above, but mirrors native's "convert each input to double on its
  // own" doc comment above exactly rather than introducing a new identity
  // idiom).
  const Expr loop = g.boundedLoop(2000, {a * g.c(1.0), g.c(1.0), g.c(1.0), x * g.c(1.0), alwaysTrue}, std::move(b));
  const Expr finalSum = g.loopResult(loop, 2);
  return select(eq(scale, g.c(0.0)), g.c(0.0), finalSum * scale);
}

// native: igamma_detail::continuedFraction (Legendre's continued fraction).
// Carried slots: 0 c, 1 y, 2 z, 3 pkm2, 4 qkm2, 5 pkm1, 6 qkm1, 7 fraction,
// 8 stillOpen. native's own isinf(x) short-circuit is not reproduced as a
// separate check: with a > 0 already guaranteed by the caller (lower/upper
// return NaN for a<=0 before reaching this), `a*log(x) - x - logGamma` is
// NaN for x = +-inf (log(-inf) is NaN; a*log(+inf) - (+inf) is inf - inf =
// NaN), so composeIgammaPrefactor's own NaN guard already yields the same
// scale == 0 -> 0.0 result for every infinite x -- a provably equivalent
// final value, just reached through the shared guard instead of a second one.
Expr composeIgammaContinuedFraction(ExprGraph& g, Expr a, Expr x) {
  // logGamma(a): an LGAMMA token -- see composeIgammaSeries' identical note
  // just above for why this is bit-exact with the direct call it replaces
  // and why every lane reaching it composes LGAMMA safely (DAG, not a cycle).
  // native's sd_lgamma<double, double>(a): binary64 whatever the IGAMMAC/IGAMMA node's own scope (composeIgammaSeries).
  Expr logGamma = g.unary(ExprOp::LGAMMA, a);
  g.setNodePolicy(logGamma, DataType::DOUBLE, false);
  const Expr scale = composeIgammaPrefactor(g, a, x, logGamma);
  const Expr y0 = g.c(1.0) - a;
  const Expr z0 = x + y0 + g.c(1.0);
  const Expr pkm2_0 = g.c(1.0);
  // Same bare-parameter gap as composeIgammaSeries' `a`/`x` initial slots
  // above (see that function's doc comment): every other use of `x` here
  // (z0, pkm1_0, qkm1_0) flows through a fresh arithmetic node composeExprGraph
  // retags to computeType DOUBLE, but qkm2_0 passed `x` straight through as a
  // BOUNDED_LOOP initial carried value, typing that loop slot at ambient
  // width (f32 for a non-DOUBLE storage row) against the forced-f64 "next"
  // value the loop body computes for it every iteration -- the identical
  // arith.select type-mismatch.
  const Expr qkm2_0 = x * g.c(1.0);
  const Expr pkm1_0 = x + g.c(1.0);
  const Expr qkm1_0 = z0 * x;
  const Expr fraction0 = pkm1_0 / qkm1_0;
  const Expr alwaysTrue0 = eq(g.c(0.0), g.c(0.0));

  ExprGraph b;
  const Expr c = b.loopCarried(0);
  const Expr y = b.loopCarried(1);
  const Expr z = b.loopCarried(2);
  const Expr pkm2 = b.loopCarried(3);
  const Expr qkm2 = b.loopCarried(4);
  const Expr pkm1 = b.loopCarried(5);
  const Expr qkm1 = b.loopCarried(6);
  const Expr fraction = b.loopCarried(7);
  const Expr stillOpen = b.loopCarried(8, /*isBoolean=*/true);

  const Expr cNext = c + b.c(1.0);
  const Expr yNext = y + b.c(1.0);
  const Expr zNext = z + b.c(2.0);
  const Expr yc = yNext * cNext;
  // Each of pk/qk is a sum of two independent products. native
  // (templatemath.h's igamma_detail::continuedFraction) now states this
  // boundary explicitly via math::sd_add_materialized, and this composition
  // must state the identical boundary via kernelspec::materializedSum
  // (FmaSumContraction.h) so every contracting lane (Triton, NVRTC, PTX,
  // Vulkan) agrees with native instead of guessing which product a real
  // compiler would fuse into the subtract -- the same "cross" precedent
  // (KernelSpecOpTable.cpp's cross row, helpers/cross.h/cross.cu) uses for
  // its own two-product sums. materializedSum builds `left + right` and
  // marks the ADD noContraction; negating the second product first (the
  // same `a - b == a + (-b)` fold cross's rows use) keeps the sum a plain
  // ADD underneath.
  const Expr pk = materializedSum(pkm1 * zNext, -(pkm2 * yc));
  const Expr qk = materializedSum(qkm1 * zNext, -(qkm2 * yc));
  const Expr qkNonzero = ne(qk, b.c(0.0));
  const Expr fractionCandidate = select(qkNonzero, pk / qk, fraction);
  const Expr convergeNow =
      logicalAnd(qkNonzero, abs(fractionCandidate - fraction) <= b.c(kIgammaEpsilon) * abs(fractionCandidate));

  const Expr rescale = abs(pk) > b.c(kIgammaBig);
  const Expr pkm2Raw = pkm1;   // native's unconditional carry-forward, before rescale
  const Expr pkm1Raw = pk;
  const Expr qkm2Raw = qkm1;
  const Expr qkm1Raw = qk;
  const Expr pkm2Rescaled = select(rescale, pkm2Raw * b.c(kIgammaBigInverse), pkm2Raw);
  const Expr pkm1Rescaled = select(rescale, pkm1Raw * b.c(kIgammaBigInverse), pkm1Raw);
  const Expr qkm2Rescaled = select(rescale, qkm2Raw * b.c(kIgammaBigInverse), qkm2Raw);
  const Expr qkm1Rescaled = select(rescale, qkm1Raw * b.c(kIgammaBigInverse), qkm1Raw);

  const Expr cOut = select(stillOpen, cNext, c);
  const Expr yOut = select(stillOpen, yNext, y);
  const Expr zOut = select(stillOpen, zNext, z);
  const Expr pkm2Out = select(stillOpen, pkm2Rescaled, pkm2);
  const Expr qkm2Out = select(stillOpen, qkm2Rescaled, qkm2);
  const Expr pkm1Out = select(stillOpen, pkm1Rescaled, pkm1);
  const Expr qkm1Out = select(stillOpen, qkm1Rescaled, qkm1);
  const Expr fractionOut = select(stillOpen, fractionCandidate, fraction);
  const Expr stillOpenOut = logicalAnd(stillOpen, logicalNot(convergeNow));

  b.setRoot(cOut);
  b.addOutput(yOut);
  b.addOutput(zOut);
  b.addOutput(pkm2Out);
  b.addOutput(qkm2Out);
  b.addOutput(pkm1Out);
  b.addOutput(qkm1Out);
  b.addOutput(fractionOut);
  b.addOutput(stillOpenOut);
  b.addOutput(stillOpenOut);  // trailing boolean continue flag (BOUNDED_LOOP contract)

  const Expr loop = g.boundedLoop(
      2000, {g.c(0.0), y0, z0, pkm2_0, qkm2_0, pkm1_0, qkm1_0, fraction0, alwaysTrue0}, std::move(b));
  const Expr finalFraction = g.loopResult(loop, 7);
  return select(eq(scale, g.c(0.0)), g.c(0.0), finalFraction * scale);
}

// native: igamma_detail::lower / sd_igamma -- regularized lower incomplete
// gamma P(a, x). Guard precedence matches native's if/else-if chain exactly
// (outermost select = native's first-checked condition): x == 0 first, then
// the a<=0/x<0/NaN decline, then the series-vs-continued-fraction branch.
Expr composeIgamma(ExprGraph& g, Expr a, Expr x, int) {
  const Expr seriesResult = composeIgammaSeries(g, a, x);
  const Expr cfResult = composeIgammaContinuedFraction(g, a, x);
  const Expr nan = g.c(0.0) / g.c(0.0);
  const Expr invalid = logicalOr(logicalOr(x < g.c(0.0), a <= g.c(0.0)), logicalOr(ne(a, a), ne(x, x)));
  const Expr useCf = logicalAnd(x > g.c(1.0), x > a);
  const Expr branch = select(useCf, g.c(1.0) - cfResult, seriesResult);
  const Expr invalidOrBranch = select(invalid, nan, branch);
  return select(eq(x, g.c(0.0)), g.c(0.0), invalidOrBranch);
}

// native: igamma_detail::upper / sd_igammac -- regularized upper incomplete
// gamma Q(a, x) = 1 - P(a, x). Guard precedence matches native's chain:
// the a<=0/x<0/NaN decline first, then x == 0, then the branch.
Expr composeIgammac(ExprGraph& g, Expr a, Expr x, int) {
  const Expr seriesResult = composeIgammaSeries(g, a, x);
  const Expr cfResult = composeIgammaContinuedFraction(g, a, x);
  const Expr nan = g.c(0.0) / g.c(0.0);
  const Expr invalid = logicalOr(logicalOr(x < g.c(0.0), a <= g.c(0.0)), logicalOr(ne(a, a), ne(x, x)));
  const Expr useSeries = logicalOr(x < g.c(1.0), x < a);
  const Expr branch = select(useSeries, g.c(1.0) - seriesResult, cfResult);
  const Expr xZero = select(eq(x, g.c(0.0)), g.c(1.0), branch);
  return select(invalid, nan, xZero);
}

// ---------------------------------------------------------------------------
// Shared transcendental compositions: fdlibm's erf/erfc and the Cody-Waite
// exp, the one statement every lane (MLX, Vulkan binary32 and binary64)
// interprets. Every step below is ordinary ADD/SUB/MUL/DIV/
// SELECT/CMP/FLOOR arithmetic -- no bitcast, no integer reinterpretation --
// so any lane that already maps those primitives (every lane does) can
// interpret the expansion without a lane-specific escape hatch.
// ---------------------------------------------------------------------------

// Ascending (lowest-degree-first) Horner, mirroring VulkanF64Math.cpp's
// hornerLowestFirst convention: c[0] + c[1] z + c[2] z^2 + ...
Expr hornerLowFirst(ExprGraph& g, Expr z, const double* c, int n) {
  Expr acc = g.c(c[n - 1]);
  for (int i = n - 2; i >= 0; --i) acc = acc * z + g.c(c[i]);
  return acc;
}

// Exact IEEE-754 construction of 2^e for an integer-valued float e, with no
// bitcast: e is peeled one low-order "binary digit" at a time via floor/mod
// arithmetic (never a bit shift), each digit toggling in one more squared
// power of two. Every multiply here is between two values that are each
// already an exact power of two, so IEEE-754 multiplication rounds with
// zero error at every step, including into the subnormal range: the
// mathematical product 2^e is either itself exactly representable (normal
// or subnormal) or overflows/underflows exactly where the real result would.
// `steps` must be large enough that 2^(2^(steps-1)) does not itself overflow
// the caller's compute type -- callers choose it from their own pre-clamped
// exponent range (see expCore below), never from an unbounded e.
Expr pow2FromExponent(ExprGraph& g, Expr e, int steps) {
  const Expr isNegative = e < g.c(0.0);
  Expr magnitude = select(isNegative, -e, e);
  Expr result = g.c(1.0);
  Expr base = g.c(2.0);
  for (int i = 0; i < steps; ++i) {
    const Expr half = floor(magnitude * 0.5);
    const Expr lowBit = magnitude - half * 2.0;
    result = select(eq(lowBit, g.c(1.0)), result * base, result);
    magnitude = half;
    if (i + 1 < steps) base = base * base;
  }
  return select(isNegative, g.c(1.0) / result, result);
}

// glibc 2.35 sysdeps/ieee754/flt-32/e_expf.c constants, each as a sum of exact binary32 pieces (an Expr constant
// is rounded to the lane's compute type, so every value here is itself a binary32): N = 32, InvLn2N =
// 0x1.71547652b82fep0 * N, the polynomial C[2] = 0x1.62e42ff0c52d6p-1 / N, C[1] = 0x1.ebfce50fac1f3p-3 / N^2 and
// C[0] = 0x1.c6af84b912394p-5 / N^3, and __exp2f_data.tab's 2^(i/32) rounded to binary64 (three pieces each).
constexpr double kExpL[3] = {46.166240692138672, 6.1630817072000355e-07, -1.4210854715202004e-14};
constexpr double kExpC2[3] = {0.021660849452018738, -5.5405603716085494e-11, 0};  // exact in two pieces
constexpr double kExpC1[2] = {0.00023459810472559184, -6.8305226925968743e-12};   // 2^-48 relative
constexpr double kExpC0[2] = {1.6938358839979628e-06, 4.1094057545926557e-14};    // 2^-48 relative
constexpr double kExpTable[32][3] = {
    {1, 0, 0},
    {1.0218971967697144, -4.811559861650494e-08, 8.8817841970012523e-16},
    {1.0442737340927124, 4.8334701574503924e-08, -2.2204460492503131e-16},
    {1.0671404600143433, -5.9337519786595294e-08, 2.2204460492503131e-16},
    {1.0905077457427979, -1.3077539939843064e-08, -2.2204460492503131e-16},
    {1.1143867969512939, -5.4355400180838842e-08, -1.3322676295501878e-15},
    {1.1387885808944702, 5.3862223126088793e-08, -1.7763568394002505e-15},
    {1.1637248992919922, -4.051441493402308e-08, 2.2204460492503131e-16},
    {1.1892070770263672, 3.7976352729174323e-08, 1.1102230246251565e-15},
    {1.2152473926544189, -3.2673948879846648e-08, -1.1102230246251565e-15},
    {1.2418577671051025, 4.4968381018861692e-08, 4.4408920985006262e-16},
    {1.2690509557723999, 1.4193333175427369e-09, 0},
    {1.2968395948410034, -4.0189995331729733e-08, 1.5543122344752192e-15},
    {1.3252366781234741, -3.4963733241966111e-08, 4.4408920985006262e-16},
    {1.3542555570602417, -1.0123349269974824e-08, 2.2204460492503131e-16},
    {1.3839099407196045, -5.8755773579832749e-08, 1.1102230246251565e-15},
    {1.4142135381698608, 2.4203234971764687e-08, -6.6613381477509392e-16},
    {1.4451807737350464, 3.3241999375377418e-08, 8.8817841970012523e-16},
    {1.4768261909484863, -4.5008988536210381e-08, 1.5543122344752192e-15},
    {1.5091644525527954, -2.4959373234878512e-08, 6.6613381477509392e-16},
    {1.5422108173370361, 8.0709048333460487e-09, -2.2204460492503131e-16},
    {1.5759809017181396, -5.6610254262068338e-08, 1.1102230246251565e-15},
    {1.6104903221130371, 9.8362171740973281e-09, 0},
    {1.6457555294036865, -5.1249720911528129e-08, -6.6613381477509392e-16},
    {1.6817928552627563, -2.4755326677450284e-08, -6.6613381477509392e-16},
    {1.7186193466186523, -4.8496175963919086e-08, 1.5543122344752192e-15},
    {1.7562521696090698, -9.2357703707079963e-09, 0},
    {1.7947090864181519, -1.141504490931311e-08, 2.2204460492503131e-16},
    {1.8340080976486206, -1.1239277952768134e-08, -2.2204460492503131e-16},
    {1.8741676807403564, -4.6630056260710262e-08, -2.2204460492503131e-16},
    {1.9152065515518188, 9.845328108326612e-09, 4.4408920985006262e-16},
    {1.9571441411972046, -1.7021804410433106e-08, 0}};

struct Exp32Pair {
  Expr hi, lo;
};

// Knuth TwoSum: a + b == hi + lo exactly. No products, so contraction cannot change it.
Exp32Pair exp32TwoSum(Expr a, Expr b) {
  const Expr s = a + b;
  const Expr bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}

// Veltkamp split of a binary32 value (2^12 + 1): a == hi + lo exactly, both 12-bit.
Exp32Pair exp32Split(ExprGraph& g, Expr a) {
  const Expr c = a * g.c(4097.0);
  const Expr hi = c - (c - a);
  return {hi, a - hi};
}

// Dekker TwoProduct: a * b == hi + lo exactly (no FMA), given both operands' Veltkamp splits.
Exp32Pair exp32TwoProd(Expr a, const Exp32Pair& as, Expr b, const Exp32Pair& bs) {
  const Expr p = a * b;
  return {p, (((as.hi * bs.hi - p) + as.hi * bs.lo) + as.lo * bs.hi) + as.lo * bs.lo};
}

// Exact multiset sum of `terms` (descending magnitude) as `outputs` leading components: each pass is a Knuth
// VecSum (error-free), so hi + lo + ... equals the true sum up to the dropped residual of the last pass.
std::vector<Expr> exp32Distill(std::vector<Expr> terms, size_t outputs) {
  std::vector<Expr> out;
  for (size_t pass = 0; pass < outputs; ++pass) {
    for (size_t i = terms.size() - 1; i > pass; --i) {
      const Exp32Pair s = exp32TwoSum(terms[i - 1], terms[i]);
      terms[i - 1] = s.hi;
      terms[i] = s.lo;
    }
    out.push_back(terms[pass]);
  }
  return out;
}

// exp(x) for binary32 storage, bit-identical to glibc 2.35's expf (sysdeps/ieee754/flt-32/e_expf.c, the FMA
// build this host and every x86-64 AVX2 machine runs): z = x * InvLn2N where N = 32, n = rint(z), r = z - n
// (both from the exact product, since the compiled kd/r contract the multiply), then
//   y = (1 + C2 r + r^2 (C1 + C0 r)) * 2^(n/32), y rounded to binary64 and then to binary32.
// Every quantity below is an exact float-float (or float-float-float) expansion, so the value before glibc's
// own final binary64 rounding is exact to ~2^-58 relative; the tie rule at the end replays that binary64
// rounding (RN53 then RN24) and the subnormal branch replays the single rounding into the subnormal grid.
// `lo` is an optional tail added to the argument (z gains lo * InvLn2N); `extraScale` shifts the exponent.
// Proven by exhaustive float emulation of this exact node sequence: 0 mismatches against expf over all
// 2,242,117,634 floats in [-110, 100]. (The former Cody-Waite/Taylor body differed on 0.81% of them, 45,426 by
// more than 1 ulp.) Only ADD/SUB/MUL/DIV/NEG/SELECT/CMP(<, >, ==, !=)/FLOOR/RINT: no bitcast, no integer
// reinterpretation, no binary64 node, no FMA.
Expr expCore32(ExprGraph& g, Expr x, Expr lo, Expr extraScale) {
  const double lowerBound = -104.0;
  const double upperBound = 90.0;
  const Expr zero = g.c(0.0);
  const Expr one = g.c(1.0);
  const Expr negOne = g.c(-1.0);
  const Expr half = g.c(0.5);
  const Expr isNan = ne(x, x);
  const Expr clamped = select(x < g.c(lowerBound), g.c(lowerBound), select(x > g.c(upperBound), g.c(upperBound), x));

  // ---- reduction: P = clamped * InvLn2N as the exact sum ah + al + bh + bl + c -----------------------------
  const Expr l1 = g.c(kExpL[0]);
  const Expr l2 = g.c(kExpL[1]);
  const Expr l3 = g.c(kExpL[2]);
  const Exp32Pair xs = exp32Split(g, clamped);
  const Exp32Pair pa = exp32TwoProd(clamped, xs, l1, exp32Split(g, l1));
  const Exp32Pair pb = exp32TwoProd(clamped, xs, l2, exp32Split(g, l2));
  const Exp32Pair m1 = exp32TwoSum(pa.lo, pb.hi);
  const Exp32Pair q = exp32TwoSum(pa.hi, m1.hi);
  Expr lowAll = (m1.lo + pb.lo) + clamped * l3;
  if (lo.valid()) lowAll = lowAll + lo * l1;
  // n = rint(P): q.hi is P to float accuracy, so only an exact half-integer q.hi needs the tail's sign.
  const Expr ql = q.lo + lowAll;
  const Expr fl = floor(q.hi);
  const Expr tie = eq(q.hi - fl, half);
  const Expr n = select(tie, fl + select(ql > zero, one, zero), g.unary(ExprOp::RINT, q.hi));
  // r = P - n exactly as r1 + r2 + r3 (q.hi - n is exact).
  const Exp32Pair u1 = exp32TwoSum(q.hi - n, q.lo);
  const Exp32Pair u2 = exp32TwoSum(u1.lo, lowAll);
  const Expr r1 = u1.hi;
  const Expr r2 = u2.hi;
  const Expr r3 = u2.lo;

  // ---- w = C2 r + r^2 (C1 + C0 r) as three non-overlapping floats --------------------------------------------
  const Expr c2a = g.c(kExpC2[0]);
  const Expr c2b = g.c(kExpC2[1]);  // kExpC2[2] is exactly 0
  const Exp32Pair r1s = exp32Split(g, r1);
  const Exp32Pair r2s = exp32Split(g, r2);
  const Exp32Pair c2as = exp32Split(g, c2a);
  const Exp32Pair p11 = exp32TwoProd(r1, r1s, c2a, c2as);
  const Exp32Pair p12 = exp32TwoProd(r1, r1s, c2b, exp32Split(g, c2b));
  const Exp32Pair p21 = exp32TwoProd(r2, r2s, c2a, c2as);
  const Expr a1Tiny = ((p12.lo + p21.lo) + (r2 * c2b + r3 * c2a));
  const Exp32Pair sq = exp32TwoProd(r1, r1s, r1, r1s);
  const Expr r1r2 = r1 * r2;
  const Expr sqLo = sq.lo + (r1r2 + r1r2);
  const Expr c0a = g.c(kExpC0[0]);
  const Expr c0b = g.c(kExpC0[1]);
  const Exp32Pair wc = exp32TwoProd(r1, r1s, c0a, exp32Split(g, c0a));
  const Exp32Pair uu = exp32TwoSum(g.c(kExpC1[0]), wc.hi);
  const Expr uLo = ((uu.lo + g.c(kExpC1[1])) + wc.lo) + (r1 * c0b + r2 * c0a);
  const Exp32Pair a2 = exp32TwoProd(sq.hi, exp32Split(g, sq.hi), uu.hi, exp32Split(g, uu.hi));
  const Expr a2Mid = sq.hi * uLo + sqLo * uu.hi;
  const std::vector<Expr> w = exp32Distill({p11.hi, a2.hi, p11.lo, p12.hi, p21.hi, (a2.lo + a2Mid) + a1Tiny}, 3);

  // ---- table: 2^(i/32) as three binary32 pieces, i = n mod 32, m = floor(n / 32) -------------------------------
  const Expr m = floor(n * g.c(0.03125));
  const Expr idx = n - m * g.c(32.0);
  const Expr bit4 = idx > g.c(15.5);
  const Expr i3 = idx - select(bit4, g.c(16.0), zero);
  const Expr bit3 = i3 > g.c(7.5);
  const Expr i2 = i3 - select(bit3, g.c(8.0), zero);
  const Expr bit2 = i2 > g.c(3.5);
  const Expr i1 = i2 - select(bit2, g.c(4.0), zero);
  const Expr bit1 = i1 > g.c(1.5);
  const Expr i0 = i1 - select(bit1, g.c(2.0), zero);
  const Expr bit0 = i0 > half;
  const Expr bits[5] = {bit0, bit1, bit2, bit3, bit4};
  Expr tp[3];
  for (int piece = 0; piece < 3; ++piece) {
    std::vector<Expr> level;
    for (int i = 0; i < 32; ++i) level.push_back(g.c(kExpTable[i][piece]));
    for (int b = 0; b < 5; ++b) {
      std::vector<Expr> next;
      for (size_t j = 0; j < level.size(); j += 2) next.push_back(select(bits[b], level[j + 1], level[j]));
      level = next;
    }
    tp[piece] = level[0];
  }
  const Expr th = tp[0];
  const Expr tm = tp[1];
  const Expr tl = tp[2];

  // ---- M = T (1 + w) = th + R, R as a float-float (Rh, Rl) ---------------------------------------------------------
  const Exp32Pair ths = exp32Split(g, th);
  const Exp32Pair w0s = exp32Split(g, w[0]);
  const Exp32Pair q1 = exp32TwoProd(th, ths, w[0], w0s);
  const Exp32Pair q2 = exp32TwoProd(th, ths, w[1], exp32Split(g, w[1]));
  const Exp32Pair q3 = exp32TwoProd(tm, exp32Split(g, tm), w[0], w0s);
  const Expr lowR = tl + ((q2.lo + q3.lo) + ((th * w[2] + tm * w[1]) + tl * w[0]));
  const std::vector<Expr> rr = exp32Distill({q1.hi, tm, q1.lo, q2.hi, q3.hi, lowR}, 3);
  const Expr rl = rr[1] + rr[2];

  // ---- final rounding: RN24(RN53(th + Rh + Rl)) or, for a subnormal result, RNsub(RN53(...)) --------------------
  const Exp32Pair f = exp32TwoSum(th, rr[0]);
  const Expr f1 = f.hi;
  const Expr f2 = f.lo;
  const Expr ulp23 = g.c(1.0 / 8388608.0);
  const Expr ulp24 = g.c(1.0 / 16777216.0);
  const Expr below1 = f1 < one;
  const Expr dir = select(f2 > zero, one, select(f2 < zero, negOne, select(rl < zero, negOne, one)));
  const Expr ulpDir = select(below1, ulp24, select(eq(f1, one), select(dir < zero, ulp24, ulp23), ulp23));
  // Normal result: |delta| = |f2 + rl| against the binary24 half-ulp H, replaying the binary53 rounding of delta
  // (grid G = 2^-29 ulp, G/2 = ulpDir * 2^-30): D = H - |delta| decides f1, the tie (even), or the neighbour.
  const Expr hUlp = ulpDir * half;
  const Expr halfG = ulpDir * g.c(1.0 / 1073741824.0);
  const Expr dDelta = (hUlp - dir * f2) - dir * rl;
  const Expr f1n = f1 + dir * ulpDir;
  const Expr mant = f1 * select(below1, g.c(16777216.0), g.c(8388608.0));
  const Expr odd = (mant - floor(mant * half) * g.c(2.0)) > half;
  const Expr normal = select(dDelta < -halfG, f1n, select(dDelta > halfG, f1, select(odd, f1n, f1)));
  // Subnormal result: the target grid Q = 2^(-149 - kt) in M's scale (kt = m + extraScale); only a tie of f1 with
  // the Q grid can be decided by delta (nonzero once the binary53 rounding keeps it).
  const Expr kt = extraScale.valid() ? m + extraScale : m;
  const Expr qExp = g.c(-149.0) - kt;
  // Below -24 the grid is finer than any binary32 ulp of M, so the clamp (Q = 2^-24 never exceeds ulpDir) is exact.
  const Expr qSub = pow2FromExponent(g, select(qExp < g.c(-24.0), g.c(-24.0), qExp), 5);
  const Expr isSub = qSub > ulpDir;
  const Expr magic = qSub * g.c(8388608.0);
  const Expr snapped = (f1 + magic) - magic;
  const Expr gap = f1 - snapped;
  const Expr qHalf = qSub * half;
  const Expr tieQ = eq(select(gap < zero, -gap, gap), qHalf);
  const Expr delta = f2 + rl;
  const Expr nonzero = select(delta < zero, -delta, delta) > select(below1, g.c(1.0 / 18014398509481984.0), g.c(1.0 / 9007199254740992.0));
  const Expr subnormal = select(tieQ, select(nonzero, f1 + select(delta < zero, negOne, one) * qHalf, snapped), snapped);
  const Expr mantissa = select(isSub, subnormal, normal);

  // ---- scale by 2^kt in two exact power-of-two steps (the second may land in the subnormal grid) ------------
  const Expr k1 = floor(kt * half);
  const Expr k2 = kt - k1;
  const Expr result = (mantissa * pow2FromExponent(g, k1, 7)) * pow2FromExponent(g, k2, 7);
  const Expr bounded = select(x > g.c(upperBound), g.c(std::numeric_limits<double>::infinity()),
                              select(x < g.c(lowerBound), zero, result));
  return select(isNan, x, bounded);
}

// exp(x). Width 32 is expCore32 above: glibc's own expf evaluated in float-float arithmetic, so a compiled lane
// composing EXP returns exactly what native sd_exp's expf does. Width 64 is a Cody-Waite reduction by ln2 and a
// Taylor kernel on the reduced |r| <= ln2/2, then a two-factor power-of-two rescale -- the same structure as the
// formerly-separate VulkanF64Math.cpp expParts, generalized over the exponent range instead of a hand copy. x is
// pre-clamped to e_exp.c's exact bounds [kExpUnderflow, kExpOverflow] (|k| <= 1075, halves <= 538, 10 steps covers
// |half| < 1024) so the exponent k always stays within what pow2FromExponent's fixed step count safely covers. k
// is split in half (k1 = floor(k/2), k2 = k - k1) before scaling so neither pow2FromExponent call is asked to
// build a power of two anywhere near the full exponent's magnitude. The ln2 split and the degree-13 Taylor tail
// are fdlibm's e_exp.c values (VulkanF64Math.cpp's kLn2Hi/kLn2Lo/kTaylor13, "remainder below 5e-18 relative"
// there) -- a degree-7 tail is only accurate to float32, not float64.
// `lo` (default invalid/Expr(), meaning "no tail") and `extraScale` (default
// invalid/Expr(), meaning "no extra shift") subsume the two features the
// former lane-local f32 port (VulkanOpLowerings.cpp's now-deleted
// emitExpF32Core) had that this shared core otherwise lacked: `lo` is a tail
// far below ulp(x) added to the reduced argument before the Taylor kernel
// runs (width 32: to z = x * InvLn2N before n = rint(z), see expCore32), so a
// caller holding its argument as an unevaluated double-float sum
// (pow, the (float)M_E base SwishDerivative raises) keeps its bits;
// `extraScale` (an exact integer-valued constant, g.c(-1.0) in every known
// caller) shifts the integer exponent by one extra power of two before the
// k1/k2 split, halving the result before it can overflow (sinh/cosh, which
// stay finite up to ln(2 * FLT_MAX)). `extraScale` is an Expr (not a plain
// int) so it can be carried as an ordinary ExprGraph node: it is the second
// operand of ExprOp::EXP_SCALED (composeExpScaled below), the token
// composeSinhScalar/composeCoshScalar's narrow-width branches emit instead
// of calling expCore directly -- see EXP_SCALED's doc comment in
// KernelExpr.h. Shifting the *floating* k by extraScale here
// (kShifted = k + extraScale) is the exact equivalent of the old f32 port's
// integer `ki = k_int + extra` followed by an arithmetic shift: k is already
// RINT'd to an exact integer value, so the add is exact, and
// floor(kShifted * 0.5) agrees with an arithmetic right shift by one for
// every integer (both round toward -infinity) -- see pow2FromExponent's own
// doc comment for why the subsequent power-of-two construction needs no
// bitcast either, including for subnormal results.
Expr expCore(ExprGraph& g, Expr x, int width, Expr lo = Expr(), Expr extraScale = Expr()) {
  if (width < 64) return expCore32(g, x, lo, extraScale);
  // fdlibm's own underflow/overflow boundaries: beyond these the true result
  // is already exactly 0 or +inf, so clamping here never changes a reachable
  // result. (VulkanF64Math.cpp's kExpUnderflow / kExpOverflow.)
  const double lowerBound = -7.45133219101941108420e+02;
  const double upperBound = 7.09782712893383973096e+02;
  const int steps = 10;
  const Expr isNan = ne(x, x);
  const Expr clamped = select(x < g.c(lowerBound), g.c(lowerBound), select(x > g.c(upperBound), g.c(upperBound), x));
  const Expr k = g.unary(ExprOp::RINT, clamped * g.c(kLog2EF64));
  // ln2 split wide enough that k * kLn2HiF64 rounds with zero error for every
  // reachable |k| (KernelExprMath.h's kLn2HiF64/kLn2LoF64).
  const Expr rReduced = (clamped - k * g.c(kLn2HiF64)) - k * g.c(kLn2LoF64);
  const Expr r = lo.valid() ? rReduced + lo : rReduced;
  // p = 1 + r + tail is the Taylor series for e^r, degree 13 (tail =
  // r^2 (1/2! + r/3! + ... + r^11/13!)) -- kTaylor13 (KernelExprMath.h), ascending instead of
  // VulkanF64Math.cpp's kTaylor13's descending order.
  const Expr tail = (r * r) * hornerLowFirst(g, r, kTaylor13, 12);
  const Expr p = g.c(1.0) + (r + tail);
  const Expr kShifted = extraScale.valid() ? k + extraScale : k;
  const Expr k1 = floor(kShifted * 0.5);
  const Expr k2 = kShifted - k1;
  // 2^k reaches p in two exact steps, never as the one factor 2^k1 * 2^k2: that factor is 2^1024 (infinite) at
  // k = 1024, where p < 1 puts the result below the largest finite value, and 2^-1075 (zero) at k = -1075, where
  // p > 1 puts it above half the smallest subnormal. p * 2^k1 is exact (k1 lies in [-538, 512]); the second
  // product is the one rounding of p 2^k, into the subnormal range or up to the largest finite value as the value
  // says, the way expCore32 scales.
  const Expr scaled = (p * pow2FromExponent(g, k1, steps)) * pow2FromExponent(g, k2, steps);
  // The clamp only keeps k inside pow2FromExponent's range. These bounds are
  // fdlibm's exact thresholds, so the clamped value is still finite
  // (exp(o_threshold) ~ DBL_MAX) or the smallest subnormal: the arguments past
  // them are decided here, as e_exp.c does.
  const Expr bounded = select(x > g.c(upperBound), g.c(std::numeric_limits<double>::infinity()),
                              select(x < g.c(lowerBound), g.c(0.0), scaled));
  return select(isNan, x, bounded);
}

Expr composeExpCodyWaite(ExprGraph& g, Expr x, Expr, int width) { return expCore(g, x, width); }

// exprComposition(ExprOp::EXP_SCALED)'s registered composition: exp(x) *
// 2^scale as one fused expCore call, `scale` passed straight through as
// expCore's `extraScale` operand (no `lo` tail -- the narrow-sinh/cosh
// callers this token exists for never carry one; a caller needing both
// reaches expCore directly through composeExpWithTailAndScale below
// instead). This is ADR-0141's promoted primitive
// for the feature exprComposition(ExprOp::EXP)/composeExpCodyWaite
// deliberately does not expose (see EXP_SCALED's doc comment in
// KernelExpr.h): every composing lane gets it for free through
// ExprLaneTable::compose(EXP_SCALED), the same way ASINH/ACOSH/ATANH do,
// with no per-lane statement.
Expr composeExpScaled(ExprGraph& g, Expr x, Expr scale, int width) { return expCore(g, x, width, Expr(), scale); }

// Public bridge for the one feature expCore's dispatcher slot
// (exprComposition(ExprOp::EXP) / composeExpCodyWaite) deliberately does not
// expose: the lo-tail/extra-scale pair the former VulkanOpLowerings.cpp
// emitExpF32Core took directly. Declared in KernelExprMath.h next to
// composeFastExpReproducible -- not reachable through exprComposition (that
// slot stays plain Cody-Waite for every lane's EXP node; EXP_SCALED's own
// exprComposition slot above only carries the scale half of this, never a
// tail), a lane bridges this the same way VulkanF64Math.cpp's expF64
// bridges composeExpCodyWaite: build a tiny ExprGraph, setRoot() it,
// interpret with the generic MLIR bridge. `lo` may be an invalid/default
// Expr() for "no tail"; `extraScale` 0 means no extra shift (converted to
// expCore's invalid/default Expr() at the call below, so passing 0 here
// and omitting EXP_SCALED's `scale` operand reach the identical expCore
// call).
// fdlibm s_expm1.c's Q1 .. Q5, ascending behind R's leading 1: the rational
// kernel's coefficients for r1 = R(hxs). s_expm1f.c's binary32 port uses the
// same values rounded to float, which is what every 32-bit lane's constant
// rounding produces from these.
constexpr double kExpm1Q[6] = {1.0,
                               -3.33333333333331316428e-02,
                               1.58730158725481460165e-03,
                               -7.93650757867487942473e-05,
                               4.00821782732936239552e-06,
                               -2.01099218183624371326e-07};

// expm1 per fdlibm s_expm1.c / s_expm1f.c, after sd_expm1's own [-88, 88]
// clamp (templatemath.h) at every width. It reaches only ADD/SUB/MUL/DIV/
// NEG/SELECT/CMP/FLOOR -- no EXP, LOG or rounding node besides FLOOR -- so a
// lane that composes EXP composes EXPM1 too (seal()'s one-pass rule), and a
// narrow lane maps nothing beyond the arithmetic it already has plus FLOOR.
// k = floor(x / ln2 + 1/2), fdlibm's nearest-integer reduction up to the
// tie direction, and x - k ln2 = r + c with r the rounded reduced argument
// and c its rounding error (k ln2Hi is exact for every reachable k); the
// k == 0 / -1 / 1 cases and the far, near and mid rescales are
// fdlibm's own, with "add k to y's exponent" as a multiply by
// pow2FromExponent's exact 2^k (|k| <= 127 after the clamp, so 7 steps at
// both widths). fdlibm's near/mid split sits at k < 20 for binary64 and
// k < 23 for binary32, where 1 - 2^-k stops being exact in the high word /
// the float significand. The reduction reads -0 as +0, so a zero input is
// returned as itself, as expm1(+-0) = +-0.
Expr composeExpm1Fdlibm(ExprGraph& g, Expr x, Expr, int width) {
  const bool wide = width >= 64;
  const Expr isNan = ne(x, x);
  const Expr clamped = select(x > g.c(88.0), g.c(88.0), select(x < g.c(-88.0), g.c(-88.0), x));
  const Expr k = floor(clamped * g.c(kLog2EF64) + g.c(0.5));
  const Expr hi = clamped - k * g.c(wide ? kLn2HiF64 : kLn2HiF32);
  const Expr lo = k * g.c(wide ? kLn2LoF64 : kLn2LoF32);
  const Expr r = hi - lo;
  const Expr c = (hi - r) - lo;
  const Expr hfx = r * 0.5;
  const Expr hxs = r * hfx;
  const Expr r1 = hornerLowFirst(g, hxs, kExpm1Q, 6);
  const Expr t = g.c(3.0) - r1 * hfx;
  const Expr e = hxs * ((r1 - t) / (g.c(6.0) - r * t));
  // r*e and hxs are each their own product (hxs is the same already-
  // materialized MUL node reused from its own statement above), so this is
  // fdlibm's actual k==0 return `r-(e-hxs)` ambiguous two-product sum: real
  // C evaluates `r*e` and the already-rounded `hxs` separately, never an
  // FMA, matching materializedSum's contract (see FmaSumContraction.h /
  // ADR-0147's cross/igamma/updater sites for the identical shape).
  const Expr kZero = r - materializedSum(r * e, -hxs);
  const Expr ek = (r * (e - c) - c) - hxs;
  const Expr kMinusOne = g.c(0.5) * (r - ek) - g.c(0.5);
  const Expr kOne =
      select(r < g.c(-0.25), g.c(-2.0) * (ek - (r + g.c(0.5))), g.c(1.0) + g.c(2.0) * (r - ek));
  const Expr twoK = pow2FromExponent(g, k, 7);
  const Expr twoNegK = g.c(1.0) / twoK;
  const Expr far = (g.c(1.0) - (ek - r)) * twoK - g.c(1.0);
  const Expr nearScale = ((g.c(1.0) - twoNegK) - (ek - r)) * twoK;
  const Expr midScale = ((r - (ek + twoNegK)) + g.c(1.0)) * twoK;
  Expr result = select(k < g.c(wide ? 20.0 : 23.0), nearScale, midScale);
  result = select(k > g.c(56.0), far, result);
  result = select(k <= g.c(-2.0), far, result);
  result = select(eq(k, g.c(1.0)), kOne, result);
  result = select(eq(k, g.c(-1.0)), kMinusOne, result);
  result = select(eq(k, g.c(0.0)), kZero, result);
  result = select(eq(clamped, g.c(0.0)), clamped, result);
  return select(isNan, x, result);
}

// erf/erfc, fdlibm's s_erf.c / s_erff.c (every rational-fit coefficient
// below is shared verbatim between the float32 and float64 ports in
// fdlibm itself -- only the two interval-split thresholds and the small-
// |x| subnormal-safety shortcut differ by width, exactly as the
// now-deleted lane-local copies in MlxKernelExprLane.cpp, the Vulkan f32
// expr lane (emitErfF32) and VulkanF64Math.cpp (erfValue/erfcValue) did.
// z keeps only a width-appropriate number of significant bits of |x| so
// that z*z and z*z + 0.5625 are exact; VulkanF64Math.cpp already did this
// via an arithmetic floor-to-a-grid (not a bitmask), so that technique is
// reused here for both widths instead of the f32 ports' bitmask trick.
struct ErfPolyTable {
  double pp[5];
  double qq[6];
  double pa[7];
  double qa[7];
  double ra[8];
  double sa[9];
  double rb[8];  // last element is 0.0 padding, matching ra's degree
  double sb[9];  // last element is 0.0 padding, matching sa's degree
  double erx;
  double splitErf;
  double splitErfc;
  double gridScale;
  double tailLimit;
  // > 0 (float32 only): z keeps this many explicit mantissa bits of |x| in its own binade, and
  // the tail is exp(-z^2 - 0.5625) * exp((z - |x|)(z + |x|) + R/S) / |x| as two exps -- glibc's
  // s_erff.c exactly (erff masks with 0xfffff000 = 11 bits, erfcf with 0xffffe000 = 10 bits).
  // Measured against glibc 2.35 over every float in [1.25, 28): 0 differing results for erff and
  // for erfcf of either sign, where the fixed 2^-7 grid with one exp of the summed exponent
  // differed on 82% of them (1-2 ulp). 0 (float64): the fixed gridScale grid and one exp.
  int erfZBits;
  int erfcZBits;
};

const ErfPolyTable& erfPolyTable(int width) {
  // fdlibm's s_erf.c / s_erff.c share this rational approximation's
  // coefficients bit-for-bit between float32 and float64; only the split
  // thresholds below (and the tiny-|x| handling in composeErfFdlibm) move.
  static const ErfPolyTable kTable64 = {
      {1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
       -5.77027029648944159157e-03, -2.37630166566501626084e-05},
      {1.0, 3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
       1.32494738004321644526e-04, -3.96022827877536812320e-06},
      {-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
       3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
       -2.16637559486879084300e-03},
      {1.0, 1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
       1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02},
      {-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
       -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
       -8.12874355063065934246e+01, -9.81432934416914548592e+00},
      {1.0, 1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
       6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
       6.57024977031928170135e+00, -6.04244152148580987438e-02},
      {-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
       -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
       -4.83519191608651397019e+02, 0.0},
      {1.0, 3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
       3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
       -2.24409524465858183362e+01, 0.0},
      8.45062911510467529297e-01,
      2.8571434020996094,
      2.8571414947509766,
      1048576.0,  // 2^20
      28.0,
      0,
      0};
  static const ErfPolyTable kTable32 = [] {
    ErfPolyTable t = kTable64;
    // f32's split threshold (fdlibm's s_erff.c): the one float32 value
    // nearest 1 / 0.35, shared by both the erf and erfc tails there.
    t.splitErf = 2.857142925262451;
    t.splitErfc = 2.857142925262451;
    t.erfZBits = 11;   // s_erff.c erff: ix & 0xfffff000
    t.erfcZBits = 10;  // s_erff.c erfcf: ix & 0xffffe000
    return t;
  }();
  return width >= 64 ? kTable64 : kTable32;
}

// P(x^2) / Q(x^2) for |x| < 0.84375.
Expr erfSmallRatio(ExprGraph& g, const ErfPolyTable& t, Expr z) {
  return hornerLowFirst(g, z, t.pp, 5) / hornerLowFirst(g, z, t.qq, 6);
}

// P(s) / Q(s), s = |x| - 1, for 0.84375 <= |x| < 1.25.
Expr erfMidRatio(ExprGraph& g, const ErfPolyTable& t, Expr ax) {
  const Expr s = ax - g.c(1.0);
  return hornerLowFirst(g, s, t.pa, 7) / hornerLowFirst(g, s, t.qa, 7);
}

// erfc(ax) for 1.25 <= ax < tailLimit (0 beyond, and for +inf).
// float32 (zBits > 0): glibc's s_erff.c exactly -- z = ax truncated to zBits explicit mantissa
// bits (an exact floor at ax's own binade scale, the arithmetic form of its bit mask), then
// exp(-z^2 - 0.5625) * exp((z - ax)(z + ax) + R/S) / ax as two exps. Summing the two exponents
// first (about -2.1 at ax = 1.25) rounds away ~2^-24 relative before the exp, which is what put
// the single-exp form 1-2 ulp from native erff/erfcf.
// float64 (zBits == 0): one exp of the summed exponent with z floored to a 1/gridScale grid.
Expr erfTail(ExprGraph& g, const ErfPolyTable& t, Expr ax, double split, int zBits) {
  const Expr s = g.c(1.0) / (ax * ax);
  const Expr useA = ax < g.c(split);
  // Coefficient-wise choice between the [1.25, split) and [split, tailLimit)
  // fits (rb/sb zero-padded to ra/sa's degree), then one Horner evaluation --
  // mirrors VulkanF64Math.cpp's erfTail exactly, just over Expr instead of
  // mlir::Value.
  Expr numerator = select(useA, g.c(t.ra[7]), g.c(t.rb[7]));
  for (int i = 6; i >= 0; --i) numerator = numerator * s + select(useA, g.c(t.ra[i]), g.c(t.rb[i]));
  Expr denominator = select(useA, g.c(t.sa[8]), g.c(t.sb[8]));
  for (int i = 7; i >= 0; --i) denominator = denominator * s + select(useA, g.c(t.sa[i]), g.c(t.sb[i]));
  if (zBits > 0) {
    // Binade scale of ax over the tail's own domain [1.25, tailLimit = 28) -- [1,2), [2,4), [4,8),
    // [8,16), [16,32). q is a power of two, so ax * q, its floor and the product with 1/q are exact.
    const double keep = std::ldexp(1.0, zBits);
    Expr q = g.c(keep / 16.0);
    Expr qInv = g.c(16.0 / keep);
    const double bounds[4] = {16.0, 8.0, 4.0, 2.0};
    for (const double bound : bounds) {
      const Expr below = ax < g.c(bound);
      q = select(below, g.c(keep * 2.0 / bound), q);
      qInv = select(below, g.c(bound / (keep * 2.0)), qInv);
    }
    const Expr z = floor(ax * q) * qInv;
    const Expr expHi = exp(-(z * z) - g.c(0.5625));
    const Expr expLo = exp((z - ax) * (z + ax) + numerator / denominator);
    const Expr tail = expHi * expLo / ax;
    return select(ax >= g.c(t.tailLimit), g.c(0.0), tail);
  }
  const Expr z = floor(ax * g.c(t.gridScale)) * g.c(1.0 / t.gridScale);
  const Expr hi = -(z * z) - g.c(0.5625);
  const Expr loPart = (z - ax) * (z + ax) + numerator / denominator;
  // An EXP token, not a direct expCore call: exprComposition(EXP) is
  // composeExpCodyWaite(g,x,_,width){ return expCore(g,x,width); }, reached
  // via composeExprGraphToFixpoint at this token's own ambient width -- the
  // same width erfTail's direct expCore(g,hi+loPart,width) call used to
  // thread explicitly, now implicit the same way composeIgammaPrefactor's
  // own `exp(logTerm)` token already relies on (erfTail dropped its now-
  // unused `width` parameter; callers still pass width into erfPolyTable()).
  // A lane with its own native EXP primitive (every current ERF/ERFC-
  // composing lane that actually MAPS EXP -- TPU/Triton/Ptx/Nvrtc) now
  // evaluates this exact exponent through that primitive instead of
  // unconditionally through the portable polynomial, the same ADR-0141 fix
  // composeIgammaPrefactor's own `exp(logTerm)` already applies. MLX's EXP
  // is dual compose()+supply() (MlxKernelExprLane.cpp) specifically so this
  // nested occurrence still resolves through composeExpCodyWaite -- never
  // through mx::exp, whose results are not guaranteed to agree with native
  // CPU's sd_erf/sd_erfc bit-for-bit -- so MLX's erf/erfc values are
  // unchanged from the direct call this replaces. OpenVINO
  // (OpenVinoKernelExprLane.cpp) is a delegation lane (ADR-0184) and never
  // composes this tail: it states ERF/ERFC as rejected with the vendor's
  // reason, so an erf/erfc slot declines there and runs where it is admitted.
  const Expr tail = exp(hi + loPart) / ax;
  return select(ax >= g.c(t.tailLimit), g.c(0.0), tail);
}

Expr composeErfFdlibm(ExprGraph& g, Expr x, Expr, int width) {
  const ErfPolyTable& t = erfPolyTable(width);
  const Expr ax = abs(x);
  const Expr y = erfSmallRatio(g, t, x * x);
  // x + x y, as (8x + x 8y) / 8 so a subnormal x is rounded once -- the
  // same subnormal-safety shape VulkanF64Math.cpp's erfValue already uses,
  // now shared by every width instead of only the f64 port. 8x and x*8y are
  // each their own product, so this ADD is the same ambiguous two-product
  // shape FmaSumContraction declines without a stated boundary; native (and
  // VulkanF64Math.cpp's existing port) evaluates each multiply and adds the
  // already-rounded results, never an FMA, so materializedSum states that.
  const Expr small = g.c(0.125) * materializedSum(g.c(8.0) * x, x * (g.c(8.0) * y));
  const Expr mid = g.c(t.erx) + erfMidRatio(g, t, ax);
  const Expr tail = erfTail(g, t, ax, t.splitErf, t.erfZBits);
  const Expr big = select(ax >= g.c(6.0), g.c(1.0), g.c(1.0) - tail);
  const Expr midOrBig = select(ax < g.c(1.25), mid, big);
  const Expr signedValue = select(x < g.c(0.0), -midOrBig, midOrBig);
  const Expr result = select(ax < g.c(0.84375), small, signedValue);
  return select(ne(x, x), x, result);
}

Expr composeErfcFdlibm(ExprGraph& g, Expr x, Expr, int width) {
  const ErfPolyTable& t = erfPolyTable(width);
  const Expr ax = abs(x);
  const Expr y = erfSmallRatio(g, t, x * x);
  const Expr belowQuarter = x < g.c(0.25);
  // 1 - erf(x) below 1/4; 1/2 - (x y + (x - 1/2)) from there to 0.84375 (the
  // x - 1/2 subtraction is exact).
  const Expr small = select(belowQuarter, g.c(1.0) - (x + x * y),
                            g.c(0.5) - (x * y + (x - g.c(0.5))));
  const Expr mid = erfMidRatio(g, t, ax);
  const Expr midValue = select(x >= g.c(0.0), g.c(1.0 - t.erx) - mid, g.c(1.0) + (g.c(t.erx) + mid));
  const Expr tail = erfTail(g, t, ax, t.splitErfc, t.erfcZBits);
  const Expr tailValue = select(x > g.c(0.0), tail, g.c(2.0) - tail);
  const Expr result = select(ax < g.c(0.84375), small, select(ax < g.c(1.25), midValue, tailValue));
  return select(ne(x, x), x, result);
}

// Hyperbolics reach their EXP/EXPM1/MIN dependencies as plain tokens (ADR-
// 0141's single-source fix), not direct calls: composeExprGraphToFixpoint
// (KernelExprEmitter.h's composedBody) expands any of these a composing
// lane reaches. The one-pass-contract concern applies through Vulkan's f64
// math (VulkanF64Math.cpp's composedScalar), which pre-expands any
// EXP/EXPM1/MIN token through composeExprGraphToFixpoint before its own
// sparse hook interpreter ever walks the graph (KernelExprMlirEmitter.h's
// preExpandForMlirPolicy) -- both paths converge on the same fixpoint
// expansion, so nothing here needs to keep these expanded by hand. OpenVINO
// (OpenVinoKernelExprLane.cpp) is a delegation lane (ADR-0184): it maps TANH
// onto its own vendor op under the approximate-transcendental permission and
// never composes it from EXPM1/EXP, so this composition does not reach it.
Expr composeTanhScalar(ExprGraph& g, Expr x, Expr, int) {
  const Expr ax = abs(x), zero = g.c(0.0), one = g.c(1.0), two = g.c(2.0);
  const Expr magnitude = min(ax, g.c(22.0));
  const Expr large = ax >= one;
  const Expr t = expm1(select(large, two, -two) * magnitude);
  const Expr z = select(large, one - two / (t + two), -t / (t + two));
  const Expr saturated = select(ax >= g.c(22.0), one, z);
  const Expr signedResult = select(x < zero, -saturated, saturated);
  return select(logicalOr(ne(x, x), ax < g.c(0x1p-55)), x, signedResult);
}

Expr composeSinhScalar(ExprGraph& g, Expr x, Expr, int width) {
  const Expr ax = abs(x), x2 = x * x;
  const int degree = width == 64 ? 17 : 13;
  Expr polynomial = g.c(math::kernel::reciprocalFactorial(degree));
  for (int k = degree - 2; k >= 3; k -= 2)
    polynomial = polynomial * x2 + g.c(math::kernel::reciprocalFactorial(k));
  const Expr series = x + (x * x2) * polynomial;
  Expr h;
  if (width == 64) {
    // A plain EXP token (ADR-0141's single-source fix): exprComposition(EXP)
    // is composeExpCodyWaite(g,x,_,width){ return expCore(g,x,width); }, the
    // identical call this token reaches at this same ambient width. See
    // composeTanhScalar's doc comment above for why no lane needs this kept
    // expanded by hand.
    const Expr halfExp = exp(ax * g.c(0.5));
    h = halfExp * (halfExp * g.c(0.5));
  } else {
    // An EXP_SCALED token (ADR-0141 primitive promotion): folds the final
    // halving INTO the exponent's own power-of-two bit construction
    // (exp(ax) * 2^-1) inside one fused expCore call -- exprComposition(EXP)
    // cannot express this (its registered composeExpCodyWaite always calls
    // expCore with extraScale's default, no shift), so this reaches
    // exprComposition(EXP_SCALED)/composeExpScaled instead, the exact
    // equivalent of the direct expCore(g, ax, width, Expr(), g.c(-1.0)) call
    // this token replaces (see EXP_SCALED's doc comment in KernelExpr.h).
    // Switching this to a plain EXP token and a separate `* 0.5` would
    // change the result (a second, independent rounding instead of one
    // fused one), which is exactly why EXP_SCALED exists as its own token
    // rather than being expressed over EXP.
    h = expScaled(ax, g.c(-1.0));
  }
  const Expr magnitude = h - g.c(0.25) / h;
  const Expr result = select(ax < g.c(1.0), series, select(x < g.c(0.0), -magnitude, magnitude));
  return select(logicalOr(ne(x, x), ax < g.c(0x1p-28)), x, result);
}

Expr composeCoshScalar(ExprGraph& g, Expr x, Expr, int width) {
  const Expr ax = abs(x);
  const Expr half = g.c(0.5), one = g.c(1.0);
  Expr result;
  if (width == 64) {
    const Expr moderate = ax < g.c(709.0);
    // A plain EXP token -- see composeSinhScalar's wide-width branch above
    // for why this is bit-exact with the direct expCore call it replaces.
    const Expr e = exp(select(moderate, ax, half * ax));
    const Expr medium = half * (e + one / e);
    const Expr huge = (half * e) * e;
    const Expr z = ax * ax;
    Expr p = g.c(math::kernel::reciprocalFactorial(16));
    for (int k = 14; k >= 2; k -= 2) p = p * z + g.c(math::kernel::reciprocalFactorial(k));
    const Expr small = one + z * p;
    result = select(ax < g.c(math::kernel::kHalfLn2), small, select(moderate, medium, huge));
  } else {
    // An EXP_SCALED token -- same fused exp(ax)*2^-1 reason composeSinhScalar's
    // narrow-width branch documents above.
    const Expr h = expScaled(ax, g.c(-1.0));
    result = h + g.c(0.25) / h;
  }
  return select(ne(x, x), x, result);
}

// C's round / roundf (ROUND: half away from zero, ADR-0154), exact at every
// width over the lane's own FLOOR: |x| splits into floor(|x|) and the exact
// fraction |x| - floor(|x|) (Sterbenz: both lie in one binade or the floor is
// 0); a fraction of at least one half rounds the magnitude up, and floor + 1
// is exact (beyond 2^p the value is already integral and the fraction is 0).
// The sign is restored by negation, and a zero result is the signed zero
// x * 0 (round(-0.3) and round(-0.0) are -0.0). NaN fails every ordered
// compare and stays NaN; +-inf have fraction NaN and stay +-inf.
//
// Only integral constants (the doubled fraction against 1, not the fraction
// against 0.5): the composition is width-blind, so under INTEGRAL compute --
// where ROUND is the identity (KernelExpr.h) and constants are integers the
// type holds -- it reduces to x exactly (fraction 0, ABS(MIN) wrapping back).
Expr composeRoundHalfAway(ExprGraph& g, Expr x, Expr, int) {
  const Expr magnitude = abs(x);
  const Expr whole = floor(magnitude);
  const Expr rounded = select((magnitude - whole) * 2.0 >= g.c(1.0), whole + 1.0, whole);
  const Expr signedRounded = select(x < g.c(0.0), -rounded, rounded);
  return select(eq(rounded, g.c(0.0)), x * 0.0, signedRounded);
}

// KernelExprMath.h's composeAtan (fdlibm s_atan.c / s_atanf.c) over the
// ExprGraph primitives, so a lane without an accurate atan primitive composes
// ATAN like every other transcendental (ASIN / ACOS / ATAN2 reach ATAN, so a
// lane composing ATAN maps those three). composeAtan's multiply-adds: binary32
// rounds the product separately (its native port's separate primitives, the
// product marked noContraction); binary64 leaves the sum of a product to the
// lane's own contraction policy (FmaSumContraction.h), as every other
// width-64 polynomial in this file does.
struct AtanGraphLane {
  ExprGraph& g;
  int width;
  Expr c(double v) const { return g.c(v); }
  Expr abs(Expr x) const { return sd::kernelspec::abs(x); }
  Expr neg(Expr x) const { return -x; }
  Expr add(Expr a, Expr b) const { return a + b; }
  Expr sub(Expr a, Expr b) const { return a - b; }
  Expr mul(Expr a, Expr b) const { return a * b; }
  Expr div(Expr a, Expr b) const { return a / b; }
  Expr fma(Expr a, Expr b, Expr addend) const {
    const Expr product = a * b;
    if (width != 64) g.setNodePolicy(product, DataType::UNKNOWN, true);
    return product + addend;
  }
  Expr lt(Expr a, Expr b) const { return a < b; }
  Expr eq(Expr a, Expr b) const { return sd::kernelspec::eq(a, b); }
  Expr isNan(Expr x) const { return ne(x, x); }
  Expr select(Expr p, Expr a, Expr b) const { return sd::kernelspec::select(p, a, b); }
};

Expr composeAtanGraph(ExprGraph& g, Expr x, Expr, int width) {
  AtanGraphLane lane{g, width == 64 ? 64 : 32};
  return composeAtan(lane, x, lane.width);
}

// ---------------------------------------------------------------------------
// ExprOp::FMA's central composition: S. Graillat, J.-M. Muller, "Emulation
// of the FMA and the correctly-rounded sum of three numbers in rounding-to-
// nearest floating-point arithmetic" (Numerische Mathematik 157, 2025,
// https://doi.org/10.1007/s00211-025-01487-2) -- their own stated design
// goal is exactly this framework's own constraint: "they do not perform
// integer or logical operations on the bit strings representing the
// floating-point operands", i.e. no round-to-odd, no bitcast, every step
// plain round-to-nearest ADD/SUB/MUL and comparisons. FMA(a,b,c) reduces to
// their own RN(x_h+x_ℓ+c) (their Sect. 3, "the problem of computing FMA can
// be reduced to computing RN(x_h+x_ℓ+c)... by choosing (x_h,x_ℓ) =
// DekkerProd(a,b)"): fmaTwoProduct below is their Algorithm 4 (DekkerProd,
// built on Algorithm 3 Split / fmaVeltkampSplit and Algorithm 2 2Sum /
// fmaTwoSum), fmaCorrectlyRoundedDWPlusFP is their Algorithm 6
// (CR-DWPlusFP, Theorem 3.2) over their Algorithm 5
// (IsNot1or3TimesPowerOf2, Theorem 3.1) / fmaIsNot1Or3TimesPowerOfTwo. Every
// lane that maps ADD/SUB/MUL/compare/SELECT/ABS -- every lane does --
// derives FMA with no lane-specific statement.
// ---------------------------------------------------------------------------

// Veltkamp/Dekker's splitting constant K = 2^s+1 for the working width's own
// significand precision p (53 bits/double, 24 bits/float32), s = ceil(p/2)
// (Algorithm 3's own requirement 2 <= s <= p-2): splits a finite nonzero,
// safely-scaled operand (fmaRescaleToSafeExponent below) into two halves
// each exactly representable with half the significand, so their pairwise
// products are each exact.
double fmaSplitConstant(bool wide) { return wide ? 134217729.0 : 4097.0; }

// Graillat & Muller's Algorithm 2 (2Sum): exact (hi, lo) with hi = RN(x+y),
// hi+lo == x+y as real numbers, for ANY two finite floats x, y -- no
// ordering/range restriction, six ADD/SUB roundings (the classical
// Knuth/Møller rearrangement: v = RN(hi-x), err =
// RN(RN(x-RN(hi-v))+RN(y-v)), the same six roundings as the paper's own
// a'=RN(hi-y); b'=RN(hi-a'); da=RN(x-a'); db=RN(y-b'); err=RN(da+db), just
// algebraically regrouped -- IEEE subtraction being exactly a+(-b) makes
// the regrouping bit-identical).
struct FmaTwoResult {
  Expr hi;
  Expr lo;
};
FmaTwoResult fmaTwoSum(ExprGraph&, Expr x, Expr y) {
  const Expr s = x + y;
  const Expr v = s - x;
  const Expr err = (x - (s - v)) + (y - v);
  return {s, err};
}

// Graillat & Muller's Algorithm 3 (Split): Veltkamp's exact split of a
// finite, already safely-scaled (see fmaRescaleToSafeExponent below)
// nonzero x into (hi, lo), each exactly representable in half the
// significand, hi + lo == x exactly. gamma=RN(K*x); hi=RN(gamma-(gamma-x))
// is the paper's own RN(gamma+RN(x-gamma)) exactly -- RN(gamma-x) ==
// -RN(x-gamma) (IEEE negation of a rounded subtraction is the rounded
// negated subtraction, always exact), and gamma-(-delta) is the same single
// rounding as gamma+delta (IEEE subtraction is defined as a+(-b)).
FmaTwoResult fmaVeltkampSplit(ExprGraph& g, Expr x, double splitConstant) {
  const Expr gamma = g.c(splitConstant) * x;
  const Expr hi = gamma - (gamma - x);
  const Expr lo = x - hi;
  return {hi, lo};
}

// Graillat & Muller's Algorithm 4 (DekkerProd), built on fmaVeltkampSplit:
// exact (hi, lo) with hi = RN(x*y), hi+lo == x*y as real numbers, PROVIDED x
// and y are each already scaled into fmaRescaleToSafeExponent's safe window
// (the paper's own stated precondition throughout: "the exponent range is
// assumed unbounded... provided that underflow and overflow do not occur").
FmaTwoResult fmaTwoProduct(ExprGraph& g, Expr x, Expr y, double splitConstant) {
  const Expr p = x * y;
  const FmaTwoResult xs = fmaVeltkampSplit(g, x, splitConstant);
  const FmaTwoResult ys = fmaVeltkampSplit(g, y, splitConstant);
  const Expr err = ((xs.hi * ys.hi - p) + xs.hi * ys.lo + xs.lo * ys.hi) + xs.lo * ys.lo;
  return {p, err};
}

// Rescales nonzero finite `x` by an exact power of two to keep
// fmaVeltkampSplit/fmaTwoProduct's own multiplies safely inside the
// exponent range -- the one precondition ("provided that underflow and
// overflow do not occur") the Graillat-Muller paper states but leaves to
// its caller. Two zones, chosen with wide margin rather than tightly:
// a subnormal (or just-barely-normal) x is lifted by a fixed exact power of
// two large enough to clear subnormal range entirely (even the SMALLEST
// subnormal magnitude, 2^-1074/2^-149, lifted by 2^60/2^35, lands at a
// comfortably normal 2^-1014/2^-114 -- nowhere near the normal-range
// boundary, let alone overflow), and a near-overflow x is pulled down by a
// fixed exact power of two so SPLIT*scaled and every TwoProduct
// cross-product stay far inside range; every other (the overwhelming
// majority of) x is left unscaled. Comparison
// thresholds and shifts are plain literal doubles (std::ldexp is exact for
// any in-range integer exponent), so this never touches a bit pattern.
// pow2FromExponent (steps=10 at width 64, 7 at width 32, matching expCore's
// own per-width step counts above -- chosen so pow2FromExponent's own
// squaring never overflows that width) covers the |60|/|100| (double) and
// |35|/|40| (float32) shifts used here many times over. Returns the scaled
// value and the exact exponent shift applied (x == scaled * 2^-shift).
struct FmaRescaled {
  Expr scaled;
  Expr shift;
};
FmaRescaled fmaRescaleToSafeExponent(ExprGraph& g, Expr x, bool wide, int steps) {
  const double smallThreshold = std::ldexp(1.0, wide ? -1022 : -126);
  const double largeThreshold = std::ldexp(1.0, wide ? 900 : 90);
  const double liftShift = wide ? 60.0 : 35.0;
  const double dropShift = wide ? -100.0 : -40.0;
  const Expr magnitude = abs(x);
  const Expr shift = select(logicalAnd(ne(x, g.c(0.0)), magnitude < g.c(smallThreshold)), g.c(liftShift),
                            select(magnitude > g.c(largeThreshold), g.c(dropShift), g.c(0.0)));
  const Expr scaled = x * pow2FromExponent(g, shift, steps);
  return {scaled, shift};
}

// Reconstructs RN(x) * 2^k for an exact integer-valued `k` whose own
// magnitude may exceed what one pow2FromExponent call safely covers (two
// operands each rescaled by fmaRescaleToSafeExponent can need a combined
// unscale shift up to the sum of both their own shifts): halves `k` into
// k1 + k2, mirroring expCore's own k1/k2 split for exactly the same reason
// (neither half-call is asked to build a power of two near the full
// magnitude), so each half stays comfortably within pow2FromExponent
// (steps)'s own proved-safe range.
Expr fmaRescaleUnshift(ExprGraph& g, Expr value, Expr totalShift, int steps) {
  const Expr k1 = floor(totalShift * 0.5);
  const Expr k2 = totalShift - k1;
  return value * (pow2FromExponent(g, k1, steps) * pow2FromExponent(g, k2, steps));
}

// Graillat & Muller's Algorithm 5 (IsNot1or3TimesPowerOf2, Theorem 3.1):
// true iff the nonzero finite x is NOT of the form 2^k or 3*2^k, for any
// k in Z, decided with two MUL roundings, one SUB rounding and one
// comparison -- P = 2^(p-2)+1, Q = 2^(p-2) at the working precision p (53
// double / 24 float32, each exactly representable: p-2 >= 22 in both
// cases, comfortably under each width's own significand).
Expr fmaIsNot1Or3TimesPowerOfTwo(ExprGraph& g, Expr x, bool wide) {
  const double q = std::ldexp(1.0, wide ? 51 : 22);
  const Expr p = g.c(q + 1.0);
  const Expr qc = g.c(q);
  const Expr l = p * x;
  const Expr r = qc * x;
  return ne(l - r, x);
}

// Graillat & Muller's Algorithm 6 (CR-DWPlusFP, Theorem 3.2): RN(xh+xl+c)
// for a double-word (xh, xl) with |xl| <= ulp(xh)/2 (fmaTwoProduct's own
// pair) and any finite c -- their published correctly-rounded combination
// step, entirely round-to-nearest ADD/SUB/MUL/compare/SELECT. The 9/8 and
// 7/8 constants are exact at p >= 4 (both p=24 and p=53 qualify): each is a
// 4-bit binary fraction.
Expr fmaCorrectlyRoundedDWPlusFP(ExprGraph& g, Expr xh, Expr xl, Expr c, bool wide) {
  const FmaTwoResult s = fmaTwoSum(g, xh, c);
  const FmaTwoResult v = fmaTwoSum(g, xl, s.lo);
  const Expr plain = s.hi + v.hi;
  const Expr sameSign = logicalOr(logicalAnd(v.lo > g.c(0.0), v.hi > g.c(0.0)),
                                  logicalAnd(v.lo < g.c(0.0), v.hi < g.c(0.0)));
  const Expr nudged = select(sameSign, s.hi + (g.c(9.0 / 8.0) * v.hi), s.hi + (g.c(7.0 / 8.0) * v.hi));
  const Expr takesPlain = logicalOr(fmaIsNot1Or3TimesPowerOfTwo(g, v.hi, wide), eq(v.lo, g.c(0.0)));
  return select(takesPlain, plain, nudged);
}

// ExprOp::FMA's exact central composition (a*b+c, single rounding):
// short-circuits to the plain two-rounding a*b+c wherever that is PROVABLY
// the same result a dedicated fma instruction would give -- every case
// where a*b itself carries no rounding error (a or b is exactly zero), or
// where any operand, or a's and b's own finite product, is already
// NaN/infinite, so IEEE's ordinary propagation rules decide the result, not
// fma's extra precision. Otherwise rescales a and b into
// fmaRescaleToSafeExponent's safe window, runs fmaTwoProduct, unscales the
// exact product pair back to real magnitude, and folds in c via
// fmaCorrectlyRoundedDWPlusFP.
//
// Known scope limit, shared with every FMA emulation that has no wider
// native type to fall back to: a true a*b that would itself overflow to
// infinity while a correctly-rounded fma(a,b,c) is finite (c cancelling an
// intermediate a dedicated fma instruction never actually materializes) is
// not reachable here either -- that one case is redirected to the plain
// path below (matching native fma whenever the intermediate overflow is
// not itself exactly cancelled, i.e. every case except that needle-in-a-
// haystack exact cancellation).
Expr composeFmaTernary(ExprGraph& g, Expr a, Expr b, Expr c, int width) {
  const bool wide = width >= 64;
  const int steps = wide ? 10 : 7;
  const double splitConstant = fmaSplitConstant(wide);
  const Expr infinity = g.c(std::numeric_limits<double>::infinity());
  const auto isInf = [&](Expr x) { return eq(abs(x), infinity); };

  const Expr plainProduct = a * b;
  const Expr plainPath = plainProduct + c;

  const Expr isNanAny = logicalOr(ne(a, a), logicalOr(ne(b, b), ne(c, c)));
  const Expr factorNonFinite = logicalOr(isInf(a), isInf(b));
  const Expr factorZero = logicalOr(eq(a, g.c(0.0)), eq(b, g.c(0.0)));
  const Expr productOverflow = logicalAnd(logicalNot(factorNonFinite), isInf(plainProduct));
  const Expr isSpecial =
      logicalOr(logicalOr(isNanAny, isInf(c)), logicalOr(logicalOr(factorNonFinite, factorZero), productOverflow));

  const FmaRescaled ra = fmaRescaleToSafeExponent(g, a, wide, steps);
  const FmaRescaled rb = fmaRescaleToSafeExponent(g, b, wide, steps);
  const FmaTwoResult productScaled = fmaTwoProduct(g, ra.scaled, rb.scaled, splitConstant);
  // a == aScaled * 2^-shiftA, b == bScaled * 2^-shiftB, so a*b ==
  // (aScaled*bScaled) * 2^-(shiftA+shiftB): unshift by the NEGATED combined
  // shift to recover the real-magnitude TwoProduct pair for a*b itself.
  const Expr totalUnshift = -(ra.shift + rb.shift);
  const Expr pHi = fmaRescaleUnshift(g, productScaled.hi, totalUnshift, steps);
  const Expr pLo = fmaRescaleUnshift(g, productScaled.lo, totalUnshift, steps);

  const Expr exact = fmaCorrectlyRoundedDWPlusFP(g, pHi, pLo, c, wide);

  return select(isSpecial, plainPath, exact);
}

// Registration-facing (a, b, width) wrapper matching ExprComposition's own
// signature: ExprOp::FMA is the framework's one composed ternary primitive
// (its other ternary primitive, SELECT, is always lane-mapped, never
// derived), and that signature has no slot for a third operand. It exists
// so exprComposition(FMA) is non-null for ExprLaneTable::laneReachOf's
// structural probe (KernelExprEmitter.h), which walks it with two
// synthesized inputs to discover which other ExprOps FMA's composition
// reaches -- composeFmaTernary's own primitive set (ADD/SUB/MUL/compare/
// SELECT/ABS) answers that identically regardless of which Expr feeds the
// addend slot, so reusing `b` there changes nothing the probe looks at. The
// real derivation path (composeExprGraphWith below) dispatches ExprOp::FMA
// straight to composeFmaTernary with the node's actual three operands
// instead of calling through this pointer.
Expr composeFmaProbe(ExprGraph& g, Expr a, Expr b, int width) { return composeFmaTernary(g, a, b, b, width); }

}  // namespace

// This bridge has external linkage: it is called by the Vulkan scalar lane.
// Its old definition was accidentally inside the anonymous namespace above.
// Public signature keeps `extraScale` a plain int (every real caller passes
// a compile-time literal, 0 in both current Vulkan call sites) so neither
// Vulkan bridge needs to change; converted to expCore's Expr-typed operand
// here, matching composeExpScaled's own conversion for the EXP_SCALED token.
Expr composeExpWithTailAndScale(ExprGraph& g, Expr x, Expr lo, int width, int extraScale) {
  return expCore(g, x, width, lo, extraScale != 0 ? g.c(static_cast<double>(extraScale)) : Expr());
}

const ExprMathFunction& exprMathFunction(ExprOp op) {
  static const std::vector<ExprMathFunction> table = buildMathTable();
  const auto ordinal = static_cast<size_t>(op);
  if (ordinal >= table.size()) THROW_EXCEPTION("exprMathFunction: unknown ExprOp");
  return table[ordinal];
}

// reproducible_math.h's fastExp<AccT>: a deliberately DIFFERENT exp from
// expCore/composeExpCodyWaite above (log2e / single-term ln2 reduction, not
// Cody-Waite's hi/lo split; round-half-away-from-zero exponent extraction,
// not RINT), standalone precisely so two independent backends computing it
// stay bit-identical -- the reproducibility contract gated_delta_rule's
// native kernels need fastExp for. Not reachable through
// exprComposition(ExprOp::EXP) (already composeExpCodyWaite); a lane needing
// fastExp calls this function directly (see KernelExprMath.h's doc comment).
//
// bias = select(scaled >= 0, 0.5, -0.5); k = TRUNC(scaled + bias) matches
// reproducible_math.h's `(int)(scaled + bias)` bit-for-bit: both truncate
// toward zero, and the exact integer value TRUNC produces is always within
// a double's exactly-representable integer range, so no real integer type
// is needed here. The polynomial is AccT's own fixed-degree Horner (degree
// 18 for width 64, degree 9 for width 32 -- NOT expCore's degree-13/7
// tails, a different accuracy target, so this cannot reuse taylor13/
// taylor7), copied literal-for-literal from reproducible_math.h. The
// power-of-two rescale is pow2FromExponent's bit-exact, no-bitcast
// construction (see its own doc comment for the subnormal-exactness proof),
// called once on the *unsplit* exponent: fastExp's clamp to [-88, 88] keeps
// |k| <= 127 at either width, within what 7 pow2FromExponent steps already
// cover (the largest intermediate power-of-two contribution a 127-wide
// magnitude ever needs is 2^64, comfortably inside float32's representable
// range), so this never needs expCore's k1/k2 halving.
Expr composeFastExpReproducible(ExprGraph& g, Expr x, Expr, int width) {
  const bool wide = width >= 64;
  const Expr isNan = ne(x, x);
  const Expr clamped = select(x > g.c(88.0), g.c(88.0), select(x < g.c(-88.0), g.c(-88.0), x));
  const Expr scaled = clamped * g.c(static_cast<double>(math::kernel::kLog2E));
  const Expr bias = select(scaled >= g.c(0.0), g.c(0.5), g.c(-0.5));
  const Expr k = g.unary(ExprOp::TRUNC, scaled + bias);
  const Expr reduced = clamped - k * g.c(static_cast<double>(math::kernel::kLn2));

  // Same table and descending Horner order as reproducible::fastExp. The
  // graph's constant node is double; each lane rounds it to its compute type.
  constexpr auto c = math::kernel::kExpCoefficients;
  const int degree = wide ? math::kernel::kExpDoubleDegree : math::kernel::kExpFloatDegree;
  Expr p = g.c(static_cast<double>(c[degree]));
  for (int i = degree - 1; i >= 0; --i) p = p * reduced + g.c(static_cast<double>(c[i]));
  const Expr scale = pow2FromExponent(g, k, 7);
  return select(isNan, x, p * scale);
}

// ExprOp::FAST_EXP is flashExp<AccT> (FlashAttentionHelper.cu): sd_exp's
// clamped exact exp (sdExp) at a 64-bit compute width, __expf (FAST_EXP_APPROX)
// below it. Every lane composes it; only the primitive is lane-mapped.
Expr composeFastExp(ExprGraph&, Expr x, Expr, int width) {
  if (width >= 64) return sdExp(x);
  return fastExpApprox(x);
}

// ExprOp::FAST_EXP_APPROX for a lane with no hardware fast exponential: the
// lane's exact EXP. No software approximation of ex2.approx is invented.
Expr composeFastExpApprox(ExprGraph&, Expr x, Expr, int) { return exp(x); }

// ExprOp::SQRT for a lane whose own square root is not correctly rounded
// (ExprOp::SQRT_SEED's doc comment, KernelExpr.h): native's sqrtf / sqrt, the
// correctly rounded root, recovered from the lane's seed in three steps.
//  1. x outside [2^-60, 2^60] (binary32) / [2^-500, 2^500] (binary64) is
//     scaled by an exact power of four into [2^-62, 2^64] / [2^-422, 2^424],
//     so every product, residual and neighbour below stays far inside the
//     normal range; the root is unscaled by that factor's square root, exact
//     because the root of every positive finite input is normal.
//  2. One Newton step s1 = s0 + (m - s0^2) / (2 s0) on the seed s0. Its error
//     is quadratic in the seed's plus its own last rounding, so s1 lies within
//     one ulp of the rounded root.
//  3. Tuckerman's rounding test on s1's neighbours s- / s+: RN(sqrt m) is s+
//     iff m > s1 s+, s- iff m <= s1 s-, s1 otherwise. m sits on a lattice no
//     coarser than ulp(s1)^2, so neither product can fall between it and a
//     midpoint's square. Each comparison reads the sign of one ExprOp::FMA,
//     whose single rounding (FMA's contract, KernelExpr.h) keeps the exact
//     sign. The neighbours are Rump, Zimmermann, Boldo and Melquiond's
//     float-only successor / predecessor in rounding to nearest,
//     c +- RN(phi c) with phi = 2^-p (1 + 2^(1-p)), valid for c far from
//     underflow (true after step 1); the product is noContraction so no lane
//     folds it into the sum.
// +-0, negatives, +Inf and NaN keep the seed's own result, exact for them. A
// subnormal x is compared as is: a device that flushes subnormal operands
// reads it as zero, the subnormal-operand class ADR 0177 leaves to the
// device's declared float environment.
Expr composeRoundedSqrt(ExprGraph& g, Expr x, Expr, int width) {
  const bool wide = width >= 64;
  const int precision = wide ? 53 : 24;
  const double bound = std::ldexp(1.0, wide ? 500 : 60);
  const double lift = std::ldexp(1.0, wide ? 600 : 64);
  const double liftRoot = std::ldexp(1.0, wide ? -300 : -32);  // sqrt(1 / lift)
  const Expr general = logicalAnd(x > g.c(0.0), x < g.c(std::numeric_limits<double>::infinity()));
  const Expr small = x < g.c(1.0 / bound);
  const Expr large = x > g.c(bound);
  const Expr scale = select(small, g.c(lift), select(large, g.c(1.0 / lift), g.c(1.0)));
  const Expr unscale = select(small, g.c(liftRoot), select(large, g.c(1.0 / liftRoot), g.c(1.0)));
  const Expr m = x * scale;
  const Expr s0 = sqrtSeed(m);
  const Expr s1 = s0 + fma(-s0, s0, m) / (s0 * 2.0);
  const double phi = std::ldexp(1.0, -precision) * (1.0 + std::ldexp(1.0, 1 - precision));
  const Expr step = s1 * phi;
  g.setNodePolicy(step, DataType::UNKNOWN, true);
  const Expr up = s1 + step;
  const Expr down = s1 - step;
  const Expr negated = -m;
  const Expr goUp = fma(s1, up, negated) < g.c(0.0);
  const Expr goDown = fma(s1, down, negated) >= g.c(0.0);
  const Expr rooted = select(goUp, up, select(goDown, down, s1));
  return select(general, rooted * unscale, sqrtSeed(x));
}

// ExprOp::SQRT_SEED on a lane whose square root needs no correction: the
// lane's SQRT itself, so only a lane that composes SQRT maps the seed.
Expr composeSqrtSeed(ExprGraph&, Expr x, Expr, int) { return sqrt(x); }

namespace {
// ExprOp::WORDS_TO_64 (KernelExpr.h): (high << 32) | (low & 0xFFFFFFFF) at a 64-bit width, where SHL drops high's
// upper word and the mask drops low's (a sign- or zero-extended word joins the same); below 64 bits the value modulo
// 2^width is low itself. The one default every lane with 64-bit SHL / BIT_OR / BIT_AND composes.
Expr composeWordsTo64(ExprGraph& g, Expr low, Expr high, int width) {
  if (width < 64) return low;
  return bitOr(shiftLeft(high, g.c(32.0)), bitAnd(low, g.c(4294967295.0)));
}

// ExprOp::HIGH_WORD_64: (x >> 32) & 0xFFFFFFFF at a 64-bit width (the mask clears an arithmetic shift's sign fill);
// a value of 32 bits or fewer has no high word.
Expr composeHighWord64(ExprGraph& g, Expr x, Expr, int width) {
  if (width < 64) return g.c(0.0);
  return bitAnd(shiftRight(x, g.c(32.0)), g.c(4294967295.0));
}
}  // namespace

// Declares, per composed ExprOp, its composition function and the ADR-0141
// "Bounded-numerics admission" policy tolerance for that composition, in ULP
// against native's single-call result -- one entry instead of a composition
// switch plus a separate hardcoded predicate. approximateUlpBound defaults to
// 0.0 (bit-exact by construction). Every composition runs; the bound is what
// a parity test holds it to.
struct ExprCompositionEntry {
  ExprComposition fn;
  double approximateUlpBound = 0.0;
};

ExprCompositionEntry exprCompositionEntry(ExprOp op) {
  switch (op) {
    case ExprOp::FAST_EXP: return {composeFastExp, 0.0};
    case ExprOp::FAST_EXP_APPROX: return {composeFastExpApprox, 0.0};
    // composeRoundedSqrt decides the correctly rounded root (its own doc
    // comment), bit-exact with native's sqrtf / sqrt; composeSqrtSeed is the
    // lane's own SQRT.
    case ExprOp::SQRT: return {composeRoundedSqrt, 0.0};
    case ExprOp::SQRT_SEED: return {composeSqrtSeed, 0.0};
    case ExprOp::CEIL: return {composeCeil, 0.0};
    // FLOOR over RINT and RINT over FLOOR: a lane maps one and may compose the other, never both.
    case ExprOp::FLOOR: return {composeFloorFromRint, 0.0};
    case ExprOp::RINT: return {composeRintHalfEven, 0.0};
    // composeLog1pCompensated is the Kahan/HP correction over a trusted LOG
    // call: y = 1 + x (one rounding), d = y - 1 (exact by Sterbenz once y and
    // 1 are within a factor of 2, which 1 + x always leaves them), then
    // (x / d) * log(y) -- a DIV and a MUL, each its own rounding, stacked on
    // top of LOG's own single trusted rounding. That is three inexact
    // roundings (ADD, DIV, MUL) feeding one LOG, against native's
    // log1pf/log1p computing the whole function as ONE primitive call --
    // measured on the OpenVINO lane (KernelPrimitiveConformanceTest) to
    // diverge from native's FLOAT32 log1pf by 1 ULP in 17 of 256 sampled
    // elements, so the composition is not bit-exact despite every op it
    // reaches (LOG, ADD, SUB, MUL, DIV, SELECT, CMP_EQ) being individually
    // mapped or composed safely. It runs like every composition; its declared
    // bound is the measured 1 ULP, inside kNotSignificantUlpWide.
    case ExprOp::LOG1P: return {composeLog1pCompensated, 1.0};
    // ADR-0141 "Bounded-numerics admission" designates
    // COS/EXP/ERF/ERFC as policy-approximate at kNotSignificantUlpWide (the
    // flat FLOAT32/DOUBLE compute bound, NumericsPermission.h) -- relocated
    // here from KernelSpecConsistency.cpp's former hardcoded isApproximateLeafOp
    // list, same value, now read from this one declaration site instead of
    // duplicated in a second switch.
    case ExprOp::COS: return {composeCos, kNotSignificantUlpWide};
    case ExprOp::TAN: return {composeTan, 0.0};
    case ExprOp::TRUNC: return {composeTrunc, 0.0};
    case ExprOp::MIN: return {composeMinTernary, 0.0};
    case ExprOp::MAX: return {composeMaxTernary, 0.0};
    case ExprOp::ASINH: return {composeAsinh, 0.0};
    case ExprOp::ACOSH: return {composeAcosh, 0.0};
    case ExprOp::ATANH: return {composeAtanh, 0.0};
    // ADR-0141 "composition vs host libm" (coordinator ruling 909f814a, 2026-11-27): native's float call is the
    // host libm's function, and each composition marked kNotSignificantUlpWide below is a different algorithm from
    // glibc's sysdeps/ieee754/flt-32 one, so it cannot claim bit-exactness (0.0). ASIN / ACOS / ATAN2 reach the ATAN
    // composition (the FreeBSD-msun 5-coefficient atanf table, KernelMathConstants.h), where glibc's e_asinf.c /
    // e_acosf.c are fdlibm's pS / qS rational forms and e_atan2f.c calls __atanf's 11-term table.
    case ExprOp::ASIN: return {composeAsin, kNotSignificantUlpWide};
    case ExprOp::ACOS: return {composeAcos, kNotSignificantUlpWide};
    case ExprOp::ATAN2: return {composeAtan2, kNotSignificantUlpWide};
    case ExprOp::TANH: return {composeTanhScalar, 0.0};
    // SINH / COSH: the F32 compositions are a degree-13 odd polynomial and h -/+ 0.25 / h over EXP_SCALED's
    // Cody-Waite expCore; glibc's e_sinhf.c / e_coshf.c are fdlibm's expm1f forms and 0.5 t + 0.5 / t over its own
    // expf (composition vs host libm, as ASIN above).
    case ExprOp::SINH: return {composeSinhScalar, kNotSignificantUlpWide};
    case ExprOp::COSH: return {composeCoshScalar, kNotSignificantUlpWide};
    case ExprOp::MUL_HI: return {composeMulHi, 0.0};
    case ExprOp::REMAINDER: return {composeRemainderFloat, 0.0};
    case ExprOp::LGAMMA: return {composeLgamma, 0.0};
    case ExprOp::DIGAMMA: return {composeDigamma, 0.0};
    case ExprOp::POLYGAMMA: return {composePolygamma, 0.0};
    case ExprOp::IGAMMA: return {composeIgamma, 0.0};
    case ExprOp::IGAMMAC: return {composeIgammac, 0.0};
    // See the ADR-0141 comment at ExprOp::COS above: EXP/ERF/ERFC share the
    // same policy-approximate designation and the same flat tolerance.
    case ExprOp::EXP: return {composeExpCodyWaite, kNotSignificantUlpWide};
    case ExprOp::EXP_SCALED: return {composeExpScaled, 0.0};
    case ExprOp::EXPM1: return {composeExpm1Fdlibm, 0.0};
    case ExprOp::ERF: return {composeErfFdlibm, kNotSignificantUlpWide};
    case ExprOp::ERFC: return {composeErfcFdlibm, kNotSignificantUlpWide};
    case ExprOp::ROUND: return {composeRoundHalfAway, 0.0};
    // ATAN: composeAtan's F32 table is FreeBSD-msun's 5-coefficient atanf (KernelMathConstants.h kAtanEvenF32 /
    // kAtanOddF32); glibc's flt-32 s_atanf.c evaluates fdlibm's 11-term aT[] (composition vs host libm).
    case ExprOp::ATAN: return {composeAtanGraph, kNotSignificantUlpWide};
    case ExprOp::TRUTH: return {composeTruthCompare, 0.0};
    case ExprOp::WORDS_TO_64: return {composeWordsTo64, 0.0};
    case ExprOp::HIGH_WORD_64: return {composeHighWord64, 0.0};
    // composeFmaProbe's own doc comment: the registered function matches
    // ExprComposition's (a, b, width) signature for laneReachOf's structural
    // probe only. The real per-node derivation (composeExprGraphWith below)
    // special-cases ExprOp::FMA to call composeFmaTernary directly with the
    // node's actual three operands, since this op is the one composed
    // ternary primitive and node.c has no slot in this entry's signature.
    // composeFmaTernary's own doc comment states its exactness argument and
    // its one documented, narrow scope limit (an exactly-cancelling
    // overflowing intermediate product), shared with every FMA emulation
    // lacking a wider native type.
    case ExprOp::FMA: return {composeFmaProbe, 0.0};
    default: return {nullptr, 0.0};
  }
}

ExprComposition exprComposition(ExprOp op) { return exprCompositionEntry(op).fn; }

// The ADR-0141 policy tolerance for exprComposition(op)'s own entry (0.0 if
// op has no composition, or is one proven bit-exact by construction). SIN is the
// one case not reached through exprCompositionEntry's table at all (its
// composition, composeSinCos/composeSinCosWithoutIntegers, lives directly in
// KernelExprMath.h as a joint sin+cos primitive) -- special-cased here, right
// next to the table it otherwise defers to, rather than adding a second
// hardcoded predicate elsewhere. The bound is against native's own libm sin,
// not the true value: composeSinCos is ~1 ulp from the true value and so is
// native, so the two may differ by kNotSignificantUlpWide -- the same bound
// COS declares in its exprCompositionEntry case.
double exprCompositionApproximateUlpBound(ExprOp op) {
  if (op == ExprOp::SIN) return kNotSignificantUlpWide;
  return exprCompositionEntry(op).approximateUlpBound;
}

ExprGraph errorFunctionGraph(bool complementary, int width) {
  return transcendentalFunctionGraph(complementary ? ExprOp::ERFC : ExprOp::ERF, width);
}

ExprGraph transcendentalFunctionGraph(ExprOp op, int width) {
  ExprGraph graph;
  const Expr x = graph.input(0);
  const auto composition = exprComposition(op);
  if (!composition) THROW_EXCEPTION("KernelExprMath: requested scalar function has no shared composition");
  const Expr y = exprMathFunction(op).arity == 2 ? graph.input(1) : x;
  graph.setRoot(composition(graph, x, y, width));
  return graph;
}

// POW/ATAN2/EXP/LOG/... on a non-float storage type: native's own generic
// (non-float16/bfloat16/float/double-specialized) instantiation computes
// f(static_cast<float>(x), ...), narrowed into T through sd::sd_cast<float,
// T> (SATURATING_FLOAT_TO_INT, not a raw static_cast<T>) -- platformmath.h's
// p_pow<T>/p_atan2<T>/p_exp<T>/p_log<T>/... fallback bodies, confirmed
// individually (every one casts through `float`, none through `double`; see
// composeIntegralFloatReturn below for the matching symbolic narrow).
// Composed here as the SAME node rebuilt fresh and
// tagged computeType FLOAT32:
// composeExprGraph below only ever substitutes this for a node whose own
// computeType is still UNKNOWN under an `integral` walk, so the original shared
// body's FLOAT/DOUBLE signature -- which renders the untagged node
// directly, never through this table -- is untouched; the width tag lives
// only on the freshly-built replacement node this returns.
// This pair tags the float32 scope only -- no clamp -- so a lane's own
// scope-exit conversion narrows an unclamped value: correct only where there
// is genuinely no storage to clamp to (exprIntegralMeaningTableFor's
// DataType::UNKNOWN default, a structural probe with no live Lane).
// exprIntegralWideStorageComposition<Storage> below overrides this same op
// set with composeIntegralUnaryFloatBoundary/composeIntegralBinaryFloatBoundary
// (storage-clamped) whenever a live lane's own bound compute type is
// INT32/UINT32/INT64/UINT64, which every such lane walk now is.
template <ExprOp Op>
Expr composeIntegralUnaryPromoted(ExprGraph& g, Expr a, Expr, int) {
  Expr node = g.unary(Op, a);
  g.setNodePolicy(node, DataType::FLOAT32);
  return node;
}

template <ExprOp Op>
Expr composeIntegralBinaryPromoted(ExprGraph& g, Expr a, Expr b, int) {
  Expr node = g.binary(Op, a, b);
  g.setNodePolicy(node, DataType::FLOAT32);
  return node;
}

// Rounding to an integer is the identity on a value that already is one
// (KernelExpr.h's INTEGRAL contract; STORAGE_ROUND stays the lane's storage
// conversion). Resolved here, ahead of a lane's own
// composition of the op: composeRoundHalfAway's ABS/ADD/MUL reduce to x at an
// integer width but are not arithmetic BOOL holds.
Expr composeIntegralIdentity(ExprGraph&, Expr a, Expr, int) { return a; }

ExprComposition exprIntegralComposition(ExprOp op) {
  switch (op) {
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::RINT:
    case ExprOp::TRUNC: return composeIntegralIdentity;
    case ExprOp::FMOD: return composeIntegralFmod;
    case ExprOp::REMAINDER: return composeRemainderIntegral;
    case ExprOp::ROTL: return composeRotl;
    case ExprOp::ROTR: return composeRotr;
    // Float32-promoted generic primitives (see the comment above): each has
    // no non-float specialization in platformmath.h, so its only
    // non-identity instantiation at integer/bool storage is the
    // static_cast<T>(f(static_cast<float>(x)))-style fallback. LOG1P and
    // ATAN2 also have a FLOAT composition (composeLog1pCompensated,
    // composeAtan2 above) for lanes without a native primitive at FLOAT
    // width; composeExprGraph checks this table first under an integral
    // walk, so the entries here correctly take priority for integer/bool
    // storage without disturbing those FLOAT compositions.
    case ExprOp::EXP: return composeIntegralUnaryPromoted<ExprOp::EXP>;
    case ExprOp::LOG: return composeIntegralUnaryPromoted<ExprOp::LOG>;
    case ExprOp::LOG1P: return composeIntegralUnaryPromoted<ExprOp::LOG1P>;
    case ExprOp::EXPM1: return composeIntegralUnaryPromoted<ExprOp::EXPM1>;
    case ExprOp::SIN: return composeIntegralUnaryPromoted<ExprOp::SIN>;
    case ExprOp::COS: return composeIntegralUnaryPromoted<ExprOp::COS>;
    case ExprOp::TAN: return composeIntegralUnaryPromoted<ExprOp::TAN>;
    case ExprOp::SQRT: return composeIntegralUnaryPromoted<ExprOp::SQRT>;
    case ExprOp::TANH: return composeIntegralUnaryPromoted<ExprOp::TANH>;
    case ExprOp::SINH: return composeIntegralUnaryPromoted<ExprOp::SINH>;
    case ExprOp::COSH: return composeIntegralUnaryPromoted<ExprOp::COSH>;
    case ExprOp::ASIN: return composeIntegralUnaryPromoted<ExprOp::ASIN>;
    case ExprOp::ACOS: return composeIntegralUnaryPromoted<ExprOp::ACOS>;
    case ExprOp::ATAN: return composeIntegralUnaryPromoted<ExprOp::ATAN>;
    case ExprOp::ACOSH: return composeIntegralUnaryPromoted<ExprOp::ACOSH>;
    case ExprOp::ATANH: return composeIntegralUnaryPromoted<ExprOp::ATANH>;
    case ExprOp::ERF: return composeIntegralUnaryPromoted<ExprOp::ERF>;
    case ExprOp::ERFC: return composeIntegralUnaryPromoted<ExprOp::ERFC>;
    case ExprOp::POW: return composeIntegralBinaryPromoted<ExprOp::POW>;
    case ExprOp::ATAN2: return composeIntegralBinaryPromoted<ExprOp::ATAN2>;
    default: return nullptr;
  }
}

// The storage-width-correct narrow of an INT32-compute-width value, built
// from ops that already compute correctly, unnarrowed, at that promoted
// width (BIT_AND, BIT_XOR, SUB, CMP_NE, SELECT): UINT8 / UINT16 mask to the
// low byte / halfword; INT8 / INT16 mask then fold the sign bit back through
// two's complement (the standard (x & mask) ^ sign - sign trick); BOOL
// narrows through != 0 (composeTruth's own rule, ConversionCompositions.h --
// never a low-bit truncation, since narrowing to bool is a C++ conversion,
// not two's-complement wraparound). `storage` outside these five returns `x`
// unchanged: the two function-boundary/width-defined callers below only ever
// pass one of them.
Expr composeIntegralNarrowTo(Expr x, DataType storage) {
  ExprGraph* g = x.graph();
  switch (storage) {
    case DataType::BOOL:
      return select(ne(x, g->c(0.0)), g->c(1.0), g->c(0.0));
    case DataType::UINT8:
      return bitAnd(x, g->c(255.0));
    case DataType::UINT16:
      return bitAnd(x, g->c(65535.0));
    case DataType::INT8: {
      const Expr masked = bitAnd(x, g->c(255.0));
      return bitXor(masked, g->c(128.0)) - g->c(128.0);
    }
    case DataType::INT16: {
      const Expr masked = bitAnd(x, g->c(65535.0));
      return bitXor(masked, g->c(32768.0)) - g->c(32768.0);
    }
    default:
      return x;
  }
}

// bits(storage): the width ROTL / ROTR / MUL_HI expand their own composition
// at (composeRotl / composeRotr / composeMulHi's own `width` parameter).
int integralStorageBits(DataType storage) {
  switch (storage) {
    case DataType::BOOL:
    case DataType::INT8:
    case DataType::UINT8: return 8;
    case DataType::INT16:
    case DataType::UINT16: return 16;
    default: return 32;
  }
}

// The unsigned-only mask ROTL / ROTR / MUL_HI's operands narrow through:
// these primitives are specified over the unsigned bit pattern regardless of
// `storage`'s own signedness (ExprOp::MUL_HI's own doc comment; a rotation
// moves bits, not a signed magnitude), so a signed storage still narrows
// through a plain mask, never composeIntegralNarrowTo's two's-complement
// sign fold above.
Expr composeIntegralUnsignedMaskTo(Expr x, int bits) {
  ExprGraph* g = x.graph();
  const double mask = bits >= 32 ? 4294967295.0 : static_cast<double>((1ULL << bits) - 1ULL);
  return bitAnd(x, g->c(mask));
}

// ABS / MIN / MAX / DIV / FMOD / REMAINDER under promoted INT32 compute:
// native's own call (sd_abs<T,T> / sd_min<T,T,T> / sd_max<T,T,T> /
// sd_quotient<T> / the integral FMOD / REMAINDER compositions) takes
// `Storage`-typed parameters, so an un-narrowed operand narrows at that
// implicit argument conversion, and the call's own return narrows the result
// again -- e.g. DIV's MIN / -1 = MIN wraparound only reproduces once the
// quotient narrows back down to `Storage` (INT32's 128 wraps to INT8's -128
// exactly the way the two's-complement call return would).
template <ExprOp Op, DataType Storage>
Expr composeIntegralUnaryFunctionBoundary(ExprGraph& g, Expr a, Expr, int) {
  const Expr result = g.unary(Op, composeIntegralNarrowTo(a, Storage));
  return composeIntegralNarrowTo(result, Storage);
}

template <ExprOp Op, DataType Storage>
Expr composeIntegralBinaryFunctionBoundary(ExprGraph& g, Expr a, Expr b, int) {
  const Expr result = g.binary(Op, composeIntegralNarrowTo(a, Storage), composeIntegralNarrowTo(b, Storage));
  return composeIntegralNarrowTo(result, Storage);
}

// The float32-promoted family's return, static_cast<T>(f(...)) on the float
// f returns natively (ADR-0165 step 2): the scoped primitive
// (exprIntegralComposition's node, tagged here) leaves its scope through two
// ExprOp::CONVERT nodes rather than a hand-rebuilt clamp. `CONVERT(storage)`
// dispatches conversionRuleOf(FLOAT32, storage) == SATURATING_FLOAT_TO_INT to
// the SAME composeSaturatingFloatToInt (ConversionCompositions.h) every
// lane's explicit cast already uses -- not a raw truncating static_cast<T>,
// which is undefined behavior in C++ for a NaN/out-of-range/+-inf float and
// resolved differently per backend, exactly what made CPU and CUDA disagree
// on e.g. `pow(0, -3)` at INT32 storage before ADR-0154. `CONVERT(compute)`
// then dispatches conversionRuleOf(storage, compute) -- IDENTITY when
// `compute == storage` (the wide-storage table,
// exprIntegralWideStorageComposition<Storage> at Storage in
// {INT32,UINT32,INT64,UINT64}: INTEGRAL compute does not widen these any
// further, so `compute` IS `storage`), INTEGER_WRAP when they differ (the
// narrow-storage table, exprIntegralPromotionCompositionAt<Storage> at
// Storage in {BOOL,INT8,UINT8,INT16,UINT16}: every one of those promotes to
// signed INT32 compute, KernelExpr.h's own INTEGRAL contract, so `compute`
// is INT32 while `storage` stays the row's own narrow type). Both tables
// instantiate this SAME template with `Storage` as the function-boundary
// storage; `integralPromotedComputeType` (IntegralPromotedComputeType.h) is the one place that maps
// `Storage` to the right `compute` for either caller, so neither table has
// to pass its own identity through another template parameter.
// A bool is no truncation: static_cast<bool> of the float is f != 0
// (atan2(1, 1) is true), so that comparison runs inside the scope, on the
// float -- never saturating, since a bool has nothing to saturate into.
Expr composeIntegralFloatReturn(ExprGraph& g, Expr result, DataType storage, DataType compute) {
  g.setNodePolicy(result, DataType::FLOAT32);
  if (storage != DataType::BOOL) {
    const Expr toStorage = g.convert(result, storage);
    return g.convert(toStorage, compute);
  }
  const Expr zero = g.c(0.0);
  g.setNodePolicy(zero, DataType::FLOAT32);
  const Expr truth = ne(result, zero);
  g.setNodePolicy(truth, DataType::FLOAT32);
  return select(truth, g.c(1.0), g.c(0.0));
}

// composeIntegralFloatReturn's own float32-to-storage-to-compute narrow,
// minus the storage leg: ops.h's BinaryComputeType<X,Y,Z> =
// AggregateType<promote_type3<X,Y,Z>>::type family (Axpy, LogPoissonLoss,
// LogPoissonLossFull -- KernelComputeType::INTEGRAL_AGGREGATE) calls this
// function-boundary primitive with `compute` as its own explicit OUTPUT
// template argument (sd_exp<Y,ComputeT>, sd_log<ComputeT,ComputeT>), never
// Z, so the single static_cast<ComputeT>(...) that ends the call is the
// ONLY narrow before the row's own trailing storageRound() -- there is no
// intermediate narrow through the row's storage type the way a generic
// float32-promoted primitive's static_cast<T>(f(...)) (composeIntegralFloatReturn,
// used by a row whose native primitive genuinely has no non-float
// specialization, e.g. POW's platformmath.h fallback p_pow<T>) has.
// `convert(result, compute)` alone reproduces that: FLOAT32->INT32/UINT32/
// INT64/UINT64 is SATURATING_FLOAT_TO_INT (ConversionCompositions.h),
// matching a raw static_cast<ComputeT> of an in-range float exactly
// (out-of-range is undefined behavior in C++ either way, so there is no
// native behavior to diverge from). `compute` here is always one of those
// four widths (integralPromotedComputeType's own range, IntegralPromotedComputeType.h), never BOOL,
// so unlike composeIntegralFloatReturn there is no truthy-select branch.
Expr composeIntegralAggregateFloatReturn(ExprGraph& g, Expr result, DataType compute) {
  g.setNodePolicy(result, DataType::FLOAT32);
  return g.convert(result, compute);
}

// integralPromotedComputeType itself now lives in the shared
// graph/kernelspec/IntegralPromotedComputeType.h (ADR-0166 Section 8): there
// is no longer a function-boundary-family-local copy here, so
// exprIntegralWideStorageComposition/exprIntegralPromotionCompositionAt's two
// call sites below and KernelExprEmitter.cpp's native-width INTEGRAL compute
// path resolve the same bare name to the one definition.

template <ExprOp Op, DataType Storage>
Expr composeIntegralUnaryFloatBoundary(ExprGraph& g, Expr a, Expr, int) {
  return composeIntegralFloatReturn(g, g.unary(Op, composeIntegralNarrowTo(a, Storage)), Storage,
                                     integralPromotedComputeType(Storage));
}

template <ExprOp Op, DataType Storage>
Expr composeIntegralBinaryFloatBoundary(ExprGraph& g, Expr a, Expr b, int) {
  return composeIntegralFloatReturn(
      g, g.binary(Op, composeIntegralNarrowTo(a, Storage), composeIntegralNarrowTo(b, Storage)), Storage,
      integralPromotedComputeType(Storage));
}

// composeIntegralUnaryFloatBoundary's own clamp, through
// composeIntegralAggregateFloatReturn instead of composeIntegralFloatReturn
// -- see that function's doc comment for why this family (unlike
// composeIntegralUnaryFloatBoundary's own ABS/MIN/MAX/DIV/FMOD/REMAINDER/
// POW/... callers) narrows straight to `compute`, never through `Storage`
// first. composeIntegralNarrowTo(a, Storage) on the operand is unchanged
// from composeIntegralUnaryFloatBoundary: EXP/LOG's own native call reads a
// value already held in the row's narrow storage (LogPoissonLoss's d2,
// Axpy's d1/d2), so narrowing the operand here is the identity for any
// value that was never allowed to leave that range in the first place --
// it is the OUTPUT narrow this template changes, not the input one.
template <ExprOp Op, DataType Storage>
Expr composeIntegralUnaryAggregateBoundary(ExprGraph& g, Expr a, Expr, int) {
  return composeIntegralAggregateFloatReturn(g, g.unary(Op, composeIntegralNarrowTo(a, Storage)),
                                              integralPromotedComputeType(Storage));
}

// The meaning `op` has under INTEGRAL compute at a storage type C++ does not
// promote (INT32/UINT32/INT64/UINT64, `compute == storage`, KernelExprEmitter.h's
// KernelExprInvocation doc comment): the float32-promoted function-boundary
// family only (composeIntegralFloatReturn's own family, listed in
// exprIntegralComposition above), clamped to `Storage` through
// composeIntegralUnaryFloatBoundary/composeIntegralBinaryFloatBoundary instead
// of exprIntegralComposition's unclamped composeIntegralUnaryPromoted/
// composeIntegralBinaryPromoted -- the fix for this family disagreeing
// between a device's hardware-saturating float->int convert and a host
// compiler's undefined one at this storage width (D2: unlike an
// INT8/UINT8/INT16/UINT16 row, which composeIntegralPromotionGraph rewrites
// once in RowDispatchSelect.cpp before any lane ever walks it, a wide row's
// body still holds the raw EXP/LOG/POW/... node when a lane's own
// composedBody walk reaches it, so only a storage-aware table reaching that
// walk can clamp it). composeIntegralNarrowTo(a,
// Storage) inside those two is already an identity at this width (its switch
// has no INT32/UINT32/INT64/UINT64 case), so this reduces to exactly
// composeIntegralFloatReturn(g, g.unary/binary(Op, a, ...), Storage) -- the
// same clamp a narrow row's pre-rewritten body gets, just reached here
// instead. Every other op (the raw-operator family: ADD/SUB/MUL/CMP_*/
// SELECT/bitwise, DIV's MIN/-1 wrap, ABS/MIN/MAX/FMOD/REMAINDER, ROTL/ROTR/
// MUL_HI, FLOOR/CEIL/ROUND/RINT/TRUNC) falls through to
// exprIntegralComposition unchanged -- precisely the composition a wide
// storage's lane walk already uses for them today, never
// exprIntegralPromotionCompositionAt<Storage> (whose ABS/MIN/MAX/DIV/FMOD/
// REMAINDER/ROTL/ROTR/MUL_HI entries exist only for the already-rewritten
// INT8/UINT8/INT16/UINT16/BOOL case, and whose integralStorageBits -- 32 for
// every storage past 16 bits, never 64 -- would silently mis-size a ROTL/
// ROTR/MUL_HI at this storage if reached from here).
template <DataType Storage>
ExprComposition exprIntegralWideStorageComposition(ExprOp op) {
  switch (op) {
    case ExprOp::EXP: return composeIntegralUnaryFloatBoundary<ExprOp::EXP, Storage>;
    case ExprOp::LOG: return composeIntegralUnaryFloatBoundary<ExprOp::LOG, Storage>;
    case ExprOp::LOG1P: return composeIntegralUnaryFloatBoundary<ExprOp::LOG1P, Storage>;
    case ExprOp::EXPM1: return composeIntegralUnaryFloatBoundary<ExprOp::EXPM1, Storage>;
    case ExprOp::SIN: return composeIntegralUnaryFloatBoundary<ExprOp::SIN, Storage>;
    case ExprOp::COS: return composeIntegralUnaryFloatBoundary<ExprOp::COS, Storage>;
    case ExprOp::TAN: return composeIntegralUnaryFloatBoundary<ExprOp::TAN, Storage>;
    case ExprOp::SQRT: return composeIntegralUnaryFloatBoundary<ExprOp::SQRT, Storage>;
    case ExprOp::TANH: return composeIntegralUnaryFloatBoundary<ExprOp::TANH, Storage>;
    case ExprOp::SINH: return composeIntegralUnaryFloatBoundary<ExprOp::SINH, Storage>;
    case ExprOp::COSH: return composeIntegralUnaryFloatBoundary<ExprOp::COSH, Storage>;
    case ExprOp::ASIN: return composeIntegralUnaryFloatBoundary<ExprOp::ASIN, Storage>;
    case ExprOp::ACOS: return composeIntegralUnaryFloatBoundary<ExprOp::ACOS, Storage>;
    case ExprOp::ATAN: return composeIntegralUnaryFloatBoundary<ExprOp::ATAN, Storage>;
    case ExprOp::ACOSH: return composeIntegralUnaryFloatBoundary<ExprOp::ACOSH, Storage>;
    case ExprOp::ATANH: return composeIntegralUnaryFloatBoundary<ExprOp::ATANH, Storage>;
    case ExprOp::ERF: return composeIntegralUnaryFloatBoundary<ExprOp::ERF, Storage>;
    case ExprOp::ERFC: return composeIntegralUnaryFloatBoundary<ExprOp::ERFC, Storage>;
    case ExprOp::POW: return composeIntegralBinaryFloatBoundary<ExprOp::POW, Storage>;
    case ExprOp::ATAN2: return composeIntegralBinaryFloatBoundary<ExprOp::ATAN2, Storage>;
    default: return exprIntegralComposition(op);
  }
}

// STORAGE_ROUND under promoted INTEGRAL compute: the round-trip-to-storage
// conversion barrier it always was, now that compute genuinely differs from
// storage -- narrow once, no further op to re-widen (STORAGE_ROUND's result
// is immediately usable at the promoted width, same as any other leaf).
template <DataType Storage>
Expr composeIntegralStorageRoundPromoted(ExprGraph&, Expr a, Expr, int) {
  return composeIntegralNarrowTo(a, Storage);
}

// ROTL / ROTR / MUL_HI under promoted INTEGRAL compute: fully expanded here
// at `Storage`'s own bit width (never left to run at the promoted width,
// unlike the function-boundary family above), because composeRotl /
// composeRotr / composeMulHi's masks and shifts are only exact at the real
// storage width -- composing them at the promoted width would rotate / split
// within a 32-bit register instead of an 8- or 16-bit one. This cannot
// reach that realization through the ROTL/ROTR ExprOp token the way
// composeAsin/composeAcos/composeRemainderFloat reach ATAN/FMOD: that path
// needs a node tagged with the real storage width via setNodePolicy, so a
// later composeExprGraphWith pass threads it into composeRotl/composeRotr
// as `width` instead of the promoted width. setNodePolicy carries a compute
// TYPE scope (a wide reflection embedded in a narrow row), and `bits` here is
// 8 or 16 for BOOL/INT8/UINT8/INT16/UINT16, whose scope would be an integer
// compute type that the composition walk's float compositions do not take.
// composeRotl/composeRotr are therefore called directly with `bits` as a plain
// int parameter, the way to thread a sub-32-bit width into them.
template <ExprOp Op, DataType Storage>
Expr composeIntegralRotPromoted(ExprGraph& g, Expr a, Expr n, int) {
  const int bits = integralStorageBits(Storage);
  const Expr na = composeIntegralUnsignedMaskTo(a, bits);
  const Expr nn = composeIntegralUnsignedMaskTo(n, bits);
  const Expr rotated = Op == ExprOp::ROTL ? composeRotl(g, na, nn, bits) : composeRotr(g, na, nn, bits);
  return composeIntegralUnsignedMaskTo(rotated, bits);
}

template <DataType Storage>
Expr composeIntegralMulHiPromoted(ExprGraph& g, Expr a, Expr b, int) {
  const int bits = integralStorageBits(Storage);
  const Expr na = composeIntegralUnsignedMaskTo(a, bits);
  const Expr nb = composeIntegralUnsignedMaskTo(b, bits);
  return composeIntegralUnsignedMaskTo(composeMulHi(g, na, nb, bits), bits);
}

// The meaning `op` has under promoted INTEGRAL compute at narrow storage
// `Storage`: null for a raw operator, a leaf, or the width-invariant
// FLOOR/CEIL/ROUND/RINT/TRUNC identities (composeIntegralPromotionGraph's own
// doc comment, KernelExprMath.h, has the full classification).
template <DataType Storage>
ExprComposition exprIntegralPromotionCompositionAt(ExprOp op) {
  switch (op) {
    case ExprOp::ABS: return composeIntegralUnaryFunctionBoundary<ExprOp::ABS, Storage>;
    case ExprOp::MIN: return composeIntegralBinaryFunctionBoundary<ExprOp::MIN, Storage>;
    case ExprOp::MAX: return composeIntegralBinaryFunctionBoundary<ExprOp::MAX, Storage>;
    case ExprOp::DIV: return composeIntegralBinaryFunctionBoundary<ExprOp::DIV, Storage>;
    case ExprOp::FMOD: return composeIntegralBinaryFunctionBoundary<ExprOp::FMOD, Storage>;
    case ExprOp::REMAINDER: return composeIntegralBinaryFunctionBoundary<ExprOp::REMAINDER, Storage>;
    // platformmath.h's generic p_exp<T> / p_pow<T> / ... take and return T,
    // narrowing the float32 primitive's result through sd::sd_cast<float, T>
    // (SATURATING_FLOAT_TO_INT): the same boundary composeIntegralFloatReturn
    // states, through its two ExprOp::CONVERT nodes.
    case ExprOp::EXP: return composeIntegralUnaryFloatBoundary<ExprOp::EXP, Storage>;
    case ExprOp::LOG: return composeIntegralUnaryFloatBoundary<ExprOp::LOG, Storage>;
    case ExprOp::LOG1P: return composeIntegralUnaryFloatBoundary<ExprOp::LOG1P, Storage>;
    case ExprOp::EXPM1: return composeIntegralUnaryFloatBoundary<ExprOp::EXPM1, Storage>;
    case ExprOp::SIN: return composeIntegralUnaryFloatBoundary<ExprOp::SIN, Storage>;
    case ExprOp::COS: return composeIntegralUnaryFloatBoundary<ExprOp::COS, Storage>;
    case ExprOp::TAN: return composeIntegralUnaryFloatBoundary<ExprOp::TAN, Storage>;
    case ExprOp::SQRT: return composeIntegralUnaryFloatBoundary<ExprOp::SQRT, Storage>;
    case ExprOp::TANH: return composeIntegralUnaryFloatBoundary<ExprOp::TANH, Storage>;
    case ExprOp::SINH: return composeIntegralUnaryFloatBoundary<ExprOp::SINH, Storage>;
    case ExprOp::COSH: return composeIntegralUnaryFloatBoundary<ExprOp::COSH, Storage>;
    case ExprOp::ASIN: return composeIntegralUnaryFloatBoundary<ExprOp::ASIN, Storage>;
    case ExprOp::ACOS: return composeIntegralUnaryFloatBoundary<ExprOp::ACOS, Storage>;
    case ExprOp::ATAN: return composeIntegralUnaryFloatBoundary<ExprOp::ATAN, Storage>;
    case ExprOp::ACOSH: return composeIntegralUnaryFloatBoundary<ExprOp::ACOSH, Storage>;
    case ExprOp::ATANH: return composeIntegralUnaryFloatBoundary<ExprOp::ATANH, Storage>;
    case ExprOp::ERF: return composeIntegralUnaryFloatBoundary<ExprOp::ERF, Storage>;
    case ExprOp::ERFC: return composeIntegralUnaryFloatBoundary<ExprOp::ERFC, Storage>;
    case ExprOp::POW: return composeIntegralBinaryFloatBoundary<ExprOp::POW, Storage>;
    case ExprOp::ATAN2: return composeIntegralBinaryFloatBoundary<ExprOp::ATAN2, Storage>;
    case ExprOp::STORAGE_ROUND: return composeIntegralStorageRoundPromoted<Storage>;
    case ExprOp::ROTL: return composeIntegralRotPromoted<ExprOp::ROTL, Storage>;
    case ExprOp::ROTR: return composeIntegralRotPromoted<ExprOp::ROTR, Storage>;
    case ExprOp::MUL_HI: return composeIntegralMulHiPromoted<Storage>;
    default: return nullptr;
  }
}

// exprIntegralPromotionCompositionAt<Storage>'s own table, except EXP --
// the one function-boundary op a currently-evidenced KernelComputeType::
// INTEGRAL_AGGREGATE row (LogPoissonLoss) actually reaches -- composes
// through composeIntegralUnaryAggregateBoundary instead of
// composeIntegralUnaryFloatBoundary. Every other op, including LOG
// (reached only by LogPoissonLossFull's untested non-float signature,
// KernelSpecOpTable.cpp), falls through to
// exprIntegralPromotionCompositionAt<Storage> unchanged -- identical to
// what an INTEGRAL-declared row already composed, so redeclaring
// Axpy/LogPoissonLossFull's signature at INTEGRAL_AGGREGATE instead of
// INTEGRAL cannot regress either: Axpy never reaches a function-boundary
// op at all (its ComputeT arithmetic is plain MUL/ADD, composed unchanged
// by both tables, never rewritten by either promotion graph), and
// LogPoissonLossFull's LOG keeps the exact composition it already had.
//
// BOOL is its own aggregate type (ops/op_types.h: AggregateType<bool>::type is bool, unlike the
// 32-bit aggregate of INT8 / UINT8 / INT16 / UINT16), so native's sd_exp<Y, ComputeT> returns the
// truth of the float there -- static_cast<bool>(exp(c)) is true for every c -- and
// LogPoissonLoss's bool - bool * bool then runs in C++'s promoted int: !(z && c). That is plain
// INTEGRAL's BOOL boundary (composeIntegralFloatReturn's f != 0), not a truncation to INT32,
// which turned exp(1) into 2 and (z, c) = (1, 1) into true.
template <DataType Storage>
ExprComposition exprIntegralAggregateCompositionAt(ExprOp op) {
  if (Storage == DataType::BOOL) return exprIntegralPromotionCompositionAt<Storage>(op);
  switch (op) {
    case ExprOp::EXP: return composeIntegralUnaryAggregateBoundary<ExprOp::EXP, Storage>;
    default: return exprIntegralPromotionCompositionAt<Storage>(op);
  }
}

namespace {
// The meaning table a compose walk substitutes for an unannotated node:
// exprIntegralComposition under INTEGRAL compute at a storage width C++
// itself promotes (narrow storage already pre-rewritten by
// composeIntegralPromotionGraph before any lane walks it, or no concrete
// storage known at all -- a structural probe with no live Lane);
// exprIntegralPromotionCompositionAt<Storage> under that promoted-storage
// rewrite itself; exprIntegralWideStorageComposition<Storage> under
// INTEGRAL compute at a storage width C++ does not promote (INT32/UINT32/
// INT64/UINT64), where the body a lane walks is never pre-rewritten for the
// float32-promoted function-boundary clamp this table exists for (D2 above
// exprIntegralWideStorageComposition's own doc comment) -- UINT32/UINT64
// are, however, pre-rewritten by composeIntegralPromotionGraph below for a
// different, narrower reason: foldDeadRangeBranches' dead-SELECT-arm prune
// (unsigned-aware integral bodies, KernelSpec.h's INTEGRAL doc comment),
// which never touches a function-boundary node and so never interferes
// with this table.
using ExprMeaningTable = ExprComposition (*)(ExprOp);

// `walkCompute`: the compute type the walk over `graph` binds (the live lane's boundCompute, ExprTypeBinding::compute),
// UNKNOWN for a caller with none. A composition standing in for an interior node holds that node's own type through it
// (narrowComposedRoot below).
ExprGraph composeExprGraphWith(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width,
                               ExprMeaningTable meanings, ComposedAtNode composedAtNode = nullptr,
                               void* composedAtContext = nullptr, DataType walkCompute = DataType::UNKNOWN);
// Per-node dtype-keyed composition decision (KernelExprMath.h's ComposedAtNode
// doc comment): consulted IN ADDITION to the flat `composed` mask, with the
// node's own compute type and the invocation width. Null (the default) is the
// flat-mask behavior every existing caller has. The whole-slot output
// exemption is the context's job.
// Rebuilds `graph` verbatim except that every SELECT node whose condition
// is a comparison of one of this row's own INPUT leaves against a CONST_F
// literal, and whose truth is decided for every value the storage range
// [lo, hiExclusive) represents (e.g. an unsigned storage's value is never
// < 0), collapses directly into its live branch -- dropping the dead
// branch's subtree (e.g. sgnEquation's `-1` leaf, not representable in an
// unsigned storage type) from the rebuilt graph's own reachability. See the
// definition below (after composeExprGraphWith) for the full contract and
// why this never prunes a branch that is not provably dead.
ExprGraph foldDeadRangeBranches(const ExprGraph& graph, double lo, double hiExclusive);
// True when `graph` has at least one SELECT foldDeadRangeBranches(graph, lo,
// hiExclusive) would actually change -- the cheap pre-check
// composeIntegralPromotionGraph uses so a UINT32/UINT64 row with no such
// SELECT (almost every row) takes the untouched `return graph;` path
// exactly as before, and only a row shaped like Sign ever runs the rebuild.
bool hasDecidedRangeBranch(const ExprGraph& graph, double lo, double hiExclusive);

// The meaning `op` has when a lane computes in BOOL itself (a STORAGE-compute
// predicate or fold over BOOL storage -- Epsilon, MatchCondition, the
// IsFinite / IsInf folds, TruncateMod -- which, unlike a MAP row, is never
// pre-rewritten to promoted INT32 by composeIntegralPromotionGraph). Native
// evaluates each op on T = bool: C++ promotes the operands to int, and the
// op's own bool return narrows through != 0. So ADD is OR (1 + 1 = 2 != 0),
// SUB is != (1 - 1 = 0, 0 - 1 = -1 != 0), MUL / MIN are AND, MAX is OR, DIV
// is AND under the integral x / 0 = 0 rule, and NEG / ABS are the identity.
// A lane's own arithmetic statement therefore never sees BOOL operands.
// The replaced node keeps its IR type: its operands are numeric 0/1 values
// (truthy reads each one's truth), and its result is the numeric 0/1 the row
// body goes on to use -- the same select-to-{1, 0} narrowing
// composeIntegralNarrowTo applies for BOOL storage.
Expr boolComputeValue(ExprGraph& g, Expr truth) { return select(truth, g.c(1.0), g.c(0.0)); }
Expr composeBoolComputeOr(ExprGraph& g, Expr a, Expr b, int) {
  return boolComputeValue(g, logicalOr(truthy(a), truthy(b)));
}
Expr composeBoolComputeAnd(ExprGraph& g, Expr a, Expr b, int) {
  return boolComputeValue(g, logicalAnd(truthy(a), truthy(b)));
}
Expr composeBoolComputeNe(ExprGraph& g, Expr a, Expr b, int) { return boolComputeValue(g, ne(a, b)); }

ExprComposition exprBoolComputeComposition(ExprOp op) {
  switch (op) {
    case ExprOp::ADD:
    case ExprOp::MAX: return composeBoolComputeOr;
    case ExprOp::SUB: return composeBoolComputeNe;
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::MIN: return composeBoolComputeAnd;
    case ExprOp::NEG:
    case ExprOp::ABS: return composeIntegralIdentity;
    default: return exprIntegralComposition(op);
  }
}

ExprMeaningTable exprIntegralMeaningTableFor(DataType storage) {
  switch (storage) {
    case DataType::BOOL: return exprBoolComputeComposition;
    case DataType::INT32: return exprIntegralWideStorageComposition<DataType::INT32>;
    case DataType::UINT32: return exprIntegralWideStorageComposition<DataType::UINT32>;
    case DataType::INT64: return exprIntegralWideStorageComposition<DataType::INT64>;
    case DataType::UINT64: return exprIntegralWideStorageComposition<DataType::UINT64>;
    default: return exprIntegralComposition;
  }
}
}  // namespace

ExprComposition exprIntegralCompositionFor(ExprOp op, DataType storage) {
  return exprIntegralMeaningTableFor(storage)(op);
}

// `storage` is the live lane's own bound compute type (ExprLaneTable::
// composedBody's caller, KernelExprEmitter.h) when one is walking the graph,
// DataType::UNKNOWN for every caller with no concrete storage to report (a
// structural probe, an already storage-rewritten narrow body, or `integral`
// false, where it is never read). Defaulted so every existing call site this
// signature already had keeps its exact prior behavior unless it opts in.
ExprGraph composeExprGraph(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width, bool integral,
                           DataType storage, ComposedAtNode composedAtNode, void* composedAtContext) {
  return composeExprGraphWith(graph, composed, width, integral ? exprIntegralMeaningTableFor(storage) : nullptr,
                              composedAtNode, composedAtContext, storage);
}

ExprGraph composeIntegralPromotionGraph(const ExprGraph& graph, DataType storage) {
  switch (storage) {
    case DataType::BOOL:
      return composeExprGraphWith(graph, {}, 32, exprIntegralPromotionCompositionAt<DataType::BOOL>);
    case DataType::INT8:
      return composeExprGraphWith(graph, {}, 32, exprIntegralPromotionCompositionAt<DataType::INT8>);
    case DataType::UINT8:
      return composeExprGraphWith(graph, {}, 32, exprIntegralPromotionCompositionAt<DataType::UINT8>);
    case DataType::INT16:
      return composeExprGraphWith(graph, {}, 32, exprIntegralPromotionCompositionAt<DataType::INT16>);
    case DataType::UINT16:
      return composeExprGraphWith(graph, {}, 32, exprIntegralPromotionCompositionAt<DataType::UINT16>);
    // UINT32/UINT64 are never promoted (compute == storage, same as INT32/
    // INT64 just below, which still falls to `default`): the only
    // preparation they need is foldDeadRangeBranches' dead-SELECT-arm prune
    // -- a comparison this storage's own unsigned range decides
    // unconditionally (e.g. x < 0 is always false), which native's own
    // narrow-typed evaluation never takes either (ops.h's raw `d1 <
    // static_cast<X>(0)` is always false at an unsigned X too). Pruning it
    // is what lets a row like Sign (KernelSpecFusedMembers.cpp's
    // sgnEquation) describe these two storage types at all: the dead
    // branch's own constant (-1) is not representable in them, and without
    // this fold KernelSpec::validate()'s constant-fits check would see it
    // as still reachable and reject the signature.
    case DataType::UINT32:
    case DataType::UINT64: {
      double lo = 0.0, hiExclusive = 0.0;
      storageRangeDecidesComparisons(storage, lo, hiExclusive);
      return hasDecidedRangeBranch(graph, lo, hiExclusive) ? foldDeadRangeBranches(graph, lo, hiExclusive) : graph;
    }
    default:
      return graph;
  }
}

ExprGraph composeIntegralAggregatePromotionGraph(const ExprGraph& graph, DataType storage) {
  switch (storage) {
    case DataType::BOOL:
      return composeExprGraphWith(graph, {}, 32, exprIntegralAggregateCompositionAt<DataType::BOOL>);
    case DataType::INT8:
      return composeExprGraphWith(graph, {}, 32, exprIntegralAggregateCompositionAt<DataType::INT8>);
    case DataType::UINT8:
      return composeExprGraphWith(graph, {}, 32, exprIntegralAggregateCompositionAt<DataType::UINT8>);
    case DataType::INT16:
      return composeExprGraphWith(graph, {}, 32, exprIntegralAggregateCompositionAt<DataType::INT16>);
    case DataType::UINT16:
      return composeExprGraphWith(graph, {}, 32, exprIntegralAggregateCompositionAt<DataType::UINT16>);
    // UINT32/UINT64 resolve to the identical compute type as storage
    // (integralPromotedComputeType's own range) under INTEGRAL_AGGREGATE
    // too, so they need exactly the dead-range-branch prune
    // composeIntegralPromotionGraph already applies for them above, never
    // the promotion rewrite this function exists for.
    case DataType::UINT32:
    case DataType::UINT64: {
      double lo = 0.0, hiExclusive = 0.0;
      storageRangeDecidesComparisons(storage, lo, hiExclusive);
      return hasDecidedRangeBranch(graph, lo, hiExclusive) ? foldDeadRangeBranches(graph, lo, hiExclusive) : graph;
    }
    default:
      return graph;
  }
}

namespace {
// composeFloatBitwiseOperandGraph's composition (KernelExprMath.h): the
// mirror of composeIntegralFloatReturn's scope exit. The operands enter the
// INT32 scope through CONVERT(INT32) and the result leaves it through
// CONVERT(Storage), then CONVERT(compute) where the walk computes wider than
// Storage -- so float16 / bfloat16 round the int exactly as native's
// static_cast<Z>(int) does, never through a FLOAT32 rounding first.
template <ExprOp Op, DataType Storage>
Expr composeFloatBitwiseOperands(ExprGraph& g, Expr a, Expr b, int) {
  constexpr DataType compute = Storage == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
  const Expr result = g.binary(Op, g.convert(a, DataType::INT32), g.convert(b, DataType::INT32));
  g.setNodePolicy(result, DataType::INT32);
  const Expr stored = g.convert(result, Storage);
  return Storage == compute ? stored : g.convert(stored, compute);
}

template <DataType Storage>
ExprComposition exprFloatBitwiseCompositionAt(ExprOp op) {
  switch (op) {
    case ExprOp::BIT_AND: return composeFloatBitwiseOperands<ExprOp::BIT_AND, Storage>;
    case ExprOp::BIT_OR: return composeFloatBitwiseOperands<ExprOp::BIT_OR, Storage>;
    case ExprOp::BIT_XOR: return composeFloatBitwiseOperands<ExprOp::BIT_XOR, Storage>;
    default: return nullptr;
  }
}
}  // namespace

bool exprOpHasFloatBitwiseMeaning(ExprOp op) { return exprFloatBitwiseCompositionAt<DataType::FLOAT32>(op) != nullptr; }

ExprGraph composeFloatBitwiseOperandGraph(const ExprGraph& graph, DataType storage) {
  switch (storage) {
    case DataType::HALF: return composeExprGraphWith(graph, {}, 32, exprFloatBitwiseCompositionAt<DataType::HALF>);
    case DataType::BFLOAT16:
      return composeExprGraphWith(graph, {}, 32, exprFloatBitwiseCompositionAt<DataType::BFLOAT16>);
    case DataType::FLOAT32:
      return composeExprGraphWith(graph, {}, 32, exprFloatBitwiseCompositionAt<DataType::FLOAT32>);
    case DataType::DOUBLE: return composeExprGraphWith(graph, {}, 64, exprFloatBitwiseCompositionAt<DataType::DOUBLE>);
    default: return graph;
  }
}

namespace {
bool isIntegralOrBoolStorage(DataType storage) {
  switch (storage) {
    case DataType::BOOL:
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::INT64:
    case DataType::UINT64: return true;
    default: return false;
  }
}

// static_cast<T>(value) for integer/bool T: truncation toward zero (+0.0 makes
// a truncated -0.x the integer 0), and the value's truth for BOOL.
double storageCastConstantValue(DataType storage, double value) {
  if (storage == DataType::BOOL) return value != 0.0 ? 1.0 : 0.0;
  return std::trunc(value) + 0.0;
}

bool isStorageCastConstant(const ExprGraph& graph, const ExprNode& node) {
  return node.op == ExprOp::STORAGE_ROUND && node.a >= 0 &&
         graph.nodes()[static_cast<size_t>(node.a)].op == ExprOp::CONST_F;
}
}  // namespace

bool hasStorageCastConstant(const ExprGraph& graph, DataType storage) {
  if (!isIntegralOrBoolStorage(storage)) return false;
  for (const ExprNode& node : graph.nodes())
    if (isStorageCastConstant(graph, node)) return true;
  return false;
}

ExprGraph foldStorageCastConstants(const ExprGraph& graph, DataType storage) {
  if (!hasStorageCastConstant(graph, storage)) return graph;
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    mapped[i] = isStorageCastConstant(graph, node)
                    ? out.c(storageCastConstantValue(storage, nodes[static_cast<size_t>(node.a)].f))
                    : copyExprNode(out, graph, static_cast<int32_t>(i), child, [&](const ExprGraph& body) {
                        return foldStorageCastConstants(body, storage);
                      });
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (graph.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

bool hasComputeCastConstant(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].computeCastConst) return true;
    if (nodes[i].op == ExprOp::BOUNDED_LOOP &&
        hasComputeCastConstant(graph.loopBody(static_cast<int32_t>(i)).body))
      return true;
  }
  return false;
}

ExprGraph foldComputeCastConstants(const ExprGraph& graph, DataType compute) {
  if (!isIntegralOrBoolStorage(compute) || !hasComputeCastConstant(graph)) return graph;
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    mapped[i] = node.op == ExprOp::CONST_F && node.computeCastConst
                    ? out.c(storageCastConstantValue(compute, node.f))
                    : copyExprNode(out, graph, static_cast<int32_t>(i), child, [&](const ExprGraph& body) {
                        return foldComputeCastConstants(body, compute);
                      });
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (graph.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

ExprGraph elideStorageRounds(const ExprGraph& graph) {
  bool any = false;
  for (const ExprNode& node : graph.nodes()) any = any || node.op == ExprOp::STORAGE_ROUND;
  if (!any) return graph;
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if (node.op == ExprOp::STORAGE_ROUND) {
      mapped[i] = mapped[static_cast<size_t>(node.a)];
      continue;
    }
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    mapped[i] = copyExprNode(out, graph, static_cast<int32_t>(i), child,
                             [](const ExprGraph& body) { return elideStorageRounds(body); });
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (graph.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

namespace {
// stagedFloatOutputGraph's walk. `stageOutputs` is false inside a BOUNDED_LOOP
// body, whose outputs are carried values and the continue flag, never stored:
// only its STORAGE_ROUNDs are T rounds there.
ExprGraph stagedFloatOutputGraphOf(const ExprGraph& graph, DataType value, DataType compute, bool stageOutputs,
                                  bool elideIdentityRounds = false) {
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  // static_cast<T>(x) evaluated back in `to`: the value's own rounding, then the
  // walk's type again (composeFloatBitwiseOperandGraph's CONVERT(storage),
  // CONVERT(compute) pair).
  const auto throughValue = [&](Expr x, DataType to) { return out.convert(out.convert(x, value), to); };
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if (node.op == ExprOp::STORAGE_ROUND) {
      // A scoped round (node.computeType set) lives in its own scope's type.
      const DataType scope = node.computeType == DataType::UNKNOWN ? compute : node.computeType;
      const Expr operand = mapped[static_cast<size_t>(node.a)];
      mapped[i] = elideIdentityRounds && scope == value ? operand : throughValue(operand, scope);
      continue;
    }
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    mapped[i] = copyExprNode(out, graph, static_cast<int32_t>(i), child, [&](const ExprGraph& body) {
      return stagedFloatOutputGraphOf(body, value, compute, /*stageOutputs=*/false, elideIdentityRounds);
    });
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (graph.outputCount() == 0) return out;
  // Every stored output is staged in T before the store converts it into the caller's type.
  const auto stored = [&](int32_t index) {
    const Expr result = mapped[static_cast<size_t>(index)];
    return stageOutputs ? throughValue(result, compute) : result;
  };
  out.setRoot(stored(graph.rootIndex()));
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(stored(graph.outputIndex(k)));
  return out;
}
}  // namespace

ExprGraph stagedFloatOutputGraph(const ExprGraph& graph, DataType value, DataType compute) {
  return stagedFloatOutputGraphOf(graph, value, compute, true);
}

ExprGraph bindStorageRounds(const ExprGraph& graph, DataType value, DataType compute) {
  return stagedFloatOutputGraphOf(graph, value, compute, /*stageOutputs=*/false, /*elideIdentityRounds=*/true);
}

namespace {
// promotedValueRoundGraph's walk (PromotedValueOutputSignature.h). It builds from the outputs and copies a node once per
// scope it is read in: the walk's own (`compute`) and, under a STORAGE_ROUND, the value operand's accumulation type
// (`scope`, native's AggregateType<X>). A node only the activation reads exists once, in scope; a node the product also
// reads exists twice, so neither consumer sees the other's precision. A leaf has no operand for a scope to convert, so
// it is one node whichever scope reads it: its consumer's scope converts it, as the typed walk does for the numeric
// operands of any scoped node.
class PromotedValueRound {
 public:
  PromotedValueRound(const ExprGraph& graph, DataType value, DataType compute)
      : graph_(graph),
        nodes_(graph.nodes()),
        value_(value),
        compute_(compute),
        scope_(doubleOrFloat32Accumulator(value)),
        plain_(graph.nodes().size()),
        scoped_(graph.nodes().size()) {}

  ExprGraph run() {
    if (graph_.outputCount() == 0) return std::move(out_);
    out_.setRoot(copy(graph_.rootIndex(), false));
    for (int32_t k = 1; k < graph_.outputCount(); ++k) out_.addOutput(copy(graph_.outputIndex(k), false));
    return std::move(out_);
  }

 private:
  static bool isLeaf(const ExprNode& node) {
    return node.a < 0 && node.b < 0 && node.c < 0 && node.op != ExprOp::INPUT_GATHER &&
           node.op != ExprOp::BOUNDED_LOOP;
  }

  // Node `i` as `inScope` reads it: under a STORAGE_ROUND (the value's accumulation scope) or in the walk's own.
  Expr copy(int32_t i, bool inScope) {
    const ExprNode& node = nodes_[static_cast<size_t>(i)];
    const bool scoped = inScope && !isLeaf(node);
    Expr& memo = (scoped ? scoped_ : plain_)[static_cast<size_t>(i)];
    if (memo.valid()) return memo;
    if (node.op == ExprOp::STORAGE_ROUND) {
      // native's static_cast<X>(f): f evaluates in X's accumulation type (the scope, where that is narrower than the
      // walk's compute type), rounds to X and returns to the type this round is read in -- the CONVERT pair
      // stagedFloatOutputGraph composes for a staged output, without either conversion that would be the identity. A
      // scoped round (node.computeType set) returns to its own scope's type.
      const bool cone = scope_ != compute_;
      Expr rounded = copy(node.a, cone);
      DataType held = cone ? scope_ : compute_;
      if (held != value_) {
        rounded = out_.convert(rounded, value_);
        held = value_;
      }
      const DataType back = node.computeType != DataType::UNKNOWN ? node.computeType : (inScope ? scope_ : compute_);
      if (held != back) rounded = out_.convert(rounded, back);
      memo = rounded;
      return memo;
    }
    const auto operand = [&](int32_t k) { return k >= 0 ? copy(k, scoped) : Expr(); };
    const Expr copied = copyExprNode(out_, graph_, i, operand, copyLoopBodyVerbatim);
    // An operation under the round evaluates in the scope unless its own node already names a precision (a node a
    // composition built, such as the double reflection inside composeDigammaCore, mirrors native's own internal type
    // there). A CONVERT is consumed as written, whatever scope it sits in.
    const bool landsScope = scoped && node.op != ExprOp::CONVERT && node.computeType == DataType::UNKNOWN;
    out_.setNodePolicy(copied, landsScope ? scope_ : node.computeType, node.noContraction);
    memo = copied;
    return memo;
  }

  const ExprGraph& graph_;
  const std::vector<ExprNode>& nodes_;
  const DataType value_;
  const DataType compute_;
  const DataType scope_;
  ExprGraph out_;
  std::vector<Expr> plain_;
  std::vector<Expr> scoped_;
};
}  // namespace

ExprGraph promotedValueRoundGraph(const ExprGraph& graph, DataType value, DataType compute) {
  return PromotedValueRound(graph, value, compute).run();
}

namespace {
// The value a composition stands in for: the replaced node as the typed walk holds it -- its own computeType scope, else
// the walk's compute type (typeExprWalk: an unscoped node of a float walk holds the compute type, or the common type of
// its operands). A composition that evaluates internally in a declared precision (composeLgammaCore's binary64, native's
// sd_lgamma evaluating in double and returning its result type) carries that scope on its root too; left there, every
// unscoped consumer would compute in it (the typed walk's agreeing-operands rule) where the primitive it replaces, a
// lane's own mapped statement, holds the compute type. So the root leaves its scope here, once, straight to the replaced
// node's type (one CONVERT, never through a narrower type first). Unchanged when the walk's compute is unknown (a
// structural probe), not a float, or already the root's own; for a boolean-producing op; and for a root with no scope of
// its own (its nodes already carry the replaced node's policy).
Expr narrowComposedRoot(ExprGraph& out, Expr root, const ExprNode& replaced, DataType walkCompute) {
  const DataType held = replaced.computeType != DataType::UNKNOWN ? replaced.computeType : walkCompute;
  if (held == DataType::UNKNOWN || !elementTypeInfo(held).isFloat()) return root;
  if (exprOpIsBooleanProducing(replaced.op)) return root;
  const DataType rootScope = out.nodes()[static_cast<size_t>(root.index())].computeType;
  if (rootScope == DataType::UNKNOWN || rootScope == held || !elementTypeInfo(rootScope).isFloat()) return root;
  Expr narrowed = out.convert(root, held);
  out.setNodePolicy(narrowed, replaced.computeType, replaced.noContraction);
  return narrowed;
}

ExprGraph composeExprGraphWith(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width,
                               ExprMeaningTable meanings, ComposedAtNode composedAtNode, void* composedAtContext,
                               DataType walkCompute) {
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  // What each node of `graph` is as one of its OUTPUTS: a composed output keeps its composition's own root, which the
  // output's store narrows once to storage (native's sd_lgamma<T, T> return), so a row whose root is the composed op
  // (the unary lgamma row) stores exactly what it did; `mapped` is what every consumer inside the graph reads.
  std::vector<Expr> asOutput(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    const auto ordinal = static_cast<size_t>(node.op);
    const ExprComposition integralMeaning = meanings != nullptr && node.computeType == DataType::UNKNOWN
                                                ? meanings(node.op) : nullptr;
    // The dtype-keyed compose route (U4 unit 2): the flat mask ORs the
    // per-node predicate, whose decision may key on this node's own compute
    // type (a wide reflection embedded in a narrow row composes as binary64;
    // the same op at narrow compute stays the lane's mapped statement).
    const bool composedHere =
        (ordinal < composed.size() && composed[ordinal] != 0) ||
        (composedAtNode != nullptr && composedAtNode(composedAtContext, node.op, node.computeType, width));
    if (integralMeaning != nullptr || composedHere) {
      const ExprComposition composition = integralMeaning != nullptr ? integralMeaning : exprComposition(node.op);
      if (composition == nullptr) {
        const std::string message = std::string("composeExprGraph: no shared composition for ") + exprOpName(node.op);
        THROW_EXCEPTION(message.c_str());
      }
      // This is the one place that actually rewrites `node.op` through a
      // shared composition, regardless of which caller reached here
      // (composedBody's per-lane walk, preExpandForMlirPolicy's direct
      // fixpoint call, or an integral/bool meaning table) -- so it is the
      // single correct place to record that the rewrite happened, instead of
      // each caller re-detecting composability on its own to witness it.
      noteEmittedExprOp(node.op, true);
      // The composed node's policy scopes every node its composition creates,
      // except where the composition itself declares a precision: a node it
      // built with an explicit computeType mirrors native's own internal type
      // there (e.g. the double reflection inside composeDigammaCore), which an
      // outer scope must not overwrite. noContraction only ever strengthens.
      const size_t first = out.nodes().size();
      // Coefficient/range selection is a property of this node's declared
      // compute precision, not of the enclosing storage lane. In particular
      // a wide reflection embedded in a narrow row must compose as binary64.
      const int computeWidth =
          node.computeType != DataType::UNKNOWN ? elementTypeInfo(node.computeType).valueBits : width;
      // ExprOp::FMA is the one composed ternary primitive (SELECT, the
      // framework's other ternary primitive, is always lane-mapped, never
      // derived): its real addend (node.c) has no slot in ExprComposition's
      // (a, b, width) signature, which every other composed op -- all
      // unary/binary -- never needs a third operand for. Route it to
      // composeFmaTernary with all three real operands directly instead of
      // through `composition` (composeFmaProbe, reached only by
      // laneReachOf's own two-input structural probe, never here).
      mapped[i] = node.op == ExprOp::FMA
                      ? composeFmaTernary(out, child(node.a), child(node.b), child(node.c), computeWidth)
                      : composition(out, child(node.a), child(node.b), computeWidth);
      for (size_t j = first; j < out.nodes().size(); ++j) {
        const ExprNode& inner = out.nodes()[j];
        out.setNodePolicy(Expr(&out, static_cast<int32_t>(j)),
                          inner.computeType != DataType::UNKNOWN ? inner.computeType : node.computeType,
                          inner.noContraction || node.noContraction);
      }
      asOutput[i] = mapped[i];
      // A meaning table's composition (integral promotion, float bitwise) states its own scope exit.
      if (integralMeaning == nullptr) mapped[i] = narrowComposedRoot(out, mapped[i], node, walkCompute);
      continue;
    }
    // A loop body is a standalone ExprGraph that can hold ops needing the same
    // composition, so it recurses rather than copying verbatim. Its walk computes
    // in the loop node's own scope, else the enclosing walk's (loopBodyTypeBinding).
    const DataType bodyCompute = node.computeType != DataType::UNKNOWN ? node.computeType : walkCompute;
    mapped[i] = copyExprNode(out, graph, static_cast<int32_t>(i), child, [&](const ExprGraph& body) {
      return composeExprGraphWith(body, composed, width, meanings, composedAtNode, composedAtContext, bodyCompute);
    });
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
    asOutput[i] = mapped[i];
  }
  if (graph.outputCount() == 0) return out;
  out.setRoot(asOutput[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(asOutput[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

// Whether a comparison between a value known to lie in [lo, hiExclusive)
// (one storage type's own representable range) and `constant` evaluates to
// the SAME boolean for every value that range represents. `valueOnLeft`
// states which side of `op` the non-constant operand is on (the mirrored
// comparison otherwise: `constant OP value` reads as `value OP' constant`
// for the reversed operator OP'). Returns false (not decided) for anything
// not strictly provable either way, which is the only safe default: this
// result goes straight into pruning a branch, so an unproven "maybe" must
// never be treated as a proof.
bool integralComparisonDecidedByRange(ExprOp op, bool valueOnLeft, double constant, double lo, double hiExclusive,
                                       bool& decidedTrue) {
  ExprOp valueCompare = op;
  if (!valueOnLeft) {
    switch (op) {
      case ExprOp::CMP_LT: valueCompare = ExprOp::CMP_GT; break;
      case ExprOp::CMP_LE: valueCompare = ExprOp::CMP_GE; break;
      case ExprOp::CMP_GT: valueCompare = ExprOp::CMP_LT; break;
      case ExprOp::CMP_GE: valueCompare = ExprOp::CMP_LE; break;
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE: break;  // symmetric
      default: return false;
    }
  }
  const double hiInclusive = hiExclusive - 1.0;
  // A value of the range equals only an integer inside it: a fraction or a
  // constant outside the range (an unsigned value against -1, sdLog1p's pole)
  // is never equal, whatever the value.
  const bool unrepresentable = constant != std::trunc(constant) || constant < lo || constant > hiInclusive;
  switch (valueCompare) {
    case ExprOp::CMP_EQ:  // value == constant
      if (unrepresentable) { decidedTrue = false; return true; }
      return false;
    case ExprOp::CMP_NE:  // value != constant
      if (unrepresentable) { decidedTrue = true; return true; }
      return false;
    case ExprOp::CMP_LT:  // value < constant
      if (constant <= lo) { decidedTrue = false; return true; }
      if (constant > hiInclusive) { decidedTrue = true; return true; }
      return false;
    case ExprOp::CMP_LE:  // value <= constant
      if (constant < lo) { decidedTrue = false; return true; }
      if (constant >= hiInclusive) { decidedTrue = true; return true; }
      return false;
    case ExprOp::CMP_GT:  // value > constant
      if (constant >= hiInclusive) { decidedTrue = false; return true; }
      if (constant < lo) { decidedTrue = true; return true; }
      return false;
    case ExprOp::CMP_GE:  // value >= constant
      if (constant > hiInclusive) { decidedTrue = false; return true; }
      if (constant <= lo) { decidedTrue = true; return true; }
      return false;
    default:
      return false;
  }
}

// Every node index `body`'s own structure directly depends on at `idx` --
// the same reference set planExprWalk's backward reachability pass follows:
// ordinary a/b/c children, or (for the two leaf-like ops with aux-table
// dependents instead) INPUT_GATHER's axisValues / BOUNDED_LOOP's
// initialValues.
void appendBodyChildren(const ExprGraph& body, int32_t idx, std::vector<int32_t>& out) {
  const ExprNode& node = body.nodes()[static_cast<size_t>(idx)];
  if (node.op == ExprOp::INPUT_GATHER) {
    for (int32_t axis : body.gatherInfo(idx).axisValues)
      if (axis >= 0) out.push_back(axis);
    return;
  }
  if (node.op == ExprOp::BOUNDED_LOOP) {
    for (int32_t init : body.loopBody(idx).initialValues)
      if (init >= 0) out.push_back(init);
    return;
  }
  if (node.a >= 0) out.push_back(node.a);
  if (node.b >= 0) out.push_back(node.b);
  if (node.c >= 0) out.push_back(node.c);
}

// foldDeadRangeBranches' definition, forward-declared above alongside
// composeExprGraphWith: a verbatim per-node rebuild (same leaf/aux-table/
// arity handling as composeExprGraphWith's own "nothing to substitute"
// path -- deliberately duplicated rather than shared, since this pass
// substitutes no primitive and so has no use for composeExprGraphWith's
// `composed`/`meanings` machinery), except a SELECT node whose
// deadSelectBranchInRange is provable collapses directly into its live
// branch's already-rebuilt Expr instead of rebuilding a new SELECT. Every
// original node, including a dropped dead branch's, still gets its own
// unconditional rebuild pass below (construction order processes every
// index once, exactly like composeExprGraphWith) -- but a node only the
// dead branch pointed to is never referenced by anything the new root
// reaches, so it is simply absent from `out`'s own reachability
// (planExprWalk's backward walk from the root, the same authority every
// lane and KernelSpec::validate()'s constant check already use) even
// though its rebuilt node still physically exists in `out.nodes()`, the
// same way any other unused append-only-arena entry would.
ExprGraph foldDeadRangeBranches(const ExprGraph& graph, double lo, double hiExclusive) {
  ExprGraph out;
  const auto& nodes = graph.nodes();
  std::vector<Expr> mapped(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto child = [&mapped](int32_t k) { return k >= 0 ? mapped[static_cast<size_t>(k)] : Expr(); };
    if (node.op == ExprOp::SELECT) {
      // Collapsing onto the live branch's own already-rebuilt node
      // deliberately skips this SELECT's own setNodePolicy call below: that
      // node may be shared by another live consumer elsewhere in the graph,
      // and a SELECT needing its own distinct computeType/noContraction
      // policy (the exotic "wide reflection embedded in a narrow row" case
      // composeExprGraphWith's own doc comments describe) is not a shape
      // deadSelectBranchInRange ever matches -- it only fires on a plain
      // own-storage-leaf-vs-constant comparison, never on one of those
      // specially-scoped nodes.
      const int32_t deadChild = deadSelectBranchInRange(graph, node, lo, hiExclusive);
      if (deadChild == node.b) {
        mapped[i] = child(node.c);
        continue;
      }
      if (deadChild == node.c) {
        mapped[i] = child(node.b);
        continue;
      }
    }
    // The loop body is a standalone ExprGraph in its own index space -- this
    // pass's range fold is scoped to the outer graph's own INPUT leaves
    // (deadSelectBranchInRange only ever matches those), so the body is
    // carried over unchanged rather than recursed into.
    mapped[i] = copyExprNode(out, graph, static_cast<int32_t>(i), child, copyLoopBodyVerbatim);
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (graph.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

bool hasDecidedRangeBranch(const ExprGraph& graph, double lo, double hiExclusive) {
  for (const ExprNode& node : graph.nodes())
    if (node.op == ExprOp::SELECT && deadSelectBranchInRange(graph, node, lo, hiExclusive) >= 0) return true;
  return false;
}
}  // namespace

bool storageRangeDecidesComparisons(DataType storage, double& lo, double& hiExclusive) {
  switch (storage) {
    case DataType::UINT32: lo = 0.0; hiExclusive = std::ldexp(1.0, 32); return true;
    case DataType::UINT64: lo = 0.0; hiExclusive = std::ldexp(1.0, 64); return true;
    default: return false;
  }
}

// A decided SELECT collapses onto its live branch (foldDeadRangeBranches), so
// its condition -- and the constant it compares against -- is no longer an
// operand of it: rangeFoldedReachability releases both, as emission does.
int32_t deadSelectBranchInRange(const ExprGraph& body, const ExprNode& select, double lo, double hiExclusive) {
  if (select.a < 0 || static_cast<size_t>(select.a) >= body.nodes().size()) return -1;
  const ExprNode& cond = body.nodes()[static_cast<size_t>(select.a)];
  switch (cond.op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      break;
    default:
      return -1;
  }
  if (cond.a < 0 || cond.b < 0 || static_cast<size_t>(cond.a) >= body.nodes().size() ||
      static_cast<size_t>(cond.b) >= body.nodes().size())
    return -1;
  const ExprNode& left = body.nodes()[static_cast<size_t>(cond.a)];
  const ExprNode& right = body.nodes()[static_cast<size_t>(cond.b)];
  double constant;
  bool valueOnLeft;
  if (left.op == ExprOp::INPUT && right.op == ExprOp::CONST_F) {
    constant = right.f;
    valueOnLeft = true;
  } else if (right.op == ExprOp::INPUT && left.op == ExprOp::CONST_F) {
    constant = left.f;
    valueOnLeft = false;
  } else {
    return -1;
  }
  bool decidedTrue = false;
  if (!integralComparisonDecidedByRange(cond.op, valueOnLeft, constant, lo, hiExclusive, decidedTrue)) return -1;
  return decidedTrue ? select.c : select.b;
}

std::vector<uint8_t> rangeFoldedReachability(const ExprGraph& body, const std::vector<uint8_t>& baseReachable,
                                             double lo, double hiExclusive) {
  const size_t n = body.nodes().size();
  std::vector<uint8_t> reachable = baseReachable;
  std::vector<int32_t> refs(n, 0);
  for (size_t i = 0; i < n; ++i) {
    if (!reachable[i]) continue;
    std::vector<int32_t> children;
    appendBodyChildren(body, static_cast<int32_t>(i), children);
    for (int32_t c : children)
      if (static_cast<size_t>(c) < n) refs[static_cast<size_t>(c)]++;
  }
  for (int32_t k = 0; k < body.outputCount(); ++k) {
    const int32_t idx = body.outputIndex(k);
    if (idx >= 0 && static_cast<size_t>(idx) < n) refs[static_cast<size_t>(idx)]++;
  }
  std::vector<int32_t> toRemove;
  for (size_t i = 0; i < n; ++i) {
    if (!reachable[i]) continue;
    const ExprNode& node = body.nodes()[i];
    if (node.op != ExprOp::SELECT) continue;
    const int32_t deadChild = deadSelectBranchInRange(body, node, lo, hiExclusive);
    if (deadChild < 0 || static_cast<size_t>(deadChild) >= n || !reachable[static_cast<size_t>(deadChild)]) continue;
    if (--refs[static_cast<size_t>(deadChild)] <= 0) toRemove.push_back(deadChild);
    // The collapsed SELECT no longer reads its condition either.
    const auto condition = static_cast<size_t>(node.a);
    if (reachable[condition] && --refs[condition] <= 0) toRemove.push_back(node.a);
  }
  while (!toRemove.empty()) {
    const int32_t idx = toRemove.back();
    toRemove.pop_back();
    if (idx < 0 || static_cast<size_t>(idx) >= n || !reachable[static_cast<size_t>(idx)]) continue;
    reachable[static_cast<size_t>(idx)] = 0;
    std::vector<int32_t> children;
    appendBodyChildren(body, idx, children);
    for (int32_t c : children) {
      if (static_cast<size_t>(c) >= n) continue;
      if (--refs[static_cast<size_t>(c)] <= 0 && reachable[static_cast<size_t>(c)]) toRemove.push_back(c);
    }
  }
  return reachable;
}

namespace {
// True when `graph` still holds a node the pass would expand -- either a
// `composed`-set op, or (under `integral`) an unannotated node with an
// integral meaning. Mirrors composeExprGraph's own per-node admission test
// exactly, so this never disagrees with it about when another pass is
// needed.
bool composedGraphHasMoreWork(const ExprGraph& graph, const std::vector<uint8_t>& composed, bool integral,
                              DataType storage, ComposedAtNode composedAtNode, void* composedAtContext) {
  for (const ExprNode& node : graph.nodes()) {
    const auto ordinal = static_cast<size_t>(node.op);
    if (ordinal < composed.size() && composed[ordinal] != 0) return true;
    if (composedAtNode != nullptr && composedAtNode(composedAtContext, node.op, node.computeType, 0)) return true;
    if (integral && node.computeType == DataType::UNKNOWN && exprIntegralCompositionFor(node.op, storage) != nullptr) return true;
  }
  return false;
}
}  // namespace

ExprGraph composeExprGraphToFixpoint(const ExprGraph& graph, const std::vector<uint8_t>& composed, int width,
                                      bool integral, DataType storage, ComposedAtNode composedAtNode,
                                      void* composedAtContext) {
  ExprGraph current = composeExprGraph(graph, composed, width, integral, storage, composedAtNode, composedAtContext);
  // One pass handles every case seen so far (ERF -> EXP, IGAMMA -> LGAMMA,
  // POLYGAMMA -> DIGAMMA all resolve in their very next pass, since LGAMMA/
  // DIGAMMA/EXP's own compositions call their internal core directly rather
  // than emitting a further token). The cap is a defensive backstop a sealed
  // lane's cycle-free compose graph (checkComposedExprCycles) never reaches.
  for (int pass = 0;
       pass < 8 && composedGraphHasMoreWork(current, composed, integral, storage, composedAtNode, composedAtContext);
       ++pass)
    current = composeExprGraph(current, composed, width, integral, storage, composedAtNode, composedAtContext);
  return current;
}

std::string checkComposedExprCycles(const std::vector<uint8_t>& composed, const std::vector<uint8_t>& unsafeLeaf,
                                     const std::vector<std::vector<ExprOp>>& reach, const char* laneName) {
  if (reach.size() < static_cast<size_t>(kExprOpCount))
    return std::string("KernelExpr lane ") + laneName + " sealed without its per-op reach";
  for (int op = 0; op < kExprOpCount; ++op) {
    if (static_cast<size_t>(op) >= composed.size() || composed[static_cast<size_t>(op)] == 0) continue;
    for (const ExprOp reachedOp : reach[static_cast<size_t>(op)]) {
      const size_t idx = static_cast<size_t>(reachedOp);
      if (idx < unsafeLeaf.size() && unsafeLeaf[idx] != 0) {
        return std::string("KernelExpr lane ") + laneName + " composes " + exprOpName(static_cast<ExprOp>(op)) +
               " into " + exprOpName(reachedOp) + ", which it rejects or supplies without composing";
      }
    }
  }
  // DFS cycle detection restricted to composed-op -> composed-op edges: an
  // edge into a mapped/supplied-only leaf is a dead end here (already proven
  // safe above), never part of a cycle composeExprGraphToFixpoint could fail
  // to terminate on.
  std::vector<int> state(kOpCount, 0);  // 0 unvisited, 1 in progress (on the DFS stack), 2 done
  std::vector<int> stack;
  std::string cycleError;
  std::function<bool(int)> visit = [&](int op) -> bool {
    state[static_cast<size_t>(op)] = 1;
    stack.push_back(op);
    for (const ExprOp reachedOp : reach[static_cast<size_t>(op)]) {
      const int next = static_cast<int>(reachedOp);
      if (static_cast<size_t>(next) >= composed.size() || composed[static_cast<size_t>(next)] == 0) continue;
      if (state[static_cast<size_t>(next)] == 1) {
        std::string cycle = exprOpName(static_cast<ExprOp>(next));
        for (size_t i = stack.size(); i-- > 0;) {
          cycle = std::string(exprOpName(static_cast<ExprOp>(stack[i]))) + " -> " + cycle;
          if (stack[i] == next) break;
        }
        cycleError = std::string("KernelExpr lane ") + laneName + " composes a cycle: " + cycle;
        return true;
      }
      if (state[static_cast<size_t>(next)] == 0 && visit(next)) return true;
    }
    stack.pop_back();
    state[static_cast<size_t>(op)] = 2;
    return false;
  };
  for (int op = 0; op < kExprOpCount; ++op) {
    if (static_cast<size_t>(op) >= composed.size() || composed[static_cast<size_t>(op)] == 0) continue;
    if (state[static_cast<size_t>(op)] == 0 && visit(op)) return cycleError;
  }
  return "";
}

namespace {
// widenDeterminateUnderflowGraph's value-range walk: a closed interval per
// node over every input value (NaN is outside every interval; it never makes
// a range exclude zero). `empty` marks an unreachable SELECT arm.
struct UnderflowRange {
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  bool empty = false;
  static UnderflowRange point(double v) { return {v, v, false}; }
  static UnderflowRange span(double lo, double hi) { return {lo, hi, false}; }
  static UnderflowRange none() { return {0.0, 0.0, true}; }
  bool isPoint() const { return !empty && lo == hi; }
  bool excludesZero() const { return !empty && (lo > 0.0 || hi < 0.0); }
  double minMagnitude() const { return lo > 0.0 ? lo : (hi < 0.0 ? -hi : 0.0); }
};

UnderflowRange underflowHull(const UnderflowRange& a, const UnderflowRange& b) {
  if (a.empty) return b;
  if (b.empty) return a;
  return UnderflowRange::span(std::min(a.lo, b.lo), std::max(a.hi, b.hi));
}

UnderflowRange underflowIntersect(const UnderflowRange& a, double lo, double hi) {
  if (a.empty) return a;
  const double l = std::max(a.lo, lo), h = std::min(a.hi, hi);
  return l > h ? UnderflowRange::none() : UnderflowRange::span(l, h);
}

// The hull of candidate endpoint values; a NaN candidate (inf - inf, 0 * inf,
// inf / inf) means the bound is unknown, so the range is everything.
UnderflowRange underflowCandidates(std::initializer_list<double> values) {
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (double v : values) {
    if (std::isnan(v)) return {};
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  return UnderflowRange::span(lo, hi);
}

// The smallest nonzero magnitude `type` holds; a value at or below half of it
// rounds to a zero there (round to nearest even). An integer conversion
// truncates, so anything below 1 can become 0.
double underflowZeroThreshold(DataType type) {
  switch (type) {
    case DataType::DOUBLE: return std::numeric_limits<double>::denorm_min() / 2.0;
    case DataType::FLOAT32: return static_cast<double>(std::numeric_limits<float>::denorm_min()) / 2.0;
    case DataType::HALF: return std::ldexp(1.0, -25);
    case DataType::BFLOAT16: return std::ldexp(1.0, -134);
    default: return 1.0;
  }
}

UnderflowRange underflowRounded(const UnderflowRange& r, DataType type) {
  if (!r.excludesZero() || r.minMagnitude() > underflowZeroThreshold(type)) return r;
  return underflowHull(r, UnderflowRange::point(0.0));
}

bool underflowTruthValued(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT: case ExprOp::CMP_LE: case ExprOp::CMP_GT: case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ: case ExprOp::CMP_NE: case ExprOp::AND: case ExprOp::OR:
    case ExprOp::NOT: case ExprOp::TRUTH:
      return true;
    default:
      return false;
  }
}

// A float operation whose own result a flushing device may round to zero:
// the nodes a determinate underflow can START at.
bool underflowArithmetic(ExprOp op) {
  switch (op) {
    case ExprOp::NEG: case ExprOp::ABS: case ExprOp::EXP: case ExprOp::EXPM1: case ExprOp::LOG:
    case ExprOp::LOG10: case ExprOp::LOG2:
    case ExprOp::LOG1P: case ExprOp::SQRT: case ExprOp::SQRT_SEED: case ExprOp::TANH: case ExprOp::SIN:
    case ExprOp::COS: case ExprOp::TAN: case ExprOp::ERF: case ExprOp::ERFC: case ExprOp::ADD: case ExprOp::SUB:
    case ExprOp::MUL: case ExprOp::DIV: case ExprOp::POW: case ExprOp::ATAN2: case ExprOp::ASIN:
    case ExprOp::ACOS: case ExprOp::ATAN: case ExprOp::SINH: case ExprOp::COSH: case ExprOp::ASINH:
    case ExprOp::ACOSH: case ExprOp::ATANH: case ExprOp::FMOD: case ExprOp::REMAINDER: case ExprOp::FMA:
      return true;
    default:
      return false;
  }
}

// Every op a widened cone may hold: the arithmetic above, the value
// selections and roundings, and the truth-valued ops that read cone values.
bool underflowWidenable(ExprOp op) {
  if (underflowArithmetic(op) || underflowTruthValued(op)) return true;
  switch (op) {
    case ExprOp::SELECT: case ExprOp::MIN: case ExprOp::MAX: case ExprOp::FLOOR: case ExprOp::CEIL:
    case ExprOp::ROUND: case ExprOp::RINT: case ExprOp::TRUNC: case ExprOp::STORAGE_ROUND: case ExprOp::CONVERT:
      return true;
    default:
      return false;
  }
}

class UnderflowRangeWalk {
 public:
  UnderflowRangeWalk(const ExprGraph& graph, DataType valueStorage)
      : nodes_(graph.nodes()), valueStorage_(valueStorage), memo_(graph.nodes().size()), known_(graph.nodes().size(), 0) {}

  bool exhausted() const { return exhausted_; }

  // `refined` holds the SELECT-arm restrictions in effect: node -> its range
  // on that arm. Memoized only outside every arm.
  UnderflowRange of(int32_t i, const std::vector<std::pair<int32_t, UnderflowRange>>& refined) {
    if (exhausted_ || ++steps_ > kStepBudget) {
      exhausted_ = true;
      return {};
    }
    for (const auto& r : refined)
      if (r.first == i) return r.second;
    const size_t at = static_cast<size_t>(i);
    if (refined.empty() && known_[at]) return memo_[at];
    const UnderflowRange r = compute(i, refined);
    if (refined.empty()) {
      memo_[at] = r;
      known_[at] = 1;
    }
    return r;
  }

 private:
  // A body the walk cannot finish within this many node visits keeps its
  // original program: an unfinished walk never widens.
  static constexpr size_t kStepBudget = 200000;

  UnderflowRange compute(int32_t i, const std::vector<std::pair<int32_t, UnderflowRange>>& refined) {
    const ExprNode& n = nodes_[static_cast<size_t>(i)];
    const auto arg = [&](int32_t k) { return of(k, refined); };
    switch (n.op) {
      case ExprOp::CONST_F: return UnderflowRange::point(n.f);
      case ExprOp::NEG: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(-a.hi, -a.lo);
      }
      case ExprOp::ABS: {
        const UnderflowRange a = arg(n.a);
        if (a.empty || a.lo >= 0.0) return a;
        if (a.hi <= 0.0) return UnderflowRange::span(-a.hi, -a.lo);
        return UnderflowRange::span(0.0, std::max(-a.lo, a.hi));
      }
      case ExprOp::EXP: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::exp(a.lo), std::exp(a.hi));
      }
      case ExprOp::EXPM1: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::expm1(a.lo), std::expm1(a.hi));
      }
      case ExprOp::LOG: {
        const UnderflowRange a = arg(n.a);
        return a.empty || a.lo <= 0.0 ? UnderflowRange() : UnderflowRange::span(std::log(a.lo), std::log(a.hi));
      }
      case ExprOp::LOG10: {
        const UnderflowRange a = arg(n.a);
        return a.empty || a.lo <= 0.0 ? UnderflowRange() : UnderflowRange::span(std::log10(a.lo), std::log10(a.hi));
      }
      case ExprOp::LOG2: {
        const UnderflowRange a = arg(n.a);
        return a.empty || a.lo <= 0.0 ? UnderflowRange() : UnderflowRange::span(std::log2(a.lo), std::log2(a.hi));
      }
      case ExprOp::LOG1P: {
        const UnderflowRange a = arg(n.a);
        return a.empty || a.lo <= -1.0 ? UnderflowRange() : UnderflowRange::span(std::log1p(a.lo), std::log1p(a.hi));
      }
      case ExprOp::SQRT:
      case ExprOp::SQRT_SEED: {
        const UnderflowRange a = arg(n.a);
        return a.empty || a.lo < 0.0 ? UnderflowRange() : UnderflowRange::span(std::sqrt(a.lo), std::sqrt(a.hi));
      }
      case ExprOp::TANH: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::tanh(a.lo), std::tanh(a.hi));
      }
      case ExprOp::ERF: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::erf(a.lo), std::erf(a.hi));
      }
      case ExprOp::ERFC: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::erfc(a.hi), std::erfc(a.lo));
      }
      case ExprOp::ATAN: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::atan(a.lo), std::atan(a.hi));
      }
      case ExprOp::SIN:
      case ExprOp::COS: return UnderflowRange::span(-1.0, 1.0);
      case ExprOp::ADD: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        return underflowCandidates({a.lo + b.lo, a.hi + b.hi});
      }
      case ExprOp::SUB: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        return underflowCandidates({a.lo - b.hi, a.hi - b.lo});
      }
      case ExprOp::MUL: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        return underflowCandidates({a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi});
      }
      case ExprOp::DIV: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        if (b.lo <= 0.0 && b.hi >= 0.0) return {};
        return underflowCandidates({a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi});
      }
      case ExprOp::MIN: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        return UnderflowRange::span(std::min(a.lo, b.lo), std::min(a.hi, b.hi));
      }
      case ExprOp::MAX: {
        const UnderflowRange a = arg(n.a), b = arg(n.b);
        if (a.empty || b.empty) return UnderflowRange::none();
        return UnderflowRange::span(std::max(a.lo, b.lo), std::max(a.hi, b.hi));
      }
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC: {
        const UnderflowRange a = arg(n.a);
        return a.empty ? a : UnderflowRange::span(std::floor(a.lo), std::ceil(a.hi));
      }
      case ExprOp::STORAGE_ROUND: return underflowRounded(arg(n.a), valueStorage_);
      case ExprOp::CONVERT: return underflowRounded(arg(n.a), exprConvertTarget(n));
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::NOT:
      case ExprOp::TRUTH: return UnderflowRange::span(0.0, 1.0);
      case ExprOp::SELECT: return select(n, refined);
      default: return {};
    }
  }

  // select(p OP c, t, f) with c a known point restricts p on each arm: the
  // clamp sdExp uses (select(x > hi, hi, select(x < lo, lo, x))) yields
  // exactly [lo, hi]. Bounds stay closed, which only ever widens a range.
  UnderflowRange select(const ExprNode& n, const std::vector<std::pair<int32_t, UnderflowRange>>& refined) {
    const ExprNode& cond = nodes_[static_cast<size_t>(n.a)];
    std::vector<std::pair<int32_t, UnderflowRange>> onTrue = refined, onFalse = refined;
    const bool ordered = cond.op == ExprOp::CMP_LT || cond.op == ExprOp::CMP_LE || cond.op == ExprOp::CMP_GT ||
                         cond.op == ExprOp::CMP_GE;
    if (ordered) {
      const UnderflowRange p = of(cond.a, refined), q = of(cond.b, refined);
      if (q.isPoint()) {
        const double c = q.lo, inf = std::numeric_limits<double>::infinity();
        const bool greater = cond.op == ExprOp::CMP_GT || cond.op == ExprOp::CMP_GE;
        const UnderflowRange whenTrue = greater ? underflowIntersect(p, c, inf) : underflowIntersect(p, -inf, c);
        const UnderflowRange whenFalse = greater ? underflowIntersect(p, -inf, c) : underflowIntersect(p, c, inf);
        onTrue.emplace_back(cond.a, whenTrue);
        onFalse.emplace_back(cond.a, whenFalse);
        if (whenTrue.empty) return of(n.c, onFalse);
        if (whenFalse.empty) return of(n.b, onTrue);
      }
    }
    return underflowHull(of(n.b, onTrue), of(n.c, onFalse));
  }

  const std::vector<ExprNode>& nodes_;
  const DataType valueStorage_;
  std::vector<UnderflowRange> memo_;
  std::vector<uint8_t> known_;
  size_t steps_ = 0;
  bool exhausted_ = false;
};
}  // namespace

ExprGraph widenDeterminateUnderflowGraph(const ExprGraph& graph, DataType compute, DataType valueStorage) {
  const auto& nodes = graph.nodes();
  if (nodes.empty() || graph.outputCount() == 0) return graph;
  // Loop bodies and gathers carry operands outside a / b / c; the cone walk
  // below follows only those three, so such a body keeps its program.
  for (const ExprNode& node : nodes)
    if (node.op == ExprOp::BOUNDED_LOOP || node.op == ExprOp::INPUT_GATHER) return graph;

  const auto scopeOf = [&](size_t i) {
    return nodes[i].computeType == DataType::UNKNOWN ? compute : nodes[i].computeType;
  };
  UnderflowRangeWalk walk(graph, valueStorage);
  const double float32Normal = static_cast<double>(std::numeric_limits<float>::min());
  std::vector<uint8_t> cone(nodes.size(), 0);
  bool any = false;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto operandInCone = [&](int32_t k) { return k >= 0 && cone[static_cast<size_t>(k)] != 0; };
    if (operandInCone(node.a) || operandInCone(node.b) || operandInCone(node.c)) {
      cone[i] = 1;
      continue;
    }
    if (!underflowArithmetic(node.op) || scopeOf(i) != DataType::FLOAT32) continue;
    const UnderflowRange r = walk.of(static_cast<int32_t>(i), {});
    if (walk.exhausted()) return graph;
    if (r.excludesZero() && r.minMagnitude() < float32Normal) {
      cone[i] = 1;
      any = true;
    }
  }
  if (!any) return graph;
  for (size_t i = 0; i < nodes.size(); ++i)
    if (cone[i] && !underflowWidenable(nodes[i].op)) return graph;

  ExprGraph out;
  std::vector<Expr> scoped(nodes.size()), wide(nodes.size());
  const auto resultType = [&](size_t k) {
    return nodes[k].op == ExprOp::CONVERT ? exprConvertTarget(nodes[k]) : scopeOf(k);
  };
  // A value as DOUBLE: its own (already rounded) value converted exactly.
  const auto wideOf = [&](int32_t k) -> Expr {
    const size_t at = static_cast<size_t>(k);
    if (!wide[at].valid()) {
      Expr v = scoped[at];
      const DataType t = resultType(at);
      if (t != compute && t != DataType::DOUBLE) v = out.convert(v, compute);
      wide[at] = t == DataType::DOUBLE ? v : out.convert(v, DataType::DOUBLE);
    }
    return wide[at];
  };
  const auto identityBody = [](const ExprGraph& body) { return body; };
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const int32_t at = static_cast<int32_t>(i);
    const bool truth = underflowTruthValued(node.op);
    if (!cone[i] || node.op == ExprOp::STORAGE_ROUND || node.op == ExprOp::CONVERT ||
        (truth && node.op != ExprOp::CMP_LT && node.op != ExprOp::CMP_LE && node.op != ExprOp::CMP_GT &&
         node.op != ExprOp::CMP_GE && node.op != ExprOp::CMP_EQ && node.op != ExprOp::CMP_NE)) {
      // Outside the cone, a rounding, or a logical op over truths: the node as
      // it was, on its operands' own (rounded) values.
      scoped[i] = copyExprNode(out, graph, at, [&](int32_t k) { return k >= 0 ? scoped[static_cast<size_t>(k)] : Expr(); },
                               identityBody);
      out.setNodePolicy(scoped[i], node.computeType, node.noContraction);
      continue;
    }
    // A cone value op or comparison evaluates in DOUBLE on DOUBLE operands
    // (a truth operand -- a SELECT condition -- stays as it is).
    Expr widened = copyExprNode(
        out, graph, at,
        [&](int32_t k) {
          if (k < 0) return Expr();
          return underflowTruthValued(nodes[static_cast<size_t>(k)].op) ? scoped[static_cast<size_t>(k)] : wideOf(k);
        },
        identityBody);
    out.setNodePolicy(widened, DataType::DOUBLE, node.noContraction);
    if (truth) {
      scoped[i] = widened;
      continue;
    }
    // Native's own rounding of this node into its scope type (FLOAT32 keeps
    // every subnormal: the device's f64 -> f32 conversion is the subnormal-
    // exact legalization), then that rounded value for every consumer.
    const DataType round = scopeOf(i);
    scoped[i] = round == DataType::DOUBLE ? widened : out.convert(widened, round);
    if (round == DataType::DOUBLE) wide[i] = widened;
  }
  out.setRoot(scoped[static_cast<size_t>(graph.rootIndex())]);
  for (int32_t k = 1; k < graph.outputCount(); ++k) out.addOutput(scoped[static_cast<size_t>(graph.outputIndex(k))]);
  return out;
}

std::vector<std::string> logarithmTableSelfCheck() {
  using math::kernel::kLogDoubleFloatInverse;
  using math::kernel::kLogDoubleFloatLogHi;
  using math::kernel::kLogDoubleFloatLogLo;
  using math::kernel::kLogDoubleFloatTableBits;
  using math::kernel::kLogDoubleFloatTableSize;
  constexpr uint32_t kOff = 0x3f330000u;
  constexpr int kTableShift = 23 - kLogDoubleFloatTableBits;
  std::vector<std::string> defects;
  auto hex = [](double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%a", value);
    return std::string(text);
  };
  auto valueOfBits = [](uint32_t word) {
    return std::ldexp(1.0 + static_cast<double>(word & 0x7fffffu) / 8388608.0, static_cast<int>(word >> 23) - 127);
  };
  auto isBinary32 = [](double value) { return static_cast<double>(static_cast<float>(value)) == value; };
  for (int i = 0; i < kLogDoubleFloatTableSize; ++i) {
    const std::string at = "LOG_DOUBLE_FLOAT_TABLE[" + std::to_string(i) + "] ";
    const uint32_t first = kOff + (static_cast<uint32_t>(i) << kTableShift);
    const double low = valueOfBits(first), high = valueOfBits(first + (1u << kTableShift));
    double reciprocal = 1.0;
    if (!(low <= 1.0 && 1.0 < high)) {
      int binade = 0;
      const double mantissa = std::frexp(2.0 / (low + high), &binade);
      reciprocal = std::ldexp(std::nearbyint(std::ldexp(mantissa, 12)), binade - 12);
    }
    const double inverse = kLogDoubleFloatInverse[i], hi = kLogDoubleFloatLogHi[i], lo = kLogDoubleFloatLogLo[i];
    if (inverse != reciprocal)
      defects.push_back(at + "inverse pinned=" + hex(inverse) + " derived=" + hex(reciprocal));
    if (!isBinary32(hi) || !isBinary32(lo))
      defects.push_back(at + "logHi/logLo not binary32 values: hi=" + hex(hi) + " lo=" + hex(lo));
    if (reciprocal == 1.0) {
      if (!(hi == 0.0 && std::signbit(hi) && lo == 0.0 && !std::signbit(lo)))
        defects.push_back(at + "the subinterval holding 1 must pin -0.0 / +0.0, has hi=" + hex(hi) + " lo=" + hex(lo));
      continue;
    }
    const double logC = -std::log(reciprocal);
    const double sum = hi + lo;  // exact: lo lies below hi's last bit
    if (!(std::fabs(sum - logC) <= std::ldexp(std::fabs(logC), -45)))
      defects.push_back(at + "hi + lo=" + hex(sum) + " is not -ln(1/c)=" + hex(logC) + " to 2^-45 relative");
    if (static_cast<float>(sum) != static_cast<float>(hi))
      defects.push_back(at + "hi=" + hex(hi) + " is not the binary32 rounding of hi + lo=" + hex(sum));
  }
  // Contraction canary (ADR-0196 P1 / P2), through the leaf's own scalar lane and compiled with this TU's flags --
  // the flags every host TU gets (CompilerOptimizations.cmake's -ffp-contract=off). (1 + e)(1 - e) - 1 with e = 2^-27
  // (2^-13 at binary32): the product 1 - e^2 rounds to 1 (it is the midpoint at binary64, ties-to-even; nearer 1 at
  // binary32), so the unfused result is +0, while a contracted fma returns -e^2. volatile keeps the operands out of
  // compile-time folding.
  {
    using Lane64 = math::kernel::ScalarCompositionLane<64>;
    volatile double a = 1.0 + std::ldexp(1.0, -27), b = 1.0 - std::ldexp(1.0, -27), c = -1.0;
    Lane64 m;
    const double result =
        Lane64::valueOf(m.add(m.mul(Lane64::of(a), Lane64::of(b)), Lane64::of(c)));
    if (!(result == 0.0 && !std::signbit(result)))
      defects.push_back("CONTRACTION_CANARY binary64: (1+2^-27)(1-2^-27) + -1 gave " + hex(result) +
                        ", not the unfused +0x0p+0; this build fuses a multiply into an add (-ffp-contract)");
  }
  {
    using Lane32 = math::kernel::ScalarCompositionLane<32>;
    volatile float a = 1.0f + std::ldexp(1.0f, -13), b = 1.0f - std::ldexp(1.0f, -13), c = -1.0f;
    Lane32 m;
    const float result = Lane32::valueOf(m.add(m.mul(Lane32::of(a), Lane32::of(b)), Lane32::of(c)));
    if (!(result == 0.0f && !std::signbit(result)))
      defects.push_back("CONTRACTION_CANARY binary32: (1+2^-13)(1-2^-13) + -1 gave " + hex(result) +
                        ", not the unfused +0x0p+0; this build fuses a multiply into an add (-ffp-contract)");
  }
  return defects;
}

}  // namespace kernelspec
}  // namespace sd
