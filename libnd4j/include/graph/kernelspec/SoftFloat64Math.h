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

#ifndef LIBND4J_KERNELSPEC_SOFTFLOAT64MATH_H
#define LIBND4J_KERNELSPEC_SOFTFLOAT64MATH_H

// Binary64 functions beyond IEEE arithmetic, on the integer words of SoftFloat64.h (ADR-0184): the ONE definition every
// lane binds through its own Prims, as the arithmetic of SoftFloat64.h is bound. A DOUBLE value is its bit pattern, and
// every function here returns the bits the native C function returns for it.
//
// This header needs one primitive beyond the vocabulary of SoftFloat64.h:
//   RemU(a, b)   the unsigned remainder of two words; b is never zero for a value the algorithms below pass
//
// fmod and remainder (exact, bit for bit the C functions)
//   Both are the integer significand reduction of KernelExprIeeeMlir.h's composeFmodExact at the 64-bit width. With
//   x = sx * 2^(ex - 1075) and y = sy * 2^(ey - 1075) (sx, sy in [2^52, 2^53), a subnormal normalized as unpack does),
//   |x| mod |y| is (sx * 2^(ex - ey)) mod sy: start from sx mod sy and repeat "shift the running remainder left by
//   up to 11 bits, reduce it with RemU" until the exponent gap is spent. The running remainder is below sy < 2^53, so
//   a shift of 11 never leaves 64 bits, and every step is exact: the result is x - trunc(x / y) * y with no rounding at
//   all, a multiple of y's last place below |y|, packed back through the one round/pack routine.
//   remainder runs the same reduction in half units of y (one more fractional bit) against the modulus 4 * sy, so the
//   residue modulo 2|y| carries the parity of the quotient: residue >= 2 sy means an odd quotient, the residue modulo
//   |y| follows by one subtraction, and the nearest-integer decision (above half of |y|, or exactly half with an odd
//   quotient) picks the result r or r - |y|. Its magnitude never exceeds |y| / 2, so it is exact too. The reduction
//   takes 9 bits per round there (the modulus is below 2^55).
//   The rounds are the fixed bound the largest exponent gap needs (2046 - (-51) = 2097 for fmod, one more for
//   remainder), and a round past a lane's own gap changes nothing (shift 0, remainder of a value already below the
//   modulus), so a lane runs the loop for its whole space.
//   Special values, as C's: a NaN operand gives that NaN quieted (x first); x infinite or y zero gives the positive quiet
//   NaN 0x7FF8000000000000; y infinite or x zero gives x; |x| < |y| (for remainder, |x| below |y| / 2) gives x; a zero
//   result takes the sign of x.
//
// exp, log, pow, atan, atan2 (the bodies of KernelExprMath, run on these words)
//   KernelExprMath.h / .cpp author each function once, over a small vocabulary: add, sub, mul, div, fma, the roundings,
//   comparisons, select, and a float's bit pattern as an integer. log is composeLogarithm<64> (the reduction on the
//   bits, fdlibm e_log.c's kernel), pow is composeExponentiation<64> (y log|x| carried as a double-double into the one
//   exp), atan is composeAtan (fdlibm s_atan.c), exp is expCore (the Cody-Waite reduction by ln2, a degree-13 Taylor
//   kernel, two exact power-of-two scalings) and atan2 is composeAtan2 over atan. Here the vocabulary is bound to the
//   exact operations above (MathLane), so each function returns the bits its body returns on a device whose binary64
//   operations are IEEE and whose multiply-add is fused (the Vulkan f64 path, VulkanF64Math.cpp), on every lane that
//   binds the Prims: no lane keeps a transcription of the numerics, and a DOUBLE row stops depending on a vendor
//   library.
//   The graph-shaped bodies (exp, atan2, the exp inside pow) run through evaluate(), which walks the ExprGraph node by
//   node on the same operations.
//   Accuracy. Every operation is correctly rounded, so the figures are the bodies' own: exp, log and atan within 1 ulp of
//   the true value (VulkanF64Math.cpp, measured against 113-bit references over the whole range); atan2 within 3 ulp
//   (atan's 1, the quotient's rounding, the fold pi - atan and pi's own rounding); pow within 1.5 ulp for |y| <= 100,
//   its error being the logarithm's 3e-18 relative error times |y log x|, which stays below 11 ulp wherever the result
//   is finite (|y log x| < 746). TranscendentalUlpBounds.h declares the distance to native's libm from these.
//   Special values are C99 Annex F's. A signaling NaN operand of pow is outside it: Annex F gives pow(x, 0) and
//   pow(1, y) as 1 for any NaN, where glibc returns a quiet NaN for a signaling one.

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/SoftFloat64.h>
#include <system/common.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

template <typename Prims>
class SoftFloat64Math : public SoftFloat64<Prims> {
 public:
  using Soft = SoftFloat64<Prims>;
  using V = typename Prims::Value;
  using Unpacked = typename Soft::Unpacked;

  using Soft::Soft;
  using Soft::c;
  using Soft::Add;
  using Soft::Sub;
  using Soft::Xor;
  using Soft::Shl;
  using Soft::Shru;
  using Soft::Eq;
  using Soft::Ne;
  using Soft::Ult;
  using Soft::Ugt;
  using Soft::Uge;
  using Soft::Slt;
  using Soft::Sge;
  using Soft::Sel;
  using Soft::bOr;
  using Soft::bAnd;
  using Soft::bNot;
  using Soft::loop;
  using Soft::clz64;
  using Soft::unpack;
  using Soft::roundPack;
  using Soft::quiet;
  using Prims::RemU;

  // The rounds and bits per round of the two reductions (see the algorithm note above)
  static constexpr int kFmodChunk = 11;
  static constexpr int kFmodRounds = 191;      // ceil(2097 / 11)
  static constexpr int kRemainderChunk = 9;
  static constexpr int kRemainderRounds = 234;  // ceil(2098 / 9)

  // C's fmod: x - trunc(x / y) * y, exactly, with the sign of x
  V fmod(V x, V y) {
    Unpacked a = unpack(x), q = unpack(y);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(a.isInf, q.isZero);
    V identity = bOr(q.isInf, a.isZero);
    V usable = bNot(bOr(bOr(anyNaN, invalid), identity));
    // the lanes whose result is not the reduction's run it on 1.0 / 1.0, so no shift or division is ever undefined
    V sigX = Sel(usable, a.sig, c(Soft::kHiddenBit));
    V sigY = Sel(usable, q.sig, c(Soft::kHiddenBit));
    V ex = Sel(usable, a.exp, c(1023));
    V ey = Sel(usable, q.exp, c(1023));
    V gap = Sub(ex, ey);
    V left = Sel(Sge(gap, c(0)), gap, c(0));
    V rem = reduceShifted(RemU(sigX, sigY), left, sigY, kFmodChunk, kFmodRounds);
    V res = Sel(Eq(rem, c(0)), a.signBit, scaledMagnitude(a.signBit, rem, Sub(ey, c(52))));
    res = Sel(bOr(identity, Slt(gap, c(0))), x, res);
    res = Sel(invalid, c(Soft::kQuietNaN), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), quiet(y)), res);
    return res;
  }

  // C's remainder: x - n * y for the integer n nearest x / y (ties to even), exactly; a zero result has the sign of x
  V remainder(V x, V y) {
    Unpacked a = unpack(x), q = unpack(y);
    V anyNaN = bOr(a.isNaN, q.isNaN);
    V invalid = bOr(a.isInf, q.isZero);
    V identity = bOr(q.isInf, a.isZero);
    V usable = bNot(bOr(bOr(anyNaN, invalid), identity));
    V sigX = Sel(usable, a.sig, c(Soft::kHiddenBit));
    V sigY = Sel(usable, q.sig, c(Soft::kHiddenBit));
    V ex = Sel(usable, a.exp, c(1023));
    V ey = Sel(usable, q.exp, c(1023));
    // half units of y: |x| = sx * 2^rounds, |y| = 2 sy, the modulus 2 |y| = 4 sy
    V rounds = Add(Sub(ex, ey), c(1));
    V left = Sel(Sge(rounds, c(0)), rounds, c(0));
    V whole = Shl(sigY, c(1));
    V residue = reduceShifted(sigX, left, Shl(sigY, c(2)), kRemainderChunk, kRemainderRounds);
    V odd = Uge(residue, whole);
    V rem = Sel(odd, Sub(residue, whole), residue);
    V above = bOr(Ugt(rem, sigY), bAnd(Eq(rem, sigY), odd));
    V magnitude = Sel(above, Sub(whole, rem), rem);
    V sign = Sel(above, Xor(a.signBit, c(Soft::kSignBit)), a.signBit);
    V res = Sel(Eq(magnitude, c(0)), a.signBit, scaledMagnitude(sign, magnitude, Sub(ey, c(53))));
    res = Sel(bOr(identity, Slt(rounds, c(0))), x, res);
    res = Sel(invalid, c(Soft::kQuietNaN), res);
    res = Sel(anyNaN, Sel(a.isNaN, quiet(x), quiet(y)), res);
    return res;
  }

 private:
  // (rem << left) mod modulus for rem < modulus and left >= 0, `chunk` bits of the shift per round, `rounds` rounds
  V reduceShifted(V rem, V left, V modulus, int chunk, int rounds) {
    std::vector<V> done = loop(rounds, {rem, left, modulus}, [&](const std::vector<V>& carried) {
      V width = c(static_cast<uint64_t>(chunk));
      V step = Sel(Ult(carried[1], width), carried[1], width);
      return std::vector<V>{RemU(Shl(carried[0], step), carried[2]), Sub(carried[1], step), carried[2]};
    });
    return done[0];
  }

  // sign * magnitude * 2^(unitBiased - 1023) for a nonzero word magnitude below 2^62 holding at most 53 significant
  // bits: exact, subnormal results included
  V scaledMagnitude(V signBit, V magnitude, V unitBiased) {
    V lz = clz64(magnitude);
    V sig = Shl(magnitude, Sub(lz, c(1)));
    return roundPack(Shru(signBit, c(63)), Sub(Add(unitBiased, c(63)), lz), sig, kSoftF64);
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SOFTFLOAT64MATH_H
