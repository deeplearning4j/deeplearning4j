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

#include <graph/kernelspec/RandomGenerationContract.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <graph/RandomGenerator.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <math/PhiloxConstants.h>
#include <ops/declarable/helpers/random.h>
#include <system/op_enums.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <types/bfloat16.h>
#include <types/types.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sd {
namespace kernelspec {

namespace {
// A pure-constant Expr, routed through whichever ExprGraph `any` already
// belongs to -- every builder below that is not itself handed an ExprGraph&
// still has one indirectly through its Expr operands (Expr::graph()).
inline Expr konst(Expr any, double v) { return any.graph()->c(v); }
// sd_log<T, T> read as a T.
Expr storageLog(Expr x) { return storageRound(logEquation(x)); }

// PTRS's log-domain test: log(V) + logInvAlpha - log(a/us^2 + b) <= bound.
Expr poissonPtrsLogAccept(Expr V, Expr us, const PoissonPtrsInvariants& inv, Expr bound) {
  return log(V) + inv.logInvAlpha - log(inv.a / (us * us) + inv.b) <= bound;
}

// The legacy identity's PTRS bound, CounterSampling::poissonLogBound
// (random_ops.h): log(k!) from the logFactorialSmall table for k < 10,
// otherwise numpy's random_loggam series inside the rearranged form whose
// O(lambda log lambda) terms cancel analytically. Modern samplePoisson
// subtracts sd_lgamma(k + 1) instead (poissonLogBound below); the two round
// apart in float storage and flip PTRS acceptances, so each identity reads
// its own.
Expr counterSamplingPoissonLogBound(Expr k, Expr lambda, Expr logLambda) {
  static constexpr double kLogFactorial[10] = {0.0, 0.0, 0.69314718055994530942, 1.79175946922805500081,
                                               3.17805383034794561964, 4.78749174278204599425,
                                               6.57925121201010099506, 8.52516136106541430017,
                                               10.6046029027452502284, 12.8018274800814696112};
  Expr logFactorial = konst(k, 0.0);
  for (int i = 2; i < 10; ++i)
    logFactorial = select(eq(k, konst(k, i)), konst(k, kLogFactorial[i]), logFactorial);
  Expr small = -lambda + k * logLambda - logFactorial;
  // Horner order, highest power of 1/x0^2 first.
  static constexpr double kSeries[10] = {-1.39243221690590e+00, 1.796443723688307e-01, -2.955065359477124e-02,
                                         6.410256410256410e-03, -1.917526917526918e-03, 8.417508417508418e-04,
                                         -5.952380952380952e-04, 7.936507936507937e-04, -2.777777777777778e-03,
                                         8.333333333333333e-02};
  Expr x0 = k + 1.0;
  Expr x2 = 1.0 / (x0 * x0);
  Expr series = konst(k, kSeries[0]);
  for (int i = 1; i < 10; ++i) series = series * x2 + kSeries[i];
  // log1pOf: Goldberg's log(w) * d / (w - 1), w = 1 + d, exactly d when w == 1.
  Expr d = (lambda - x0) / x0;
  Expr w = d + 1.0;
  Expr log1p = select(eq(w, konst(w, 1.0)), d, log(w) * (d / (w - 1.0)));
  Expr large = k * log1p + (x0 - lambda) - log(x0) * 0.5 - 0.91893853320467274178 - series / x0;
  return select(k < 10.0, small, large);
}
}  // namespace

IntegerRandomUniformProgram integerRandomUniformProgram(DataType storage) {
  IntegerRandomUniformProgram program;
  program.storage = storage;
  // The unsigned integer of the same width (ElementTypeTable.h's integerDataType),
  // not a hand-listed signed/unsigned pair per width; 64-bit storage additionally
  // needs DOUBLE compute to span its full range.
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (!info.isInteger()) THROW_EXCEPTION("integer uniform requires arithmetic integer storage");
  program.unsignedStorage = integerDataType(info.valueBits, /*isSigned=*/false);
  if (info.valueBits == 64) program.compute = DataType::DOUBLE;
  auto& span = program.span;
  const Expr low = span.input(0), high = span.input(1);
  span.setRoot(select(high >= low, high - low, low - high));
  auto& product = program.product;
  product.setRoot(product.input(0) * product.input(1));
  auto& result = program.result;
  const Expr from = result.input(0), to = result.input(1), offset = result.input(2);
  result.setRoot(select(to >= from, from + offset, from - offset));
  return program;
}

namespace {
// Exact unsigned 64-bit arithmetic on UINT32 words in an INTEGRAL UINT32 walk: ADD / SUB / MUL wrap at 2^32, MUL_HI
// is the high word of the unsigned product, SHR is logical and every comparison is unsigned (KernelExpr.h).
struct Words64 {
  Expr lo;
  Expr hi;
};

Expr wordOf(Expr predicate) {
  ExprGraph& g = *predicate.graph();
  return select(predicate, g.c(1.0), g.c(0.0));
}

Words64 constWords(ExprGraph& g, uint64_t value) {
  return {g.c(static_cast<double>(value & 0xFFFFFFFFull)), g.c(static_cast<double>(value >> 32))};
}

Words64 selectWords(Expr condition, const Words64& a, const Words64& b) {
  return {select(condition, a.lo, b.lo), select(condition, a.hi, b.hi)};
}

Words64 addWords(const Words64& a, const Words64& b) {
  const Expr lo = a.lo + b.lo;
  return {lo, a.hi + b.hi + wordOf(lo < a.lo)};
}

Words64 subWords(const Words64& a, const Words64& b) { return {a.lo - b.lo, a.hi - b.hi - wordOf(a.lo < b.lo)}; }

Expr wordsNonZero(ExprGraph& g, const Words64& a) { return logicalOr(ne(a.lo, g.c(0.0)), ne(a.hi, g.c(0.0))); }

// a < b, unsigned.
Expr wordsBelow(const Words64& a, const Words64& b) {
  return logicalOr(a.hi < b.hi, logicalAnd(eq(a.hi, b.hi), a.lo < b.lo));
}

// a << c and a >> c (logical) for a constant 0 < c < 64.
Words64 shiftLeftWords(ExprGraph& g, const Words64& a, int c) {
  if (c >= 32) return {g.c(0.0), c == 32 ? a.lo : shiftLeft(a.lo, g.c(c - 32))};
  return {shiftLeft(a.lo, g.c(c)), bitOr(shiftLeft(a.hi, g.c(c)), shiftRight(a.lo, g.c(32 - c)))};
}

Words64 shiftRightWords(ExprGraph& g, const Words64& a, int c) {
  if (c >= 32) return {c == 32 ? a.hi : shiftRight(a.hi, g.c(c - 32)), g.c(0.0)};
  return {bitOr(shiftRight(a.lo, g.c(c)), shiftLeft(a.hi, g.c(32 - c))), shiftRight(a.hi, g.c(c))};
}

// a shifted by a run-time amount below 64: one conditional constant shift per bit of the amount. An amount of 64 or
// more gives an unspecified value, which every caller selects away.
Words64 shiftLeftWordsBy(ExprGraph& g, Words64 a, Expr amount) {
  for (int c : {32, 16, 8, 4, 2, 1})
    a = selectWords(ne(bitAnd(amount, g.c(c)), g.c(0.0)), shiftLeftWords(g, a, c), a);
  return a;
}

Words64 shiftRightWordsBy(ExprGraph& g, Words64 a, Expr amount) {
  for (int c : {32, 16, 8, 4, 2, 1})
    a = selectWords(ne(bitAnd(amount, g.c(c)), g.c(0.0)), shiftRightWords(g, a, c), a);
  return a;
}

// The bit length of a word (0 for 0), by halving over 16, 8, 4, 2 and 1 bits.
Expr wordBitLength(ExprGraph& g, Expr w) {
  Expr n = g.c(0.0);
  for (int c : {16, 8, 4, 2, 1}) {
    const Expr above = w >= g.c(static_cast<double>(uint32_t{1} << c));
    w = select(above, shiftRight(w, g.c(c)), w);
    n = select(above, n + g.c(c), n);
  }
  return n + wordOf(ne(w, g.c(0.0)));
}

Expr wordsBitLength(ExprGraph& g, const Words64& a) {
  return select(ne(a.hi, g.c(0.0)), wordBitLength(g, a.hi) + g.c(32.0), wordBitLength(g, a.lo));
}

// The 128-bit unsigned product a * b as four words, least significant first (schoolbook over MUL / MUL_HI).
std::array<Expr, 4> multiplyWords(const Words64& a, const Words64& b) {
  const Expr p00 = a.lo * b.lo;
  const Expr p00h = mulHi(a.lo, b.lo);
  const Expr p01 = a.lo * b.hi;
  const Expr p01h = mulHi(a.lo, b.hi);
  const Expr p10 = a.hi * b.lo;
  const Expr p10h = mulHi(a.hi, b.lo);
  const Expr p11 = a.hi * b.hi;
  const Expr p11h = mulHi(a.hi, b.hi);
  const Expr s1 = p00h + p01;
  const Expr w1 = s1 + p10;
  const Expr s2 = p01h + p10h;
  const Expr t2 = s2 + p11;
  const Expr u2 = t2 + wordOf(s1 < p00h);
  const Expr w2 = u2 + wordOf(w1 < s1);
  const Expr w3 = p11h + wordOf(s2 < p01h) + wordOf(t2 < s2) + wordOf(u2 < t2) + wordOf(w2 < u2);
  return {p00, w1, w2, w3};
}

// q / 2^shift rounded to nearest, ties to even, for 32 < shift < 64 and q < 2^(shift + 64): bit shift - 1 is the
// rounding bit and every bit below it the sticky bit.
Words64 roundShiftedWords(ExprGraph& g, const std::array<Expr, 4>& q, int shift) {
  const int s = shift - 32;
  const Words64 kept{bitOr(shiftRight(q[1], g.c(s)), shiftLeft(q[2], g.c(32 - s))),
                     bitOr(shiftRight(q[2], g.c(s)), shiftLeft(q[3], g.c(32 - s)))};
  const Expr half = ne(bitAnd(shiftRight(q[1], g.c(s - 1)), g.c(1.0)), g.c(0.0));
  const Expr belowMask = g.c(static_cast<double>((uint32_t{1} << (s - 1)) - 1u));
  const Expr sticky = logicalOr(ne(bitAnd(q[1], belowMask), g.c(0.0)), ne(q[0], g.c(0.0)));
  const Expr odd = ne(bitAnd(kept.lo, g.c(1.0)), g.c(0.0));
  return selectWords(logicalAnd(half, logicalOr(sticky, odd)), addWords(kept, constWords(g, 1)), kept);
}
}  // namespace

WideIntegerRandomUniformProgram wideIntegerRandomUniformProgram(DataType storage) {
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (!info.isInteger() || info.valueBits != 64) THROW_EXCEPTION("wide integer uniform requires INT64 or UINT64 storage");
  WideIntegerRandomUniformProgram program;
  program.storage = storage;
  ExprGraph& g = program.words;
  const Expr drawHigh = g.input(0);
  const Expr drawLow = g.input(1);
  const Words64 from{g.input(2), g.input(3)};
  const Words64 to{g.input(4), g.input(5)};
  // Direction and span (scaleUnitIntoIntegerRange): to >= from in the storage's own order (a signed order is the
  // unsigned one with each high word's sign bit flipped), the span |to - from| in Bits.
  const Expr sign = g.c(2147483648.0);
  const bool isSigned = !info.isUnsignedInteger();
  const Words64 fromKey = isSigned ? Words64{from.lo, bitXor(from.hi, sign)} : from;
  const Words64 toKey = isSigned ? Words64{to.lo, bitXor(to.hi, sign)} : to;
  const Expr ascending = logicalNot(wordsBelow(toKey, fromKey));
  const Words64 span = selectWords(ascending, subWords(to, from), subWords(from, to));
  // static_cast<double>(span) = s * 2^(spanBits - 53 + carry) with s in [2^52, 2^53): the span shifted up to 53 bits
  // when it has no more (exact), else shifted down by the excess and rounded to nearest-even, a carry into 2^53
  // renormalizing to 2^52 with the exponent one higher. A zero span stays 0.
  const Expr spanBits = wordsBitLength(g, span);
  const Expr wide = g.c(53.0) < spanBits;
  const Words64 exactSpan = shiftLeftWordsBy(g, span, g.c(53.0) - spanBits);
  const Expr excess = spanBits - g.c(53.0);  // 1..11 where wide
  const Words64 keptSpan = shiftRightWordsBy(g, span, excess);
  const Expr spanHalf = ne(bitAnd(shiftRightWordsBy(g, span, excess - g.c(1.0)).lo, g.c(1.0)), g.c(0.0));
  const Expr spanSticky =
      logicalAnd(ne(excess, g.c(1.0)), wordsNonZero(g, shiftLeftWordsBy(g, span, g.c(65.0) - excess)));
  const Expr spanOdd = ne(bitAnd(keptSpan.lo, g.c(1.0)), g.c(0.0));
  const Words64 roundedSpan = selectWords(logicalAnd(spanHalf, logicalOr(spanSticky, spanOdd)),
                                          addWords(keptSpan, constWords(g, 1)), keptSpan);
  const Expr carried = logicalAnd(eq(roundedSpan.hi, g.c(2097152.0)), eq(roundedSpan.lo, g.c(0.0)));  // 2^53
  const Words64 wideSpan = selectWords(carried, constWords(g, uint64_t{1} << 52), roundedSpan);
  const Words64 s = selectWords(wide, wideSpan, exactSpan);
  const Expr carry = wordOf(logicalAnd(wide, carried));
  // The unit draw is k * 2^-52 with k = (word1 << 20) | (word0 >> 12) < 2^52, normalized to k' = k << (52 - drawBits)
  // in [2^51, 2^52) (0 stays 0).
  const Words64 k{bitOr(shiftLeft(drawHigh, g.c(20.0)), drawLow), shiftRight(drawHigh, g.c(12.0))};
  const Expr drawBits = wordsBitLength(g, k);
  const Words64 normalized = shiftLeftWordsBy(g, k, g.c(52.0) - drawBits);
  // Q = k' * s in [2^103, 2^105) (or 0). The double product rounds Q to 53 bits: M * 2^precisionShift, at bit 52
  // when Q has 105 bits (word 3's bit 8), at bit 51 otherwise; M <= 2^53.
  const std::array<Expr, 4> product = multiplyWords(normalized, s);
  const Expr longProduct = g.c(255.0) < product[3];
  const Words64 mantissa =
      selectWords(longProduct, roundShiftedWords(g, product, 52), roundShiftedWords(g, product, 51));
  const Expr precisionShift = select(longProduct, g.c(52.0), g.c(51.0));
  // unit * double(span) = M * 2^(precisionShift + drawBits + spanBits + carry - 157); its truncation is
  // M << -D for D <= 0 (D's UINT32 wrap reads 0 or >= 2^31 there), M >> D below 64 and 0 from 64 on.
  const Expr down = g.c(157.0) - precisionShift - drawBits - spanBits - carry;
  const Expr leftward = logicalOr(eq(down, g.c(0.0)), g.c(2147483647.0) < down);
  const Words64 raised = shiftLeftWordsBy(g, mantissa, g.c(0.0) - down);
  const Words64 lowered = selectWords(g.c(63.0) < down, constWords(g, 0), shiftRightWordsBy(g, mantissa, down));
  const Words64 offset = selectWords(leftward, raised, lowered);
  // from + offset ascending, from - offset descending, in Bits: the storage's two's complement.
  const Words64 result = selectWords(ascending, addWords(from, offset), subWords(from, offset));
  g.setRoot(result.lo);
  g.addOutput(result.hi);
  program.high.setRoot(highWord64(program.high.input(0)));
  program.join.setRoot(wordsTo64(program.join.input(0), program.join.input(1)));
  return program;
}

ExprGraph dropoutNoiseIndexGraph(int noiseRank) {
  if (noiseRank < 0) THROW_EXCEPTION("dropout noise rank cannot be negative");
  ExprGraph graph;
  Expr rest = graph.input(0);
  std::vector<Expr> coordinates(static_cast<size_t>(noiseRank));
  for (int d = noiseRank - 1; d >= 0; --d) {
    const Expr extent = graph.input(2 + 2 * d);
    const Expr quotient = rest / extent;
    // Every index and extent is non-negative: the product is <= rest,
    // so this exact remainder expansion cannot overflow signed INT64.
    coordinates[static_cast<size_t>(d)] = rest - quotient * extent;
    rest = quotient;
  }
  Expr index = graph.c(0);
  for (int d = 0; d < noiseRank; ++d) {
    const Expr dim = graph.input(1 + 2 * d);
    const Expr coordinate = select(eq(dim, graph.c(1)), graph.c(0), coordinates[static_cast<size_t>(d)]);
    index = index * dim + coordinate;
  }
  graph.setRoot(noiseRank == 0 ? rest : index);
  return graph;
}

RandomRelativeDrawProgram relativeRandomDrawProgram(DataType compute, bool floatDraw) {
  // INT64 is RandomGenerator::relativeLong: both Philox words, zero-extended into
  // unsigned 64-bit compute and reduced into [0, INT64_MAX] (relativeLongFromWords).
  // Every other result type is a float: the element table's (ElementTypeTable.h)
  // float kind at >=32 bits is exactly {FLOAT32, DOUBLE} today, and Philox's
  // word-based math has no path for a narrower float.
  const bool integer = compute == DataType::INT64;
  if (!integer) {
    const ElementTypeInfo& computeInfo = elementTypeInfo(compute);
    if (!computeInfo.isFloat() || computeInfo.storageBits < 32)
      THROW_EXCEPTION("relative draw compute type must be FLOAT32, DOUBLE or INT64");
  }
  RandomRelativeDrawProgram program;
  program.resultType = compute;
  if (integer) program.drawType = DataType::UINT64;
  else program.drawType = compute == DataType::DOUBLE && !floatDraw ? DataType::DOUBLE : DataType::FLOAT32;
  auto& raw = program.words;
  const auto words = buildPhiloxBlock(raw, raw.input(0), raw.input(1), raw.input(2), raw.input(3),
                                     raw.input(4), raw.input(5));
  auto& bridge = program.relative;
  if (integer) {
    raw.setRoot(words.word0);
    raw.addOutput(words.word1);
    bridge.setRoot(relativeLongFromWords(bridge, bridge.input(0), bridge.input(1)));
  } else if (program.drawType == DataType::DOUBLE) {
    const auto shifted = relativeDoubleShiftedWords(raw, words.word0, words.word1);
    raw.setRoot(shifted.word1);
    raw.addOutput(shifted.shiftedWord0);
    bridge.setRoot(relativeDoubleFromShiftedCast(bridge.input(0), bridge.input(1)));
  } else {
    raw.setRoot(relativeFloatShiftedWord(raw, words.word0));
    bridge.setRoot(relativeFloatFromShiftedCast(bridge.input(0)));
  }
  return program;
}

IntegerRandomUniformBound integerRandomUniformBound(double argument, DataType storage) {
  if (storage == DataType::UNKNOWN || !DataTypeUtils::isZ(storage)) return {};
  return integerRandomUniformBound(argument, static_cast<uint32_t>(DataTypeUtils::sizeOfElement(storage)) * 8,
                                   DataTypeUtils::isU(storage));
}

IntegerRandomUniformBound integerRandomUniformBound(double argument, uint32_t width, bool isUnsigned) {
  if (width != 8 && width != 16 && width != 32 && width != 64) return {};
  const double truncated = std::trunc(argument);
  const double span = std::ldexp(1.0, static_cast<int>(width));
  if (!(truncated >= (isUnsigned ? 0.0 : -span / 2.0) && truncated < (isUnsigned ? span : span / 2.0)))
    return {};
  const uint64_t bits = isUnsigned ? static_cast<uint64_t>(truncated)
                                   : static_cast<uint64_t>(static_cast<int64_t>(truncated));
  const uint64_t mask = width == 64 ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
  const uint64_t masked = bits & mask;
  const bool negative = width < 64 && ((masked >> (width - 1)) & 1u) != 0;
  return {negative ? static_cast<int64_t>(masked | ~mask) : static_cast<int64_t>(masked), true};
}

std::optional<RandomGenerationOperands> describeRandomGenerationOperands(int abi) {
  switch (abi) {
    case random::UniformDistribution: return RandomGenerationOperands{2, false, false};
    case random::DropOut:
    case random::DropOutInverted: return RandomGenerationOperands{1, true, false, 1};
    case random::BernoulliDistribution: return RandomGenerationOperands{1, true, false};
    case random::ProbablisticMerge: return RandomGenerationOperands{1, true, true, 2};
    case random::Linspace: return RandomGenerationOperands{3, false, false};
    case random::Choice: {
      RandomGenerationOperands choice{0, true, true, 2};
      choice.drawnInput = 1;  // the probabilities
      return choice;
    }
    case random::GaussianDistribution:
    case random::LogNormalDistribution:
    case random::TruncatedNormalDistribution:
    case random::BinomialDistribution:
    case random::BinomialDistributionEx: return RandomGenerationOperands{2, false, true};
    case random::AlphaDropOut: return RandomGenerationOperands{4, true, false, 1};
    case random::ExponentialDistribution:
    case random::ExponentialDistributionInv: return RandomGenerationOperands{1, true, false};
    // Poisson/Gamma are the only kinds whose describeRandomGenerationSchedule handler
    // (below) gates every one of its own parameter reads on tensor coverage per-parameter
    // rather than reading at least one unconditionally -- see parametersMayComeFromTensors'
    // own doc comment in RandomGenerationContract.h. Exponential shares this ABI number's
    // struct literal above but never reaches that handler at all (it is a MAP-path kind,
    // routed through describeRandomGenerationMap's own, separate precondition), so it is
    // split out here rather than grouped with Poisson to avoid a misleading table entry.
    case random::PoissonDistribution: return RandomGenerationOperands{1, true, false, 0, true};
    case random::GammaDistribution: {
      RandomGenerationOperands gamma{2, true, true, 0, true};
      // Only the rate (ordinal 1, beta) has a native default; alpha (ordinal 0) is always
      // required. See RandomGenerationOperands::customOptionalExtraArgumentsFrom's doc comment.
      gamma.customOptionalExtraArgumentsFrom = 1;
      gamma.customExtraArgumentDefault = 1.0;
      return gamma;
    }
    default: return std::nullopt;
  }
}

std::string formatRandomGenerationOperandError(int nativeAbi, int required, int got) {
  return "execRandom: legacy random op " + std::to_string(nativeAbi) + " needs " + std::to_string(required) +
         " input array(s), got " + std::to_string(got);
}

RandomGenerationWiring requireRandomGenerationWiring(int nativeAbi, bool hasX, bool hasY, bool yIsZ) {
  const auto operands = describeRandomGenerationOperands(nativeAbi);
  if (!operands.has_value()) {
    const std::string message =
        "execRandom: legacy random op " + std::to_string(nativeAbi) + " is not a recognized random operation";
    THROW_EXCEPTION(message.c_str());
  }
  // A samplers-that-read-y-alone op (readsY && !readsX, e.g. GaussianDistribution) takes a y
  // that is the same storage as z to mean "no y was really supplied", not "y was supplied".
  const bool yMeansNoYWhenZ = operands->readsY && !operands->readsX;
  RandomGenerationWiring wiring;
  wiring.passX = operands->readsX && hasX;
  wiring.passY = operands->readsY && hasY && !(yMeansNoYWhenZ && yIsZ);
  wiring.extraArguments = operands->extraArguments;
  const int got = (wiring.passX ? 1 : 0) + (wiring.passY ? 1 : 0);
  if (got < operands->requiredInputs) {
    const std::string message = formatRandomGenerationOperandError(nativeAbi, operands->requiredInputs, got);
    THROW_EXCEPTION(message.c_str());
  }
  return wiring;
}

RandomGenerationProgram describeRandomGenerationProgram(const KernelSpec* row) {
  RandomGenerationProgram out;
  if (!row || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::RNG) {
    out.reason = "row has no shared random generation program";
    return out;
  }
  out.kind = row->constantGenRngKind;
  switch (out.kind) {
    case ConstantGenRngKind::UNIFORM: out.nativeAbi = random::UniformDistribution; break;
    case ConstantGenRngKind::GAUSSIAN: out.nativeAbi = random::GaussianDistribution; break;
    case ConstantGenRngKind::BERNOULLI: out.nativeAbi = random::BernoulliDistribution; break;
    case ConstantGenRngKind::EXPONENTIAL: out.nativeAbi = random::ExponentialDistribution; break;
    case ConstantGenRngKind::LOG_NORMAL: out.nativeAbi = random::LogNormalDistribution; break;
    case ConstantGenRngKind::BINOMIAL: out.nativeAbi = random::BinomialDistribution; break;
    case ConstantGenRngKind::TRUNCATED_NORMAL: out.nativeAbi = random::TruncatedNormalDistribution; break;
    case ConstantGenRngKind::POISSON: out.nativeAbi = random::PoissonDistribution; break;
    case ConstantGenRngKind::GAMMA: out.nativeAbi = random::GammaDistribution; break;
    case ConstantGenRngKind::ALPHA_DROPOUT: out.nativeAbi = random::AlphaDropOut; break;
    case ConstantGenRngKind::DROPOUT: out.nativeAbi = random::DropOut; break;
    case ConstantGenRngKind::PROBABLISTIC_MERGE: out.nativeAbi = random::ProbablisticMerge; break;
    case ConstantGenRngKind::CHOICE: out.nativeAbi = random::Choice; break;
    case ConstantGenRngKind::PERMUTATION: break;  // structural device program, not a legacy ABI
    default: out.reason = "unresolved random generation kind"; return out;
  }
  if (row->identity == KernelIdentityKind::LEGACY) {
    out.nativeAbi = row->legacyOpNum;
    out.inverted = out.nativeAbi == random::DropOutInverted ||
                   out.nativeAbi == random::ExponentialDistributionInv;
    out.probabilityPerElement = out.nativeAbi == random::BinomialDistributionEx;
  }
  return out;
}

bool isRandomPermutationRow(const KernelSpec* row) {
  return row && row->category == KernelCategory::CONSTANT_GENERATION &&
      row->constantGenExpansion == ConstantGenExpansion::RNG &&
      row->constantGenRngKind == ConstantGenRngKind::PERMUTATION;
}

// See RandomGenerationContract.h for the full design note. Row-only, shape-free: a pure
// field read, never an op-name switch, so a row outside CONSTANT_GENERATION/RNG that
// resets the context generator from an IArg states it the same way.
RandomSeedArgument describeRandomSeedArgument(const KernelSpec* row) {
  RandomSeedArgument out;
  if (row == nullptr || row->randomSeedArgument < 0) return out;
  out.present = true;
  out.ordinal = row->randomSeedArgument;
  return out;
}

void applyRandomSeedArgument(graph::RandomGenerator& rng, int64_t seedValue) {
  ops::helpers::applySeedArgument(rng, static_cast<LongType>(seedValue));
}

// See RandomGenerationContract.h for the full design note. Row-only, shape-free: a pure
// field read, never an op-name switch -- dropout/alpha_dropout are the only rows that set
// randomStreamRootSeed today, but any future row with the same local-throwaway-generator
// shape opts in the same way.
RandomStreamSource describeRandomStreamSource(const KernelSpec* row) {
  RandomStreamSource out;
  if (row == nullptr || row->randomStreamRootSeed == 0) return out;
  out.isLocalRootSeed = true;
  out.rootSeed = row->randomStreamRootSeed;
  out.seedArgumentOrdinal = row->randomLocalStreamSeedArgument;
  return out;
}

// See RandomGenerationContract.h's custom dropout family note. Row-only: the
// identity (custom vs legacy) and kind decide, never an op name.
bool isDropoutFamilyRow(const KernelSpec* row) {
  if (row == nullptr || row->identity == KernelIdentityKind::LEGACY) return false;
  if (row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::RNG) return false;
  return row->constantGenRngKind == ConstantGenRngKind::DROPOUT ||
         row->constantGenRngKind == ConstantGenRngKind::ALPHA_DROPOUT;
}

bool randomDrawIsFloatForEveryStorage(const KernelSpec* row) { return isDropoutFamilyRow(row); }

DropoutFamilyProgram describeDropoutFamilyProgram(const KernelSpec* row, int tensorInputs, int outputs,
                                                  const double* tArgs, int numTArgs, const bool* bArgs,
                                                  int numBArgs, DataType storage) {
  DropoutFamilyProgram out;
  if (!isDropoutFamilyRow(row)) { out.reason = "row is not a custom dropout-family row"; return out; }
  // Every float the element table knows (ElementTypeTable.h) at 16 bits or
  // wider; the two FP8 formats have no native dropout instantiation.
  {
    const ElementTypeInfo& info = elementTypeInfo(storage);
    if (!info.isFloat() || info.storageBits < 16) {
      out.reason = "dropout storage must be floating"; return out;
    }
  }
  out.alpha = row->constantGenRngKind == ConstantGenRngKind::ALPHA_DROPOUT;
  if (tensorInputs < 1 || tensorInputs > 2) {
    out.reason = "dropout takes its input and an optional noise shape"; return out;
  }
  if (outputs < 1 || outputs > 2) { out.reason = "dropout writes its output and an optional mask"; return out; }
  if (numTArgs < (out.alpha ? 4 : 1) || tArgs == nullptr) {
    out.reason = "dropout probability arguments missing"; return out;
  }
  // dropout.cpp's dropoutKeepProbability: only dropout reads the inverting BArg.
  const bool inverted = !out.alpha && numBArgs > 0 && bArgs != nullptr && bArgs[0];
  out.keepProbability = inverted ? 1.0 - tArgs[0] : tArgs[0];
  // The native op REQUIRE_TRUEs this range; declining keeps that failure native.
  if (!(out.keepProbability >= 0.0 && out.keepProbability <= 1.0)) {
    out.reason = "dropout keep probability outside [0, 1]"; return out;
  }
  float threshold = static_cast<float>(out.keepProbability);
  if (static_cast<double>(threshold) < out.keepProbability)
    threshold = std::nextafter(threshold, std::numeric_limits<float>::infinity());
  out.keepThreshold = threshold;
  out.noiseInput = tensorInputs > 1 ? 1 : -1;
  out.writesMask = outputs > 1;

  ExprGraph& g = out.body;
  Expr draw = g.input(0);
  Expr x = g.input(1);
  Expr keep = draw < g.c(static_cast<double>(threshold));
  Expr value;
  if (out.alpha) {
    // dropoutForward_: a, b and alphaPrime are AggregateType<T> values; the
    // dropped value is a * alphaPrime + b in that same type.
    Expr a = g.c(tArgs[1]);
    Expr b = g.c(tArgs[2]);
    value = select(keep, a * x + b, a * g.c(tArgs[3]) + b);
  } else {
    value = select(keep, x, g.c(0.0));
  }
  g.setRoot(value);
  if (out.writesMask) g.addOutput(select(keep, g.c(1.0), g.c(0.0)));
  return out;
}

// helpers/cpu/fused_llm_ops.cpp's fusedBiasDropoutResidual_ in AggregateType<T>:
// keepProb = 1 - p, scale = 1 / keepProb (1 when keepProb is 0), and the dropped
// value is 0 before the residual is added.
StochasticBiasSumProgram describeStochasticBiasSumProgram(const KernelSpec* row, int tensorInputs, int outputs,
                                                          const double* tArgs, int numTArgs, const bool* bArgs,
                                                          int numBArgs) {
  StochasticBiasSumProgram out;
  if (row == nullptr || !row->stochasticBiasSum) { out.reason = "row has no stochastic bias sum"; return out; }
  if (tensorInputs != 3 || outputs != 1) {
    out.reason = "stochastic bias sum reads x, bias and residual and writes one output"; return out;
  }
  const double p = numTArgs > 0 && tArgs != nullptr ? tArgs[0] : 0.0;
  // The native op REQUIRE_TRUEs this range; declining keeps that failure native.
  if (!(p >= 0.0 && p <= 1.0)) { out.reason = "dropout probability outside [0, 1]"; return out; }
  out.applyDropout = numBArgs > 0 && bArgs != nullptr && bArgs[0] && p > 0.0;
  out.keepProbability = 1.0 - p;
  float threshold = static_cast<float>(out.keepProbability);
  if (static_cast<double>(threshold) < out.keepProbability)
    threshold = std::nextafter(threshold, std::numeric_limits<float>::infinity());
  out.keepThreshold = threshold;
  out.scale = out.applyDropout && out.keepProbability > 0.0 ? 1.0 / out.keepProbability : 1.0;

  ExprGraph& g = out.body;
  Expr value = g.input(1) + g.input(2);
  if (out.applyDropout) {
    Expr keep = g.input(0) < g.c(static_cast<double>(threshold));
    value = select(keep, value * g.c(out.scale), g.c(0.0));
  }
  g.setRoot(value + g.input(3));
  return out;
}

void buildDropoutStreamNodeWords(ExprGraph& g) {
  // The constructor's own default, read from the generator rather than copied.
  const auto fallback = static_cast<uint64_t>(graph::RandomGenerator(1, 0).nodeState());
  Expr low = g.input(0);
  Expr high = g.input(1);
  Expr unset = logicalAnd(eq(low, g.c(0.0)), eq(high, g.c(0.0)));
  g.setRoot(select(unset, g.c(static_cast<double>(static_cast<uint32_t>(fallback))), low));
  g.addOutput(select(unset, g.c(static_cast<double>(static_cast<uint32_t>(fallback >> 32))), high));
}

void buildRandomGenerationPostprocess(ExprGraph& g, const RandomGenerationProgram& program,
                                     bool sampleIsInput) {
  if (!program.ok()) THROW_EXCEPTION("cannot emit an unresolved random program");
  Expr r = g.input(0);
  auto parameter = [&](int i) { return storageRound(g.input(i)); };
  switch (program.kind) {
    case ConstantGenRngKind::UNIFORM:
      g.setRoot(buildUniformFromRelative(r, g.input(1), g.input(2))); return;
    case ConstantGenRngKind::BERNOULLI:
      g.setRoot(buildBernoulliFromRelative(r, parameter(1))); return;
    case ConstantGenRngKind::DROPOUT:
      g.setRoot(program.inverted ? buildDropoutInvertedFromRelative(r, parameter(1), parameter(2))
                                : buildDropoutFromRelative(r, parameter(1), parameter(2))); return;
    case ConstantGenRngKind::ALPHA_DROPOUT:
      g.setRoot(buildAlphaDropoutFromRelative(r, parameter(1), parameter(2), parameter(3), parameter(4), parameter(5))); return;
    case ConstantGenRngKind::PROBABLISTIC_MERGE:
      g.setRoot(buildProbablisticMergeFromRelative(r, parameter(1), parameter(2), parameter(3))); return;
    case ConstantGenRngKind::EXPONENTIAL: {
      Expr lambda = parameter(1);
      if (program.inverted) {
        lambda = select(eq(lambda, g.c(0)), g.c(1), lambda);
        g.setRoot(buildExponentialInvFromOneMinusX(g.c(1) - r, lambda));
      } else {
        g.setRoot(sampleIsInput ? buildExponentialValue(r, lambda)
                                : buildExponentialFromRangedDraw(r, lambda));
      }
      return;
    }
    default: THROW_EXCEPTION("random program needs its paired/search/attempt template");
  }
}

namespace {
template <typename T>
double maximumAsDouble() {
  return static_cast<double>(DataTypeUtils::max<T>());
}

// DataTypeUtils::max<T>() for the floating draw storage T: randomuniform's maximum when its max input is absent
// (helpers/cpu/random.cpp:141-143), exact in T.
double randomGenerationStorageMaximum(DataType storage) {
  double maximum = 0.0;
  BUILD_SINGLE_SELECTOR(storage, maximum = maximumAsDouble, (), SD_FLOAT_TYPES);
  return maximum;
}
}  // namespace

RandomGenerationMap describeRandomGenerationMap(const KernelSpec* row, int tensorInputs,
                                                int scalarArguments, DataType storage) {
  RandomGenerationMap map;
  const auto program = describeRandomGenerationProgram(row);
  if (!program.ok()) { map.reason = program.reason; return map; }
  if (isDropoutFamilyRow(row)) {
    map.reason = "custom dropout family binds describeDropoutFamilyProgram"; return map;
  }
  // Every float the element table knows (ElementTypeTable.h) at 16 bits or
  // wider; the two FP8 formats have no native instantiation here.
  {
    const ElementTypeInfo& info = elementTypeInfo(storage);
    if (!info.isFloat() || info.storageBits < 16) {
      map.reason = "single-draw MAP requires floating storage"; return map;
    }
  }
  using Source = RandomGenerationMapInput::Source;
  const bool custom = row->identity != KernelIdentityKind::LEGACY;
  const int firstData = custom ? 1 : 0;  // custom input 0 is the output shape
  const int dataInputs = tensorInputs - firstData;
  if (dataInputs < 0) { map.reason = "random shape operand missing"; return map; }
  const auto operands = describeRandomGenerationOperands(program.nativeAbi);
  if (!operands) { map.reason = "random operand ABI missing"; return map; }
  // Every input role below is native's graph-execution ABI -- the custom op bodies (generic/random/*.cpp) and
  // LegacyRandomOp::validateAndExecute_ (LegacyRandomOp.cpp), which the slot runs (NativeSlotRegion.cpp) -- never
  // execRandom's eager x / y operands. A custom op's input 0 is its shape; a legacy generator's input 0, when present,
  // is the vector whose extents (or values) the output takes (LegacyRandomOp::calculateOutputShape), never data. A
  // legacy op reads its parameters as scalar inputs following its data operands (arg->e<T>(0)) when it has that many
  // inputs, else as tArgs; an input native does not read is not read here either.
  auto draw = [&] { map.inputs.push_back({Source::DRAW, 0, false}); };
  auto argument = [&](int i) {
    if (i >= scalarArguments) map.reason = "random scalar argument missing";
    map.inputs.push_back({Source::ARGUMENT, i, false});
  };
  // Slot input `ordinal`, element for element: a transform-style op's data operand.
  auto data = [&](int ordinal) {
    if (ordinal >= tensorInputs) map.reason = "random data operand missing";
    map.inputs.push_back({Source::TENSOR, ordinal, false});
  };
  // A parameter: element 0 of slot input `ordinal` when the op reads its parameters from tensors, else tArg `i`.
  auto parameter = [&](bool fromTensors, int ordinal, int i) {
    if (fromTensors) map.inputs.push_back({Source::TENSOR, ordinal, true});
    else argument(i);
  };
  bool inputSample = false;
  switch (program.kind) {
    case ConstantGenRngKind::UNIFORM:
      draw();
      if (custom) {
        // uniform.cpp:50-73: min and max are inputs 1 and 2 unless neither is given or two tArgs are; an absent max
        // is DataTypeUtils::max<T>() (helpers/cpu/random.cpp:141-143).
        const bool fromTensors = tensorInputs > 1 && scalarArguments < 2;
        parameter(fromTensors, 1, 0);
        if (fromTensors && tensorInputs < 3) {
          RandomGenerationMapInput maximum{Source::CONSTANT, 0, true};
          maximum.constant = randomGenerationStorageMaximum(storage);
          map.inputs.push_back(maximum);
        } else {
          parameter(fromTensors, 2, 1);
        }
      } else {
        // LegacyRandomOp.cpp:63-84: from and to are scalar inputs 1 and 2 when the op has three inputs, else tArgs.
        const bool fromTensors = tensorInputs > 2;
        parameter(fromTensors, 1, 0);
        parameter(fromTensors, 2, 1);
      }
      break;
    case ConstantGenRngKind::BERNOULLI:
      // bernoulli.cpp:34 reads tArg 0 alone, whatever else it is handed; LegacyRandomOp.cpp:156-174 reads scalar
      // input 1, else tArg 0. Input 0 is the shape in both.
      draw();
      parameter(!custom && tensorInputs > 1, 1, 0);
      break;
    case ConstantGenRngKind::DROPOUT:
      // LegacyRandomOp.cpp:85-129 (DropOut / DropOutInverted): x is input 0; p is scalar input 1, else tArg 0.
      draw();
      data(0);
      parameter(tensorInputs > 1, 1, 0);
      break;
    case ConstantGenRngKind::ALPHA_DROPOUT: {
      // LegacyRandomOp.cpp:357-388: x is input 0; (p, a, b, alphaPrime) are scalar inputs 1-4 when the op has five
      // inputs, else tArgs 0-3. The body reads p, alphaPrime, a, b.
      const bool fromTensors = tensorInputs > 4;
      draw();
      data(0);
      parameter(fromTensors, 1, 0);
      parameter(fromTensors, 4, 3);
      parameter(fromTensors, 2, 1);
      parameter(fromTensors, 3, 2);
      break;
    }
    case ConstantGenRngKind::PROBABLISTIC_MERGE:
      // LegacyRandomOp.cpp:325-352: x and y are inputs 0 and 1; the probability is scalar input 2, else tArg 0.
      draw();
      parameter(tensorInputs > 2, 2, 0);
      data(0);
      data(1);
      break;
    case ConstantGenRngKind::EXPONENTIAL:
      // exponential.cpp:35 reads tArg 0 alone; LegacyRandomOp.cpp:302-323 reads scalar input 1, else tArg 0. Both
      // fill z from the draw (fillExponential / fillExponentialInv): no graph op reads a sample operand.
      draw();
      parameter(!custom && tensorInputs > 1, 1, 0);
      break;
    default:
      map.reason = "random program requires a paired/search/rejection schedule"; return map;
  }
  if (!map.ok()) return map;
  buildRandomGenerationPostprocess(map.body, program, inputSample);
  // Native exponential's z-only overload first ranges its relative draw over
  // [min_positive<T>,1]. Keep that equation here, never in a GPU emitter.
  if (program.kind == ConstantGenRngKind::EXPONENTIAL && !inputSample && !program.inverted) {
    // The draw leaf is explicitly ranged according to the native overload.
    Expr raw = map.body.input(0);
    Expr lambda = storageRound(map.body.input(1));
    map.body.setRoot(buildExponentialFromRangedDraw(
        buildUniformFromRelative(raw, map.body.c(randomGenerationMinPositive(storage)), map.body.c(1)), lambda));
  }
  // The inverse form's x overload holds a HALF / BFLOAT16 x in float and clamps it into (0, 1)
  // before the log (random_ops.h ExponentialDistributionInv, the 16-bit branch): x <= 0 becomes
  // min_positive<float> and x >= 1 becomes 1 - min_positive<float>, which is 1 in float, so 1 - x
  // is exactly 1 and exactly 0 there. FLOAT32 / DOUBLE evaluate 1 - x unclamped.
  if (program.kind == ConstantGenRngKind::EXPONENTIAL && inputSample && program.inverted &&
      elementTypeInfo(storage).storageBits == 16) {
    ExprGraph& g = map.body;
    Expr x = g.input(0);
    Expr lambda = storageRound(g.input(1));
    lambda = select(eq(lambda, g.c(0)), g.c(1), lambda);
    Expr oneMinusX = select(x <= 0.0, g.c(1), select(x >= 1.0, g.c(0), g.c(1) - x));
    g.setRoot(buildExponentialInvFromOneMinusX(oneMinusX, lambda));
  }
  return map;
}

Expr buildGaussianValue(Expr r0, Expr r1, Expr mean, Expr stddev, bool sine) {
  GaussianPair pair = buildGaussianPairFromRelatives(r0, r1, mean, stddev);
  return sine ? pair.valueAtEPlusMiddle : pair.valueAtE;
}
Expr buildTruncatedNormalDistance(Expr stddev) { return storageRound(abs(storageRound(stddev)) * 2.0); }
Expr buildChoiceCumulative(Expr cumulative, Expr probability) { return storageRound(cumulative + probability); }
// Native success is int32, not T. Consume this graph with INTEGRAL compute;
// convert the completed count to output storage exactly once.
Expr buildBinomialCount(Expr count, Expr success) { return count + success; }
Expr buildExponentialValue(Expr sample, Expr lambda) {
  return select(sample <= 0.0, konst(sample, 0.0), storageRound(sample / lambda));
}

void buildRandomGenerationStep(ExprGraph& g, RandomGenerationStep step) {
  Expr x = g.input(0);
  Expr value;
  switch (step) {
    case RandomGenerationStep::POISSON_VALID:
    case RandomGenerationStep::GAMMA_VALID_BETA:
    case RandomGenerationStep::GAMMA_VALID_ALPHA: value = x > 0.0; break;
    case RandomGenerationStep::POISSON_USE_KNUTH: value = x < 10.0; break;
    case RandomGenerationStep::POISSON_DEFAULT: value = floor(x); break;
    case RandomGenerationStep::POISSON_COUNT: value = select(g.input(1) > 0.0, x, x + 1.0); break;
    case RandomGenerationStep::POISSON_ACCEPT:
      value = logicalOr(x > 0.0, logicalAnd(eq(g.input(1), g.c(0)), g.input(2) > 0.0)); break;
    case RandomGenerationStep::GAMMA_BOOST: value = x < 1.0; break;
    case RandomGenerationStep::GAMMA_SHAPE: value = select(x < 1.0, x + 1.0, x); break;
    case RandomGenerationStep::GAMMA_INVALID:
      value = select(x > 0.0, g.c(0), g.input(1)); break;
    case RandomGenerationStep::GAMMA_FINISH:
      value = select(x > 0.0, g.input(1), g.input(2)) / g.input(3); break;
  }
  g.setRoot(value);
}

double randomGenerationScalar(double argument, DataType storage) {
  if (!isNativeFloatStorage(storage)) THROW_EXCEPTION("random scalar requires a floating storage type");
  return roundToStorage(argument, storage);
}

bool randomGenerationTrialsValid(double argument, DataType storage) {
  const double rounded = randomGenerationScalar(argument, storage);
  return std::isfinite(rounded) && rounded >= std::numeric_limits<int>::min() &&
         rounded <= std::numeric_limits<int>::max();
}

int randomGenerationTrials(double argument, DataType storage) {
  if (!randomGenerationTrialsValid(argument, storage))
    THROW_EXCEPTION("binomial trials cannot be represented by native int32 after storage conversion");
  return std::max(0, static_cast<int>(randomGenerationScalar(argument, storage)));
}

namespace {
template <typename T>
double minPositiveAsDouble() {
  return static_cast<double>(DataTypeUtils::min_positive<T>());
}
}  // namespace

double randomGenerationMinPositive(DataType storage) {
  // DataTypeUtils::min_positive<T> for the storage's own T, including BF16's minimum subnormal.
  double minimum = 0.0;
  BUILD_SINGLE_SELECTOR(storage, minimum = minPositiveAsDouble, (), SD_FLOAT_TYPES);
  return minimum;
}

namespace {
// One Marsaglia-Tsang attempt in either identity's own rounding. Native CUDA
// (nvcc --fmad=false) and every lane (NativeFmaPolicy::SEPARATE) round each
// product before the sum; the noContraction marks below state the products
// native rounds on their own explicitly, which every artifact now does anyway
// (float and double, both identities):
//  - v = root^3 crosses the root > 0 branch, so `1 - v` subtracts the rounded
//    cube;
//  - in `0.5 * n2 + d * (...)` both products round separately before the sum;
//  - the quartic associates per identity: random_ops.h's legacy
//    0.0331 * (n2 * n2) and random_samplers.h's modern 0.0331 * x2 * x2, i.e.
//    (0.0331 * x2) * x2. The outer product rounds before the `1 -`.
struct GammaAttemptForm {
  Expr value;
  Expr accepted;
  Expr positive;  // root > 0: the modern sampler draws its acceptance uniform only then
};
GammaAttemptForm gammaAttemptForm(Expr r0, Expr r1, Expr u, Expr d, Expr c, bool modern) {
  ExprGraph& g = *r0.graph();
  Expr normal = sqrt(log(r0) * -2.0) * cos(r1 * 6.283185307179586);
  Expr root = c * normal + 1.0;
  Expr v = root * root * root;
  g.setNodePolicy(v, DataType::UNKNOWN, true);
  Expr n2 = normal * normal;
  Expr quartic = modern ? (n2 * 0.0331) * n2 : (n2 * n2) * 0.0331;
  Expr fastAccept = u < (1.0 - quartic);
  Expr scaled = d * ((1.0 - v) + log(v));
  g.setNodePolicy(scaled, DataType::UNKNOWN, true);
  Expr logAccept = log(u) < (n2 * 0.5 + scaled);
  GammaAttemptForm out;
  out.positive = root > 0.0;
  out.value = d * v;
  out.accepted = logicalAnd(out.positive, logicalOr(fastAccept, logAccept));
  return out;
}

// A small typed SSA/control-flow builder, not another distribution interpreter.
// All mathematical bodies below are the already-authoritative Expr builders.
class RandomScheduleBuilder {
 public:
  RandomGenerationSchedule program;
  DataType storage;
  std::vector<RandomScheduleInstruction>* code = &program.instructions;
  explicit RandomScheduleBuilder(DataType type) : storage(type) {}
  int primitive(RandomScheduleOp op, std::vector<int> inputs = {},
                RandomScheduleType type = RandomScheduleType::INDEX,
                double constant = 0, int ordinal = 0, bool floatDraw = false) {
    RandomScheduleInstruction instruction;
    instruction.op = op; instruction.type = type; instruction.inputs = std::move(inputs);
    instruction.constant = constant;
    if (type != RandomScheduleType::COMPUTE) instruction.integer = static_cast<int64_t>(constant);
    instruction.ordinal = ordinal; instruction.floatDraw = floatDraw;
    const int result = program.values++;
    instruction.outputs = {result}; code->push_back(std::move(instruction)); return result;
  }
  int index(int64_t value) {
    int id = primitive(RandomScheduleOp::CONSTANT, {}, RandomScheduleType::INDEX);
    code->back().integer = value;
    return id;
  }
  int number(double value) { return primitive(RandomScheduleOp::CONSTANT, {}, RandomScheduleType::COMPUTE, value); }
  int bit(bool value) { return primitive(RandomScheduleOp::CONSTANT, {}, RandomScheduleType::PREDICATE, value); }
  // A dummy carry seed in the OUTPUT's own storage dtype, never COMPUTE: the
  // exact-copy VALUE kind a loaded tensor element (e.g. CHOICE's chosen
  // source) flows through end to end.
  int value(double v) { return primitive(RandomScheduleOp::CONSTANT, {}, RandomScheduleType::VALUE, v); }
  int binary(RandomScheduleOp op, int a, int b) { return primitive(op, {a, b}); }
  int choose(int predicate, int a, int b) { return primitive(RandomScheduleOp::SELECT, {predicate, a, b}); }
  int both(int a, int b) { return binary(RandomScheduleOp::AND, a, b); }
  int invert(int a) { return primitive(RandomScheduleOp::NOT, {a}); }
  int load(int tensor, int position, int active, RandomScheduleType kind = RandomScheduleType::COMPUTE) {
    return primitive(RandomScheduleOp::LOAD, {position, active}, kind, 0, tensor);
  }
  std::vector<int> expression(const std::vector<int>& inputs,
                            const std::function<void(ExprGraph&)>& build) {
    RandomScheduleInstruction instruction;
    instruction.op = RandomScheduleOp::EXPRESSION; instruction.inputs = inputs;
    build(instruction.expression);
    // Every node computes at the storage's native width. Contraction is the
    // lane's own native rule, as for every other KernelExpr body: no lane
    // fuses a product into a sum (the CPU samplers are -ffp-contract=off, the
    // CUDA samplers nvcc --fmad=false, special_random_ops.h,
    // random_samplers.h; every lane declares SEPARATE).
    // A node the body already marked noContraction keeps it: that states
    // explicitly where the native kernel rounds a product on its own.
    // The NATIVE_FLOAT held-as type (ElementTypeTable.h): `storage` is
    // already gated to a floating type by describeRandomGenerationSchedule.
    const DataType heldAs = elementTypeInfo(storage).heldAs;
    for (int i = 0; i < static_cast<int>(instruction.expression.nodes().size()); ++i)
      instruction.expression.setNodePolicy(Expr(&instruction.expression, i), heldAs,
                                           instruction.expression.nodes()[static_cast<size_t>(i)].noContraction);
    auto error = instruction.expression.validate();
    if (!error.empty()) THROW_EXCEPTION(("random schedule expression: " + error).c_str());
    for (int i = 0; i < instruction.expression.outputCount(); ++i)
      instruction.outputs.push_back(program.values++);
    auto outputs = instruction.outputs; code->push_back(std::move(instruction)); return outputs;
  }
  int expr(const std::vector<int>& inputs, const std::function<Expr(ExprGraph&)>& build) {
    return expression(inputs, [&](ExprGraph& g) { g.setRoot(build(g)); }).front();
  }
  int step(RandomGenerationStep step, std::vector<int> inputs) {
    return expression(inputs, [&](ExprGraph& g) { buildRandomGenerationStep(g, step); }).front();
  }
  int rounded(int value) { return expr({value}, [](ExprGraph& g) { return storageRound(g.input(0)); }); }
  int argument(int ordinal) {
    return rounded(primitive(RandomScheduleOp::ARGUMENT, {}, RandomScheduleType::COMPUTE, 0, ordinal));
  }
  int draw(int counter, bool open = false) {
    int raw = primitive(RandomScheduleOp::DRAW, {counter}, RandomScheduleType::COMPUTE, 0, 0, open);
    return open ? expr({raw}, [](ExprGraph& g) { return counterSamplingOpenUniform(g.input(0)); }) : raw;
  }
  int rangedDraw(int counter) {
    return expr({draw(counter)}, [](ExprGraph& g) { return buildEpsClamped(g.input(0), 1e-5); });
  }
  // Modern streamUniform<T>: relativeT<T>(counter) in the schedule's actual
  // storage precision (floatDraw=false, unlike legacy's forced-float32
  // draw(counter, open=true)), inverted to 1 - relativeT per
  // helpers/{cpu,cuda}/random_samplers.h. No open-interval epsilon shift --
  // that is a legacy CounterSampling quirk, not part of the modern contract.
  int modernDraw(int counter) {
    const int raw = primitive(RandomScheduleOp::DRAW, {counter}, RandomScheduleType::COMPUTE, 0, 0, /*floatDraw=*/false);
    return expr({raw}, [](ExprGraph& g) { return 1.0 - g.input(0); });
  }
  int strided(int position, int draw, int stride) {
    return binary(RandomScheduleOp::ADD, position, binary(RandomScheduleOp::MULTIPLY, draw, stride));
  }
  std::vector<int> repeat(int64_t first, int64_t limit, const std::vector<int>& initial,
      const std::function<std::vector<int>(int, const std::vector<int>&)>& body) {
    RandomScheduleInstruction instruction;
    instruction.op = RandomScheduleOp::REPEAT; instruction.first = first; instruction.limit = limit;
    instruction.inputs = initial; instruction.iteration = program.values++;
    for (size_t i = 0; i < initial.size(); ++i) instruction.carried.push_back(program.values++);
    auto* outer = code; code = &instruction.body;
    instruction.yields = body(instruction.iteration, instruction.carried);
    code = outer;
    if (instruction.yields.size() != initial.size()) THROW_EXCEPTION("random repeat carry mismatch");
    for (size_t i = 0; i < initial.size(); ++i) instruction.outputs.push_back(program.values++);
    auto outputs = instruction.outputs; code->push_back(std::move(instruction)); return outputs;
  }
};
}  // namespace

RandomGenerationSchedule describeRandomGenerationSchedule(const KernelSpec* row,
    const std::vector<std::vector<int64_t>>& inputShapes, const std::vector<double>& arguments,
    const std::vector<int64_t>& outputShape, DataType storage, bool legacyPerElementParams) {
  auto lengthOfShape = [](const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  };
  // inputLengths/outputLength keep every existing exact-length consumer below
  // (fullLength, CHOICE, BINOMIAL, GAUSSIAN's mean extent check) byte-for-byte
  // unchanged; only GAMMA/POISSON's parameter() lambda below additionally
  // needs the raw shapes for broadcast-correct indexing.
  std::vector<int64_t> inputLengths;
  inputLengths.reserve(inputShapes.size());
  for (const auto& shape : inputShapes) inputLengths.push_back(lengthOfShape(shape));
  const int64_t outputLength = lengthOfShape(outputShape);
  RandomScheduleBuilder b(storage);
  auto fail = [&](const std::string& why) { b.program.reason = why; return b.program; };
  const auto program = describeRandomGenerationProgram(row);
  if (!program.ok()) return fail(program.reason);
  if (isDropoutFamilyRow(row)) return fail("custom dropout family binds describeDropoutFamilyProgram");
  // Every float the element table knows (ElementTypeTable.h) at 16 bits or
  // wider; the two FP8 formats have no native instantiation here.
  if (!elementTypeInfo(storage).isFloat() || elementTypeInfo(storage).storageBits < 16)
    return fail("higher-order random schedule requires native floating storage");
  if (outputLength < 0) return fail("random output length is unresolved");
  const bool legacyIdentity = row->identity == KernelIdentityKind::LEGACY;
  const int inputCount = static_cast<int>(inputLengths.size());
  const bool legacyPerElementProb = legacyIdentity && program.probabilityPerElement && inputCount == 2;
  const int firstData = (legacyIdentity && !legacyPerElementProb) ? 0 : 1;
  if (inputCount < firstData) return fail("random shape operand missing");
  const auto operands = describeRandomGenerationOperands(program.nativeAbi);
  if (!operands) return fail("random schedule operand ABI mismatch");
  // The tensors each native body reads in its graph-execution ABI (never execRandom's eager x / y):
  //  - choice (LegacyRandomOp::validateAndExecute) reads its source and probabilities, inputs 0 and 1;
  //  - BinomialDistributionEx with 2 inputs reads template input 0 and per-element probabilities input 1;
  //  - random_gamma / random_poisson (gamma.cpp:34-42, poisson.cpp:34-35) read element tensors from input 1 on;
  //  - random_normal (normal.cpp:35) reads tArgs 0 and 1 alone, whatever else it is handed;
  //  - a legacy generator (LegacyRandomOp.cpp: gaussian :130-155, bernoulli-family binomial :178-208, lognormal
  //    :209-233, truncated :234-257, poisson :258-277, gamma :278-301) takes input 0 as its shape and reads its n
  //    parameters as scalar inputs 1..n when it has more than n inputs (arg->e<T>(0)), else as tArgs.
  const bool choiceKind = program.kind == ConstantGenRngKind::CHOICE;
  const bool legacyPerElement =
      legacyIdentity && !choiceKind && !legacyPerElementProb && legacyPerElementParams &&
      (((program.kind == ConstantGenRngKind::POISSON || program.kind == ConstantGenRngKind::GAMMA) &&
        inputCount >= 1 && inputCount <= operands->extraArguments) ||
       ((program.kind == ConstantGenRngKind::BINOMIAL || program.kind == ConstantGenRngKind::GAUSSIAN ||
         program.kind == ConstantGenRngKind::LOG_NORMAL ||
         program.kind == ConstantGenRngKind::TRUNCATED_NORMAL) &&
        inputCount == 1));
  const int count = legacyIdentity ? (choiceKind ? inputCount : (legacyPerElementProb ? 1 : (legacyPerElement ? inputCount : 0)))
                                   : (operands->parametersMayComeFromTensors ? inputCount - 1 : 0);
  const bool scalarTensors = legacyIdentity && !choiceKind && !legacyPerElement && inputCount > operands->extraArguments;
  if (count < operands->requiredInputs || count > int(operands->readsX) + int(operands->readsY))
    return fail("random schedule operand ABI mismatch");
  if (scalarTensors)
    for (int i = 1; i <= operands->extraArguments; ++i)
      if (inputLengths[static_cast<size_t>(i)] < 1) return fail("a legacy random parameter tensor is empty");
  // GAMMA/POISSON's parameter(i, ordinal) lambda below (used for every one of their
  // distribution parameters, never a hardcoded b.argument() call) already falls back to a
  // scalar argument only for the parameter indices the tensor inputs do not cover (i >= count).
  // The modern declarable ops (random_gamma/random_poisson) pass alpha/beta/rate as full
  // tensors with zero scalar tArgs, so requiring arguments.size() >= extraArguments
  // unconditionally here rejected every modern all-tensor call -- "random schedule scalar
  // argument missing" -- before parameter() ever ran, even though it never needed one. Other
  // kinds below still call b.argument() unconditionally for at least one parameter regardless
  // of count (GAUSSIAN/LOG_NORMAL/TRUNCATED_NORMAL's stddev, BINOMIAL's probability when
  // !probabilityPerElement), so this relaxation is scoped by the operand table's own
  // parametersMayComeFromTensors flag (RandomGenerationContract.h), set only for the kinds
  // whose handler is fully parameter()-gated and can therefore satisfy every parameter from
  // tensors alone -- not by a local kind-name check here.
  //
  // random_gamma's own registered row (KernelSpecOpTable.cpp) is neither fully-tensor nor
  // fully-scalar: it supplies alpha as a tensor and leaves beta entirely unwired (gamma.cpp's
  // optional 3rd input), the same shape real callers use to get native's literal rate default
  // (helpers/cpu/random.cpp's fillRandomGamma_: "rateBuf != nullptr ? rateBuf[p] : C(1)").
  // customOptionalExtraArgumentsFrom narrows how many trailing extraArguments this guard --
  // and parameter() below -- still requires on the custom identity; the legacy opNumber ABI
  // has no such default (RandomLauncher::fillGamma always supplies both extraParams) and
  // keeps requiring every one of them.
  const bool customIdentity = row->identity != KernelIdentityKind::LEGACY;
  const int requiredExtraArguments = (customIdentity && operands->customOptionalExtraArgumentsFrom >= 0)
      ? operands->customOptionalExtraArgumentsFrom : operands->extraArguments;
  if (!scalarTensors && (!operands->parametersMayComeFromTensors || count < requiredExtraArguments) &&
      arguments.size() < static_cast<size_t>(requiredExtraArguments))
    return fail("random schedule scalar argument missing");
  auto tensor = [&](int i) { return firstData + i; };
  const int position = b.primitive(RandomScheduleOp::POSITION);
  const int active = b.bit(true), zero = b.number(0), one = b.number(1);
  const int length = b.index(outputLength);
  auto parameter = [&](int i, int ordinal) {
    return i < count ? b.load(tensor(i), position, active) : b.argument(ordinal);
  };
  // Parameter i of a legacy generator: scalar input i + 1 as native reads it, arg->e<T>(0) -- element 0 in its own
  // storage, rounded once into T -- when the op reads its parameters from tensors; tArg `ordinal` otherwise.
  auto scalarParameter = [&](int i, int ordinal) -> int {
    if (!scalarTensors) return b.argument(ordinal);
    const int element = b.load(i + 1, b.index(0), active);
    return b.expr({element}, [](ExprGraph& g) { return storageRound(g.input(0)); });
  };
  auto fullLength = [&](int i) { return inputLengths[tensor(i)] == outputLength; };
  using Op = RandomScheduleOp;
  using Kind = ConstantGenRngKind;
  if (program.kind == Kind::GAUSSIAN || program.kind == Kind::LOG_NORMAL || program.kind == Kind::TRUNCATED_NORMAL) {
    if (legacyPerElement && inputLengths[tensor(0)] < outputLength)
      return fail("legacy per-element mean tensor is shorter than the output");
    const int middle = b.index(outputLength / 2 + outputLength % 2);
    const int sine = b.invert(b.binary(Op::LESS, position, middle));
    const int first = b.choose(sine, b.binary(Op::SUBTRACT, position, middle), position);
    const int second = b.binary(Op::ADD, first, middle);
    const int mean = legacyPerElement ? parameter(0, 0) : scalarParameter(0, 0), stddev = scalarParameter(1, 1);
    auto gaussian = [&](int r0, int r1, int branch) {
      auto pair = b.expression({r0, r1, mean, stddev}, [](ExprGraph& g) {
        auto pair = buildGaussianPairFromRelatives(g.input(0), g.input(1), g.input(2), g.input(3));
        g.setRoot(pair.valueAtE); g.addOutput(pair.valueAtEPlusMiddle);
      });
      return b.choose(branch, pair[1], pair[0]);
    };
    int value = gaussian(b.rangedDraw(first), b.rangedDraw(second), sine);
    if (program.kind == Kind::TRUNCATED_NORMAL) {
      const int distance = b.expr({stddev}, [](ExprGraph& g) { return buildTruncatedNormalDistance(g.input(0)); });
      auto rejected = [&](int sample) {
        return b.expr({sample, mean, distance}, [](ExprGraph& g) {
          return buildTruncatedNormalOutOfBounds(g.input(0), g.input(1), g.input(2));
        });
      };
      const int stride = b.binary(Op::ADD, middle, middle);
      auto result = b.repeat(1, kTruncatedNormalRedraws + 1, {value, rejected(value)},
          [&](int k, const std::vector<int>& carried) {
            const int base = b.strided(position, b.binary(Op::ADD, k, k), stride);
            const int next = gaussian(b.rangedDraw(base), b.rangedDraw(b.binary(Op::ADD, base, stride)), b.bit(false));
            return std::vector<int>{b.choose(carried[1], next, carried[0]), b.both(carried[1], rejected(next))};
          });
      value = b.choose(result[1], mean, result[0]);  // exact native exhaustion, not a clamp
    } else if (program.kind == Kind::LOG_NORMAL) {
      value = b.expr({value}, [&](ExprGraph& g) { return buildLogNormalFromGaussian(g.input(0)); });
    }
    b.program.result = value;
  } else if (program.kind == Kind::BINOMIAL) {
    // LegacyRandomOp.cpp:183-190 reads the trial count from scalar input 1 at run time; the trial loop below is
    // unrolled to a count known when the program is built.
    if (scalarTensors) return fail("legacy binomial reads its trial count from scalar input 1 at run time");
    if (!randomGenerationTrialsValid(arguments[0], storage)) return fail("binomial trials overflow native int32");
    const int trials = randomGenerationTrials(arguments[0], storage);
    if (count && inputLengths[tensor(0)] < (program.probabilityPerElement ? outputLength : trials))
      return fail("binomial probability extent violates native trial/element ABI");
    const int probability = program.probabilityPerElement ? parameter(0, 1) : b.argument(1);
    const int base = b.binary(Op::MULTIPLY, position, b.index(trials));
    auto result = b.repeat(0, trials, {b.primitive(Op::CONSTANT, {}, RandomScheduleType::COUNT), active},
        [&](int trial, const std::vector<int>& carried) {
          const int p = count && !program.probabilityPerElement ? b.load(tensor(0), trial, carried[1]) : probability;
          const int success = b.expr({b.draw(b.binary(Op::ADD, base, trial)), p}, [](ExprGraph& g) {
            return buildBinomialTrialSuccess(g.input(0), g.input(1));
          });
          return std::vector<int>{b.binary(Op::ADD, carried[0], b.primitive(Op::TO_COUNT, {success})), carried[1]};
        });
    b.program.result = b.primitive(Op::TO_COMPUTE, {result[0]});
  } else if (program.kind == Kind::CHOICE) {
    const int64_t choices = inputLengths[tensor(1)];
    if (choices <= 0 || inputLengths[tensor(0)] < choices) return fail("choice requires nonempty matching source/probability extents");
    const int draw = b.draw(position);
    // carried[0] is the chosen SOURCE element: an exact copy (VALUE kind, the
    // output's own storage dtype), never COMPUTE -- randomFamilyComputeType
    // is always floating, and round-tripping an INT32/INT64 (or BOOL) source
    // element through it would silently corrupt values above 2^24/2^53 (or
    // misrepresent a bool). The probabilities load below stays COMPUTE.
    auto result = b.repeat(0, choices, {b.value(0), zero, active}, [&](int i, const std::vector<int>& carried) {
      const int cumulative = b.expr({carried[1], b.load(tensor(1), i, carried[2])}, [](ExprGraph& g) {
        return buildChoiceCumulative(g.input(0), g.input(1));
      });
      const int reached = b.expr({draw, cumulative}, [](ExprGraph& g) { return buildChoiceReached(g.input(0), g.input(1)); });
      const int last = b.invert(b.binary(Op::LESS, i, b.index(choices - 1)));
      const int take = b.both(carried[2], b.invert(b.both(b.invert(reached), b.invert(last))));
      return std::vector<int>{
          b.choose(take, b.load(tensor(0), i, take, RandomScheduleType::VALUE), carried[0]), cumulative,
          b.both(carried[2], b.invert(take))};
    });
    b.program.result = result[0];
  } else if (program.kind == Kind::POISSON || program.kind == Kind::GAMMA) {
    // Legacy identity: CounterSampling's j*length+element stream, exact-length
    // parameters, forced-float32 draws (ADR 0130). Modern identity: the
    // modern helpers' element*65536+draw stream, modulo-broadcast parameters
    // and seed IArgs, storage-precision draws -- see helpers/{cpu,cuda}/
    // random_samplers.h's streamUniform<T>/sampleGamma<T>/samplePoisson<T>.
    // Every bounded attempt/repeat loop below is shared verbatim between the
    // two identities; only these two leaf closures differ.
    const bool modern = row->identity != KernelIdentityKind::LEGACY;
    if (!modern)
      for (int i = 0; i < count; ++i) if (!fullLength(i)) return fail("sampler parameter extent differs from output");
    // paramShape: the broadcast of every parameter tensor's own shape -- the
    // suffix of outputShape the op's own DECLARE_SHAPE_FN appends after the
    // explicit "new shape" prefix (gamma.cpp:52-69, poisson.cpp:43-53). Native
    // materializes every parameter to exactly this shape before any flat
    // indexing (randomParameter(), helpers/impl/random.cpp:29-40): element i
    // of the output reads materialized_param[i % paramLength]. A tensor
    // shaped exactly like paramShape (the only case the legacy identity's
    // fullLength check above ever allows) degenerates to a direct index via
    // kernelExprPosition's atIndex, so this is a strict superset of the
    // previous flat-modulo-on-own-length behavior, not a behavior change for
    // the already-tested same-shape case.
    int paramRank = 0;
    for (int i = 0; i < count; ++i)
      paramRank = std::max(paramRank, static_cast<int>(inputShapes[tensor(i)].size()));
    paramRank = std::min(paramRank, static_cast<int>(outputShape.size()));
    const std::vector<int64_t> paramShape(outputShape.end() - paramRank, outputShape.end());
    const int64_t paramLength = lengthOfShape(paramShape);
    auto parameter = [&](int i, int ordinal) -> int {
      if (i >= count) {
        if (scalarTensors) return scalarParameter(i, ordinal);
        // GAMMA's beta (ordinal 1): native has no scalar-argument path for it at all on the
        // custom identity -- gamma.cpp passes beta as nullptr and fillRandomGamma_ substitutes
        // the literal rate default directly in C++ ("rateBuf != nullptr ? rateBuf[p] : C(1)"),
        // never a TArg read. Using that same literal here (instead of an unconditional
        // argument(ordinal)) matches native exactly and keeps this lambda shared verbatim with
        // POISSON, which has no such default (customOptionalExtraArgumentsFrom stays -1 for
        // PoissonDistribution, so this branch never triggers for it).
        if (modern && operands->customOptionalExtraArgumentsFrom >= 0 &&
            ordinal >= operands->customOptionalExtraArgumentsFrom)
          return b.number(operands->customExtraArgumentDefault);
        return b.argument(ordinal);
      }
      if (!modern) return b.load(tensor(i), position, active);
      const int p = b.binary(Op::REMAINDER, position, b.index(paramLength));
      const auto& tensorShape = inputShapes[tensor(i)];
      const KernelExprAlignedOperand aligned{tensorShape, 'c', false};
      const auto read = kernelExprRead(tensorShape, aligned, paramShape);
      const auto coordinate = kernelExprPosition(paramShape, read.scales);
      int index = p;
      if (!coordinate.atIndex) {
        index = b.index(0);
        for (const auto& term : coordinate.terms) {
          const int axis = b.binary(Op::REMAINDER, b.binary(Op::DIVIDE, p, b.index(term.divisor)), b.index(term.extent));
          index = b.binary(Op::ADD, index, b.binary(Op::MULTIPLY, axis, b.index(term.scale)));
        }
      }
      return b.load(tensor(i), index, active);
    };
    auto open = [&](int draw) -> int {
      if (modern) return b.modernDraw(b.binary(Op::ADD, b.binary(Op::MULTIPLY, position, b.index(65536)), draw));
      return b.draw(b.strided(position, draw, length), true);
    };
    if (program.kind == Kind::POISSON) {
      const int lambda = parameter(0, 0);
      const int valid = b.step(RandomGenerationStep::POISSON_VALID, {lambda});
      const int knuth = b.step(RandomGenerationStep::POISSON_USE_KNUTH, {lambda});
      const int limit = b.expr({lambda}, [](ExprGraph& g) { return poissonKnuthLimit(g.input(0)); });
      // samplePoisson<T> multiplies at most kPoissonKnuthMaxDraws - 1 further
      // uniforms into its first one: 1 (the repeat's iteration 0, open(0),
      // mirroring the pre-loop `product = streamUniform(...)`) + up to
      // kPoissonKnuthMaxDraws - 1 further multiplies (repeat iterations
      // 1..kPoissonKnuthMaxDraws-1, each mirroring one native loop body
      // `product *= streamUniform(...)`) = kPoissonKnuthMaxDraws total
      // iterations/draws -- the same total CounterSampling's legacy loop
      // takes over its own j=0..63 range. Both identities need the full
      // kPoissonKnuthDraws iteration count; subtracting 1 here dropped the
      // native kernel's final (unchecked, but still consumed) draw at
      // offset kPoissonKnuthDraws - 1, desyncing every later draw of the
      // generator's per-element stream whenever that tail iteration is
      // reached.
      auto small = b.repeat(0, kPoissonKnuthDraws, {one, zero, b.both(valid, knuth)},
          [&](int j, const std::vector<int>& carried) {
            const int product = b.expr({carried[0], open(j)}, [](ExprGraph& g) { return poissonKnuthStep(g.input(0), g.input(1)); });
            const int stop = b.expr({product, limit}, [](ExprGraph& g) { return poissonKnuthShouldStop(g.input(0), g.input(1)); });
            const int count = b.step(RandomGenerationStep::POISSON_COUNT, {carried[1], stop});
            return std::vector<int>{product, b.choose(carried[2], count, carried[1]), b.both(carried[2], b.invert(stop))};
          });
      const auto inv = b.expression({lambda}, [](ExprGraph& g) {
        auto inv = poissonPtrsInvariants(g.input(0));
        g.setRoot(inv.slam); g.addOutput(inv.logLambda); g.addOutput(inv.b); g.addOutput(inv.a);
        g.addOutput(inv.twoA); g.addOutput(inv.logInvAlpha); g.addOutput(inv.vr);
      });
      auto large = b.repeat(0, kPoissonPtrsAttempts,
          {b.step(RandomGenerationStep::POISSON_DEFAULT, {lambda}), b.both(valid, b.invert(knuth))},
          [&](int k, const std::vector<int>& carried) {
            int draw = b.binary(Op::ADD, k, k);
            std::vector<int> inputs{open(draw), open(b.binary(Op::ADD, draw, b.index(1))), lambda};
            inputs.insert(inputs.end(), inv.begin(), inv.end());
            auto attempt = b.expression(inputs, [modern](ExprGraph& g) {
              PoissonPtrsInvariants inv{g.input(3), g.input(4), g.input(5), g.input(6), g.input(7), g.input(8), g.input(9)};
              auto a = poissonPtrsAttempt(g.input(0), g.input(1), inv, g.input(2));
              const Expr bound = modern ? poissonLogBound(a.kk, g.input(2), inv.logLambda)
                                        : counterSamplingPoissonLogBound(a.kk, g.input(2), inv.logLambda);
              g.setRoot(a.kk);
              g.addOutput(logicalOr(a.fastAccept, logicalAnd(logicalNot(a.fastReject),
                  poissonPtrsLogAccept(g.input(1), a.us, inv, bound))));
            });
            const int take = b.both(carried[1], attempt[1]);
            return std::vector<int>{b.choose(take, attempt[0], carried[0]), b.both(carried[1], b.invert(take))};
          });
      if (modern) {
        // samplePoisson<T>: lambda==0 -> exactly 0; lambda<0 or NaN -> NaN.
        // The legacy arm below is CounterSampling::poissonSample's
        // !(lambda > 0) -> 0 (ADR-0130).
        const int isZero = b.expr({lambda}, [](ExprGraph& g) { return eq(g.input(0), g.c(0.0)); });
        b.program.result = b.choose(valid, b.choose(knuth, small[1], large[0]),
                                     b.choose(isZero, zero, b.number(std::numeric_limits<double>::quiet_NaN())));
      } else {
        b.program.result = b.choose(valid, b.choose(knuth, small[1], large[0]), zero);
      }
    } else {
      const int alpha = parameter(0, 0), beta = parameter(1, 1);
      const int validBeta = b.step(RandomGenerationStep::GAMMA_VALID_BETA, {beta});
      const int valid = b.both(validBeta, b.step(RandomGenerationStep::GAMMA_VALID_ALPHA, {alpha}));
      const int boost = b.step(RandomGenerationStep::GAMMA_BOOST, {alpha});
      const int shape = b.step(RandomGenerationStep::GAMMA_SHAPE, {alpha});
      auto params = b.expression({shape}, [](ExprGraph& g) {
        auto p = gammaShapeParams(g.input(0)); g.setRoot(p.d); g.addOutput(p.c);
      });
      // Legacy CounterSampling reads attempt k at the fixed draws 3k..3k+2 and
      // the boost at 3*kGammaAttempts. Modern sampleGamma<T> walks one stream
      // per element: an attempt reads its Box-Muller pair, then the acceptance
      // uniform only when 1 + c*x > 0, and the boost reads the stream's next
      // draw. Carries: sample, the modern stream counter, active.
      std::vector<int> initial{params[0]};
      if (modern) initial.push_back(b.index(0));
      initial.push_back(valid);
      auto sample = b.repeat(0, kGammaAttempts, initial, [&](int k, const std::vector<int>& carried) {
        const int active = carried.back();
        const int draw = modern ? carried[1] : b.binary(Op::MULTIPLY, k, b.index(3));
        auto a = b.expression({open(draw), open(b.binary(Op::ADD, draw, b.index(1))),
                              open(b.binary(Op::ADD, draw, b.index(2))), params[0], params[1]}, [modern](ExprGraph& g) {
          auto a = gammaAttemptForm(g.input(0), g.input(1), g.input(2), g.input(3), g.input(4), modern);
          g.setRoot(a.value); g.addOutput(a.accepted);
          if (modern) g.addOutput(a.positive);
        });
        const int take = b.both(active, a[1]);
        std::vector<int> next{b.choose(take, a[0], carried[0])};
        // sampleGamma<T> breaks on acceptance: the stream stops advancing once
        // the element is no longer active, so the boost reads the draw right
        // after the accepted attempt's acceptance uniform.
        if (modern)
          next.push_back(b.choose(active, b.binary(Op::ADD, draw, b.choose(a[2], b.index(3), b.index(2))), draw));
        next.push_back(b.both(active, b.invert(take)));
        return next;
      });
      const int boostDraw = modern ? sample[1] : b.index(3 * kGammaAttempts);
      const int boosted = b.expr({sample[0], open(boostDraw), alpha}, [modern](ExprGraph& g) {
        // sampleGamma<T>: sample * pow(u, 1 / alpha); CounterSampling: exp(log(ub) / alpha).
        return modern ? g.input(0) * pow(g.input(1), 1.0 / g.input(2)) : gammaBoostRescale(g.input(0), g.input(1), g.input(2));
      });
      const int result = b.step(RandomGenerationStep::GAMMA_FINISH, {boost, boosted, sample[0], beta});
      if (modern) {
        // sampleGamma<T>: !(alpha>0) || !(rate>0) -> NaN, uniformly. The
        // legacy arm below is CounterSampling::gammaSample's !(beta > 0) ->
        // NaN, then !(alpha > 0) -> 0 (ADR-0130).
        b.program.result = b.choose(valid, result, b.number(std::numeric_limits<double>::quiet_NaN()));
      } else {
        b.program.result = b.choose(valid, result, b.choose(validBeta, zero, b.number(std::numeric_limits<double>::quiet_NaN())));
      }
    }
  } else {
    return fail("random kind uses the single-draw MAP program");
  }
  return b.program;
}

// ─────────────────────────── Philox4x32-10: the one ExprGraph statement of the
// mixing network ─────────

// Bit-exact to sd::graph::RandomGenerator::philoxBlock (graph/RandomGenerator.h).
// Constants are written as the exact double value of their
// 32-bit hex literal (every one is < 2^32 < 2^53, so the double holds it exactly); under
// ExprGraph's INTEGRAL compute contract (KernelExpr.h) a CONST_F's payload is "an integer
// the type holds," and ADD / MUL wrap two's-complement automatically, so no explicit
// masking node is needed anywhere below -- exactly as native's plain `uint32_t` locals
// wrap on overflow with no masking of their own.
PhiloxWords buildPhiloxBlock(ExprGraph& g, Expr counterLo, Expr counterHi, Expr nodeLo, Expr nodeHi, Expr rootLo,
                              Expr rootHi) {
  Expr w0 = counterLo;
  Expr w1 = counterHi;
  Expr w2 = nodeLo;
  Expr w3 = nodeHi;
  Expr key0 = rootLo;
  Expr key1 = rootHi;

  // The native generator's own constants (math/PhiloxConstants.h); a uint32 is exact in the double g.c takes.
  const Expr kWeyl0 = g.c(static_cast<double>(sd::math::kPhilox4x32Weyl0));
  const Expr kWeyl1 = g.c(static_cast<double>(sd::math::kPhilox4x32Weyl1));
  const Expr kMul0 = g.c(static_cast<double>(sd::math::kPhilox4x32Mul0));
  const Expr kMul1 = g.c(static_cast<double>(sd::math::kPhilox4x32Mul1));

  for (int round = 0; round < 10; ++round) {
    if (round > 0) {
      key0 = key0 + kWeyl0;
      key1 = key1 + kWeyl1;
    }
    Expr lo0 = w0 * kMul0;
    Expr hi0 = mulHi(w0, kMul0);
    Expr lo1 = w2 * kMul1;
    Expr hi1 = mulHi(w2, kMul1);
    Expr next0 = bitXor(bitXor(hi1, w1), key0);
    Expr next2 = bitXor(bitXor(hi0, w3), key1);
    w1 = lo1;
    w3 = lo0;
    w0 = next0;
    w2 = next2;
  }

  return PhiloxWords{w0, w1};
}

PhiloxWords buildPhiloxBlockAtOwnPosition(ExprGraph& g, Expr nodeLo, Expr nodeHi, Expr rootLo, Expr rootHi) {
  return buildPhiloxBlock(g, g.positionWord(0), g.positionWord(1), nodeLo, nodeHi, rootLo, rootHi);
}

// ─────────────────────────── 64-bit runtime offset arithmetic ──────────────

Word64 add64(ExprGraph& g, Expr lo0, Expr hi0, Expr lo1, Expr hi1) {
  Expr sumLo = lo0 + lo1;
  // CMP_LT is unsigned under INTEGRAL compute (KernelExpr.h), so
  // `sumLo < lo0` is exactly the standard two-limb unsigned-add carry test.
  Expr carry = sumLo < lo0;
  Expr carryWord = select(carry, g.c(1.0), g.c(0.0));
  Expr sumHi = hi0 + hi1 + carryWord;
  return Word64{sumLo, sumHi};
}

Word64 mul64BySmall(ExprGraph& g, Expr smallLo, Expr strideLo, Expr strideHi) {
  (void)g;
  Expr productLo = smallLo * strideLo;
  Expr crossHi = mulHi(smallLo, strideLo);
  Expr highTerm = smallLo * strideHi;
  Expr productHi = crossHi + highTerm;
  return Word64{productLo, productHi};
}

Word64 buildStridedCounter(ExprGraph& g, Word64 position, Expr drawNumber, Word64 stride) {
  Word64 offset = mul64BySmall(g, drawNumber, stride.lo, stride.hi);
  return add64(g, position.lo, position.hi, offset.lo, offset.hi);
}

Word64 constWord64(ExprGraph& g, uint64_t value) {
  double lo = static_cast<double>(static_cast<uint32_t>(value & 0xFFFFFFFFULL));
  double hi = static_cast<double>(static_cast<uint32_t>((value >> 32) & 0xFFFFFFFFULL));
  return Word64{g.c(lo), g.c(hi)};
}

PhiloxWords buildOffsetDraw(ExprGraph& g, Word64 offset, Expr nodeLo, Expr nodeHi, Expr rootLo, Expr rootHi) {
  Word64 counter = add64(g, g.positionWord(0), g.positionWord(1), offset.lo, offset.hi);
  return buildPhiloxBlock(g, counter.lo, counter.hi, nodeLo, nodeHi, rootLo, rootHi);
}

// ─────────────────────────── Phase A->B bridge ──────────────────────────────

Expr relativeFloatShiftedWord(ExprGraph& g, Expr word0) { return shiftRight(word0, g.c(9.0)); }

Expr relativeLongFromWords(ExprGraph& g, Expr word0, Expr word1) {
  const auto raw = bitOr(shiftLeft(word1, g.c(32)), word0);
  const auto maximum = bitNot(shiftLeft(g.c(1), g.c(63)));
  return select(raw <= maximum, raw, g.binary(ExprOp::FMOD, raw, maximum));
}

RelativeDoubleShiftedWords relativeDoubleShiftedWords(ExprGraph& g, Expr word0, Expr word1) {
  return RelativeDoubleShiftedWords{word1, shiftRight(word0, g.c(12.0))};
}

Expr relativeFloatFromShiftedCast(Expr shiftedAsFloat) {
  // shiftedAsFloat (an exact 23-bit integer value held in float) * 2^-23 --
  // a pure exponent adjustment, exact, no rounding.
  return shiftedAsFloat * (1.0 / 8388608.0);
}

Expr relativeDoubleFromShiftedCast(Expr word1AsDouble, Expr shiftedWord0AsDouble) {
  Expr combined = word1AsDouble * 1048576.0 + shiftedWord0AsDouble;  // * 2^20, exact
  return combined * (1.0 / 4503599627370496.0);                      // * 2^-52, exact
}

Expr buildOpenUniform(Expr relativeFloatAsCompute) {
  return relativeFloatAsCompute + 5.9604644775390625e-08;  // 2^-24
}

// ─────────────────────────── Phase B: simple kinds ─────────────────────────

Expr buildUniformFromRelative(Expr r, Expr lo, Expr hi) {
  // relativeT<HALF/BF16>(index,from,to) uses the unrounded f32 draw;
  // only span, product and sum are T-typed. Do NOT round r first.
  lo = storageRound(lo);
  hi = storageRound(hi);
  return storageRound(lo + storageRound(r * storageRound(hi - lo)));
}

Expr buildBernoulliFromRelative(Expr r, Expr prob) {
  return select(prob >= storageRound(r), konst(r, 1.0), konst(r, 0.0));
}

RandomBernoulliWordsProgram randomBernoulliWordsProgram(double probability) {
  // p >= k * 2^-52 for an integer k < 2^52: for p in [0, 1), k <= floor(p * 2^52) (ldexp shifts the exponent
  // exactly and floor is exact), so T = floor + 1; -0 compares equal to 0 and keeps k = 0 alone, as T = 1 does.
  // p >= 1 keeps every k; p < 0 and NaN keep none.
  constexpr uint64_t kUnits = uint64_t{1} << 52;
  uint64_t threshold = 0;
  if (probability >= 1.0)
    threshold = kUnits;
  else if (probability >= 0.0)
    threshold = static_cast<uint64_t>(std::floor(std::ldexp(probability, 52))) + 1;
  RandomBernoulliWordsProgram program;
  // k < T on k's words (word1, word0 >> 12 < 2^20): word1 < T >> 20, or word1 == T >> 20 and
  // word0 >> 12 < T mod 2^20. T = 2^52's high word 2^32 fits no word; (2^32 - 1, 2^20) keeps every pair.
  if (threshold >= kUnits) {
    program.thresholdHigh = 0xFFFFFFFFu;
    program.thresholdLow = 0x100000u;
  } else {
    program.thresholdHigh = static_cast<uint32_t>(threshold >> 20);
    program.thresholdLow = static_cast<uint32_t>(threshold & 0xFFFFFu);
  }
  ExprGraph& g = program.body;
  const Expr word1 = g.input(0), shifted = g.input(1), high = g.input(2), low = g.input(3);
  // CMP_LT is unsigned under INTEGRAL compute (KernelExpr.h), as add64's carry test relies on.
  g.setRoot(select(logicalOr(word1 < high, logicalAnd(eq(word1, high), shifted < low)), g.c(1.0), g.c(0.0)));
  return program;
}

namespace {
// (thresholdHigh, thresholdLow) for p given as the two words of a double. p's IEEE fields on its two words: E = bits
// 52..62, the fraction's top 20 bits in the high word.
std::pair<Expr, Expr> bernoulliThresholdOfDoubleWords(ExprGraph& g, Expr low, Expr high) {
  const Expr exponent = bitAnd(shiftRight(high, g.c(20.0)), g.c(2047.0));
  const Expr fraction = bitAnd(high, g.c(1048575.0));
  const Expr negative = ne(bitAnd(high, g.c(2147483648.0)), g.c(0.0));
  const Expr magnitudeZero = logicalAnd(eq(bitAnd(high, g.c(2147483647.0)), g.c(0.0)), eq(low, g.c(0.0)));
  const Expr nan = logicalAnd(eq(exponent, g.c(2047.0)), logicalOr(ne(fraction, g.c(0.0)), ne(low, g.c(0.0))));
  // NaN and a negative non-zero p keep no k (T = 0); -0 compares equal to 0 and keeps k = 0 alone.
  const Expr none = logicalOr(nan, logicalAnd(negative, logicalNot(magnitudeZero)));
  // A normal p < 1 is m * 2^(E - 1075) with m = 2^52 | fraction, so floor(p * 2^52) = m >> (1023 - E): 0 once the shift
  // reaches 64, and 0 for a zero or subnormal p (E = 0). T = floor + 1.
  const Words64 mantissa{low, bitOr(fraction, g.c(1048576.0))};
  const Expr down = g.c(1023.0) - exponent;
  const Expr belowOne = logicalOr(eq(exponent, g.c(0.0)), g.c(63.0) < down);
  const Words64 whole = selectWords(belowOne, constWords(g, 0), shiftRightWordsBy(g, mantissa, down));
  const Words64 threshold = addWords(whole, constWords(g, 1));
  // p >= 1 (E >= 1023, +inf included) keeps every k, and so does T = 2^52 (p = 1 - 2^-53, whose floor carries into
  // 2^52 - 1): both encode as (2^32 - 1, 2^20), which every k's words pass. Otherwise (T >> 20, T mod 2^20), T < 2^52.
  const Expr every = logicalOr(g.c(1022.0) < exponent,
                               logicalAnd(eq(threshold.hi, g.c(1048576.0)), eq(threshold.lo, g.c(0.0))));
  const Expr thresholdHigh = shiftRightWords(g, threshold, 20).lo;
  const Expr thresholdLow = bitAnd(threshold.lo, g.c(1048575.0));
  return {select(none, g.c(0.0), select(every, g.c(4294967295.0), thresholdHigh)),
          select(none, g.c(0.0), select(every, g.c(1048576.0), thresholdLow))};
}

// The two words of the double holding the value of a binary floating format with `expBits` exponent bits, `fracBits`
// fraction bits and bias `bias`, its bits in u's low 1 + expBits + fracBits bits (the rest zero): native's exact
// conversion arg->e<double>(0). Every normal, zero, infinity and NaN (its payload kept non-zero) maps field by field; a
// subnormal fraction * 2^(1 - bias - fracBits) is normalized onto the double's wider exponent by its bit length n (its
// leading bit at 2^(n - bias - fracBits)). `ieeeSpecials`: an all-ones exponent is infinity / NaN (FLOAT32, HALF,
// BFLOAT16, FLOAT8_E5M2); otherwise only the all-ones exponent and fraction is NaN and the rest of that exponent is
// finite (FLOAT8 E4M3FN).
Words64 doubleWordsOfFloatBits(ExprGraph& g, Expr u, int expBits, int fracBits, int bias, bool ieeeSpecials) {
  const double expMask = static_cast<double>((uint32_t{1} << expBits) - 1u);
  const double fracMask = static_cast<double>((uint32_t{1} << fracBits) - 1u);
  const Expr negative = ne(bitAnd(u, g.c(static_cast<double>(uint32_t{1} << (expBits + fracBits)))), g.c(0.0));
  const Expr exponent = bitAnd(shiftRight(u, g.c(static_cast<double>(fracBits))), g.c(expMask));
  const Expr fraction = bitAnd(u, g.c(fracMask));
  const Expr allOnes = eq(exponent, g.c(expMask));
  const Expr special = ieeeSpecials ? allOnes : logicalAnd(allOnes, eq(fraction, g.c(fracMask)));
  const Expr zeroOrSubnormal = eq(exponent, g.c(0.0));
  const Expr n = wordBitLength(g, fraction);
  const Expr subnormalExponent = n + g.c(static_cast<double>(1023 - bias - fracBits));
  const Expr subnormalFraction =
      bitAnd(shiftLeft(fraction, g.c(static_cast<double>(fracBits + 1)) - n), g.c(fracMask));
  const Expr biased =
      select(special, g.c(2047.0),
             select(zeroOrSubnormal, select(eq(fraction, g.c(0.0)), g.c(0.0), subnormalExponent),
                    exponent + g.c(static_cast<double>(1023 - bias))));
  const Expr kept = select(zeroOrSubnormal, subnormalFraction, fraction);
  const Expr sign = select(negative, g.c(2147483648.0), g.c(0.0));
  // The double's 52 fraction bits: the format's fraction at their top, 20 in the high word and the rest in the low.
  const Expr topFraction = fracBits <= 20 ? shiftLeft(kept, g.c(static_cast<double>(20 - fracBits)))
                                          : shiftRight(kept, g.c(static_cast<double>(fracBits - 20)));
  const Expr lowWord = fracBits <= 20 ? g.c(0.0) : shiftLeft(kept, g.c(static_cast<double>(52 - fracBits)));
  return {lowWord, bitOr(sign, bitOr(shiftLeft(biased, g.c(20.0)), topFraction))};
}

// (thresholdHigh, thresholdLow) for an integer or BOOL p given as its value's two words: a negative p (a signed
// storage's sign bit) keeps no k, 0 keeps k = 0 alone (T = 1) and p >= 1 keeps every k.
std::pair<Expr, Expr> bernoulliThresholdOfInteger(ExprGraph& g, Expr low, Expr high, bool isSigned) {
  const Expr zero = logicalAnd(eq(low, g.c(0.0)), eq(high, g.c(0.0)));
  Expr thresholdHigh = select(zero, g.c(0.0), g.c(4294967295.0));
  Expr thresholdLow = select(zero, g.c(1.0), g.c(1048576.0));
  if (isSigned) {
    const Expr negative = ne(bitAnd(high, g.c(2147483648.0)), g.c(0.0));
    thresholdHigh = select(negative, g.c(0.0), thresholdHigh);
    thresholdLow = select(negative, g.c(0.0), thresholdLow);
  }
  return {thresholdHigh, thresholdLow};
}

// A floating p's format: exponent and fraction bits, bias, specials rule and the integer its bits are taken as.
struct BernoulliFloatFormat {
  int expBits;
  int fracBits;
  int bias;
  bool ieeeSpecials;
  DataType bits;
};

bool bernoulliFloatFormat(DataType storage, BernoulliFloatFormat& format) {
  switch (storage) {
    case DataType::FLOAT32: format = {8, 23, 127, true, DataType::UINT32}; return true;
    case DataType::HALF: format = {5, 10, 15, true, DataType::UINT16}; return true;
    case DataType::BFLOAT16: format = {8, 7, 127, true, DataType::UINT16}; return true;
    case DataType::FLOAT8_E5M2: format = {5, 2, 15, true, DataType::UINT8}; return true;
    case DataType::FLOAT8: format = {4, 3, 7, false, DataType::UINT8}; return true;
    default: return false;
  }
}
}  // namespace

bool randomBernoulliWordsReadsTensor(DataType storage) {
  BernoulliFloatFormat format;
  if (storage == DataType::DOUBLE || storage == DataType::BOOL || bernoulliFloatFormat(storage, format)) return true;
  const ElementTypeInfo& info = elementTypeInfo(storage);
  return info.isInteger() && info.valueBits <= 64;
}

RandomBernoulliWordsProgram randomBernoulliWordsTensorProgram(int input, DataType storage) {
  if (input < 0) THROW_EXCEPTION("a tensor Bernoulli probability names no slot input");
  if (!randomBernoulliWordsReadsTensor(storage))
    THROW_EXCEPTION(("a tensor Bernoulli probability held in " + DataTypeUtils::asString(storage) +
                     " has no exact word program")
                        .c_str());
  // The trial body is the constant program's; its threshold words come from p instead of the host.
  RandomBernoulliWordsProgram program = randomBernoulliWordsProgram(0.0);
  program.input = input;
  ExprGraph& g = program.threshold;
  std::pair<Expr, Expr> threshold;
  BernoulliFloatFormat format;
  if (bernoulliFloatFormat(storage, format)) {
    // A narrower floating p: its bits, zero-extended into one UINT32 word, as the double holding its value.
    program.bits = format.bits;
    program.wordsCompute = DataType::UINT32;
    const Words64 p =
        doubleWordsOfFloatBits(g, g.input(0), format.expBits, format.fracBits, format.bias, format.ieeeSpecials);
    threshold = bernoulliThresholdOfDoubleWords(g, p.lo, p.hi);
  } else {
    // DOUBLE's bits, or an integer / BOOL p's value, held in INT64: two words.
    program.bits = storage == DataType::DOUBLE ? DataType::INT64 : DataType::UNKNOWN;
    program.wordsCompute = DataType::INT64;
    program.high.setRoot(highWord64(program.high.input(0)));
    const Expr low = g.input(0), high = g.input(1);
    const bool isSigned = storage != DataType::BOOL && !elementTypeInfo(storage).isUnsignedInteger();
    threshold = storage == DataType::DOUBLE ? bernoulliThresholdOfDoubleWords(g, low, high)
                                            : bernoulliThresholdOfInteger(g, low, high, isSigned);
  }
  g.setRoot(threshold.first);
  g.addOutput(threshold.second);
  return program;
}

Expr buildExponentialFromRangedDraw(Expr x, Expr lambda) {
  return buildExponentialValue(storageRound(-storageLog(x)), lambda);
}

Expr buildExponentialInvFromOneMinusX(Expr oneMinusX, Expr lambda) {
  // ExponentialDistributionInv (random_ops.h): -sd_log(1 - x) / lambda. FLOAT32 / DOUBLE evaluate it
  // in T; the HALF / BFLOAT16 branch evaluates it wholly in float and converts once, so neither
  // 1 - x nor the log is ever a T value and sd_log<float, float> substitutes its epsilon as a float.
  // Evaluated in the compute type and rounded once, that is both: compute is T for FLOAT32 / DOUBLE.
  return storageRound(-logEquation(oneMinusX, LogEvaluation::COMPUTE) / lambda);
}

GaussianPair buildGaussianPairFromRelatives(Expr r0, Expr r1, Expr mean, Expr stddev) {
  // special_random_ops.h's GaussianDistribution::specialOp:
  //   z[e]   = (sqrt(-2*log(r0)) * cos(two_pi*r1)) * stddev + realMean0;
  //   z[epm] = (sqrt(-2*log(r0)) * sin(two_pi*r1)) * stddev + realMean1;
  // two_pi = 2.0 * M_PI computed at compute type T: pi rounded to T, then
  // doubled (an exact power-of-2 scale).
  mean = storageRound(mean);
  stddev = storageRound(stddev);
  Expr pi = storageRound(konst(r0, kPiF64));
  Expr twoPi = storageRound(pi * 2.0);
  Expr radius = storageRound(sqrt(storageRound(storageLog(r0) * -2.0)));
  Expr angle = storageRound(r1 * twoPi);
  // Both branches are TRUNCATED_NORMAL's own per-attempt value step (radius * trig * stddev + mean):
  // one shared builder, never a second hand-written copy of the same formula.
  Expr valAtE = buildTruncatedNormalValue(radius, storageRound(cos(angle)), stddev, mean);
  Expr valAtEPlusMiddle = buildTruncatedNormalValue(radius, storageRound(sin(angle)), stddev, mean);
  return GaussianPair{valAtE, valAtEPlusMiddle};
}

Expr buildLogNormalFromGaussian(Expr gaussianValue) { return expEquation(gaussianValue); }

Expr buildEpsClamped(Expr r, double eps) {
  // Bit-exact to RandomGenerator::relativeT<T>(idx, eps, 1.0) = eps + raw*(1-eps)
  // (RandomGenerator.h's float/double specializations), by the safe-double-
  // rounding theorem for a single operation (double has >= 2*24+2 bits of
  // float's precision).
  return buildUniformFromRelative(r, storageRound(konst(r, eps)), konst(r, 1.0));
}

Expr buildTruncatedNormalValue(Expr radius, Expr trig, Expr stddev, Expr mean) {
  return storageRound(storageRound(storageRound(radius * trig) * stddev) + mean);
}

Expr buildTruncatedNormalOutOfBounds(Expr value, Expr mean, Expr ds) {
  mean = storageRound(mean);
  Expr meanPlusDs = storageRound(mean + ds);
  Expr meanMinusDs = storageRound(mean - ds);
  return logicalOr(value > meanPlusDs, value < meanMinusDs);
}

Expr buildDropoutFromRelative(Expr r, Expr x, Expr p) { return select(storageRound(r) >= p, konst(r, 0.0), x); }

Expr buildDropoutInvertedFromRelative(Expr r, Expr x, Expr p) {
  return select(storageRound(r) >= p, konst(r, 0.0), storageRound(x / p));
}

Expr buildAlphaDropoutFromRelative(Expr r, Expr x, Expr p, Expr alphaPrime, Expr a, Expr b0) {
  Expr kept = select(storageRound(r) >= p, alphaPrime, x);
  return storageRound(storageRound(a * kept) + b0);
}

Expr buildBinomialTrialSuccess(Expr r, Expr probability) {
  return select(storageRound(r) < probability, konst(r, 1.0), konst(r, 0.0));
}

Expr buildProbablisticMergeFromRelative(Expr r, Expr threshold, Expr x, Expr y) {
  return select(storageRound(r) <= threshold, y, x);
}

Expr buildChoiceReached(Expr r, Expr cumulativeProbability) { return storageRound(r) <= cumulativeProbability; }

// ─────────────────── Poisson / Gamma (CounterSampling, random_ops.h) ───────

Expr poissonKnuthLimit(Expr lambda) { return exp(-lambda); }

Expr poissonKnuthStep(Expr runningProduct, Expr draw) { return runningProduct * draw; }

Expr poissonKnuthShouldStop(Expr newProduct, Expr limit) {
  // Native: `if (!(product > limit)) break;` -- logicalNot preserves the
  // exact NaN-safe meaning (product > limit false for NaN => stop), not
  // just `<=` (also false for NaN, which would happen to agree here, but
  // logicalNot(>) is what native literally writes).
  return logicalNot(newProduct > limit);
}

PoissonPtrsInvariants poissonPtrsInvariants(Expr lambda) {
  PoissonPtrsInvariants inv;
  inv.slam = sqrt(lambda);
  inv.logLambda = log(lambda);
  inv.b = inv.slam * 2.53 + 0.931;
  inv.a = inv.b * 0.02483 - 0.059;
  inv.twoA = inv.a * 2.0;
  inv.logInvAlpha = log(1.1328 / (inv.b - 3.4) + 1.1239);
  inv.vr = 0.9277 - 3.6224 / (inv.b - 2.0);
  return inv;
}

PoissonPtrsAttempt poissonPtrsAttempt(Expr U, Expr V, const PoissonPtrsInvariants& inv, Expr lambda) {
  PoissonPtrsAttempt out;
  Expr uCentered = U - 0.5;
  out.us = 0.5 - abs(uCentered);
  out.kk = floor((inv.twoA / out.us + inv.b) * uCentered + lambda + 0.43);
  out.fastAccept = logicalAnd(out.us >= 0.07, V <= inv.vr);
  Expr kkNegative = out.kk < 0.0;
  Expr usSmallAndVTooBig = logicalAnd(out.us < 0.013, V > out.us);
  out.fastReject = logicalOr(kkNegative, usSmallAndVTooBig);
  return out;
}

Expr poissonPtrsSecondAccept(Expr V, Expr us, Expr kk, Expr lambda, const PoissonPtrsInvariants& inv) {
  return poissonPtrsLogAccept(V, us, inv, poissonLogBound(kk, lambda, inv.logLambda));
}

Expr poissonLogBound(Expr k, Expr lambda, Expr logLambda) {
  // The modern identity's bound: log(k!) = lgamma(k + 1) through the LGAMMA
  // intrinsic (composeLgamma in KernelExprMath.cpp, a port of templatemath.h's
  // sd_lgamma), the call samplePoisson's PTRS branch makes
  // (random_samplers.h:146, `math::sd_lgamma<T, T>(k + T(1))`). The legacy
  // identity keeps CounterSampling's own bound, counterSamplingPoissonLogBound.
  Expr x0 = k + 1.0;
  return -lambda + k * logLambda - x0.graph()->unary(ExprOp::LGAMMA, x0);
}

GammaShapeParams gammaShapeParams(Expr shape) {
  GammaShapeParams out;
  out.d = shape - (1.0 / 3.0);
  out.c = 1.0 / sqrt(9.0 * out.d);
  return out;
}

GammaAttempt gammaMarsagliaTsangAttempt(Expr r0, Expr r1, Expr u, Expr d, Expr c) {
  const GammaAttemptForm form = gammaAttemptForm(r0, r1, u, d, c, /*modern=*/false);
  GammaAttempt out;
  out.value = form.value;
  out.accepted = form.accepted;
  return out;
}

Expr gammaBoostRescale(Expr value, Expr ub, Expr alpha) { return value * exp(log(ub) / alpha); }

}  // namespace kernelspec
}  // namespace sd
