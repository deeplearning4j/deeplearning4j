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

// The token programs' math (TokenPrograms.h), each formula the native one of
// helpers/cuda/token_sample.cu, sampling_penalties.cu and
// token_sample_semantics.h, written once as an ExprGraph.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <graph/kernelspec/TokenPrograms.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <cmath>
#include <limits>

namespace sd {
namespace kernelspec {

double tokenSampleMaskSentinel(DataType storage) {
  if (storage == DataType::HALF) return -static_cast<double>(DataTypeUtils::maskSentinelOrMax<float16>());
  if (storage == DataType::BFLOAT16) return -static_cast<double>(DataTypeUtils::maskSentinelOrMax<bfloat16>());
  return -std::numeric_limits<double>::infinity();
}

void tokenSampleStoreRange(DataType storage, double& lowest, double& highest) {
  if (storage == DataType::HALF) {
    lowest = ops::helpers::tokenSampleStoreLowestUnmasked<float16>();
    highest = ops::helpers::tokenSampleStoreHighest<float16>();
  } else if (storage == DataType::BFLOAT16) {
    lowest = ops::helpers::tokenSampleStoreLowestUnmasked<bfloat16>();
    highest = ops::helpers::tokenSampleStoreHighest<bfloat16>();
  } else if (storage == DataType::DOUBLE) {
    // tokenSampleStorePenalized's AccT is deduced from its (AccT) logit argument,
    // so a DOUBLE caller stores into the widened <double, double> bound, not the
    // float bound below (token_sample_semantics.h).
    lowest = ops::helpers::tokenSampleStoreLowestUnmasked<double, double>();
    highest = ops::helpers::tokenSampleStoreHighest<double, double>();
  } else {
    lowest = ops::helpers::tokenSampleStoreLowestUnmasked<float>();
    highest = ops::helpers::tokenSampleStoreHighest<float>();
  }
}

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// DataTypeUtils::max<AccT>() for the invocation's accumulator type (token_sample_semantics.h's
// tokenSampleSaturate / the p > 0 ? -log(p) : max<AccT> deviation).
double finiteMax(DataType acc) { return DataTypeUtils::max(acc); }

// tokenSampleIsMasked: NaN, or at or below the dtype sentinel, on the raw (staged) logit.
Expr masked(Expr x, DataType storage) { return logicalOr(ne(x, x), x <= tokenSampleMaskSentinel(storage)); }

// tokenSampleSaturate<AccT>.
Expr saturate(ExprGraph& g, Expr v, double finite) {
  return select(v > finite, g.c(finite), select(v < -finite, g.c(-finite), v));
}

// |(p > 0 ? -log(p) : max<AccT>) - entropy|: a column's deviation from typical.
Expr deviation(ExprGraph& g, Expr p, Expr entropy, DataType acc) {
  return abs(select(p > 0.0, -log(p), g.c(finiteMax(acc))) - entropy);
}

// tokenSamplePenalize / tokenSampleMinPKeeps: every node of the penalty chain
// and the min-p compare runs in the invocation's AccT -- DOUBLE under
// DOUBLE storage (AccType<T>/SamplerAcc<T>, see sampling_penalties.cpp/.cu),
// FLOAT32 otherwise.
struct AccPrimitiveScope {
  ExprGraph& g;
  DataType acc;
  Expr operator()(Expr e) const {
    g.setNodePolicy(e, acc);
    return e;
  }
};

}  // namespace

// ── acc domain ─────────────────────────────────────────────────────────────

ExprGraph tokenTemperatureGraph(DataType acc) {
  const double finite = finiteMax(acc);
  return exprGraphOf([finite](ExprGraph& g) { return saturate(g, g.input(0) * g.input(1), finite); });
}

ExprGraph tokenWeightGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return select(masked(g.input(0), storage), g.c(0.0), sdExp(g.input(1) - g.input(2)));
  });
}

ExprGraph tokenProbabilityGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return select(masked(g.input(0), storage), g.c(0.0), sdExp(g.input(0) - g.input(1)) / g.input(2));
  });
}

ExprGraph tokenGreedyValueGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    const Expr x = g.input(0);
    return select(logicalNot(masked(x, storage)), x, g.c(-kInfinity));
  });
}

// token_sample stage 1 (INC-513f named exception to NaN-first, user ruling): a NaN logit reads as the dtype
// sentinel, as tokenSampleMaskedRead does, so it is never a candidate.
ExprGraph tokenNanSentinelGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    const Expr x = g.input(0);
    return select(ne(x, x), g.c(tokenSampleMaskSentinel(storage)), x);
  });
}

ExprGraph tokenPresentGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) > -kInfinity; });
}

ExprGraph tokenAtLeastGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) >= g.input(1); });
}

ExprGraph tokenGreaterGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) > g.input(1); });
}

ExprGraph tokenPositiveGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) > 0.0; });
}

ExprGraph tokenAddGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
}

ExprGraph tokenProductGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); });
}

ExprGraph tokenMidpointGraph() {
  return exprGraphOf([](ExprGraph& g) { return (g.input(0) + g.input(1)) * 0.5; });
}

ExprGraph tokenWeightAtLeastGraph() {
  return exprGraphOf([](ExprGraph& g) { return select(g.input(0) >= g.input(1), g.input(0), g.c(0.0)); });
}

ExprGraph tokenKeptGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return logicalAnd(logicalNot(masked(g.input(0), storage)), g.input(1) >= g.input(2));
  });
}

ExprGraph tokenKeptWeightGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return select(logicalAnd(logicalNot(masked(g.input(0), storage)), g.input(1) >= g.input(2)), g.input(1),
                  g.c(0.0));
  });
}

// token_sample_probabilities's per-column store (cpu/token_sample.cpp:872):
// kept > 0 ? kept / mass : 0. The gate is STRICT: a dropped column (kept 0)
// stores 0 even when mass is 0, and a row that keeps nothing (mass 0) stores
// all zeros. A plain divide -- a reciprocal-multiply would double-round.
ExprGraph tokenProbabilityStoreGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr kept = g.input(0), mass = g.input(1);
    return select(kept > g.c(0.0), kept / mass, g.c(0.0));
  });
}

// p, q, u -> u < (q > 0 ? min(1, p / q) : (p > 0 ? 1 : 0)) -- speculative_verify's
// per-round accept (cpu/speculative_decoding.cpp:117-121), strict. The untaken
// branch's discarded division computes the same nodes native's ternary would
// skip: discarded values, identical bits either way.
ExprGraph tokenSpeculativeRoundGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr p = g.input(0), q = g.input(1), u = g.input(2);
    const Expr quotient = p / q;
    const Expr ratio = select(q > g.c(0.0), select(quotient > g.c(1.0), g.c(1.0), quotient),
                              select(p > g.c(0.0), g.c(1.0), g.c(0.0)));
    return u < ratio;
  });
}

// p, q -> p - q > 0 ? p - q : 0 -- the emitted token's residual weight over
// the rejected row (cpu/speculative_decoding.cpp:143-144), the index-order
// draw's own non-negative weight.
ExprGraph tokenVerifyResidualGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr p = g.input(0), q = g.input(1);
    const Expr residual = p - q;
    return select(residual > g.c(0.0), residual, g.c(0.0));
  });
}

// w -> w > 0 ? w : 0: native indexOrderDrawCpu sums only strictly positive
// weights, so a NaN or non-positive one adds an exact 0.
ExprGraph tokenStoredRowsKeptGraph() {
  return exprGraphOf([](ExprGraph& g) { return select(g.input(0) > g.c(0.0), g.input(0), g.c(0.0)); });
}

ExprGraph tokenPositiveAtLeastGraph() {
  return exprGraphOf([](ExprGraph& g) { return logicalAnd(g.input(0) > 0.0, g.input(1) >= g.input(2)); });
}

ExprGraph tokenNucleusStepGraph() {
  ExprGraph g;
  const Expr lo = g.input(0), hi = g.input(1), threshold = g.input(2), surviving = g.input(3), topP = g.input(4),
             sumK = g.input(5), mid = g.input(6);
  const Expr take = surviving >= topP * sumK;
  g.setRoot(select(take, mid, threshold));
  g.addOutput(select(take, mid, lo));
  g.addOutput(select(take, hi, mid));
  return g;
}

ExprGraph tokenNucleusStep4Graph() {
  ExprGraph g;
  const Expr lo = g.input(0), hi = g.input(1), threshold = g.input(2), s1 = g.input(3), s2 = g.input(4),
             s3 = g.input(5), topP = g.input(6), sumK = g.input(7);
  const Expr q2 = (lo + hi) * 0.5;
  const Expr q1 = (lo + q2) * 0.5;
  const Expr q3 = (q2 + hi) * 0.5;
  const Expr target = topP * sumK;
  const Expr take1 = s1 >= target;
  const Expr take2 = s2 >= target;
  const Expr take3 = s3 >= target;
  g.setRoot(select(take2, select(take3, q3, q2), select(take1, q1, threshold)));
  g.addOutput(select(take2, select(take3, q3, q2), select(take1, q1, lo)));
  g.addOutput(select(take2, select(take3, hi, q3), select(take1, q2, q1)));
  return g;
}

ExprGraph tokenUniformScaleGraph() {
  // (0x3f800000 | m) as float - 1 is exactly m * 2^-23 (Sterbenz).
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * 1.1920928955078125e-07; });
}

ExprGraph tokenPenaltyGraph(DataType storage, DataType acc) {
  double storeLowest = 0, storeHighest = 0;
  tokenSampleStoreRange(storage, storeLowest, storeHighest);
  const double finite = finiteMax(acc);
  ExprGraph g;
  const AccPrimitiveScope f{g, acc};
  const Expr x = g.input(0), count = g.input(1), repetition = g.input(2), frequency = g.input(3),
             presence = g.input(4);
  auto saturateAcc = [&](Expr v) {
    return f(select(f(v > finite), g.c(finite), f(select(f(v < -finite), g.c(-finite), v))));
  };
  // tokenSamplePenalize: the C++ != gates are unordered.
  const Expr afterRepetition =
      f(select(f(ne(repetition, g.c(1.0))),
               saturateAcc(f(select(f(x > 0.0), f(x / repetition), f(x * repetition)))), x));
  const Expr afterFrequency =
      f(select(f(ne(frequency, g.c(0.0))), saturateAcc(f(afterRepetition - f(count * frequency))), afterRepetition));
  const Expr afterPresence =
      f(select(f(ne(presence, g.c(0.0))), saturateAcc(f(afterFrequency - presence)), afterFrequency));
  // tokenSampleStorePenalized's clamp to the finite unmasked store range.
  g.setRoot(f(select(f(afterPresence > storeHighest), g.c(storeHighest),
                     f(select(f(afterPresence < storeLowest), g.c(storeLowest), afterPresence)))));
  // Masked columns are never penalized: the mask test stays in AccT.
  g.addOutput(logicalAnd(ne(count, g.c(0.0)), logicalNot(masked(x, storage))));
  return g;
}

ExprGraph tokenMinPDropGraph(DataType acc) {
  // tokenSampleMinPKeeps: (AccT)val - (AccT)rowMax >= logMinP, AccT 64-bit
  // under DOUBLE storage, 32-bit otherwise.
  ExprGraph g;
  const AccPrimitiveScope f{g, acc};
  g.setRoot(logicalNot(f(f(g.input(0) - g.input(1)) >= g.input(2))));
  return g;
}

ExprGraph tokenEntropyStepGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr h = g.input(0), p = g.input(1);
    return select(p > 0.0, h - p * log(p), h);
  });
}

ExprGraph tokenTypicalKeptStepGraph(DataType acc) {
  return exprGraphOf([acc](ExprGraph& g) {
    const Expr k = g.input(0), p = g.input(1);
    return select(deviation(g, p, g.input(2), acc) <= g.input(3), k + p, k);
  });
}

ExprGraph tokenTypicalHighGraph() {
  return exprGraphOf([](ExprGraph& g) { return log(g.input(0)) + 2.0; });
}

ExprGraph tokenTypicalStepGraph() {
  ExprGraph g;
  const Expr lo = g.input(0), hi = g.input(1), threshold = g.input(2), kept = g.input(3), target = g.input(4),
             mid = g.input(5);
  const Expr take = kept >= target;
  g.setRoot(select(take, mid, threshold));
  g.addOutput(select(take, lo, mid));
  g.addOutput(select(take, mid, hi));
  return g;
}

ExprGraph tokenTypicalCutoffGraph() {
  // The tie epsilon keeps whole numeric tie classes together.
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + 1e-6; });
}

ExprGraph tokenTypicalDropGraph(DataType acc) {
  return exprGraphOf([acc](ExprGraph& g) { return deviation(g, g.input(0), g.input(1), acc) > g.input(2); });
}

ExprGraph tokenXtcFiresGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
}

ExprGraph tokenXtcQualifiesGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return logicalAnd(logicalNot(masked(g.input(0), storage)), g.input(1) >= g.input(2));
  });
}

ExprGraph tokenXtcCandidateGraph(DataType storage) {
  return exprGraphOf([storage](ExprGraph& g) {
    return select(logicalAnd(logicalNot(masked(g.input(0), storage)), g.input(1) >= g.input(2)), g.input(1),
                  g.c(kInfinity));
  });
}

std::vector<kernel_templates::PassGraphs> tokenMaxFoldGraphs() {
  kernel_templates::PassGraphs graphs;
  // `if (value > partial) partial = value`, then sd_max(lower, upper).
  graphs.step = exprGraphOf([](ExprGraph& g) { return select(g.input(1) > g.input(0), g.input(1), g.input(0)); });
  graphs.merge = exprGraphOf([](ExprGraph& g) { return select(g.input(0) > g.input(1), g.input(0), g.input(1)); });
  return {graphs};
}

std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphs() {
  return tokenSumFoldGraphs(exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); }));
}

std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphs(ExprGraph step) {
  kernel_templates::PassGraphs graphs;
  graphs.step = std::move(step);
  graphs.merge = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  return {graphs};
}

std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphsN(int slots) {
  std::vector<kernel_templates::PassGraphs> graphs(static_cast<size_t>(slots));
  for (int s = 0; s < slots; ++s) {
    graphs[static_cast<size_t>(s)].step =
        exprGraphOf([s, slots](ExprGraph& g) { return g.input(s) + g.input(slots + s); });
    graphs[static_cast<size_t>(s)].merge =
        exprGraphOf([s, slots](ExprGraph& g) { return g.input(s) + g.input(slots + s); });
  }
  return graphs;
}

// ── key domain ─────────────────────────────────────────────────────────────

ExprGraph tokenKeyAtLeastGraph(int keyBits) {
  return exprGraphOf([keyBits](ExprGraph& g) {
    // orderedKeyOf: a negative value flips every bit, a positive one its sign,
    // so the unsigned keys order like the values (NaN above +inf).
    const Expr bits = g.unary(ExprOp::BITCAST, g.input(0));
    const Expr sign = shiftLeft(g.c(1.0), g.c(static_cast<double>(keyBits - 1)));
    const Expr key = select(ne(bitAnd(bits, sign), g.c(0.0)), bitNot(bits), bitXor(bits, sign));
    return key >= g.input(1);
  });
}

ExprInputTypes tokenKeyAtLeastInputs(DataType accType) { return ExprInputTypes{accType, tokenKeyType(accType)}; }

ExprGraph tokenKeyCandidateGraph() {
  return exprGraphOf([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); });
}

ExprGraph tokenKeyHalfGraph() {
  return exprGraphOf([](ExprGraph& g) { return shiftRight(g.input(0), g.c(1.0)); });
}

ExprGraph tokenKeyCandidates4Graph() {
  ExprGraph g;
  const Expr base = g.input(0), bit = g.input(1);
  const Expr hi = shiftLeft(bit, g.c(1.0));
  g.setRoot(bitOr(base, bit));
  g.addOutput(bitOr(base, hi));
  g.addOutput(bitOr(bitOr(base, hi), bit));
  return g;
}

ExprGraph tokenKeyQuarterGraph() {
  return exprGraphOf([](ExprGraph& g) { return shiftRight(g.input(0), g.c(2.0)); });
}

// ── word domain ────────────────────────────────────────────────────────────

ExprGraph tokenUniformWordGraph(int64_t draw) {
  return exprGraphOf([draw](ExprGraph& g) {
    const Expr rowLo = g.input(0), rowHi = g.input(1), rootLo = g.input(2), rootHi = g.input(3);
    const Expr zeroRoot = logicalAnd(eq(rootLo, g.c(0.0)), eq(rootHi, g.c(0.0)));
    const Expr keyLo = select(zeroRoot, g.c(1.0), rootLo);
    const Expr keyHi = select(zeroRoot, g.c(0.0), rootHi);
    const Word64 index = mul64BySmall(g, g.c(static_cast<double>(ops::helpers::kTokenSampleDrawsPerRow)), rowLo, rowHi);
    const Word64 offset = constWord64(g, static_cast<uint64_t>(draw));
    const Word64 counter = add64(g, index.lo, index.hi, offset.lo, offset.hi);
    const Word64 node = constWord64(g, static_cast<uint64_t>(ops::helpers::kTokenSampleNodeState));
    const PhiloxWords words = buildPhiloxBlock(g, counter.lo, counter.hi, node.lo, node.hi, keyLo, keyHi);
    return shiftRight(words.word0, g.c(9.0));
  });
}

ExprGraph tokenContextRootGraph() {
  ExprGraph g;
  const Expr zero = g.c(0.0);
  const PhiloxWords words = buildPhiloxBlock(g, zero, zero, g.input(2), g.input(3), g.input(0), g.input(1));
  const Expr lo = words.word0, hi = words.word1;
  // r > INT64_MAX = 2^63 - 1 = M only when its top bit is set; then r - M =
  // (r & M) + 1 = t, and t - M once t >= M (r = 2^64 - 2 or 2^64 - 1).
  const Expr big = hi >= 2147483648.0;
  const Expr tLo = lo + 1.0;
  const Expr tHi = bitAnd(hi, g.c(2147483647.0)) + select(tLo < lo, g.c(1.0), g.c(0.0));
  const Expr atLeastM =
      logicalOr(tHi > 2147483647.0, logicalAnd(eq(tHi, g.c(2147483647.0)), eq(tLo, g.c(4294967295.0))));
  g.setRoot(select(big, select(atLeastM, tLo + 1.0, tLo), lo));
  g.addOutput(select(big, select(atLeastM, g.c(0.0), tHi), hi));
  return g;
}

// ── index domain ───────────────────────────────────────────────────────────

ExprGraph tokenMaskWordGraph(LongType vocab) {
  const double last = static_cast<double>(vocab - 1);
  return exprGraphOf([last](ExprGraph& g) { return shiftRight(min(g.input(0), last), g.c(5.0)); });
}

ExprGraph tokenMaskClearedGraph() {
  // tokenSampleMaskAllows: bit (col & 31) of the word; a sign-extended word
  // shifted right by at most 31 keeps it.
  return exprGraphOf([](ExprGraph& g) {
    return eq(bitAnd(shiftRight(g.input(1), bitAnd(g.input(0), g.c(31.0))), g.c(1.0)), g.c(0.0));
  });
}

ExprGraph tokenStopSetGraph(const std::vector<int32_t>& ids) {
  return exprGraphOf([&ids](ExprGraph& g) {
    const Expr col = g.input(0);
    Expr hit = eq(col, g.c(static_cast<double>(ids.front())));
    for (size_t i = 1; i < ids.size(); ++i) hit = logicalOr(hit, eq(col, g.c(static_cast<double>(ids[i]))));
    return hit;
  });
}

ExprGraph tokenStopCountGraph(LongType capacity) {
  const double bound = static_cast<double>(capacity);
  return exprGraphOf([bound](ExprGraph& g) { return min(g.input(0), bound); });
}

ExprGraph tokenStopProbeGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + shiftRight(g.input(1), g.c(1.0)); });
}

ExprGraph tokenStopStepGraph() {
  // The branch-free lower-bound search over the ascending stop block: (lo, n)
  // -> (ids[lo + n/2] <= col ? lo + n/2 : lo, n - n/2).
  ExprGraph g;
  const Expr lo = g.input(0), n = g.input(1), id = g.input(2), col = g.input(3);
  const Expr half = shiftRight(n, g.c(1.0));
  g.setRoot(select(id <= col, lo + half, lo));
  g.addOutput(n - half);
  return g;
}

ExprGraph tokenStopFoundGraph() {
  return exprGraphOf([](ExprGraph& g) { return logicalAnd(g.input(0) > 0.0, eq(g.input(1), g.input(2))); });
}

ExprGraph tokenSuppressGateGraph() {
  return exprGraphOf([](ExprGraph& g) { return logicalAnd(g.input(0) > 0.0, g.input(1) < g.input(2)); });
}

ExprGraph tokenBelowGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
}

ExprGraph tokenEqualGraph() {
  return exprGraphOf([](ExprGraph& g) { return eq(g.input(0), g.input(1)); });
}

ExprGraph tokenNotEqualGraph() {
  return exprGraphOf([](ExprGraph& g) { return ne(g.input(0), g.input(1)); });
}

ExprGraph tokenFalseGraph() {
  return exprGraphOf([](ExprGraph& g) { return ne(g.input(0), g.input(0)); });
}

ExprGraph tokenStoredRowsPickGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr picked = g.input(0), last = g.input(1), none = g.input(2), fallback = g.input(3);
    return select(ne(picked, none), picked, select(ne(last, none), last, fallback));
  });
}

ExprGraph tokenSpeculativeEmitGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr residual = g.input(0), emit = g.input(1);
    return select(residual >= g.c(0.0), residual, select(emit >= g.c(0.0), emit, g.c(0.0)));
  });
}

ExprGraph tokenClampGraph(LongType vocab) {
  const double last = static_cast<double>(vocab - 1);
  return exprGraphOf([last](ExprGraph& g) { return min(max(g.input(0), 0.0), last); });
}

ExprGraph tokenIncrementGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + 1.0; });
}

ExprGraph tokenHistoryOwnedGraph(LongType vocab, LongType lanes) {
  const double v = static_cast<double>(vocab);
  const double ownerMask = static_cast<double>(lanes - 1);
  return exprGraphOf([v, ownerMask](ExprGraph& g) {
    const Expr id = g.input(0);
    return logicalAnd(logicalAnd(id >= 0.0, id < v), eq(bitAnd(id, g.c(ownerMask)), g.input(1)));
  });
}

ExprGraph tokenHistoryValidGraph(LongType vocab) {
  const double v = static_cast<double>(vocab);
  return exprGraphOf([v](ExprGraph& g) {
    const Expr id = g.input(0);
    return logicalAnd(id >= 0.0, id < v);
  });
}

// ── the graphs a program's admission asks (admitTokenProgram, TokenStageHooks.h) ─

std::string tokenProgramGeometryRejection(LongType vocab, LongType laneWidth) {
  if (vocab <= 0) return "a token program needs a non-empty row";
  if (!kernel_templates::powerOfTwo(laneWidth)) return "a token program folds over a power-of-two lane width";
  // Counts and the kept mass are acc sums of ones: exact only below 2^24.
  if (vocab > (LongType{1} << 24)) return "a row longer than 2^24 columns counts inexactly in float";
  return "";
}

namespace {

void addCheck(std::vector<TokenProgramCheck>& checks, TokenDomainKind domain, const char* what, ExprGraph graph,
              int inputs, bool predicate, ExprInputTypes inputTypes = ExprInputTypes()) {
  checks.push_back({domain, what, std::move(graph), inputs, predicate, std::move(inputTypes)});
}

// A fold's step then its merge, per pass.
void addFolds(std::vector<TokenProgramCheck>& checks, const char* what,
              const std::vector<kernel_templates::PassGraphs>& graphs) {
  const int tupleInputs = std::max<int>(2, static_cast<int>(graphs.size()) * 2);
  for (const kernel_templates::PassGraphs& g : graphs) {
    addCheck(checks, TokenDomainKind::ACC, what, g.step, std::max<int>(g.step.inputArity(), tupleInputs), false);
    addCheck(checks, TokenDomainKind::ACC, what, g.merge, tupleInputs, false);
  }
}

// The draw, for SAMPLE and XTC. `drawTarget` is the row's draw index emission asks of uniformDraw
// (emitTokenSampleProgram: kTokenSampleDrawTarget; emitTokenFilterProgram's XTC: kTokenSampleDrawXtcGate),
// the literal tokenUniformWordGraph takes.
// `contextRoot` is false for the stored-rows readers, whose root is always the live STEP_SEED's words.
void addDraws(std::vector<TokenProgramCheck>& checks, int64_t drawTarget, bool contextRoot = true) {
  addCheck(checks, TokenDomainKind::WORD, "uniform draw", tokenUniformWordGraph(drawTarget), 4, false);
  if (contextRoot) addCheck(checks, TokenDomainKind::WORD, "context root", tokenContextRootGraph(), 4, false);
  addCheck(checks, TokenDomainKind::ACC, "uniform draw", tokenUniformScaleGraph(), 1, false);
}

}  // namespace

std::vector<TokenProgramCheck> tokenProgramChecks(TokenSamplerExpansion kind, TokenSamplerMode mode, DataType storage,
                                                  DataType accType, LongType vocab, LongType laneWidth,
                                                  const std::vector<int32_t>& stopIds, bool stopSearch,
                                                  LongType stopCapacity, bool hasMask, bool history,
                                                  LongType historyCapacity, std::string& rejection) {
  std::vector<TokenProgramCheck> checks;
  rejection = tokenProgramGeometryRejection(vocab, laneWidth);
  if (!rejection.empty()) return checks;
  const int keyBits = elementTypeInfo(accType).valueBits;
  const TokenDomainKind accDomain = TokenDomainKind::ACC;
  const TokenDomainKind keyDomain = TokenDomainKind::KEY;
  const TokenDomainKind indexDomain = TokenDomainKind::INDEX;
  // Stage 1.
  addCheck(checks, indexDomain, "stage mask", tokenFalseGraph(), 1, true);
  addCheck(checks, indexDomain, "stage mask", tokenBelowGraph(), 2, true);
  if (!stopIds.empty()) addCheck(checks, indexDomain, "stop ids", tokenStopSetGraph(stopIds), 1, true);
  if (stopSearch) {
    // suppressed(): ix.map(tokenStopCountGraph(stops.capacity), {stops.stopCount}, scalarShape()).
    addCheck(checks, indexDomain, "stop search", tokenStopCountGraph(stopCapacity), 1, false);
    addCheck(checks, indexDomain, "stop search", tokenStopProbeGraph(), 2, false);
    addCheck(checks, indexDomain, "stop search", tokenStopStepGraph(), 4, false);
    addCheck(checks, indexDomain, "stop search", tokenStopFoundGraph(), 3, true);
    addCheck(checks, indexDomain, "stop search", tokenSuppressGateGraph(), 3, true);
  }
  if (hasMask) {
    addCheck(checks, indexDomain, "token mask", tokenMaskWordGraph(vocab), 1, false);
    addCheck(checks, indexDomain, "token mask", tokenMaskClearedGraph(), 2, true);
  }
  if (kind == TokenSamplerExpansion::TOKEN_SAMPLE) {
    addCheck(checks, accDomain, "stage nan", tokenNanSentinelGraph(storage), 1, false);
    if (mode == TokenSamplerMode::GREEDY) {
      addCheck(checks, accDomain, "greedy", tokenGreedyValueGraph(storage), 1, false);
      addCheck(checks, accDomain, "greedy", tokenPresentGraph(), 1, true);
    } else {
      addCheck(checks, accDomain, "temperature", tokenTemperatureGraph(accType), 2, false);
      addCheck(checks, accDomain, "weight", tokenWeightGraph(storage), 3, false);
      addCheck(checks, accDomain, "top-k count", tokenAtLeastGraph(), 2, true);
      addCheck(checks, keyDomain, "top-k key", tokenKeyAtLeastGraph(keyBits), 2, true, tokenKeyAtLeastInputs(accType));
      addCheck(checks, keyDomain, "top-k key", tokenKeyCandidates4Graph(), 2, false);
      addCheck(checks, keyDomain, "top-k key", tokenKeyQuarterGraph(), 1, false);
      addCheck(checks, accDomain, "nucleus", tokenPositiveGraph(), 1, true);
      addCheck(checks, accDomain, "nucleus", tokenMidpointGraph(), 2, false);
      addCheck(checks, accDomain, "nucleus", tokenWeightAtLeastGraph(), 2, false);
      addCheck(checks, accDomain, "nucleus", tokenNucleusStep4Graph(), 8, false);
      addCheck(checks, accDomain, "kept", tokenKeptGraph(storage), 3, true);
      addCheck(checks, accDomain, "kept", tokenKeptWeightGraph(storage), 3, false);
      addCheck(checks, accDomain, "draw", tokenProductGraph(), 2, false);
      addCheck(checks, accDomain, "draw", tokenPresentGraph(), 1, true);
      addCheck(checks, accDomain, "draw", tokenAddGraph(), 2, false);
      addCheck(checks, indexDomain, "draw", tokenEqualGraph(), 2, true);
      addFolds(checks, "row max", tokenMaxFoldGraphs());
      addFolds(checks, "row sum", tokenSumFoldGraphs());
      addFolds(checks, "row sum 2", tokenSumFoldGraphsN(2));
      addFolds(checks, "row sum 3", tokenSumFoldGraphsN(3));
      // emitTokenSampleProgram: uniformDraw(d, p.draw, ops::helpers::kTokenSampleDrawTarget).
      addDraws(checks, ops::helpers::kTokenSampleDrawTarget);
    }
  } else if (kind == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES) {
    // emitTokenSampleProbabilitiesProgram: the shared tokenSampleDistributionPhases (the SAMPLE
    // phases of emitTokenSampleProgram) ending in the per-column store of kept * weight / mass
    // (tokenProbabilityStoreGraph); the GREEDY arm instead folds the argmax (tokenGreedyValueGraph)
    // and stores its one-hot (tokenEqualGraph / tokenPresentGraph, no truncation stages). Both arms
    // read the staged chunk with token_sample's NaN-as-mask rule (chunkAt's nanIsMasked).
    addCheck(checks, accDomain, "stage nan", tokenNanSentinelGraph(storage), 1, false);
    if (mode == TokenSamplerMode::GREEDY) {
      addCheck(checks, accDomain, "greedy", tokenGreedyValueGraph(storage), 1, false);
      addCheck(checks, accDomain, "greedy", tokenPresentGraph(), 1, true);
      addCheck(checks, indexDomain, "greedy", tokenEqualGraph(), 2, true);
      addFolds(checks, "row max", tokenMaxFoldGraphs());
    } else {
      addCheck(checks, accDomain, "temperature", tokenTemperatureGraph(accType), 2, false);
      addCheck(checks, accDomain, "weight", tokenWeightGraph(storage), 3, false);
      addCheck(checks, accDomain, "top-k count", tokenAtLeastGraph(), 2, true);
      addCheck(checks, keyDomain, "top-k key", tokenKeyAtLeastGraph(keyBits), 2, true, tokenKeyAtLeastInputs(accType));
      addCheck(checks, keyDomain, "top-k key", tokenKeyCandidates4Graph(), 2, false);
      addCheck(checks, keyDomain, "top-k key", tokenKeyQuarterGraph(), 1, false);
      addCheck(checks, accDomain, "nucleus", tokenPositiveGraph(), 1, true);
      addCheck(checks, accDomain, "nucleus", tokenMidpointGraph(), 2, false);
      addCheck(checks, accDomain, "nucleus", tokenWeightAtLeastGraph(), 2, false);
      addCheck(checks, accDomain, "nucleus", tokenNucleusStep4Graph(), 8, false);
      addCheck(checks, accDomain, "kept", tokenKeptGraph(storage), 3, true);
      addCheck(checks, accDomain, "kept", tokenKeptWeightGraph(storage), 3, false);
      addCheck(checks, accDomain, "store", tokenProbabilityStoreGraph(), 2, false);
      addFolds(checks, "row max", tokenMaxFoldGraphs());
      addFolds(checks, "row sum", tokenSumFoldGraphs());
      addFolds(checks, "row sum 3", tokenSumFoldGraphsN(3));
    }
  } else if (kind == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
             kind == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
    // The stored-rows readers (ADR-0188 decision 3), the caller's probability rows read as they are:
    //   emitProbabilityRowSampleProgram: one uniformDraw at stream row firstRow + row (the index ADD), then the
    //     shared indexOrderDraw over the row's CHUNK columns (whose stage-1 reads are listed above).
    //   emitSpeculativeVerifyProgram: the accept loop over the K draft rounds -- the gathered TAKE positions
    //     (r * V + clamp(id) under the d_r >= V guard), the proposal test (id >= 0; a UINT64 id >= 2^63 saturated to
    //     V), tokenSpeculativeRoundGraph, the boolean carries (`yes` = tokenEqualGraph, `no` = tokenFalseGraph) and
    //     the count -- then the residual and emit-row indexOrderDraws at the CAPACITY row's uniform (rowBase + K) and
    //     tokenSpeculativeEmitGraph.
    //   indexOrderDraw (both): the strictly positive weight, its running mass, target = u * mass, the first column
    //     reaching it, tokenStoredRowsPickGraph.
    if (kind == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
      addCheck(checks, accDomain, "round", tokenSpeculativeRoundGraph(), 3, true);
      addCheck(checks, accDomain, "residual", tokenVerifyResidualGraph(), 2, false);
      addCheck(checks, indexDomain, "position", tokenClampGraph(vocab), 1, false);
      addCheck(checks, indexDomain, "position", tokenProductGraph(), 2, false);
      addCheck(checks, indexDomain, "position", tokenBelowGraph(), 2, true);
      addCheck(checks, indexDomain, "round", tokenAtLeastGraph(), 2, true);
      addCheck(checks, indexDomain, "truth", tokenFalseGraph(), 1, true);
      addCheck(checks, indexDomain, "count", tokenIncrementGraph(), 1, false);
      addCheck(checks, indexDomain, "emit", tokenSpeculativeEmitGraph(), 2, false);
    }
    addCheck(checks, accDomain, "draw", tokenPositiveGraph(), 1, true);
    addCheck(checks, accDomain, "draw", tokenStoredRowsKeptGraph(), 1, false);
    addCheck(checks, accDomain, "draw", tokenAddGraph(), 2, false);
    addCheck(checks, accDomain, "draw", tokenProductGraph(), 2, false);
    addCheck(checks, accDomain, "draw", tokenPositiveAtLeastGraph(), 3, true);
    addCheck(checks, indexDomain, "draw", tokenEqualGraph(), 2, true);
    addCheck(checks, indexDomain, "draw", tokenStoredRowsPickGraph(), 4, false);
    addCheck(checks, indexDomain, "stream row", tokenAddGraph(), 2, false);
    addDraws(checks, ops::helpers::kTokenSampleDrawTarget, false);
  } else if (kind == TokenSamplerExpansion::PENALTIES) {
    addCheck(checks, accDomain, "penalties", tokenPenaltyGraph(storage, accType), 5, false);
    addCheck(checks, accDomain, "min-p", tokenMinPDropGraph(accType), 3, true);
    addFolds(checks, "row max", tokenMaxFoldGraphs());
    if (history) {
      // emitTokenFilterProgram builds, in this order, tokenClampGraph(p.historyCapacity) (the id read),
      // tokenHistoryValidGraph (parallel block pre-scan), tokenPositiveGraph, tokenHistoryOwnedGraph,
      // tokenClampGraph(d.vocab) (the count slot) and tokenIncrementGraph.
      addCheck(checks, indexDomain, "history", tokenClampGraph(historyCapacity), 1, false);
      addCheck(checks, indexDomain, "history", tokenHistoryValidGraph(vocab), 1, true);
      addCheck(checks, accDomain, "history", tokenPositiveGraph(), 1, true);
      addCheck(checks, indexDomain, "history", tokenHistoryOwnedGraph(vocab, laneWidth), 2, true);
      addCheck(checks, indexDomain, "history", tokenClampGraph(vocab), 1, false);
      addCheck(checks, indexDomain, "history", tokenIncrementGraph(), 1, false);
    }
  } else if (kind == TokenSamplerExpansion::TYPICAL_P) {
    addCheck(checks, accDomain, "typical-p", tokenWeightGraph(storage), 3, false);
    addCheck(checks, accDomain, "typical-p", tokenProbabilityGraph(storage), 3, false);
    addCheck(checks, accDomain, "typical-p", tokenTypicalHighGraph(), 1, false);
    addCheck(checks, accDomain, "typical-p", tokenMidpointGraph(), 2, false);
    addCheck(checks, accDomain, "typical-p", tokenTypicalStepGraph(), 6, false);
    addCheck(checks, accDomain, "typical-p", tokenTypicalCutoffGraph(), 1, false);
    addCheck(checks, accDomain, "typical-p", tokenTypicalDropGraph(accType), 3, true);
    addFolds(checks, "row max", tokenMaxFoldGraphs());
    addFolds(checks, "row sum", tokenSumFoldGraphs());
    addFolds(checks, "entropy", tokenSumFoldGraphs(tokenEntropyStepGraph()));
    addFolds(checks, "typical mass", tokenSumFoldGraphs(tokenTypicalKeptStepGraph(accType)));
  } else if (kind == TokenSamplerExpansion::XTC) {
    addCheck(checks, accDomain, "xtc", tokenWeightGraph(storage), 3, false);
    addCheck(checks, accDomain, "xtc", tokenProbabilityGraph(storage), 3, false);
    addCheck(checks, accDomain, "xtc", tokenXtcFiresGraph(), 2, true);
    addCheck(checks, accDomain, "xtc", tokenXtcQualifiesGraph(storage), 3, true);
    addCheck(checks, accDomain, "xtc", tokenXtcCandidateGraph(storage), 3, false);
    addCheck(checks, accDomain, "xtc", tokenAtLeastGraph(), 2, true);
    addCheck(checks, indexDomain, "xtc", tokenNotEqualGraph(), 2, true);
    addFolds(checks, "row max", tokenMaxFoldGraphs());
    addFolds(checks, "row sum", tokenSumFoldGraphs());
    // emitTokenFilterProgram's XTC: uniformDraw(d, p.draw, ops::helpers::kTokenSampleDrawXtcGate).
    addDraws(checks, ops::helpers::kTokenSampleDrawXtcGate);
  } else {
    checks.clear();
    rejection = std::string("no token program for expansion ") + tokenSamplerExpansionName(kind);
    return checks;
  }
  // An index fold's pick (GREEDY's argmax, XTC's argmin, and the distribution row's
  // GREEDY one-hot). The SAMPLE distribution sweep stores every column and no monoid
  // picks one, so only its GREEDY arm folds an index.
  // The stored-rows readers fold no index: their picks are indexOrderDraw's LOOP carries.
  const bool storedRows = kind == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
                          kind == TokenSamplerExpansion::SPECULATIVE_VERIFY;
  const bool indexFold = !storedRows && (kind != TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES ||
                                         mode == TokenSamplerMode::GREEDY);
  if (indexFold) {
    for (ReduceMonoid monoid : {ReduceMonoid::ARGMAX, ReduceMonoid::ARGMIN}) {
      addCheck(checks, accDomain, "index fold", indexBeatsOf(monoid), 2, true);
    }
    addCheck(checks, accDomain, "index fold", indexTiesOf(), 2, true);
  }
  return checks;
}

}  // namespace kernelspec
}  // namespace sd
