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

#ifndef LIBND4J_KERNELSPEC_TOKENPROGRAMS_H
#define LIBND4J_KERNELSPEC_TOKENPROGRAMS_H

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/TokenFilterContract.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The token sampler (token_sample, GREEDY and SAMPLE) and the token filters
// (sampling_penalties with min-p, typical_p_filter, xtc_filter): one program
// each, written once against KernelTemplates.h's tensor tokens (ADR-0141).
//
// The math is the ExprGraphs impl/TokenPrograms.cpp builds. The structure is
// the templates below, in the native kernels' order (helpers/cuda/
// token_sample.cu, sampling_penalties.cu): one block of W lanes per row,
// partial j folding columns j, j + W, ... in index order, the partials merged
// by the native halving tree (foldTrees over ReduceOrder{W, W}); the exact
// top-k radix select, the 32-step nucleus and 48-step typical-p bisections;
// and the multinomial draw's index-order CDF scan, one column per LOOP round.
// A lane contributes only its ExprLaneTable and TensorLaneTable statements;
// its driver binds the streams below as CHUNK and TAKE sources, stores a
// filtered element, states the row's parameters and RNG root words, copies
// the leading sequence positions and launches. Nothing here names an op or a
// backend.
//
// Values live in four domains -- one TokenDomain each over the same lane and
// tables, each binding its own types on the lane before every token it
// issues:
//   acc    AccType<T>: FLOAT32, or DOUBLE for DOUBLE logits
//   key    the unsigned radix key of a temperature-scaled logit: UINT32, or
//          UINT64 for DOUBLE
//   word   UINT32 Philox words
//   index  the lane's position type (its POSITIONS values): columns, mask
//          words, stop and history ids, counts
// A value crosses domains only as a graph INPUT (the key's BITCAST of a
// logit), through WIDEN (a word or a count read in acc), or as the boolean a
// SELECT reads. Booleans combine through SELECT: a && b is select(a, b, a).
//
// Shapes: a row's chunk is [W], a row scalar [1]; a scalar that meets a chunk
// is BROADCAST to [W] first (every input of one map has one shape). A fold's
// [1] result is held, on a SIMT lane, by its first invocation until BROADCAST
// publishes it; WHEN publishes its own condition. A sampler program's result
// is that first invocation's.
namespace sd {
namespace kernelspec {

// The streams a token program reads (CHUNK, TAKE) and writes (the driver's
// TokenStore), by TensorTokenArgs::stream. Positions are row-relative: a
// column 0 .. V - 1 of the row's last sequence position, a mask word, a stop
// slot, a history position. The driver adds the row's own bases.
enum TokenStream : int {
  kTokenLogitsStream = 0,   // CHUNK: the logits, in their storage type
  kTokenMaskStream = 1,     // TAKE: the packed INT32 allow-mask words
  kTokenStopStream = 2,     // TAKE: the sorted, distinct UINT32 stop-id block
  kTokenHistoryStream = 3,  // TAKE: the history ids (INT32 or INT64)
  kTokenCountsStream = 4,   // TAKE and store: the INT32 token counts
  kTokenOutputStream = 5,   // store: the filtered logits, in their storage type
  kTokenProbabilitiesStream = 6,  // store: the processed probability row, AccT narrowed to FLOAT32
  // The speculative_verify rows (ADR-0188 decision 3), all TAKE:
  kTokenVerifyIdsStream = 7,      // the draft token ids [K] (any integer type, read as INT64; UINT64 >= 2^63 -> V), at position r
  kTokenVerifyTargetStream = 8,   // the target probability rows [1, K+1, V], at flat r * V + v
  kTokenVerifyDraftStream = 9,    // the draft probability rows [1, K, V] (stochastic form), at flat r * V + v
};

// -maskSentinelOrMax<T> read back in AccType<T>: -inf for FLOAT32/DOUBLE, the
// finite -max for HALF/BFLOAT16 (token_sample_semantics.h tokenSampleIsMasked).
double tokenSampleMaskSentinel(DataType storage);

// tokenSampleStorePenalized's clamp range for storage T, at T's own AccT
// (tokenSampleStoreHighest<T, AccT>/tokenSampleStoreLowestUnmasked<T, AccT>):
// float, except double for DOUBLE storage.
void tokenSampleStoreRange(DataType storage, double& lowest, double& highest);

// ── the programs' graphs (impl/TokenPrograms.cpp) ──────────────────────────
// INPUT(i) in the order listed; "(bool)" marks a boolean result.

// acc domain.
ExprGraph tokenTemperatureGraph(DataType acc);       // x, invT -> saturate(x * invT) to AccT's finite range
ExprGraph tokenWeightGraph(DataType storage);        // x, tv, rowMax -> masked(x) ? 0 : sdExp(tv - rowMax)
ExprGraph tokenProbabilityGraph(DataType storage);   // x, rowMax, sumExp -> masked(x) ? 0 : sdExp(x - rowMax) / sumExp
ExprGraph tokenGreedyValueGraph(DataType storage);   // x -> !masked(x) ? x : -inf  (masked(x): x is NaN or at/below the sentinel)
ExprGraph tokenNanSentinelGraph(DataType storage);   // x -> x == x ? x : sentinel  (token_sample stage 1: NaN is never a candidate)
ExprGraph tokenPresentGraph();                       // v -> v > -inf (bool)
ExprGraph tokenAtLeastGraph();                       // a, b -> a >= b (bool)
ExprGraph tokenGreaterGraph();                       // a, b -> a > b (bool)
ExprGraph tokenPositiveGraph();                      // a -> a > 0 (bool)
ExprGraph tokenAddGraph();                           // a, b -> a + b
ExprGraph tokenProductGraph();                       // a, b -> a * b
ExprGraph tokenMidpointGraph();                      // lo, hi -> (lo + hi) * 0.5
ExprGraph tokenWeightAtLeastGraph();                 // w, mid -> w >= mid ? w : 0
ExprGraph tokenKeptGraph(DataType storage);          // x, w, pThr -> !masked(x) && w >= pThr (bool)
ExprGraph tokenKeptWeightGraph(DataType storage);    // x, w, pThr -> (!masked(x) && w >= pThr) ? w : 0
// keptW, mass -> keptW > 0 ? keptW / mass : 0 (the native per-column store
// of token_sample_probabilities, cpu/token_sample.cpp:872, a PLAIN AccT
// divide: a reciprocal-multiply would double-round and is not native).
ExprGraph tokenProbabilityStoreGraph();
// p, q, u -> u < (q > 0 ? min(1, p / q) : (p > 0 ? 1 : 0)) (bool) --
// speculative_verify's per-round accept (cpu/speculative_decoding.cpp:117-121),
// STRICT: q == 0 is a deterministic proposal outside the draft's support, the
// target's own mass decides. The ONE statement of the round rule: the streamed
// accept loop maps it per LOOP round, the whole-space program elementwise over
// the [K] draft axis (ADR-0188 decision 3). The untaken branch's division is a
// discarded value, identical bits either way.
ExprGraph tokenSpeculativeRoundGraph();
// p, q -> max(p - q, 0) -- the emitted token's residual weight over the
// rejected row (cpu/speculative_decoding.cpp:143-144), the index-order draw's
// own non-negative weight.
ExprGraph tokenVerifyResidualGraph();
// w -> w > 0 ? w : 0 -- a stored row's index-order weight (native
// indexOrderDrawCpu): only a STRICTLY positive weight enters the mass and the
// running CDF; a NaN or non-positive weight adds an exact 0.
ExprGraph tokenStoredRowsKeptGraph();
// a, b, target -> a > 0 && b >= target (bool): the first kept column whose
// running mass reaches the target -- the stored rows' index-order pick,
// token_sample's whole-space draw and the nucleus's first prefix.
ExprGraph tokenPositiveAtLeastGraph();
// lo, hi, pThr, surviving, topP, sumK, mid -> (pThr', lo', hi'), take =
// surviving >= topP * sumK: (mid, mid, hi) when taken, else (pThr, lo, mid).
ExprGraph tokenNucleusStepGraph();
// lo, hi, pThr, s1, s2, s3, topP, sumK -> (pThr', lo', hi'): exact 2-step (4-way)
// composition of tokenNucleusStepGraph over quarter-points q2=(lo+hi)/2, q1=(lo+q2)/2, q3=(q2+hi)/2.
ExprGraph tokenNucleusStep4Graph();
ExprGraph tokenUniformScaleGraph();                  // m -> m * 2^-23 (m the draw's 23-bit integer)
// x, count, repetition, frequency, presence -> output 0: the penalized logit
// (tokenSamplePenalize, in AccT) clamped to the store range
// (tokenSampleStorePenalized), an AccT value; output 1 (bool): count != 0 &&
// !masked(x), the column the penalties rewrite. AccT is `acc`: 64-bit under
// DOUBLE storage (AccType<T>/SamplerAcc<T>), 32-bit otherwise.
ExprGraph tokenPenaltyGraph(DataType storage, DataType acc);
ExprGraph tokenMinPDropGraph(DataType acc);          // v, rowMax, logMinP -> !((AccT)v - (AccT)rowMax >= logMinP) (bool)
ExprGraph tokenEntropyStepGraph();                   // h, p -> p > 0 ? h - p * log(p) : h
ExprGraph tokenTypicalKeptStepGraph(DataType acc);   // k, p, entropy, mid -> deviation(p) <= mid ? k + p : k
ExprGraph tokenTypicalHighGraph();                   // v -> log(v) + 2
// lo, hi, thr, kept, target, mid -> (thr', lo', hi'), take = kept >= target:
// (mid, lo, mid) when taken, else (thr, mid, hi).
ExprGraph tokenTypicalStepGraph();
ExprGraph tokenTypicalCutoffGraph();                 // thr -> thr + 1e-6
ExprGraph tokenTypicalDropGraph(DataType acc);       // p, entropy, cutoff -> deviation(p) > cutoff (bool)
ExprGraph tokenXtcFiresGraph();                      // u, probability -> u < probability (bool)
ExprGraph tokenXtcQualifiesGraph(DataType storage);  // x, p, threshold -> !masked(x) && p >= threshold (bool)
ExprGraph tokenXtcCandidateGraph(DataType storage);  // x, p, threshold -> qualifies ? p : +inf
// The native folds' step and merge (INPUT(0) the partial, INPUT(1) the
// element; INPUT(0) lower, INPUT(1) upper). MAX steps `element > partial ?
// element : partial` and merges sd_max(lower, upper); SUM steps partial +
// element and merges lower + upper. The step overload keeps SUM's merge.
std::vector<kernel_templates::PassGraphs> tokenMaxFoldGraphs();
std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphs();
std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphs(ExprGraph step);
std::vector<kernel_templates::PassGraphs> tokenSumFoldGraphsN(int slots);

// key domain (unsigned, keyBits wide).
ExprGraph tokenKeyAtLeastGraph(int keyBits);         // tv (an acc value), k -> key(tv) >= k (bool)
// The types tokenKeyAtLeastGraph's inputs are held in, declared to the typed walk (Emitter::map's
// `inputTypes`; TokenProgramCheck::inputTypes states the same for admission): input 0 is the acc value
// (`accType`: FLOAT32, or DOUBLE for DOUBLE logits), which the graph's BITCAST reads as its same-width
// integer pattern; input 1 is the threshold, in the unsigned key type of that width (tokenKeyType).
ExprInputTypes tokenKeyAtLeastInputs(DataType accType);
ExprGraph tokenKeyCandidateGraph();                  // k, bit -> k | bit
ExprGraph tokenKeyHalfGraph();                       // bit -> bit >> 1
ExprGraph tokenKeyCandidates4Graph();                // k, bit -> (k | bit, k | (bit << 1), k | (bit << 1) | bit)
ExprGraph tokenKeyQuarterGraph();                    // bit -> bit >> 2

// word domain (UINT32).
// rowLo, rowHi, rootLo, rootHi -> word0 >> 9 of the row's draw `draw`
// (tokenSampleUniform): counter row * kTokenSampleDrawsPerRow + draw, node
// kTokenSampleNodeState, key the root (a zero root draws as 1).
ExprGraph tokenUniformWordGraph(int64_t draw);
// s0, s1, s2, s3 (a RandomGenerator's device-resident state words: root lo/hi,
// node lo/hi) -> (rootLo, rootHi): relativeLong(0) = r <= INT64_MAX ? r : r %
// INT64_MAX of tokenSampleContextRoot.
ExprGraph tokenContextRootGraph();

// index domain (signed).
ExprGraph tokenMaskWordGraph(LongType vocab);        // col -> min(col, V - 1) >> 5
ExprGraph tokenMaskClearedGraph();                   // col, word -> ((word >> (col & 31)) & 1) == 0 (bool)
ExprGraph tokenStopSetGraph(const std::vector<int32_t>& ids);  // col -> col is one of `ids` (bool); ids non-empty
ExprGraph tokenStopCountGraph(LongType capacity);    // stopCount -> min(stopCount, capacity)
ExprGraph tokenStopProbeGraph();                     // lo, n -> lo + (n >> 1)
ExprGraph tokenStopStepGraph();                      // lo, n, id, col -> (id <= col ? lo + (n >> 1) : lo, n - (n >> 1))
ExprGraph tokenStopFoundGraph();                     // count, found, col -> count > 0 && found == col (bool)
// stopCount, generated, minNew -> stopCount > 0 && generated < minNew (bool):
// the decode policy's suppression gate (TokenSamplePolicyTail::suppresses).
ExprGraph tokenSuppressGateGraph();
ExprGraph tokenBelowGraph();                         // a, b -> a < b (bool)
ExprGraph tokenEqualGraph();                         // a, b -> a == b (bool)
ExprGraph tokenNotEqualGraph();                      // a, b -> a != b (bool)
ExprGraph tokenFalseGraph();                         // a -> false (bool)
ExprGraph tokenClampGraph(LongType vocab);           // a -> min(max(a, 0), V - 1)
ExprGraph tokenIncrementGraph();                     // a -> a + 1
// picked, last, none, fallback -> picked != none ? picked : (last != none ? last
// : fallback): the index-order draw's token -- the first column reaching the
// target, else the last positive column, else the caller's no-positive answer
// (0 for probability_row_sample, -1 inside speculative_verify).
ExprGraph tokenStoredRowsPickGraph();
// residual, emit -> residual >= 0 ? residual : (emit >= 0 ? emit : 0):
// speculative_verify's emitted token (the rejected row's residual draw, else the
// emit row's draw, else native's `token < 0` answer 0).
ExprGraph tokenSpeculativeEmitGraph();
// id, lane -> 0 <= id < V && (id & (W - 1)) == lane (bool): the lane owning
// column id's count.
ExprGraph tokenHistoryOwnedGraph(LongType vocab, LongType lanes);
// id -> 0 <= id < V (bool): whether a history slot holds a valid vocabulary id.
ExprGraph tokenHistoryValidGraph(LongType vocab);

// ── the programs ───────────────────────────────────────────────────────────

// How a stage is gated: never, always, or by a boolean of shape [1], the same
// in every lane, the driver states (a runtime parameter word).
template <typename Value>
struct TokenGate {
  enum class Kind : uint8_t { OFF = 0, ON, RUNTIME };
  Kind kind = Kind::OFF;
  Value value;

  static TokenGate fixed(bool on) {
    TokenGate gate;
    gate.kind = on ? Kind::ON : Kind::OFF;
    return gate;
  }
  static TokenGate runtime(Value condition) {
    TokenGate gate;
    gate.kind = Kind::RUNTIME;
    gate.value = std::move(condition);
    return gate;
  }
  bool off() const { return kind == Kind::OFF; }
};

// The domains a token program's values live in.
enum class TokenDomainKind : uint8_t { ACC = 0, KEY, WORD, INDEX };

// One graph a token program's admission asks: the domain whose lane types it is
// asked under, `what` (the prefix of a refusal), the graph, its input count,
// whether its root is boolean and the types its inputs are declared held in
// (empty: every input is held in the domain's compute type by assumption; the
// declaration the emission gives Emitter::map for the same graph). No lane: the
// list is a pure function of the row.
struct TokenProgramCheck {
  TokenDomainKind domain;
  const char* what;
  ExprGraph graph;
  int inputs;
  bool predicate;
  ExprInputTypes inputTypes;
};

// "" when a row of `vocab` columns folded by `laneWidth` lanes has a token program at all, else
// the reason it has none (admitTokenProgram's first three refusals).
std::string tokenProgramGeometryRejection(LongType vocab, LongType laneWidth);

// Every graph admitTokenProgram asks for the row, in ask order (impl/TokenPrograms.cpp), each with its
// domain. Empty, with the reason in `rejection`, when the row has no program (the geometry rejection, or an
// expansion no token program implements). The parameters are the ones admitTokenProgram states. Each graph is
// built with the literal emission builds it with: SAMPLE's draw is kTokenSampleDrawTarget and XTC's
// kTokenSampleDrawXtcGate (uniformDraw), the stop count is clamped at `stopCapacity` (TokenStops::capacity,
// listed under `stopSearch`) and the history id read at `historyCapacity` (TokenFilterParams::historyCapacity,
// the history row's length), besides the vocab clamp of the count slot.
std::vector<TokenProgramCheck> tokenProgramChecks(TokenSamplerExpansion kind, TokenSamplerMode mode, DataType storage,
                                                  DataType accType, LongType vocab, LongType laneWidth,
                                                  const std::vector<int32_t>& stopIds, bool stopSearch,
                                                  LongType stopCapacity, bool hasMask, bool history,
                                                  LongType historyCapacity, std::string& rejection);

// One domain's tokens: `enter` binds the domain's types on the lane (a "no"
// is the lane's own reason, thrown, since admission already bound them), then
// the token runs. A LOOP or WHEN body may issue other domains' tokens; the
// domain enters again after the body, before the lane closes the region.
template <typename Lane>
struct TokenDomain {
  using Value = typename Lane::Value;
  using Body = typename TensorTokenArgs<Value>::Body;

  kernel_templates::Emitter<Lane> e;
  std::function<void()> enter;

  TokenDomain(kernel_templates::Emitter<Lane> emitter, std::function<void()> bind)
      : e(std::move(emitter)), enter(std::move(bind)) { e.enter = enter; }

  const kernel_templates::Emitter<Lane>& operator()() const {
    if (enter) enter();
    return e;
  }
  Value widen(const Value& value, DataType type) const { return (*this)().widen(value, type); }
  Value narrow(const Value& value, DataType type, DataType from = DataType::UNKNOWN) const {
    return (*this)().narrow(value, type, from);
  }
  Value fill(const std::vector<LongType>& shape, double constant) const { return (*this)().fill(shape, constant); }
  Value broadcast(const Value& value, const std::vector<LongType>& shape) const {
    return (*this)().broadcast(value, shape);
  }
  Value select(const Value& mask, const Value& a, const Value& b) const { return (*this)().select(mask, a, b); }
  Value chunk(const kernel_templates::Affine<Value>& start, const std::vector<LongType>& shape, int stream) const {
    return (*this)().chunk(start, shape, stream);
  }
  Value positions(const kernel_templates::Affine<Value>& start, const std::vector<LongType>& shape) const {
    return (*this)().positions(start, shape);
  }
  Value take(int stream, const Value& position, const std::vector<LongType>& shape, DataType type) const {
    return (*this)().take(stream, position, shape, type);
  }
  // `inputTypes`: the types the inputs are declared held in (Emitter::map), where the program states them.
  Value map(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape,
            const ExprInputTypes* inputTypes = nullptr) const {
    return (*this)().map(graph, std::move(inputs), shape, nullptr, inputTypes);
  }
  std::vector<Value> mapAll(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape,
                            std::vector<uint8_t>& boolean) const {
    return (*this)().mapAll(graph, std::move(inputs), shape, boolean);
  }
  std::vector<Value> loop(LongType rounds, std::vector<Value> carried, Body body) const {
    return (*this)().loop(rounds, std::move(carried), reentering(std::move(body)));
  }
  std::vector<Value> when(const Value& condition, std::vector<Value> carried, Body body,
                          PredicateScope scope = PredicateScope::ROW_UNIFORM) const {
    return (*this)().when(condition, std::move(carried), reentering(std::move(body)), scope);
  }

 private:
  Body reentering(Body body) const {
    return [this, body](const std::vector<Value>& carried, const Value& round) {
      std::vector<Value> values = body(carried, round);
      (*this)();
      return values;
    };
  }
};

// One program's domains, all over one lane and one KernelLane.
template <typename Lane>
struct TokenDomains {
  TokenDomain<Lane> acc;
  TokenDomain<Lane> key;
  TokenDomain<Lane> word;
  TokenDomain<Lane> index;
  DataType storage = DataType::FLOAT32;  // the logits' storage type
  DataType accType = DataType::FLOAT32;
  DataType indexType = DataType::INT64;  // the index lane's compute (= POSITIONS) type
  LongType lanes = 0;                    // W, a power of two
  LongType vocab = 0;                    // V
  bool hasMask = false;                  // the row reads kTokenMaskStream
};

// The unsigned radix key of an acc value: the unsigned integer of the accumulator's width
// (helpers/cuda/token_sample.cu: KeyT = decltype(orderedKeyOf(AccT(0))), uint32_t for float,
// uint64_t for double).
inline DataType tokenKeyType(DataType accType) {
  return integerDataType(elementTypeInfo(accType).valueBits, false);
}

// Stage-1 suppression of stop ids: a plan-constant id list, and/or the
// lower-bound search of kTokenStopStream's sorted block under `search`, over
// min(stopCount, capacity) slots in ceil(log2(capacity)) probes.
template <typename Value>
struct TokenStops {
  std::vector<int32_t> ids;
  TokenGate<Value> idsGate = TokenGate<Value>::fixed(true);
  Value idsGateW;
  bool hasIdsGateW = false;
  TokenGate<Value> search;
  Value stopCount;  // index [1]
  LongType capacity = 0;
};

// The row's draw inputs, word [1] each: the row number's words and the root's
// (FIXED: the resolved seed; CONTEXT_ROOT: tokenContextRootGraph over the
// generator's state words; a runtime-parameter driver: its root words).
template <typename Value>
struct TokenDraw {
  Value rowLo, rowHi;
  Value rootLo, rootHi;
};

template <typename Value>
struct TokenSamplerParams {
  TokenStops<Value> stops;
  // SAMPLE only, acc [1] each; topK is the count threshold as an acc value.
  Value invTemperature;
  Value topK;
  Value topP;
  TokenGate<Value> topKActive;  // 0 < topK < V
  TokenGate<Value> topPActive;  // 0 < topP < 1 (sumK > 0 is the program's own condition)
  TokenDraw<Value> draw;
};

// A sampler program's result, [1] each: the token (index; V when the row has
// no candidate) and its score (acc: the staged logit under GREEDY, its
// temperature-scaled value under SAMPLE, -inf for V).
template <typename Value>
struct TokenSampleResult {
  Value token;
  Value score;
};

// Stores `value` -- `stream`'s storage, as NARROW gives it -- at the
// row-relative positions `at` (index values) where `mask` holds. The three
// values share one shape. `leading` states the mask's static part: only the
// first `leading` positions of the shape may hold (a row's last chunk that
// runs past V); `mask` itself may hold at fewer, by data.
template <typename Value>
using TokenStore =
    std::function<void(int stream, const Value& at, const Value& value, const Value& mask, LongType leading)>;

template <typename Value>
struct TokenFilterParams {
  TokenStops<Value> stops;
  // PENALTIES (acc [1] each).
  TokenGate<Value> penalties;
  Value repetition, frequency, presence;
  TokenGate<Value> minP;
  Value logMinP;
  // The counts history (PENALTIES with an ids operand): under countsReset the
  // counts are rebuilt from the first historyLength (index [1]) of
  // `historyCapacity` ids.
  bool hasHistory = false;
  DataType historyType = DataType::INT64;
  LongType historyCapacity = 0;
  TokenGate<Value> countsReset;
  Value historyLength;
  // TYPICAL_P (acc [1]).
  TokenGate<Value> typicalP;
  Value typicalTarget;
  // XTC (acc [1] each).
  TokenGate<Value> xtc;
  Value xtcProbability, xtcThreshold;
  TokenDraw<Value> draw;
};

namespace token_programs {

using kernel_templates::Affine;
using kernel_templates::ChunkElements;
template <typename Lane>
using Emitter = TokenDomain<Lane>;
using kernel_templates::FoldShape;
using kernel_templates::FoldState;
using kernel_templates::PassGraphs;

template <typename Lane>
using V = typename Lane::Value;
template <typename Lane>
using Carried = std::vector<V<Lane>>;
template <typename Lane>
using Stage = std::function<Carried<Lane>(const Carried<Lane>&)>;

inline std::vector<LongType> scalarShape() { return {1}; }

// The history ids one block of the counts rebuild reads.
constexpr LongType kTokenHistoryBlock = 1024;

// a && b, a || b over booleans of one shape.
template <typename Lane>
V<Lane> both(const Emitter<Lane>& e, const V<Lane>& a, const V<Lane>& b) {
  return e.select(a, b, a);
}
template <typename Lane>
V<Lane> either(const Emitter<Lane>& e, const V<Lane>& a, const V<Lane>& b) {
  return e.select(a, a, b);
}

// `body` over `carried` under `gate`: carried unchanged when OFF, inline when
// ON, through WHEN under RUNTIME.
template <typename Lane>
Carried<Lane> gated(const Emitter<Lane>& e, const TokenGate<V<Lane>>& gate, Carried<Lane> carried,
                    const Stage<Lane>& body) {
  using Kind = typename TokenGate<V<Lane>>::Kind;
  if (gate.kind == Kind::OFF) return carried;
  if (gate.kind == Kind::ON) return body(carried);
  return e.when(gate.value, std::move(carried),
                [&](const Carried<Lane>& inside, const V<Lane>&) { return body(inside); });
}

// `body` under `gate` && `condition` (a boolean [1]).
template <typename Lane>
Carried<Lane> gatedWhen(const Emitter<Lane>& e, const TokenGate<V<Lane>>& gate, const V<Lane>& condition,
                        Carried<Lane> carried, const Stage<Lane>& body) {
  using Kind = typename TokenGate<V<Lane>>::Kind;
  if (gate.kind == Kind::OFF) return carried;
  const V<Lane> holds = gate.kind == Kind::ON ? condition : both(e, gate.value, condition);
  return e.when(holds, std::move(carried),
                [&](const Carried<Lane>& inside, const V<Lane>&) { return body(inside); });
}

// `mask` under a gate that is not OFF: the mask itself when ON, gate && mask
// under RUNTIME. When OFF, feed a domain-typed numeric zero to tokenFalseGraph()
// (`ne(x, x)`) rather than the boolean `mask` (which on PTX lives in an .f32
// predicate register and violates setp.s64 operand typing under the INT64 index domain).
template <typename Lane>
V<Lane> gateMask(const Emitter<Lane>& e, const TokenGate<V<Lane>>& gate, const V<Lane>& mask,
                 const std::vector<LongType>& shape) {
  if (gate.kind == TokenGate<V<Lane>>::Kind::OFF) return e.map(tokenFalseGraph(), {e.fill(shape, 0.0)}, shape);
  if (gate.kind != TokenGate<V<Lane>>::Kind::RUNTIME) return mask;
  return both(e, e.broadcast(gate.value, shape), mask);
}

// The columns `col` (index, of `shape`) suppressed as stop ids.
template <typename Lane>
V<Lane> suppressed(const TokenDomains<Lane>& d, const TokenStops<V<Lane>>& stops, const V<Lane>& col,
                   const std::vector<LongType>& shape) {
  const Emitter<Lane>& ix = d.index;
  V<Lane> hit;
  if (stops.ids.empty() || stops.idsGate.off()) {
    hit = ix.map(tokenFalseGraph(), {col}, shape);
  } else {
    const V<Lane> matched = ix.map(tokenStopSetGraph(stops.ids), {col}, shape);
    if (stops.idsGate.kind == TokenGate<V<Lane>>::Kind::RUNTIME && stops.hasIdsGateW &&
        shape.size() == 1 && shape[0] == d.lanes) {
      hit = both(ix, stops.idsGateW, matched);
    } else {
      hit = gateMask(ix, stops.idsGate, matched, shape);
    }
  }
  if (stops.search.off()) return hit;
  LongType steps = 0;
  while ((LongType{1} << steps) < stops.capacity) ++steps;
  const V<Lane> count = ix.map(tokenStopCountGraph(stops.capacity), {stops.stopCount}, scalarShape());
  return gated(ix, stops.search, {hit}, [&](const Carried<Lane>& carried) {
    const V<Lane> counts = ix.broadcast(count, shape);
    Carried<Lane> search{ix.fill(shape, 0.0), counts};
    if (steps > 0) {
      search = ix.loop(steps, std::move(search), [&](const Carried<Lane>& s, const V<Lane>&) {
        const V<Lane> probe = ix.map(tokenStopProbeGraph(), {s[0], s[1]}, shape);
        const V<Lane> id = ix.widen(ix.take(kTokenStopStream, probe, shape, DataType::UINT32), DataType::UINT32);
        std::vector<uint8_t> boolean;
        return ix.mapAll(tokenStopStepGraph(), {s[0], s[1], id, col}, shape, boolean);
      });
    }
    const V<Lane> found = ix.widen(ix.take(kTokenStopStream, search[0], shape, DataType::UINT32), DataType::UINT32);
    return Carried<Lane>{either(ix, carried[0], ix.map(tokenStopFoundGraph(), {counts, found, col}, shape))};
  })[0];
}

// One chunk of a row: the columns, the logit widened, its stage-1 mask (a
// suppressed stop id or a column the allow-mask clears) and the staged logit
// (the dtype sentinel where masked).
template <typename Lane>
struct TokenChunk {
  V<Lane> col;
  V<Lane> stage;
  V<Lane> x;
};

// The `width` columns starting at `start` (width 1: one column, the same in
// every lane).
// `nanIsMasked` (token_sample only, INC-513f's named exception to NaN-first, user ruling): a NaN logit reads as the
// dtype sentinel, byte-identical to a column the stage or the allow-mask clears, so it is never a candidate and a
// partially-NaN row samples the same wherever its NaN sits. The filter programs leave a NaN column untouched
// (masked, weight 0), so they read the staged logit as is.
template <typename Lane>
TokenChunk<Lane> chunkAt(const TokenDomains<Lane>& d, const TokenStops<V<Lane>>& stops,
                         const Affine<V<Lane>>& start, LongType width, bool nanIsMasked = false) {
  const std::vector<LongType> shape{width};
  TokenChunk<Lane> c;
  c.col = d.index.positions(start, shape);
  const V<Lane> raw = d.acc.widen(d.acc.chunk(start, shape, kTokenLogitsStream), d.storage);
  c.stage = suppressed(d, stops, c.col, shape);
  if (d.hasMask) {
    const V<Lane> word = d.index.map(tokenMaskWordGraph(d.vocab), {c.col}, shape);
    const V<Lane> bits = d.index.widen(d.index.take(kTokenMaskStream, word, shape, DataType::INT32), DataType::INT32);
    c.stage = either(d.index, c.stage, d.index.map(tokenMaskClearedGraph(), {c.col, bits}, shape));
  }
  const V<Lane> read = nanIsMasked ? d.acc.map(tokenNanSentinelGraph(d.storage), {raw}, shape) : raw;
  c.x = d.acc.select(c.stage, d.acc.fill(shape, tokenSampleMaskSentinel(d.storage)), read);
  return c;
}

// The columns of `col` inside the row (a chunk the row ends in runs past V).
template <typename Lane>
V<Lane> inRow(const TokenDomains<Lane>& d, const V<Lane>& col, const std::vector<LongType>& shape) {
  return d.index.map(tokenBelowGraph(), {col, d.index.fill(shape, static_cast<double>(d.vocab))}, shape);
}

inline ReducePass tokenPass(ReduceMonoid monoid, double start) {
  return reducePass(monoid, start, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                    exprGraphOf([](ExprGraph& g) { return g.input(0); }));
}

inline ReducePass tokenSumPassN(int slots) {
  ReducePass pass = tokenPass(ReduceMonoid::SUM, 0.0);
  for (int s = 1; s < slots; ++s) pass.extras.push_back(ReduceExtra{ReduceMonoid::SUM, 0.0, {}});
  return pass;
}

// -DataTypeUtils::max<AccT>(): the native row max's start. accType here is
// always DOUBLE or FLOAT32 (AccType<T>, the DOUBLE_OR_FLOAT32 accumulator), so
// this is exactly kernelspec::nativeMaxSeed's DOUBLE/FLOAT32
// case -- the same native max-pool/max-reduction seed WindowProgram.h and
// AttentionBpTemplates.h use (ReduceContract.h), not a separate derivation.
inline double accLowest(DataType accType) { return nativeMaxSeed(accType); }

// One sweep over the row: `elements` at each chunk of W columns, the W
// partials folding them through `graphs` (an index pass: its pick), merged by
// the native tree. A value pass's result is [0]; an index pass's (value,
// position) is [0], [1]; each [1].
template <typename Lane>
FoldState<V<Lane>> rowFold(const TokenDomains<Lane>& d, const ReducePass& pass, const std::vector<PassGraphs>& graphs,
                           const ChunkElements<Lane>& elements, const Carried<Lane>& spread = {}) {
  const FoldShape f{{}, d.lanes};
  const LongType full = d.vocab / d.lanes;
  const LongType rest = d.vocab % d.lanes;
  FoldState<V<Lane>> state = foldStart(d.acc(), pass, f);
  state = streamedFold(d.acc(), pass, graphs, f, elements, spread, std::move(state), Affine<V<Lane>>::at(0), d.lanes,
                       full, rest, Affine<V<Lane>>::at(rest));
  const ReduceOrder order{static_cast<int>(d.lanes), static_cast<int>(d.lanes), 1, 0};
  return foldTrees(d.acc(), pass, graphs, f, order, std::move(state));
}

template <typename Lane>
V<Lane> rowMax(const TokenDomains<Lane>& d, const ChunkElements<Lane>& elements) {
  return rowFold(d, tokenPass(ReduceMonoid::MAX, accLowest(d.accType)), tokenMaxFoldGraphs(), elements)[0];
}

template <typename Lane>
V<Lane> rowSum(const TokenDomains<Lane>& d, const ChunkElements<Lane>& elements,
               const std::vector<PassGraphs>& graphs = tokenSumFoldGraphs(), const Carried<Lane>& spread = {}) {
  return rowFold(d, tokenPass(ReduceMonoid::SUM, 0.0), graphs, elements, spread)[0];
}

// The same chunks with nothing folded: a sweep that only stores.
template <typename Lane>
void rowSweep(const TokenDomains<Lane>& d, const std::function<void(const Affine<V<Lane>>&)>& body) {
  const FoldShape f{{}, d.lanes};
  const LongType rest = d.vocab % d.lanes;
  const ChunkElements<Lane> elements = [&](const Affine<V<Lane>>& start) {
    body(start);
    return Carried<Lane>{};
  };
  streamedFold(d.acc(), tokenPass(ReduceMonoid::SUM, 0.0), {}, f, elements, {}, FoldState<V<Lane>>{},
               Affine<V<Lane>>::at(0), d.lanes, d.vocab / d.lanes, rest, Affine<V<Lane>>::at(rest));
}

// The row's uniform draw `which`, acc [1]: (word0 >> 9) * 2^-23.
template <typename Lane>
V<Lane> uniformDraw(const TokenDomains<Lane>& d, const TokenDraw<V<Lane>>& draw, int64_t which) {
  const std::vector<LongType> one = scalarShape();
  const V<Lane> m = d.word.map(tokenUniformWordGraph(which), {draw.rowLo, draw.rowHi, draw.rootLo, draw.rootHi}, one);
  return d.acc.map(tokenUniformScaleGraph(), {d.acc.widen(m, DataType::UINT32)}, one);
}

// The distribution token_sample draws from and token_sample_probabilities stores: the shared
// phases (row max, the exact top-k radix threshold, the nucleus bisection, the kept mass),
// extracted once so the draw and the store sweep cannot drift (ADR-0188 decision 3). The fields
// and helpers are read by BOTH consumers; a consumer must not re-derive a phase locally.
template <typename Lane>
struct TokenSampleDistribution {
  using Value = V<Lane>;
  Value max, threshold, pThreshold;     // the phase scalars [1]
  Value maxW, thresholdW, pThresholdW;  // their [W] broadcasts
  Value sumK;   // the weight top-k keeps (the nucleus's base)
  Value mass;   // the kept mass: unmasked, kept by top-k and by the nucleus
  std::function<Value(const Value&, const Value&, const std::vector<LongType>&)> tvOf;
  std::function<Value(const Value&, const Value&, const std::vector<LongType>&)> keyAtLeast;
  std::function<Value(const Value&, const Value&)> topKOnly;              // [W] shape
  std::function<Value(const TokenChunk<Lane>&, const Value&)> weightOf;  // [W] shape
};

// Fills `out` with the shared phases. OUT PARAMETER, never a return value: the std::function
// members capture `out` by reference, so returning the struct by value would dangle them. The
// caller holds the struct on its own frame and program emission is synchronous.
// `staged` is the caller's stage-1 chunk read (token_sample passes the NaN-is-masked one).
template <typename Lane>
void tokenSampleDistributionPhases(const TokenDomains<Lane>& d, const TokenSamplerParams<typename Lane::Value>& p,
                                    const std::function<TokenChunk<Lane>(const Affine<typename Lane::Value>&, LongType)>& staged,
                                    TokenSampleDistribution<Lane>& out) {
  using Value = typename Lane::Value;
  const std::vector<LongType> lanes{d.lanes};
  const std::vector<LongType> one = scalarShape();
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& key = d.key;
  const int keyBits = elementTypeInfo(d.accType).valueBits;
  const Value invT = acc.broadcast(p.invTemperature, lanes);
  const Value zeroW = acc.fill(lanes, 0.0);
  const Value oneW = acc.fill(lanes, 1.0);

  out.tvOf = [&d](const Value& x, const Value& inverse, const std::vector<LongType>& shape) {
    return d.acc.map(tokenTemperatureGraph(d.accType), {x, inverse}, shape);
  };
  // The key program reads `tv` as the acc value it is (its BITCAST takes the integer pattern of that type) and the
  // threshold as a key: the types its admission declares (tokenProgramChecks).
  // Capture keyBits, keyInputs, lanes and zeroW by value: these std::function members are called by
  // emitTokenSampleProgram / emitTokenSampleProbabilitiesProgram after tokenSampleDistributionPhases returns.
  const ExprInputTypes keyInputs = tokenKeyAtLeastInputs(d.accType);
  out.keyAtLeast = [&d, keyBits, keyInputs](const Value& tv, const Value& thresholdV, const std::vector<LongType>& shape) {
    return d.key.map(tokenKeyAtLeastGraph(keyBits), {tv, thresholdV}, shape, &keyInputs);
  };
  out.topKOnly = [&d, &p, &out, lanes, zeroW](const Value& tv, const Value& value) {
    if (p.topKActive.off()) return value;
    return d.acc.select(out.keyAtLeast(tv, out.thresholdW, lanes), value, zeroW);
  };
  out.weightOf = [&d, &out, lanes](const TokenChunk<Lane>& c, const Value& tv) {
    return d.acc.map(tokenWeightGraph(d.storage), {c.x, tv, out.maxW}, lanes);
  };

  // Phase 1: the row max of the temperature-scaled logits.
  out.max = rowMax(d, [&](const Affine<Value>& at) {
    return Carried<Lane>{out.tvOf(staged(at, d.lanes).x, invT, lanes)};
  });
  out.maxW = acc.broadcast(out.max, lanes);

  // Phase 2: the exact top-k key threshold, 2 bits at a time from the top (4-way
  // radix): bit-identical to bit-by-bit radix with half as many full-vocab passes.
  // Inactive, K stays 0, which every key reaches.
  const ReducePass sum3Pass = tokenSumPassN(3);
  const std::vector<PassGraphs> sum3Graphs = tokenSumFoldGraphsN(3);
  const Value threshold = gated(acc, p.topKActive, {key.fill(one, 0.0)}, [&](const Carried<Lane>& carried) {
    Carried<Lane> radix{carried[0], key.fill(one, std::ldexp(1.0, keyBits - 2))};
    radix = acc.loop(keyBits / 2, std::move(radix), [&](const Carried<Lane>& r, const Value&) {
      std::vector<uint8_t> candBool;
      const Carried<Lane> cands = key.mapAll(tokenKeyCandidates4Graph(), {r[0], r[1]}, one, candBool);
      const Value c1W = key.broadcast(cands[0], lanes);
      const Value c2W = key.broadcast(cands[1], lanes);
      const Value c3W = key.broadcast(cands[2], lanes);
      const FoldState<Value> totals = rowFold(d, sum3Pass, sum3Graphs, [&](const Affine<Value>& at) {
        const Value tv = out.tvOf(staged(at, d.lanes).x, invT, lanes);
        return Carried<Lane>{
            acc.select(out.keyAtLeast(tv, c1W, lanes), oneW, zeroW),
            acc.select(out.keyAtLeast(tv, c2W, lanes), oneW, zeroW),
            acc.select(out.keyAtLeast(tv, c3W, lanes), oneW, zeroW),
        };
      });
      const Value ok1 = acc.map(tokenAtLeastGraph(), {totals[0], p.topK}, one);
      const Value ok2 = acc.map(tokenAtLeastGraph(), {totals[1], p.topK}, one);
      const Value ok3 = acc.map(tokenAtLeastGraph(), {totals[2], p.topK}, one);
      const Value hiBranch = key.select(ok3, cands[2], cands[1]);
      const Value loBranch = key.select(ok1, cands[0], r[0]);
      return Carried<Lane>{key.select(ok2, hiBranch, loBranch), key.map(tokenKeyQuarterGraph(), {r[1]}, one)};
    });
    return Carried<Lane>{radix[0]};
  })[0];
  out.threshold = threshold;
  out.thresholdW = key.broadcast(threshold, lanes);

  // sumK: the weight top-k keeps, the nucleus's base.
  out.sumK = rowSum(d, [&](const Affine<Value>& at) {
    const TokenChunk<Lane> c = staged(at, d.lanes);
    const Value tv = out.tvOf(c.x, invT, lanes);
    return Carried<Lane>{out.topKOnly(tv, out.weightOf(c, tv))};
  });

  // Phase 3: the nucleus weight threshold over the top-k survivors, 16 4-way
  // bisection steps over [0, 1] (bit-identical to 32 binary steps, half the passes).
  const Value pThreshold =
      gatedWhen(acc, p.topPActive, acc.map(tokenPositiveGraph(), {out.sumK}, one), {acc.fill(one, 0.0)},
                [&](const Carried<Lane>& carried) {
                  Carried<Lane> bisect{acc.fill(one, 0.0), acc.fill(one, 1.0), carried[0]};
                  bisect = acc.loop(16, std::move(bisect), [&](const Carried<Lane>& b, const Value&) {
                    const Value q2 = acc.map(tokenMidpointGraph(), {b[0], b[1]}, one);
                    const Value q1 = acc.map(tokenMidpointGraph(), {b[0], q2}, one);
                    const Value q3 = acc.map(tokenMidpointGraph(), {q2, b[1]}, one);
                    const Value q1W = acc.broadcast(q1, lanes);
                    const Value q2W = acc.broadcast(q2, lanes);
                    const Value q3W = acc.broadcast(q3, lanes);
                    const FoldState<Value> surviving = rowFold(d, sum3Pass, sum3Graphs, [&](const Affine<Value>& at) {
                      const TokenChunk<Lane> c = staged(at, d.lanes);
                      const Value tv = out.tvOf(c.x, invT, lanes);
                      const Value w = out.weightOf(c, tv);
                      return Carried<Lane>{
                          out.topKOnly(tv, acc.map(tokenWeightAtLeastGraph(), {w, q1W}, lanes)),
                          out.topKOnly(tv, acc.map(tokenWeightAtLeastGraph(), {w, q2W}, lanes)),
                          out.topKOnly(tv, acc.map(tokenWeightAtLeastGraph(), {w, q3W}, lanes)),
                      };
                    });
                    std::vector<uint8_t> boolean;
                    const Carried<Lane> next = acc.mapAll(
                        tokenNucleusStep4Graph(),
                        {b[0], b[1], b[2], surviving[0], surviving[1], surviving[2], p.topP, out.sumK}, one, boolean);
                    return Carried<Lane>{next[1], next[2], next[0]};
                  });
                  return Carried<Lane>{bisect[2]};
                })[0];
  out.pThreshold = pThreshold;
  out.pThresholdW = acc.broadcast(pThreshold, lanes);

  // The kept mass: unmasked, kept by top-k and by the nucleus.
  out.mass = rowSum(d, [&](const Affine<Value>& at) {
    const TokenChunk<Lane> c = staged(at, d.lanes);
    const Value tv = out.tvOf(c.x, invT, lanes);
    return Carried<Lane>{out.topKOnly(tv, acc.map(tokenKeptWeightGraph(d.storage), {c.x, out.weightOf(c, tv), out.pThresholdW},
                                              lanes))};
  });
}

template <typename Lane>
RouteVerdict admitOne(Lane& lane, const KernelLane<Lane>& tables, const char* what, const ExprGraph& graph, int inputs,
                      bool predicate, const ExprInputTypes* inputTypes = nullptr) {
  const RouteVerdict illegal =
      kernel_templates::admitGraph(lane, tables.exprs, graph, inputs, predicate, nullptr, nullptr, nullptr, inputTypes);
  return illegal.empty() ? illegal : std::string(what) + ": " + illegal;
}

}  // namespace token_programs

// The admission instances of a program's four lanes (no IR).
template <typename Lane>
struct TokenAdmissionLanes {
  Lane& acc;
  Lane& key;
  Lane& word;
  Lane& index;
  std::function<RouteVerdict(TokenDomainKind)> bind;
};

// The lane a domain's graphs are asked on.
template <typename Lane>
Lane& tokenDomainLane(const TokenAdmissionLanes<Lane>& lanes, TokenDomainKind domain) {
  if (domain == TokenDomainKind::ACC) return lanes.acc;
  if (domain == TokenDomainKind::KEY) return lanes.key;
  if (domain == TokenDomainKind::WORD) return lanes.word;
  return lanes.index;  // TokenDomainKind::INDEX, the last enumerator
}

// Empty when `tables` runs every token in `tokens` and every graph of `kind`'s program on its domain's lane.
// `tokens` is the program-primitive table's answer for the dispatch (programAdmissionOn, ADR-0151 §7): the
// fourteen tokens every token program issues, and TAKE when it reads a mask or history (TOKEN_FILTER /
// TOKEN_SAMPLER entries). `stopIds` / `stopSearch` / `stopCapacity` / `hasMask` / `history` /
// `historyCapacity` state the row's own stage-1 and history inputs.
template <typename Lane>
RouteVerdict admitTokenProgram(const TokenAdmissionLanes<Lane>& lanes, const KernelLane<Lane>& tables,
                              const std::vector<TensorOp>& tokens, TokenSamplerExpansion kind, TokenSamplerMode mode,
                              DataType storage, DataType accType, LongType vocab, LongType laneWidth,
                              const std::vector<int32_t>& stopIds, bool stopSearch, LongType stopCapacity,
                              bool hasMask, bool history, LongType historyCapacity) {
  using token_programs::admitOne;
  const std::string geometry = tokenProgramGeometryRejection(vocab, laneWidth);
  if (!geometry.empty()) return geometry;
  RouteVerdict illegal;
  for (TensorOp op : tokens) {
    illegal = kernel_templates::requireTokens(tables.tensors, {op});
    if (!illegal.empty()) return illegal;
  }
  std::string rejection;
  const std::vector<TokenProgramCheck> checks =
      tokenProgramChecks(kind, mode, storage, accType, vocab, laneWidth, stopIds, stopSearch, stopCapacity, hasMask,
                         history, historyCapacity, rejection);
  if (!rejection.empty()) return rejection;
  for (const TokenProgramCheck& check : checks) {
    if (lanes.bind) {
      illegal = lanes.bind(check.domain);
      if (!illegal.empty()) return illegal;
    }
    illegal = admitOne(tokenDomainLane(lanes, check.domain), tables, check.what, check.graph, check.inputs,
                       check.predicate, check.inputTypes.empty() ? nullptr : &check.inputTypes);
    if (!illegal.empty()) return illegal;
  }
  return "";
}

// The token_sample program: GREEDY's kept argmax, or SAMPLE's temperature,
// exact top-k, nucleus and multinomial draw (tempTopKTopPSampleKernel).
template <typename Lane>
TokenSampleResult<typename Lane::Value> emitTokenSampleProgram(const TokenDomains<Lane>& d, TokenSamplerMode mode,
                                                                const TokenSamplerParams<typename Lane::Value>& p) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::vector<LongType> lanes{d.lanes};
  const std::vector<LongType> one = scalarShape();
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& ix = d.index;
  const double inf = std::numeric_limits<double>::infinity();
  const Value none = ix.fill(one, static_cast<double>(d.vocab));
  // Stage 1 of token_sample: a NaN logit is never a candidate (INC-513f named exception, user ruling), so it reads
  // as the dtype sentinel like a mask-cleared column.
  auto staged = [&](const Affine<Value>& at, LongType width) { return chunkAt(d, p.stops, at, width, true); };

  if (mode == TokenSamplerMode::GREEDY) {
    // greedyArgmaxKernel: the larger value, then the lower column; a masked or
    // NaN column folds as -inf, below every candidate (a candidate is above
    // the sentinel), so a row without one keeps -inf and yields V.
    const FoldState<Value> best = rowFold(d, tokenPass(ReduceMonoid::ARGMAX, -inf), {}, [&](const Affine<Value>& at) {
      return Carried<Lane>{acc.map(tokenGreedyValueGraph(d.storage), {staged(at, d.lanes).x}, lanes)};
    });
    return {ix.select(acc.map(tokenPresentGraph(), {best[0]}, one), best[1], none), best[0]};
  }

  // The shared distribution phases (row max, exact top-k threshold, nucleus
  // bisection, kept mass), extracted once with token_sample_probabilities's
  // store sweep (ADR-0184 decision 3).
  TokenSampleDistribution<Lane> dist;
  // The staged chunker as the declared std::function, built explicitly: the
  // implicit lambda conversion is not part of overload resolution here (the
  // SPIR-V lane's instantiation of these rows, U32).
  const std::function<TokenChunk<Lane>(const Affine<Value>&, LongType)> stagedFn = staged;
  tokenSampleDistributionPhases(d, p, stagedFn, dist);

  // Phase 4: target = u * mass; parallel chunked scan in index order (mirrors
  // cuda/token_sample.cu's block-prefix scan): each chunk folds its kept mass
  // and kept count across all W lanes in parallel, and only the crossing chunk
  // runs an ascending <=W-step scan to pick the exact first column reaching
  // target. If rounding or zero mass leaves no pick, a parallel ARGMAX fallback
  // selects the kept argmax (ties to the lower column), else V.
  const Value target =
      acc.map(tokenProductGraph(), {uniformDraw(d, p.draw, ops::helpers::kTokenSampleDrawTarget), dist.mass}, one);
  const LongType chunks = (d.vocab + d.lanes - 1) / d.lanes;
  const ReducePass chunkPass = tokenSumPassN(2);
  const std::vector<PassGraphs> chunkGraphs = tokenSumFoldGraphsN(2);
  const FoldShape chunkFold{{}, d.lanes};
  const ReduceOrder chunkOrder{static_cast<int>(d.lanes), static_cast<int>(d.lanes), 1, 0};
  const Value invT = acc.broadcast(p.invTemperature, lanes);
  const Value zeroW = acc.fill(lanes, 0.0);
  const Value oneW = acc.fill(lanes, 1.0);
  const Value negInf = acc.fill(one, -inf);
  const Value negInfW = acc.fill(lanes, -inf);
  // cumulative, picked column, picked score
  Carried<Lane> scan{acc.fill(one, 0.0), none, negInf};
  scan = acc.loop(chunks, std::move(scan), [&](const Carried<Lane>& s, const Value& chunkRound) {
    const Value notPicked = ix.map(tokenEqualGraph(), {s[1], none}, one);
    return acc.when(notPicked, s, [&](const Carried<Lane>& cur, const Value&) {
      const Affine<Value> start = Affine<Value>::at(0).plus(chunkRound, d.lanes);
      const TokenChunk<Lane> c = staged(start, d.lanes);
      const Value inside = inRow(d, c.col, lanes);
      const Value tv = dist.tvOf(c.x, invT, lanes);
      const Value w = acc.map(tokenWeightGraph(d.storage), {c.x, tv, dist.maxW}, lanes);
      Value kept = both(acc, inside, acc.map(tokenKeptGraph(d.storage), {c.x, w, dist.pThresholdW}, lanes));
      if (!p.topKActive.off()) kept = both(acc, kept, dist.keyAtLeast(tv, dist.thresholdW, lanes));
      const FoldState<Value> folded = foldTrees(acc(), chunkPass, chunkGraphs, chunkFold, chunkOrder,
                                                {acc.select(kept, w, zeroW), acc.select(kept, oneW, zeroW)});
      const Value nextCum = acc.map(tokenAddGraph(), {cur[0], folded[0]}, one);
      const Value crosses = both(acc, acc.map(tokenPositiveGraph(), {folded[1]}, one),
                                 acc.map(tokenAtLeastGraph(), {nextCum, target}, one));
      const Carried<Lane> inner = acc.when(crosses, cur, [&](const Carried<Lane>& insideCur, const Value&) {
        return acc.loop(d.lanes, insideCur, [&](const Carried<Lane>& r, const Value& step) {
          const Value stillOpen = ix.map(tokenEqualGraph(), {r[1], none}, one);
          return acc.when(stillOpen, r, [&](const Carried<Lane>& sr, const Value&) {
            const TokenChunk<Lane> sc = staged(start.plus(step, 1), 1);
            const Value scInside = inRow(d, sc.col, one);
            const Value scTv = dist.tvOf(sc.x, p.invTemperature, one);
            const Value scW = acc.map(tokenWeightGraph(d.storage), {sc.x, scTv, dist.max}, one);
            Value scKept = both(acc, scInside, acc.map(tokenKeptGraph(d.storage), {sc.x, scW, dist.pThreshold}, one));
            if (!p.topKActive.off()) scKept = both(acc, scKept, dist.keyAtLeast(scTv, dist.threshold, one));
            const Value cum = acc.select(scKept, acc.map(tokenAddGraph(), {sr[0], scW}, one), sr[0]);
            const Value reaches = both(acc, scKept, acc.map(tokenAtLeastGraph(), {cum, target}, one));
            return Carried<Lane>{cum, ix.select(reaches, sc.col, sr[1]), acc.select(reaches, scTv, sr[2])};
          });
        });
      });
      return Carried<Lane>{acc.select(crosses, inner[0], nextCum), inner[1], inner[2]};
    });
  });
  const Value unresolved = ix.map(tokenEqualGraph(), {scan[1], none}, one);
  const Carried<Lane> resolved = acc.when(unresolved, {scan[1], scan[2]}, [&](const Carried<Lane>&, const Value&) {
    const FoldState<Value> best = rowFold(d, tokenPass(ReduceMonoid::ARGMAX, -inf), {}, [&](const Affine<Value>& at) {
      const TokenChunk<Lane> c = staged(at, d.lanes);
      const Value tv = dist.tvOf(c.x, invT, lanes);
      const Value w = acc.map(tokenWeightGraph(d.storage), {c.x, tv, dist.maxW}, lanes);
      Value kept = acc.map(tokenKeptGraph(d.storage), {c.x, w, dist.pThresholdW}, lanes);
      if (!p.topKActive.off()) kept = both(acc, kept, dist.keyAtLeast(tv, dist.thresholdW, lanes));
      return Carried<Lane>{acc.select(kept, w, negInfW)};
    });
    const Value hasBest = acc.map(tokenPresentGraph(), {best[0]}, one);
    const Value bestCol = ix.select(hasBest, ix.widen(best[1], d.indexType), none);
    const Value bestColW = ix.broadcast(bestCol, lanes);
    const Value bestScore = rowFold(d, tokenPass(ReduceMonoid::MAX, -inf), tokenMaxFoldGraphs(),
                                    [&](const Affine<Value>& at) {
                                      const TokenChunk<Lane> c = staged(at, d.lanes);
                                      const Value tv = dist.tvOf(c.x, invT, lanes);
                                      return Carried<Lane>{
                                          acc.select(ix.map(tokenEqualGraph(), {c.col, bestColW}, lanes), tv, negInfW)};
                                    })[0];
    return Carried<Lane>{bestCol, acc.select(hasBest, bestScore, negInf)};
  });
  return {resolved[0], resolved[1]};
}

// The token_sample_probabilities program: the shared distribution phases,
// then a per-column store of kept * weight / mass in the accumulator type,
// as cpu/token_sample.cpp:872 (ADR-0188 decision 3): kept > 0 ? kept / mass :
// 0, so a row that keeps nothing stores all zeros. GREEDY stores the one-hot
// of the kept argmax (the native greedy arm, cpu/token_sample.cpp:801-814:
// the larger value then the lower column, a masked or NaN column never a
// candidate, nothing when no column is one).
template <typename Lane>
void emitTokenSampleProbabilitiesProgram(const TokenDomains<Lane>& d, TokenSamplerMode mode,
                                         const TokenSamplerParams<typename Lane::Value>& p,
                                         const std::function<token_programs::TokenChunk<Lane>(
                                             const token_programs::Affine<typename Lane::Value>&, LongType)>& staged,
                                         const TokenStore<typename Lane::Value>& store) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::vector<LongType> one = scalarShape();
  const std::vector<LongType> lanes{d.lanes};
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& ix = d.index;
  // Every sweep below stores the whole W-wide chunk rowSweep presents: the chunk's columns, masked to the row.
  auto storeAt = [&](const Value& column, const Value& stored) {
    store(kTokenProbabilitiesStream, column, acc.narrow(stored, DataType::FLOAT32), inRow(d, column, lanes), d.lanes);
  };
  if (mode == TokenSamplerMode::GREEDY) {
    const double inf = std::numeric_limits<double>::infinity();
    const Value none = ix.fill(one, static_cast<double>(d.vocab));
    // The greedy argmax (greedyTakeOther: the larger value, then the lower column).
    const FoldState<Value> best = rowFold(d, tokenPass(ReduceMonoid::ARGMAX, -inf), {}, [&](const Affine<Value>& at) {
      return Carried<Lane>{acc.map(tokenGreedyValueGraph(d.storage), {staged(at, d.lanes).x}, lanes)};
    });
    const Value presentW = acc.map(tokenPresentGraph(), {acc.broadcast(best[0], lanes)}, lanes);
    const Value bestW = ix.broadcast(best[1], lanes);
    rowSweep(d, [&](const Affine<Value>& at) {
      const TokenChunk<Lane> c = staged(at, d.lanes);
      const Value hit = both(acc, presentW, ix.map(tokenEqualGraph(), {c.col, bestW}, lanes));
      storeAt(c.col, acc.select(hit, acc.fill(lanes, 1.0), acc.fill(lanes, 0.0)));
    });
    return;
  }
  TokenSampleDistribution<Lane> dist;
  tokenSampleDistributionPhases(d, p, staged, dist);
  const Value invT = acc.broadcast(p.invTemperature, lanes);
  const Value massW = acc.broadcast(dist.mass, lanes);
  rowSweep(d, [&](const Affine<Value>& at) {
    const TokenChunk<Lane> c = staged(at, d.lanes);
    const Value tv = dist.tvOf(c.x, invT, lanes);
    const Value w = acc.map(tokenWeightGraph(d.storage), {c.x, tv, dist.maxW}, lanes);
    Value kept = acc.map(tokenKeptGraph(d.storage), {c.x, w, dist.pThresholdW}, lanes);
    if (!p.topKActive.off()) kept = both(acc, kept, dist.keyAtLeast(tv, dist.thresholdW, lanes));
    const Value keptW = acc.select(kept, w, acc.fill(lanes, 0.0));
    const Value stored = acc.map(tokenProbabilityStoreGraph(), {keptW, massW}, lanes);
    storeAt(c.col, stored);
  });
}

// One column of a stored row as the index-order draw reads it: its column number (index, [1]) and its weight
// (acc, [1]).
template <typename Lane>
struct TokenColumnWeight {
  typename Lane::Value col, w;
};

// The index-order draw over one stored row (ADR-0188 decision 3; native indexOrderDrawCpu,
// cpu/speculative_decoding.cpp:46-68): the ONE streamed statement of the rule, which the whole-space program composes
// from the same graphs over whole rows (TokenTensorPrograms.h Program::storedRowsDraw). Pass 1 sums the STRICTLY
// positive weights (tokenStoredRowsKeptGraph) in index order and remembers the LAST positive column; target = u *
// mass; pass 2 picks the FIRST column whose running positive mass reaches it (tokenPositiveAtLeastGraph); the token is
// that column, else the last positive one (rounding leaves none), else `fallback` (tokenStoredRowsPickGraph).
// `columnAt(round)` reads the round's column, one per LOOP round over the row's V columns.
template <typename Lane>
typename Lane::Value indexOrderDraw(
    const TokenDomains<Lane>& d,
    const std::function<TokenColumnWeight<Lane>(const typename Lane::Value&)>& columnAt,
    const typename Lane::Value& u, double fallback) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::vector<LongType> one = scalarShape();
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& ix = d.index;
  const Value none = ix.fill(one, static_cast<double>(d.vocab));
  Carried<Lane> totals{acc.fill(one, 0.0), none};
  totals = acc.loop(d.vocab, std::move(totals), [&](const Carried<Lane>& s, const Value& round) {
    const TokenColumnWeight<Lane> c = columnAt(round);
    const Value positive = acc.map(tokenPositiveGraph(), {c.w}, one);
    const Value kept = acc.map(tokenStoredRowsKeptGraph(), {c.w}, one);
    return Carried<Lane>{acc.map(tokenAddGraph(), {s[0], kept}, one), ix.select(positive, c.col, s[1])};
  });
  const Value target = acc.map(tokenProductGraph(), {u, totals[0]}, one);
  Carried<Lane> running{acc.fill(one, 0.0), none};
  running = acc.loop(d.vocab, std::move(running), [&](const Carried<Lane>& s, const Value& round) {
    const TokenColumnWeight<Lane> c = columnAt(round);
    const Value kept = acc.map(tokenStoredRowsKeptGraph(), {c.w}, one);
    const Value run = acc.map(tokenAddGraph(), {s[0], kept}, one);
    const Value reaches = acc.map(tokenPositiveAtLeastGraph(), {kept, run, target}, one);
    const Value pick = both(acc, ix.map(tokenEqualGraph(), {s[1], none}, one), reaches);
    return Carried<Lane>{run, ix.select(pick, c.col, s[1])};
  });
  return ix.map(tokenStoredRowsPickGraph(), {running[1], totals[1], none, ix.fill(one, fallback)}, one);
}

// The probability_row_sample program (ADR-0188 decision 3): indexOrderDraw over the caller's STORED probability row
// -- the draw token_sample makes, over caller weights instead of computed ones. One row per dispatch; the weights are
// the CHUNK stream's own values (no temperature, no top-k, no nucleus, no stage); u is the sampler's Philox draw at
// stream row firstRow + row from the ROOT_SEED the contract carries (the caller's TokenDraw states both). A row without
// positive weight answers 0, the op helper's own rule.
template <typename Lane>
typename Lane::Value emitProbabilityRowSampleProgram(
    const TokenDomains<Lane>& d, const TokenDraw<typename Lane::Value>& draw,
    const std::function<token_programs::TokenChunk<Lane>(
        const token_programs::Affine<typename Lane::Value>&, LongType)>& staged) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::function<TokenColumnWeight<Lane>(const Value&)> columnAt = [&](const Value& round) {
    const TokenChunk<Lane> c = staged(Affine<Value>::at(0).plus(round, 1), 1);
    return TokenColumnWeight<Lane>{c.col, c.x};
  };
  return indexOrderDraw(d, columnAt, uniformDraw(d, draw, ops::helpers::kTokenSampleDrawTarget), 0.0);
}

// The speculative_verify program (ADR-0188 decision 3): ONE invocation verifies
// the whole [1, K+1, V] block (the contract sets rows = 1, so the dispatch row
// is 0 and the row-relative positions are the block's linear offsets r*V + v).
// Native treeSpeculativeSamplingCpu_ (cpu/speculative_decoding.cpp:87-156):
// every output slot starts -1; proposed = the count of LEADING non-negative
// draft ids; the sequential accept loop over r < proposed reads p =
// target[r][d_r] (0 when d_r >= V), q = draft[r][d_r] (stochastic) or 1 (point
// mass), ratio = q > 0 ? min(1, p/q) : (p > 0 ? 1 : 0), accepts iff
// u_r < ratio (STRICT), and the first rejection BREAKS. The loop runs with no
// early break: every round is guarded by the still-running carry (which only
// accepts keep true), and every round stores its own slot (the token when
// taken, -1 otherwise), so the slots past the window are -1 without a separate
// initialization pass. The emitted token draws u_K = the CAPACITY row's
// uniform (stream row rowBase + specLen, never numAcc's) over the residual
// max(0, p - q) of the rejected row (point mass: q = 1 at the rejected token),
// falling back to the draw over the emit row p_K when no round was rejected or
// the residual has no mass, and out[numAcc] = max(token, 0) overwrites the -1
// that round already stored.
// `drawAt(streamRow)` builds the Philox words for any runtime stream row (the
// arm adds the contract's ROW_BASE); `storeToken(position, value)` writes the
// [1, K+1] INT64 tokens output; `storeAccepted(numAcc)` writes the [1] count.
template <typename Lane>
void emitSpeculativeVerifyProgram(
    const TokenDomains<Lane>& d, LongType specLen, LongType rowBase, bool hasDraftProbs, DataType idsType,
    const std::function<TokenDraw<typename Lane::Value>(const typename Lane::Value&)>& drawAt,
    const std::function<void(const typename Lane::Value&, const typename Lane::Value&)>& storeToken,
    const std::function<void(const typename Lane::Value&)>& storeAccepted) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::vector<LongType> one = scalarShape();
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& ix = d.index;
  const Value ixZero = ix.fill(one, 0.0);
  const Value ixMinusOne = ix.fill(one, -1.0);
  const Value accZero = acc.fill(one, 0.0);
  const Value accOne = acc.fill(one, 1.0);
  const Value vocabW = ix.fill(one, static_cast<double>(d.vocab));

  // A row's per-column weight as the shared indexOrderDraw reads it, one LOOP round per column. Inside the block a
  // row without positive weight draws -1 (the raw helper's no-positive rule), which tokenSpeculativeEmitGraph maps
  // exactly as native's `token < 0` fallback does.
  const auto columnsOf = [&](const std::function<Value(const Value&)>& weightOf) {
    return std::function<TokenColumnWeight<Lane>(const Value&)>([&, weightOf](const Value& round) {
      const Value col = ix.positions(Affine<Value>::at(0).plus(round, 1), one);
      return TokenColumnWeight<Lane>{col, weightOf(col)};
    });
  };

  // The truth values the accept loop carries and combines are BOOLEANS: both/either/select read their
  // condition as a predicate (the SELECT contract, KernelExprEmitter.h operandType), so a 1.0/0.0 number
  // in that position is a select over an f32 condition that no lane can emit (CPU-MLIR's mlir::verify:
  // "'arith.select' op operand #0 must be bool-like"). `yes`/`no` are exact on the integral index
  // domain (0 == 0, 0 != 0); `negate` is not-x as a select between them.
  const Value yes = ix.map(tokenEqualGraph(), {ixZero, ixZero}, one);
  const Value no = ix.map(tokenFalseGraph(), {ixZero}, one);
  auto negate = [&](const Value& x) { return acc.select(x, no, yes); };

  // The sequential accept loop over the K draft rounds, no early break: every
  // round is guarded by the still-running carry; a round past the break or the
  // proposed end (a negative id) stores -1 and nothing else.
  // Carries: {running (bool), numAcc, rejectedToken, rejected (bool)}.
  Carried<Lane> state{yes, ixZero, ixMinusOne, no};
  state = acc.loop(specLen, std::move(state), [&](const Carried<Lane>& s, const Value& round) {
    const Value r = ix.positions(Affine<Value>::at(0).plus(round, 1), one);
    const Value widened = ix.widen(ix.take(kTokenVerifyIdsStream, r, one, idsType), idsType);
    // A UINT64 id >= 2^63 has no INT64 image: one that reads negative after the widening is beyond
    // every vocab, so it becomes V (native saturates it to INT64_MAX; both are >= V, so the draft is
    // rejected identically and the residual's point mass never matches a column) and never ends the
    // proposal. No other admitted type can read negative unless its value is.
    const Value id = idsType == DataType::UINT64
        ? ix.select(ix.map(tokenAtLeastGraph(), {widened, ixZero}, one), widened, vocabW)
        : widened;
    // The gathered reads: the column clamps so a d_r >= V never leaves the
    // block, and the out-of-range result is selected to 0 themselves (native
    // reads p = q = 0 for d_r >= V; the point-mass form reads q = 1 always).
    const Value inVocab = ix.map(tokenBelowGraph(), {id, vocabW}, one);
    const Value clamped = ix.map(tokenClampGraph(d.vocab), {id}, one);
    const Value flat = ix.map(tokenAddGraph(),
                              {ix.map(tokenProductGraph(), {r, vocabW}, one), clamped}, one);
    // A take returns the element in its storage type; the acc domain computes in d.compute (FLOAT32 for 16-bit
    // storage), the type of accZero / accOne and of every map below, so each read widens first.
    const Value pRaw = acc.widen(acc.take(kTokenVerifyTargetStream, flat, one, d.storage), d.storage);
    const Value p = acc.select(inVocab, pRaw, accZero);
    const Value q = !hasDraftProbs
        ? accOne
        : acc.select(inVocab, acc.widen(acc.take(kTokenVerifyDraftStream, flat, one, d.storage), d.storage),
                     accZero);
    const TokenDraw<Value> draw = drawAt(ix.map(tokenAddGraph(), {ix.fill(one, static_cast<double>(rowBase)), r}, one));
    const Value accept = acc.map(tokenSpeculativeRoundGraph(),
                                 {p, q, uniformDraw(d, draw, ops::helpers::kTokenSampleDrawTarget)}, one);
    const Value active = both(acc, s[0], ix.map(tokenAtLeastGraph(), {id, ixZero}, one));
    const Value took = both(acc, active, accept);
    const Value rejectedNow = both(acc, active, negate(accept));
    storeToken(r, ix.select(took, id, ixMinusOne));
    return Carried<Lane>{took, ix.select(took, ix.map(tokenIncrementGraph(), {s[1]}, one), s[1]),
                         ix.select(rejectedNow, id, s[2]), either(acc, s[3], rejectedNow)};
  });

  // The emitted token: u_K, the CAPACITY row's uniform (rowBase + specLen,
  // never numAcc's). The rejected row's residual max(0, p - q) draws first
  // (point mass: q = 1 at the rejected token); a residual without mass -- and
  // the no-rejection case, whose residual is skipped -- falls back to the draw
  // over the emit row p_K; a draw without positive weight (both -1) stores 0.
  const Value uEmit = uniformDraw(d, drawAt(ix.fill(one, static_cast<double>(rowBase + specLen))),
                                  ops::helpers::kTokenSampleDrawTarget);
  const Value emitBase = ix.map(tokenProductGraph(), {state[1], vocabW}, one);
  // The draft rows are [1, K, V]: row numAcc exists only when the block was rejected (numAcc < K). The residual's q
  // reads that row when rejected and row 0 otherwise -- a row that exists, whose residual the select below discards --
  // so no read leaves the draft block (numAcc == K read past it). A block of no draft round (K = 0) is never
  // rejected and draws no residual at all.
  const Value draftBase =
      hasDraftProbs ? ix.map(tokenProductGraph(), {ix.select(state[3], state[1], ixZero), vocabW}, one) : ixZero;
  const auto residualWeight = [&](const Value& col) {
    const Value p = acc.widen(
        acc.take(kTokenVerifyTargetStream, ix.map(tokenAddGraph(), {emitBase, col}, one), one, d.storage), d.storage);
    const Value q = hasDraftProbs
        ? acc.widen(acc.take(kTokenVerifyDraftStream, ix.map(tokenAddGraph(), {draftBase, col}, one), one, d.storage),
                    d.storage)
        : acc.select(ix.map(tokenEqualGraph(), {col, state[2]}, one), accOne, accZero);
    return acc.map(tokenVerifyResidualGraph(), {p, q}, one);
  };
  const auto emitWeight = [&](const Value& col) {
    return acc.widen(
        acc.take(kTokenVerifyTargetStream, ix.map(tokenAddGraph(), {emitBase, col}, one), one, d.storage), d.storage);
  };
  const Value residual = specLen > 0
      ? ix.select(state[3], indexOrderDraw(d, columnsOf(residualWeight), uEmit, -1.0), ixMinusOne)
      : ixMinusOne;
  const Value token =
      ix.map(tokenSpeculativeEmitGraph(), {residual, indexOrderDraw(d, columnsOf(emitWeight), uEmit, -1.0)}, one);
  // Native stores -1 into every one of the K + 1 slots first (treeSpeculativeSamplingCpu_); the
  // loop above stored slots 0..K-1, so the bonus slot K gets its -1 here. The emitted token's store
  // follows in program order and overwrites it when numAcc == K, so every slot is written (the op
  // is FULLY_WRITING) and holds what native leaves there.
  storeToken(ix.fill(one, static_cast<double>(specLen)), ixMinusOne);
  storeToken(state[1], token);
  storeAccepted(state[1]);
}

// The token-filter programs (TokenFilterContract): only the row's last
// sequence position, every one of its columns stored once through `store` --
// the staged logit where the stage or the filter rewrites it (the sentinel,
// or a penalized logit), the input element otherwise.
template <typename Lane>
void emitTokenFilterProgram(const TokenDomains<Lane>& d, TokenSamplerExpansion kind,
                            const TokenFilterParams<typename Lane::Value>& p, const TokenStore<typename Lane::Value>& store) {
  using namespace token_programs;
  using Value = typename Lane::Value;
  const std::vector<LongType> lanes{d.lanes};
  const std::vector<LongType> one = scalarShape();
  const Emitter<Lane>& acc = d.acc;
  const Emitter<Lane>& ix = d.index;
  const double sentinel = tokenSampleMaskSentinel(d.storage);
  const Value sentinelW = acc.fill(lanes, sentinel);
  // The stored element: `value` where modified, the staged (= input) logit otherwise.
  auto stored = [&](const TokenChunk<Lane>& c, const Value& modified, const Value& value) {
    return acc.narrow(acc.select(modified, value, c.x), d.storage);
  };
  auto commit = [&](const TokenChunk<Lane>& c, const Value& element) {
    store(kTokenOutputStream, c.col, element, inRow(d, c.col, lanes), d.lanes);
  };

  if (kind == TokenSamplerExpansion::PENALTIES) {
    if (p.hasHistory) {
      // The column-ownership histogram (applyPenaltiesKernel): only the lane
      // owning column c, c mod W, reads or writes its count.
      gated(ix, p.countsReset, {}, [&](const Carried<Lane>&) {
        const Value zero = ix.narrow(ix.fill(lanes, 0.0), DataType::INT32);
        rowSweep(d, [&](const Affine<Value>& at) {
          const Value col = ix.positions(at, lanes);
          store(kTokenCountsStream, col, zero, inRow(d, col, lanes), d.lanes);
        });
        const Value lane = ix.positions(Affine<Value>::at(0), lanes);
        // The ids in blocks of up to kTokenHistoryBlock, a block starting at or
        // past historyLength skipped whole: a fixed-capacity history buffer
        // costs only its live length.
        const LongType block = std::min<LongType>(p.historyCapacity, kTokenHistoryBlock);
        const LongType blocks = (p.historyCapacity + block - 1) / block;
        const Value capacity = ix.fill(one, static_cast<double>(p.historyCapacity));
        const Value capacityW = ix.fill(lanes, static_cast<double>(p.historyCapacity));
        const Value historyLenW = ix.broadcast(p.historyLength, lanes);
        const Value oneW = acc.fill(lanes, 1.0);
        const Value zeroW = acc.fill(lanes, 0.0);
        const ReducePass validPass = tokenPass(ReduceMonoid::MAX, 0.0);
        const std::vector<PassGraphs> validGraphs = tokenMaxFoldGraphs();
        const FoldShape validFold{{}, d.lanes};
        const ReduceOrder validOrder{static_cast<int>(d.lanes), static_cast<int>(d.lanes), 1, 0};
        const LongType subFull = block / d.lanes;
        const LongType subRest = block % d.lanes;
        ix.loop(blocks, {}, [&](const Carried<Lane>&, const Value& outer) {
          const Affine<Value> start = Affine<Value>::at(0).plus(outer, block);
          const Value open = ix.map(tokenBelowGraph(), {ix.positions(start, one), p.historyLength}, one);
          ix.when(open, {}, [&](const Carried<Lane>&, const Value&) {
            auto runBlock = [&]() {
              ix.loop(block, {}, [&](const Carried<Lane>&, const Value& round) {
                const Value t = ix.positions(start.plus(round, 1), one);
                const Value live = both(ix, ix.map(tokenBelowGraph(), {t, p.historyLength}, one),
                                        ix.map(tokenBelowGraph(), {t, capacity}, one));
                const Value read = ix.map(tokenClampGraph(p.historyCapacity), {t}, one);
                const Value id = ix.widen(ix.take(kTokenHistoryStream, read, one, p.historyType), p.historyType);
                const Value idW = ix.broadcast(id, lanes);
                const Value owned = both(ix, ix.broadcast(live, lanes),
                                         ix.map(tokenHistoryOwnedGraph(d.vocab, d.lanes), {idW, lane}, lanes));
                const Value slot = ix.map(tokenClampGraph(d.vocab), {idW}, lanes);
                const Value count =
                    ix.widen(ix.take(kTokenCountsStream, slot, lanes, DataType::INT32), DataType::INT32);
                store(kTokenCountsStream, slot,
                      ix.narrow(ix.map(tokenIncrementGraph(), {count}, lanes), DataType::INT32), owned, d.lanes);
                return Carried<Lane>{};
              });
            };
            if (blocks > 1) {
              // Parallel pre-scan over the block: a fixed-capacity history buffer padded
              // with -1 skips empty trailing blocks in ceil(block / W) coalesced loads
              // instead of running block scalar iterations per empty block.
              FoldState<Value> st = foldStart(acc(), validPass, validFold);
              const ChunkElements<Lane> subElements = [&](const Affine<Value>& subStart) {
                const Value col = ix.positions(subStart, lanes);
                const Value liveW = both(ix, ix.map(tokenBelowGraph(), {col, historyLenW}, lanes),
                                         ix.map(tokenBelowGraph(), {col, capacityW}, lanes));
                const Value readW = ix.map(tokenClampGraph(p.historyCapacity), {col}, lanes);
                const Value idW = ix.widen(ix.take(kTokenHistoryStream, readW, lanes, p.historyType), p.historyType);
                const Value validW = both(ix, liveW, ix.map(tokenHistoryValidGraph(d.vocab), {idW}, lanes));
                return Carried<Lane>{acc.select(validW, oneW, zeroW)};
              };
              st = streamedFold(acc(), validPass, validGraphs, validFold, subElements, {}, std::move(st), start,
                                d.lanes, subFull, subRest, Affine<Value>::at(subRest));
              const Value blockMax = foldTrees(acc(), validPass, validGraphs, validFold, validOrder, std::move(st))[0];
              const Value anyValid = acc.map(tokenPositiveGraph(), {blockMax}, one);
              ix.when(anyValid, {}, [&](const Carried<Lane>&, const Value&) {
                runBlock();
                return Carried<Lane>{};
              });
            } else {
              runBlock();
            }
            return Carried<Lane>{};
          });
          return Carried<Lane>{};
        });
        return Carried<Lane>{};
      });
    }
    const bool penalize = p.hasHistory && !p.penalties.off();
    const Value rep = penalize ? acc.broadcast(p.repetition, lanes) : Value();
    const Value freq = penalize ? acc.broadcast(p.frequency, lanes) : Value();
    const Value pres = penalize ? acc.broadcast(p.presence, lanes) : Value();
    // tokenSamplePenalize then tokenSampleStorePenalized; a masked column is
    // never lifted off the sentinel.
    auto penalized = [&](const TokenChunk<Lane>& c) {
      Value modified = c.stage;
      Value value = sentinelW;
      if (penalize) {
        const Value slot = ix.map(tokenClampGraph(d.vocab), {c.col}, lanes);
        const Value count =
            acc.widen(ix.widen(ix.take(kTokenCountsStream, slot, lanes, DataType::INT32), DataType::INT32), d.indexType);
        std::vector<uint8_t> boolean;
        const Carried<Lane> outs =
            acc.mapAll(tokenPenaltyGraph(d.storage, d.accType), {c.x, count, rep, freq, pres}, lanes, boolean);
        const Value apply = gateMask(acc, p.penalties, outs[1], lanes);
        value = acc.select(apply, acc.widen(outs[0], d.accType), value);
        modified = either(acc, modified, apply);
      }
      return stored(c, modified, value);
    };
    // min-p (minPFilterKernel): its row max is over the stored row.
    const Value max = gated(acc, p.minP, {acc.fill(one, 0.0)}, [&](const Carried<Lane>&) {
      return Carried<Lane>{rowMax(d, [&](const Affine<Value>& at) {
        return Carried<Lane>{acc.widen(penalized(chunkAt(d, p.stops, at, d.lanes)), d.storage)};
      })};
    })[0];
    const Value maxW = p.minP.off() ? Value() : acc.broadcast(max, lanes);
    const Value logMinP = p.minP.off() ? Value() : acc.broadcast(p.logMinP, lanes);
    rowSweep(d, [&](const Affine<Value>& at) {
      const TokenChunk<Lane> c = chunkAt(d, p.stops, at, d.lanes);
      Value element = penalized(c);
      if (!p.minP.off()) {
        const Value drop = gateMask(
            acc, p.minP, acc.map(tokenMinPDropGraph(d.accType), {acc.widen(element, d.storage), maxW, logMinP}, lanes),
            lanes);
        element = acc.narrow(acc.select(drop, sentinelW, acc.widen(element, d.storage)), d.storage);
      }
      commit(c, element);
    });
    return;
  }

  if (kind == TokenSamplerExpansion::TYPICAL_P) {
    // typicalPFilterKernel: rowMax, sumExp, the entropy H and the deviation
    // cutoff, then every column whose |-log p - H| exceeds it is dropped.
    Carried<Lane> stats{acc.fill(one, 0.0), acc.fill(one, 0.0), acc.fill(one, 0.0), acc.fill(one, 0.0)};
    stats = gated(acc, p.typicalP, std::move(stats), [&](const Carried<Lane>&) {
      const Value max = rowMax(d, [&](const Affine<Value>& at) {
        return Carried<Lane>{chunkAt(d, p.stops, at, d.lanes).x};
      });
      const Value maxW = acc.broadcast(max, lanes);
      const Value sumExp = rowSum(d, [&](const Affine<Value>& at) {
        const Value x = chunkAt(d, p.stops, at, d.lanes).x;
        return Carried<Lane>{acc.map(tokenWeightGraph(d.storage), {x, x, maxW}, lanes)};
      });
      const Value sumExpW = acc.broadcast(sumExp, lanes);
      const ChunkElements<Lane> probability = [&](const Affine<Value>& at) {
        return Carried<Lane>{
            acc.map(tokenProbabilityGraph(d.storage), {chunkAt(d, p.stops, at, d.lanes).x, maxW, sumExpW}, lanes)};
      };
      const Value entropy = rowSum(d, probability, tokenSumFoldGraphs(tokenEntropyStepGraph()));
      const Value entropyW = acc.broadcast(entropy, lanes);
      // The smallest deviation threshold whose kept mass reaches typicalP:
      // 48 bisection steps over [0, log(V) + 2].
      const Value high = acc.map(tokenTypicalHighGraph(), {acc.fill(one, static_cast<double>(d.vocab))}, one);
      Carried<Lane> bisect{acc.fill(one, 0.0), high, high};
      bisect = acc.loop(48, std::move(bisect), [&](const Carried<Lane>& b, const Value&) {
        const Value mid = acc.map(tokenMidpointGraph(), {b[0], b[1]}, one);
        const Value kept = rowSum(d, probability, tokenSumFoldGraphs(tokenTypicalKeptStepGraph(d.accType)),
                                  {entropyW, acc.broadcast(mid, lanes)});
        std::vector<uint8_t> boolean;
        const Carried<Lane> next =
            acc.mapAll(tokenTypicalStepGraph(), {b[0], b[1], b[2], kept, p.typicalTarget, mid}, one, boolean);
        return Carried<Lane>{next[1], next[2], next[0]};
      });
      return Carried<Lane>{max, sumExp, entropy, acc.map(tokenTypicalCutoffGraph(), {bisect[2]}, one)};
    });
    const Value maxW = acc.broadcast(stats[0], lanes);
    const Value sumExpW = acc.broadcast(stats[1], lanes);
    const Value entropyW = acc.broadcast(stats[2], lanes);
    const Value cutoffW = acc.broadcast(stats[3], lanes);
    rowSweep(d, [&](const Affine<Value>& at) {
      const TokenChunk<Lane> c = chunkAt(d, p.stops, at, d.lanes);
      Value modified = c.stage;
      if (!p.typicalP.off()) {
        const Value probability = acc.map(tokenProbabilityGraph(d.storage), {c.x, maxW, sumExpW}, lanes);
        const Value drop = gateMask(
            acc, p.typicalP, acc.map(tokenTypicalDropGraph(d.accType), {probability, entropyW, cutoffW}, lanes), lanes);
        modified = either(acc, modified, drop);
      }
      commit(c, stored(c, modified, sentinelW));
    });
    return;
  }

  if (kind == TokenSamplerExpansion::XTC) {
    // xtcFilterKernel: one gate draw per row; when it fires and at least two
    // unmasked columns reach the threshold, every qualifier but the
    // lowest-probability one (ties to the lower column) is dropped.
    Carried<Lane> stats{acc.fill(one, 0.0), acc.fill(one, 0.0), acc.fill(one, 0.0), ix.fill(one, static_cast<double>(d.vocab))};
    const Value thresholdW = p.xtc.off() ? Value() : acc.broadcast(p.xtcThreshold, lanes);
    if (!p.xtc.off()) {
      const Value fires = acc.map(tokenXtcFiresGraph(),
                                  {uniformDraw(d, p.draw, ops::helpers::kTokenSampleDrawXtcGate), p.xtcProbability}, one);
      stats = gatedWhen(acc, p.xtc, fires, std::move(stats), [&](const Carried<Lane>& carried) {
        const Value max = rowMax(d, [&](const Affine<Value>& at) {
          return Carried<Lane>{chunkAt(d, p.stops, at, d.lanes).x};
        });
        const Value maxW = acc.broadcast(max, lanes);
        const Value sumExp = rowSum(d, [&](const Affine<Value>& at) {
          const Value x = chunkAt(d, p.stops, at, d.lanes).x;
          return Carried<Lane>{acc.map(tokenWeightGraph(d.storage), {x, x, maxW}, lanes)};
        });
        const Value sumExpW = acc.broadcast(sumExp, lanes);
        const Value oneW = acc.fill(lanes, 1.0);
        const Value zeroW = acc.fill(lanes, 0.0);
        auto probability = [&](const TokenChunk<Lane>& c) {
          return acc.map(tokenProbabilityGraph(d.storage), {c.x, maxW, sumExpW}, lanes);
        };
        const Value qualified = rowSum(d, [&](const Affine<Value>& at) {
          const TokenChunk<Lane> c = chunkAt(d, p.stops, at, d.lanes);
          return Carried<Lane>{acc.select(
              acc.map(tokenXtcQualifiesGraph(d.storage), {c.x, probability(c), thresholdW}, lanes), oneW, zeroW)};
        });
        const Value twoOrMore = acc.map(tokenAtLeastGraph(), {qualified, acc.fill(one, 2.0)}, one);
        const Value keep = acc.when(twoOrMore, {carried[3]}, [&](const Carried<Lane>&, const Value&) {
          const FoldState<Value> least =
              rowFold(d, tokenPass(ReduceMonoid::ARGMIN, std::numeric_limits<double>::infinity()), {},
                      [&](const Affine<Value>& at) {
                        const TokenChunk<Lane> c = chunkAt(d, p.stops, at, d.lanes);
                        return Carried<Lane>{
                            acc.map(tokenXtcCandidateGraph(d.storage), {c.x, probability(c), thresholdW}, lanes)};
                      });
          // The slot is declared in the index domain's type (carried[3], INT64), but the ARGMIN
          // fold's position is the lane's POSITIONS type, which a lane may hold narrower (Triton:
          // i<positionBits>, i32 on small rows). The carry rule (TensorLaneTable::carryTypedBody)
          // rejects a type change, and a carry-time WIDEN would run in this WHEN's own (acc,
          // float) binding, so the widening to the declared index type happens here, in the
          // index domain, exactly as every other index value widens to d.indexType.
          return Carried<Lane>{ix.widen(least[1], d.indexType)};
        })[0];
        return Carried<Lane>{max, sumExp, qualified, keep};
      });
    }
    const Value maxW = acc.broadcast(stats[0], lanes);
    const Value sumExpW = acc.broadcast(stats[1], lanes);
    const Value doMask = p.xtc.off() ? Value() : acc.broadcast(acc.map(tokenAtLeastGraph(), {stats[2], acc.fill(one, 2.0)}, one), lanes);
    const Value keepW = ix.broadcast(stats[3], lanes);
    rowSweep(d, [&](const Affine<Value>& at) {
      const TokenChunk<Lane> c = chunkAt(d, p.stops, at, d.lanes);
      Value modified = c.stage;
      if (!p.xtc.off()) {
        const Value probability = acc.map(tokenProbabilityGraph(d.storage), {c.x, maxW, sumExpW}, lanes);
        const Value qualifies = acc.map(tokenXtcQualifiesGraph(d.storage), {c.x, probability, thresholdW}, lanes);
        const Value other = ix.map(tokenNotEqualGraph(), {c.col, keepW}, lanes);
        modified = either(acc, modified, both(acc, both(acc, doMask, other), qualifies));
      }
      commit(c, stored(c, modified, sentinelW));
    });
    return;
  }
  const std::string message = std::string("no token-filter program for expansion ") + tokenSamplerExpansionName(kind);
  THROW_EXCEPTION(message.c_str());
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TOKENPROGRAMS_H
