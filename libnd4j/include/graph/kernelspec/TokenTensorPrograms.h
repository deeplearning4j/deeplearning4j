/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_TOKEN_TENSOR_PROGRAMS_H
#define LIBND4J_KERNELSPEC_TOKEN_TENSOR_PROGRAMS_H

#ifndef LIBND4J_KERNELSPEC_TOKEN_STAGE_HOOKS_H
#error "TokenTensorPrograms.h is included only from TokenStageHooks.h"
#endif

#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The token sampler (token_sample, GREEDY and SAMPLE) and the token filters (sampling_penalties with min-p,
// typical_p_filter, xtc_filter) on a WHOLE-SPACE lane (ADR-0184). Included at global scope, once, from the bottom of
// TokenStageHooks.h, after its own namespaces close: TokenStageHooks.h's admitTokenStage / emitTokenStage reach
// admitTokenTensorStage / emitTokenTensorStage below by argument-dependent lookup, the way every family hook is reached.
//
// TokenPrograms.h composes a row from a block of W invocations; a whole-space lane has no block, only whole values, so
// the same math is composed here over the whole [rows, vocab] value from the same graph library (TokenPrograms.h) and a
// few lane statements. The structure is the native CPU helper's (helpers/cpu/token_sample.cpp tokenSample_,
// sampling_penalties.cpp), whose result it reproduces bit for bit on a lane whose device folds a scan in one strict
// serial pass:
//
//   * every float SUM native takes in column order (the softmax mass, the renormalised mass, the kept mass, the running
//     CDF, the typical-p entropy and cumulative mass) is the lane's serial prefix scan (sequentialScanAxis:
//     identity-seeded, ADD) read at its last column, or the whole scan where native reads the running value;
//   * every order statistic (the row max, the k-th largest temperature-scaled logit, the nucleus's descending weights,
//     XTC's least qualifier) is an ordered sort of the line (sortAxis); typical-p's (deviation, probability) order is
//     sortPairsAxis. A sort moves values and never rounds them, so the statistic is exact whatever sorts it;
//   * "the first column that satisfies P" (the inverse CDF's pick, the greedy and XTC winners, the first prefix that
//     reaches a mass) is the smallest column of select(P, column, V): an ordered sort read at its first position, V when
//     no column holds, exactly native's absent candidate;
//   * every other value is an element-wise graph (TokenPrograms.h's, and the few below) over whole [rows, vocab]
//     values: nothing here names an op, a backend or a device.
//
// Shapes: a row's scalars are [rows, 1] (a [1] runtime scalar is BROADCAST to it), its columns [rows, vocab]. Values
// live in the same domains as the per-row program (acc, index, word; the radix key is not needed: top-k is a compare
// against the k-th sorted value), each bound before every token it issues. The tokens the program-primitive table
// declares are WIDEN, NARROW, FILL, BROADCAST, RESHAPE and SELECT; the lane states beyond them are
//   tensorizedCoordinate / padAxis          the carried-region provider's iota and crop (TensorizedCarriedRegion.h)
//   sequentialScanAxis / scansSequentially  the serial prefix scan (ScanStageHooks.h)
//   sortAxis / sortPairsAxis                the ordered sorts, declared by HasTokenSorts
namespace sd {
namespace kernelspec {
namespace token_tensor {

// sortAxis(values, shape, type, axis, descending) -> `values` with every line of `axis` in that order (ascending, or
// largest first), NaN the greatest value (last ascending, first descending); sortPairsAxis(keys, payload, shape, keyType,
// payloadType, axis) -> (keys, payload) permuted by one stable ascending sort of the keys, a tied key keeping its input
// order. Both are lane statements: a lane that writes text or builds a graph emits them.
template <typename Lane, typename = void>
struct HasTokenSorts : std::false_type {};
template <typename Lane>
struct HasTokenSorts<
    Lane, std::void_t<decltype(std::declval<Lane&>().sortAxis(std::declval<const typename Lane::Value&>(),
                                                               std::declval<const std::vector<LongType>&>(),
                                                               DataType::FLOAT32, size_t{0}, false)),
                      decltype(std::declval<Lane&>().sortPairsAxis(
                          std::declval<const typename Lane::Value&>(), std::declval<const typename Lane::Value&>(),
                          std::declval<const std::vector<LongType>&>(), DataType::FLOAT32, DataType::FLOAT32,
                          size_t{0}))>> : std::true_type {};

// A lane that holds the whole-space token program: the carried-region provider, the sorts and the serial scan.
template <typename Lane>
struct HasTokenRegion
    : std::bool_constant<carried::HasTensorizedCarriedRegion<Lane>::value && HasTokenSorts<Lane>::value &&
                         scan_stage::tensorized::HasSequentialScanAxis<Lane>::value> {};

// ── the graphs the whole-space programs add to TokenPrograms.h's library ─────────────────────────────────────────
// INPUT(i) in the order listed; "(bool)" marks a boolean result.

// |(p > 0 ? -log(p) : max<AccT>) - entropy|: a column's deviation from typical (TokenPrograms.cpp's deviation).
inline Expr deviationOf(ExprGraph& g, Expr p, Expr entropy, DataType acc) {
  return abs(select(p > 0.0, -log(p), g.c(DataTypeUtils::max(acc))) - entropy);
}

// x -> x above -max<AccT> ? x : -max<AccT>. The native row max folds `element > partial` from -max<AccT>, so a NaN and a
// -inf never win: the max of these floored values is that fold, in any association.
inline ExprGraph floorGraph(DataType acc) {
  const double seed = token_programs::accLowest(acc);
  return exprGraphOf([seed](ExprGraph& g) { return select(g.input(0) > seed, g.input(0), g.c(seed)); });
}
// tv, w, threshold -> w where top-k keeps the column (tv >= the k-th largest, ties kept), else 0.
inline ExprGraph topKKeepGraph() {
  return exprGraphOf([](ExprGraph& g) { return select(g.input(0) >= g.input(2), g.input(1), g.c(0.0)); });
}
// w, sum -> sum > 0 ? w / sum : w: the softmax division native takes only when the row keeps mass.
inline ExprGraph normalizeGraph() {
  return exprGraphOf([](ExprGraph& g) { return select(g.input(1) > 0.0, g.input(0) / g.input(1), g.input(0)); });
}
// v, top -> v > above && v == top (bool): the columns that hold a line's maximum, when it is above `above`.
inline ExprGraph isTopGraph(double above) {
  return exprGraphOf([above](ExprGraph& g) { return logicalAnd(g.input(0) > above, eq(g.input(0), g.input(1))); });
}
// v, least -> v == least && v < +inf (bool): the columns that hold XTC's least qualifier.
inline ExprGraph isLeastGraph() {
  return exprGraphOf([](ExprGraph& g) {
    return logicalAnd(eq(g.input(0), g.input(1)), g.input(0) < std::numeric_limits<double>::infinity());
  });
}
// p -> p > 0 ? -(p * log(p)) : 0: one term of -sum p log p (native: `entropy -= p * log(p)` over p > 0, and a + (-b) is
// a - b exactly, so the serial scan of these terms is native's fold).
inline ExprGraph entropyTermGraph() {
  return exprGraphOf(
      [](ExprGraph& g) { return select(g.input(0) > 0.0, -(g.input(0) * log(g.input(0))), g.c(0.0)); });
}
// p, entropy -> |(p > 0 ? -log(p) : max<AccT>) - entropy|.
inline ExprGraph deviationValueGraph(DataType acc) {
  return exprGraphOf([acc](ExprGraph& g) { return deviationOf(g, g.input(0), g.input(1), acc); });
}
// p, entropy, cutoff -> !(p > 0) || deviation(p) > cutoff (bool): the columns typical-p drops (a column of no
// probability, and every column beyond the deviation cutoff).
inline ExprGraph typicalDropGraph(DataType acc) {
  return exprGraphOf([acc](ExprGraph& g) {
    return logicalOr(logicalNot(g.input(0) > 0.0), deviationOf(g, g.input(0), g.input(1), acc) > g.input(2));
  });
}
// i -> i == position (bool): the sequence position a filter rewrites.
inline ExprGraph isAtGraph(LongType position) {
  const double at = static_cast<double>(position);
  return exprGraphOf([at](ExprGraph& g) { return eq(g.input(0), g.c(at)); });
}

// ── admission ────────────────────────────────────────────────────────────────────────────────────────────────────

// "" when the geometry and operands are ones the program composes.
inline std::string geometryRejection(const RowDispatch& d) {
  const LongType rows = token_stage::rows(d), vocab = token_stage::vocab(d);
  if (rows <= 0 || vocab <= 0) return "a token program needs at least one row of at least one column";
  const auto& logits = d.slot.inputs.at(static_cast<size_t>(token_stage::logits(d))).shape;
  if (logits.empty() || logits.size() > 3) return "the token logits have rank 1, 2 or 3";
  if (token_stage::hasMask(d)) {
    const int mask = token_stage::sampler(d) ? d.tokenSampler.maskIdx : d.tokenFilter.maskIdx;
    const auto& words = d.slot.inputs.at(static_cast<size_t>(mask)).shape;
    if (words.empty() || words.size() > 2 || words.back() * 32 < vocab)
      return "the token mask has fewer than ceil(vocab / 32) words per row";
    if (words.size() == 2 && words[0] != 1 && words[0] != rows) return "the token mask rows are neither 1 nor the logits rows";
  }
  if (!token_stage::sampler(d)) {
    if (d.slot.outputs.at(0).type != d.storage) return "the token filter writes its logits in another type";
    if (token_stage::hasHistory(d)) {
      const auto& history = d.slot.inputs.at(static_cast<size_t>(d.tokenFilter.historyIdx)).shape;
      if (history.size() > 2) return "the token history has rank above 2";
      if (history.size() == 2 && history[0] != 1 && history[0] != rows)
        return "the token history rows are neither 1 nor the logits rows";
    }
  }
  return "";
}

// Whether the program sums floats in column order: only those need the device's serial scan (a count is an integer
// scan, exact on every device).
inline bool sumsFloatsInOrder(const RowDispatch& d) {
  const TokenSamplerExpansion kind = token_stage::expansion(d);
  if (kind == TokenSamplerExpansion::TOKEN_SAMPLE || kind == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES)
    return token_stage::mode(d) == TokenSamplerMode::SAMPLE;
  // The stored-rows readers' index-order draw sums its kept mass in column order.
  if (kind == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE || kind == TokenSamplerExpansion::SPECULATIVE_VERIFY)
    return true;
  if (kind == TokenSamplerExpansion::TYPICAL_P) return d.tokenFilter.typicalPActive;
  if (kind == TokenSamplerExpansion::XTC) return d.tokenFilter.xtcActive;
  return false;
}

// Whether the sampler row is token_sample_probabilities (ADR-0188): Program::run stores the whole [rows, vocab]
// probability row instead of a token, and tensorChecks lists that row's graphs. One predicate for both, so admission
// asks exactly what emission maps.
inline bool probabilitiesRowOf(const RowDispatch& d) {
  return token_stage::sampler(d) && d.tokenSampler.row != nullptr &&
         d.tokenSampler.row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES;
}

// Every graph the stage asks, in ask order, each with its domain: the program's own, then, on an INT64 index domain,
// the draw row's two words (token_stage::tokenStageExtraChecks); on an INT32 one (`indexType`,
// token_stage::wholeSpaceIndexType) the row's words are the row itself and 0 and need no graph. Empty, with the reason
// in `rejection`, for a row that has no whole-space program. A pure function of the row and the index type: the
// program-primitive table reads the same list. Like admitTokenProgram's list, a graph is asked whenever the program
// exists, whether or not the row's own parameters reach it.
inline std::vector<TokenProgramCheck> tensorChecks(const RowDispatch& d, const KernelStage&, DataType indexType,
                                                   std::string& rejection) {
  std::vector<TokenProgramCheck> list;
  rejection = geometryRejection(d);
  if (!rejection.empty()) return list;
  const bool sample = token_stage::sampler(d);
  const TokenSamplerExpansion kind = token_stage::expansion(d);
  const DataType storage = d.storage;
  const DataType acc = d.compute;
  const double inf = std::numeric_limits<double>::infinity();
  const TokenDomainKind A = TokenDomainKind::ACC;
  const TokenDomainKind I = TokenDomainKind::INDEX;
  const TokenDomainKind W = TokenDomainKind::WORD;
  const auto add = [&](TokenDomainKind domain, const char* what, ExprGraph graph, int inputs, bool predicate) {
    list.push_back({domain, what, std::move(graph), inputs, predicate, ExprInputTypes()});
  };
  // Stage 1: the stop ids the decode policy suppresses (while fewer than minNewTokens are generated), the allow-mask.
  // The stored-rows readers stage nothing: their rows are the caller's weights, read as they are.
  const bool stored = sample && d.tokenSampler.storedRows;
  const int minimum = sample ? d.tokenSampler.minNewTokens : d.tokenFilter.minNewTokens;
  if (!stored && !token_stage::stopIds(d).empty() && minimum > 0) {
    add(I, "stop ids", tokenStopSetGraph(token_stage::stopIds(d)), 1, true);
    add(I, "stop gate", tokenBelowGraph(), 2, true);
  }
  if (!stored && token_stage::hasMask(d)) add(I, "token mask", tokenMaskClearedGraph(), 2, true);
  if (kind == TokenSamplerExpansion::TOKEN_SAMPLE || kind == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES) {
    // Program::run's rows over one staged x: the token (greedyRow / sampleRow, writeToken) or, for
    // token_sample_probabilities, the whole probability row (probabilitiesRow, writeProbabilities). Each lists the
    // graphs it maps, in the domain it maps them on.
    const bool probabilities = probabilitiesRowOf(d);
    add(A, "stage nan", tokenNanSentinelGraph(storage), 1, false);
    // firstOf, which every sampler row reaches (greedyRow's pick, the nucleus's ending, the draw's pick and its
    // fallback): the ascending sort of the INDEX keys select(P, column, V), whose order is a < b on INDEX values.
    add(I, "first of", tokenBelowGraph(), 2, true);
    if (token_stage::mode(d) == TokenSamplerMode::GREEDY) {
      add(A, "greedy", tokenGreedyValueGraph(storage), 1, false);
      add(A, "greedy", isTopGraph(-inf), 2, true);
      // probabilitiesRow's GREEDY one-hot: the column compare against the broadcast argmax, on INDEX.
      if (probabilities) add(I, "one-hot", tokenEqualGraph(), 2, true);
    } else {
      add(A, "temperature", tokenTemperatureGraph(acc), 2, false);
      add(A, "weight", tokenWeightGraph(storage), 3, false);
      add(A, "top-k", topKKeepGraph(), 3, false);
      add(A, "softmax", normalizeGraph(), 2, false);
      add(A, "nucleus", tokenPositiveAtLeastGraph(), 3, true);
      add(A, "nucleus", tokenPositiveGraph(), 1, true);
      add(A, "nucleus", tokenKeptWeightGraph(storage), 3, false);
      // The nucleus's INDEX statements: whether its ending is a column (ending < V), and valueAt's column compare.
      add(I, "nucleus", tokenBelowGraph(), 2, true);
      add(I, "nucleus", tokenEqualGraph(), 2, true);
      if (probabilities) {
        // probabilitiesRow's store of kept * weight / mass; that row draws nothing.
        add(A, "store", tokenProbabilityStoreGraph(), 2, false);
      } else {
        add(A, "draw", tokenProductGraph(), 2, false);
        add(A, "draw", isTopGraph(0.0), 2, true);
        add(I, "draw", tokenBelowGraph(), 2, true);
        add(W, "uniform draw", tokenUniformWordGraph(ops::helpers::kTokenSampleDrawTarget), 4, false);
        add(W, "context root", tokenContextRootGraph(), 4, false);
        add(A, "uniform draw", tokenUniformScaleGraph(), 1, false);
      }
    }
  } else if (kind == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
             kind == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
    // The stored-rows readers (Program::rowSampleRow, writeVerified), in the order they map their graphs: the
    // stream rows rowBase + row and their draws (the STEP_SEED root, never a context root); speculative_verify's
    // rounds as tensor ops over the [K] draft axis (the proposal and UINT64 saturation, the column / round / row
    // masks, tokenSpeculativeRoundGraph, the K = 0 block's never-rejected truth, the residual); then storedRowsDraw.
    // No graph carries an extent: the list is the same for every K and V (the WHOLE_PROGRAM_STRUCTURE witness).
    const bool verify = kind == TokenSamplerExpansion::SPECULATIVE_VERIFY;
    add(I, "stream row", tokenAddGraph(), 2, false);
    add(W, "uniform draw", tokenUniformWordGraph(ops::helpers::kTokenSampleDrawTarget), 4, false);
    add(A, "uniform draw", tokenUniformScaleGraph(), 1, false);
    if (verify) {
      add(I, "round", tokenAtLeastGraph(), 2, true);
      add(I, "round", tokenEqualGraph(), 2, true);
      add(A, "round", tokenSpeculativeRoundGraph(), 3, true);
      add(I, "truth", tokenFalseGraph(), 1, true);
      add(A, "residual", tokenVerifyResidualGraph(), 2, false);
    }
    add(A, "draw", tokenPositiveGraph(), 1, true);
    add(A, "draw", tokenStoredRowsKeptGraph(), 1, false);
    add(A, "draw", tokenProductGraph(), 2, false);
    add(A, "draw", tokenPositiveAtLeastGraph(), 3, true);
    // firstAt's ascending sort of INDEX keys (a < b), and speculative_verify's slots before numAcc.
    add(I, "draw", tokenBelowGraph(), 2, true);
    // The last positive column: the positive count against its total.
    add(I, "draw", tokenEqualGraph(), 2, true);
    add(I, "draw", tokenStoredRowsPickGraph(), 4, false);
    if (verify) add(I, "emit", tokenSpeculativeEmitGraph(), 2, false);
  } else if (kind == TokenSamplerExpansion::PENALTIES) {
    add(A, "penalties", tokenPenaltyGraph(storage, acc), 5, false);
    add(A, "min-p", floorGraph(acc), 1, false);
    add(A, "min-p", tokenMinPDropGraph(acc), 3, true);
    add(I, "history", tokenEqualGraph(), 2, true);
    add(I, "history", tokenAddGraph(), 2, false);
  } else if (kind == TokenSamplerExpansion::TYPICAL_P) {
    add(A, "typical-p", floorGraph(acc), 1, false);
    add(A, "typical-p", tokenWeightGraph(storage), 3, false);
    add(A, "typical-p", tokenProbabilityGraph(storage), 3, false);
    add(A, "typical-p", entropyTermGraph(), 1, false);
    add(A, "typical-p", deviationValueGraph(acc), 2, false);
    add(A, "typical-p", tokenAtLeastGraph(), 2, true);
    add(A, "typical-p", tokenTypicalCutoffGraph(), 1, false);
    add(A, "typical-p", typicalDropGraph(acc), 3, true);
    add(I, "typical-p", tokenClampGraph(token_stage::vocab(d)), 1, false);
    add(I, "typical-p", tokenEqualGraph(), 2, true);
  } else if (kind == TokenSamplerExpansion::XTC) {
    add(A, "xtc", floorGraph(acc), 1, false);
    add(A, "xtc", tokenWeightGraph(storage), 3, false);
    add(A, "xtc", tokenProbabilityGraph(storage), 3, false);
    add(A, "xtc", tokenXtcFiresGraph(), 2, true);
    add(A, "xtc", tokenXtcQualifiesGraph(storage), 3, true);
    add(A, "xtc", tokenXtcCandidateGraph(storage), 3, false);
    add(A, "xtc", isLeastGraph(), 2, true);
    add(I, "xtc", tokenAtLeastGraph(), 2, true);
    add(I, "xtc", tokenNotEqualGraph(), 2, true);
    add(W, "uniform draw", tokenUniformWordGraph(ops::helpers::kTokenSampleDrawXtcGate), 4, false);
    add(W, "context root", tokenContextRootGraph(), 4, false);
    add(A, "uniform draw", tokenUniformScaleGraph(), 1, false);
  } else {
    list.clear();
    rejection = std::string("no token program for expansion ") + tokenSamplerExpansionName(kind);
    return list;
  }
  if (!sample && token_stage::sequence(d) > 1) add(I, "merge", isAtGraph(token_stage::sequence(d) - 1), 1, true);
  if (indexType == DataType::INT64)
    for (TokenProgramCheck& extra : token_stage::tokenStageExtraChecks(d)) list.push_back(std::move(extra));
  return list;
}

}  // namespace token_tensor

// The whole-space stage's admission: the program-primitive table's tokens, the lane's own statements (the sorts and the
// serial scan), then every graph of tensorChecks under its domain's types. `tokens` is programAdmissionOn's answer.
template <typename Lane>
RouteVerdict admitTokenTensorStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                   const KernelStage& stage, const std::vector<TensorOp>& tokens) {
  if constexpr (!token_tensor::HasTokenRegion<Lane>::value) {
    std::string missing;
    if (!token_tensor::HasTokenSorts<Lane>::value) missing += "the ordered sorts (sortAxis, sortPairsAxis)";
    if (!scan_stage::tensorized::HasSequentialScanAxis<Lane>::value)
      missing += std::string(missing.empty() ? "" : " and ") + "the serial prefix scan (sequentialScanAxis)";
    (void)lane;
    (void)tables;
    (void)stage;
    (void)tokens;
    return std::string(rowProgramKindName(token_stage::sampler(d) ? RowProgramKind::TOKEN_SAMPLER
                                                                  : RowProgramKind::TOKEN_FILTER)) +
           " composes a whole-space row from " + missing + ", which this lane does not declare";
  } else {
    if (stage.part != 1)
      THROW_EXCEPTION("token program admission: a whole-space lane plans exactly the program's one stage");
    std::string rejection;
    const DataType indexType = token_stage::wholeSpaceIndexType(d, tables.traits.positionsOnNarrowCarrier);
    const std::vector<TokenProgramCheck> checks = token_tensor::tensorChecks(d, stage, indexType, rejection);
    if (!rejection.empty()) return rejection;
    if (token_tensor::sumsFloatsInOrder(d) && !lane.scansSequentially())
      return "the token program sums floats in column order, as native does, and the lane's device has no serial scan "
             "primitive";
    RouteVerdict why;
    for (TensorOp op : tokens) {
      why = kernel_templates::requireTokens(tables.tensors, {op});
      if (!why.empty()) return why;
    }
    // On the INT32 index domain the program converts, exactly under tokenIndexCarrierProof: the lane's INT64
    // coordinates onto the domain, the draw row into its UINT32 low word, and a sampled token into the output's type.
    // Each is a NARROW the lane must cover.
    if (indexType != DataType::INT64) {
      why = tables.tensors.conversionRejection(TensorOp::NARROW, DataType::INT64, indexType);
      if (why.empty() && token_stage::drawsFromSeed(d))
        why = tables.tensors.conversionRejection(TensorOp::NARROW, indexType, DataType::UINT32);
      if (why.empty() && token_stage::sampler(d) && !token_tensor::probabilitiesRowOf(d))
        why = tables.tensors.conversionRejection(TensorOp::NARROW, indexType, d.slot.outputs.at(0).type);
      if (why.empty() && token_stage::sampler(d) && d.tokenSampler.mode == TokenSamplerMode::SAMPLE &&
          d.tokenSampler.topK > 0 && d.tokenSampler.topK < d.tokenSampler.vocabSize)
        why = tables.tensors.conversionRejection(TensorOp::NARROW, d.compute, indexType);
      // speculative_verify stores its accepted count too (output 1).
      if (why.empty() && token_stage::expansion(d) == TokenSamplerExpansion::SPECULATIVE_VERIFY)
        why = tables.tensors.conversionRejection(TensorOp::NARROW, indexType, d.slot.outputs.at(1).type);
      if (!why.empty()) return why;
    }
    for (const TokenProgramCheck& check : checks) {
      why = bindLaneTypes(lane, token_stage::domainTypes(d, stage, check.domain, indexType));
      if (!why.empty()) break;
      why = token_programs::admitOne(lane, tables, check.what, check.graph, check.inputs, check.predicate,
                                     check.inputTypes.empty() ? nullptr : &check.inputTypes);
      if (!why.empty()) break;
    }
    const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    return why.empty() ? restore : why;
  }
}

// ── emission ─────────────────────────────────────────────────────────────────────────────────────────────────────

namespace token_tensor {

// The history counts are built in blocks of history positions holding at most this many [rows, positions, vocab]
// one-hot elements.
constexpr LongType kCountBlockElements = LongType{1} << 22;

template <typename Lane>
class Program {
 public:
  using Value = typename Lane::Value;
  using Domain = TokenDomain<Lane>;

  Program(Lane& laneRef, const KernelLane<Lane>& tablesRef, const RowDispatch& dispatch, const KernelStage& stageRef,
          DispatchIO<Lane>& ioRef)
      : lane(laneRef),
        tables(tablesRef),
        d(dispatch),
        stage(stageRef),
        io(ioRef),
        sample(token_stage::sampler(dispatch)),
        R(token_stage::rows(dispatch)),
        V(token_stage::vocab(dispatch)),
        seq(token_stage::sequence(dispatch)),
        storage(dispatch.storage),
        accType(dispatch.compute),
        indexType(token_stage::wholeSpaceIndexType(dispatch, tablesRef.traits.positionsOnNarrowCarrier)),
        rv{R, V},
        r1{R, 1},
        one{1},
        ambient(rv),
        acc(kernel_templates::Emitter<Lane>{laneRef, tablesRef}, binding(TokenDomainKind::ACC)),
        ix(kernel_templates::Emitter<Lane>{laneRef, tablesRef}, binding(TokenDomainKind::INDEX)),
        word(kernel_templates::Emitter<Lane>{laneRef, tablesRef}, binding(TokenDomainKind::WORD)) {}

  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;

  // The stage's whole computation: read the last sequence position, stage it, run the row program, write.
  void run() {
    // The stored-rows readers (ADR-0188 decision 3) read the caller's rows as they are: no last position, no stage.
    const TokenSamplerExpansion kind = token_stage::expansion(d);
    if (kind == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE) {
      writeToken(rowSampleRow());
      return;
    }
    if (kind == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
      writeVerified();
      return;
    }
    Value raw;
    const Value x = staged(lastLogits(raw));
    if (sample) {
      // The distribution row (token_sample_probabilities, ADR-0188): the same staged x, the
      // whole [rows, vocab] probability row stored (the greedy one-hot or kept*weight/mass).
      // tensorChecks lists this row's graphs under the same predicate.
      if (probabilitiesRowOf(d)) {
        writeProbabilities(probabilitiesRow(x));
        return;
      }
      writeToken(d.tokenSampler.mode == TokenSamplerMode::GREEDY ? greedyRow(x) : sampleRow(x));
    } else {
      writeFiltered(filterRow(x), raw);
    }
  }

 private:
  Lane& lane;
  const KernelLane<Lane>& tables;
  const RowDispatch& d;
  const KernelStage& stage;
  DispatchIO<Lane>& io;
  const bool sample;
  const LongType R, V, seq;
  const DataType storage, accType;
  // The INDEX domain's type (token_stage::wholeSpaceIndexType): INT64, or INT32 under tokenIndexCarrierProof on a lane
  // that rests positions on its narrow carrier.
  const DataType indexType;
  const std::vector<LongType> rv, r1, one;
  // The shape every primitive of the next statement names. A lane typed by one ambient shape (StableHLO's `space`) is
  // told it before each token (the domains' bind below); a lane whose values carry their own shapes has none.
  std::vector<LongType> ambient;
  Domain acc, ix, word;
  Value colsValue;
  bool colsBound = false;
  Value stageMask;
  bool hasStage = false;

  std::function<void()> binding(TokenDomainKind kind) {
    return [this, kind]() {
      scan_stage::tensorized::setAmbientSpace(lane, ambient);
      const RouteVerdict why = bindLaneTypes(lane, token_stage::domainTypes(d, stage, kind, indexType));
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    };
  }

  // ── tokens, each stating the shape of its operands ──
  Value mapOn(Domain& dom, const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape) {
    ambient = shape;
    return dom.map(graph, std::move(inputs), shape);
  }
  std::vector<Value> mapAllOn(Domain& dom, const ExprGraph& graph, std::vector<Value> inputs,
                              const std::vector<LongType>& shape) {
    ambient = shape;
    std::vector<uint8_t> boolean;
    return dom.mapAll(graph, std::move(inputs), shape, boolean);
  }
  Value fillOn(Domain& dom, const std::vector<LongType>& shape, double constant) {
    ambient = shape;
    return dom.fill(shape, constant);
  }
  Value widenOn(Domain& dom, const Value& value, DataType type, const std::vector<LongType>& shape) {
    ambient = shape;
    return dom.widen(value, type);
  }
  Value narrowOn(Domain& dom, const Value& value, DataType type, DataType from, const std::vector<LongType>& shape) {
    ambient = shape;
    return dom.narrow(value, type, from);
  }
  Value broadcastOn(Domain& dom, const Value& value, const std::vector<LongType>& shape) {
    ambient = shape;
    return dom.broadcast(value, shape);
  }
  Value reshapeOn(Domain& dom, const Value& value, const std::vector<LongType>& from, const std::vector<LongType>& to) {
    ambient = from;
    return dom().reshape(value, to);
  }
  // `a` where `mask` holds, else `b`, all of `shape`; `held` is the type both arms are held in (UNKNOWN: the domain's
  // compute type).
  Value selectOn(Domain& dom, const Value& mask, const Value& a, const Value& b, const std::vector<LongType>& shape,
                 DataType held = DataType::UNKNOWN) {
    ambient = shape;
    return dom().select(mask, a, b, held);
  }
  // a && b, a || b over booleans of `shape` (the SELECT forms TokenPrograms.h's both / either state).
  Value bothOn(Domain& dom, const Value& a, const Value& b, const std::vector<LongType>& shape) {
    return selectOn(dom, a, b, a, shape);
  }
  Value eitherOn(Domain& dom, const Value& a, const Value& b, const std::vector<LongType>& shape) {
    return selectOn(dom, a, a, b, shape);
  }

  // ── lane statements ──
  // The lane's INT64 coordinates along `axis` of `shape`, held in the INDEX domain: narrowed onto an INT32 domain only
  // under tokenIndexCarrierProof, which bounds every column, row, sequence and history position, so exactly.
  Value coordinate(const std::vector<LongType>& shape, size_t axis) {
    const Value at = lane.tensorizedCoordinate(shape, axis);
    if (indexType == DataType::INT64) return at;
    return narrowOn(ix, at, indexType, DataType::INT64, shape);
  }
  // `value`, held in `type`, as an INDEX value: the domain's WIDEN, or the value itself when it is already held in the
  // INT32 domain's own type.
  Value toIndex(const Value& value, DataType type, const std::vector<LongType>& shape) {
    if (indexType != DataType::INT64 && type == indexType) return value;
    return widenOn(ix, value, type, shape);
  }
  // The columns 0 .. V - 1 of every row, in the INDEX domain's type: [R, V].
  const Value& cols() {
    if (!colsBound) {
      colsValue = coordinate(rv, 1);
      colsBound = true;
    }
    return colsValue;
  }
  // Position `at` along `axis` of a `shape` value held in `held`: `shape` with that axis 1.
  Value positionAt(Domain& dom, const Value& value, const std::vector<LongType>& shape, size_t axis, DataType held,
                   LongType at) {
    const Value padding = fillOn(dom, {}, 0.0);
    return lane.padAxis(value, shape, held, axis, -at, -(shape[axis] - 1 - at), padding);
  }
  // The inclusive serial prefix sum along `axis` (native's identity-seeded fold, in index order): `shape`.
  Value scanAlong(const Value& value, const std::vector<LongType>& shape, DataType held, size_t axis) {
    return lane.sequentialScanAxis(value, shape, held, axis, ScanMonoid::ADD, false, false);
  }
  // The serial sum along `axis`: `shape` with that axis 1.
  Value sumAlong(Domain& dom, const Value& value, const std::vector<LongType>& shape, DataType held, size_t axis) {
    return positionAt(dom, scanAlong(value, shape, held, axis), shape, axis, held, shape[axis] - 1);
  }
  // The smallest of `positions` (INDEX, `shape`) along `axis` where `condition` holds -- where it does NOT hold when
  // `unless` -- and shape[axis] where none does: `shape` with that axis 1, in the INDEX domain's type. An ordered sort
  // of the keys select(P, position, extent) read at its first position.
  Value firstAt(const Value& condition, const Value& positions, const std::vector<LongType>& shape, size_t axis,
                bool unless = false) {
    const Value none = fillOn(ix, shape, static_cast<double>(shape[axis]));
    const Value keys = unless ? selectOn(ix, condition, none, positions, shape)
                              : selectOn(ix, condition, positions, none, shape);
    return positionAt(ix, lane.sortAxis(keys, shape, indexType, axis, false), shape, axis, indexType, 0);
  }
  // The `column`th position of every line of an [R, V] value held in `held`: [R, 1].
  Value columnAt(Domain& dom, const Value& value, DataType held, LongType column) {
    return positionAt(dom, value, rv, 1, held, column);
  }
  // The inclusive serial prefix sum of every line (native's identity-seeded AccT fold): [R, V].
  Value scan(const Value& value, DataType held) { return scanAlong(value, rv, held, 1); }
  // The sum of every line in column order: [R, 1].
  Value serialSum(Domain& dom, const Value& value, DataType held) { return sumAlong(dom, value, rv, held, 1); }
  Value sorted(const Value& value, DataType held, bool descending) {
    return lane.sortAxis(value, rv, held, 1, descending);
  }
  // The smallest column of every line where `condition` ([R, V], boolean) holds, V where none does: [R, 1], in the
  // INDEX domain's type.
  Value firstOf(const Value& condition) { return firstAt(condition, cols(), rv, 1); }
  // `values` (acc, [R, V]) at the column `index` ([R, 1] INT64) of each line: [R, 1]; 0 where no column is `index`.
  Value valueAt(const Value& values, const Value& index) {
    const Value at = mapOn(ix, tokenEqualGraph(), {cols(), broadcastOn(ix, index, rv)}, rv);
    const Value picked = selectOn(acc, at, values, fillOn(acc, rv, 0.0), rv);
    return serialSum(acc, picked, accType);
  }
  // The native row max of an [R, V] value (a NaN and a -inf never win): [R, 1].
  Value rowMax(const Value& x) {
    const Value floored = mapOn(acc, floorGraph(accType), {x}, rv);
    return columnAt(acc, sorted(floored, accType, true), accType, 0);
  }

  // A runtime-state operand the dispatcher appended after the slot inputs: [1].
  Value scalar(RuntimeStateContent content) {
    const int index = token_stage::stateIndex(d, content);
    if (index < 0) THROW_EXCEPTION("token program has no centrally declared runtime operand for this content");
    return io.read(static_cast<int>(d.slot.inputs.size()) + index, {});
  }

  // ── the row's inputs ──
  // The logits' last sequence position, widened to acc: [R, V]. `raw` is the whole input in its storage type.
  Value lastLogits(Value& raw) {
    const int input = token_stage::logits(d);
    const std::vector<LongType>& shape = d.slot.inputs.at(static_cast<size_t>(input)).shape;
    raw = io.read(input, {});
    Value x = widenOn(acc, raw, storage, shape);
    if (shape.size() == 3 && seq > 1) {
      const Value padding = fillOn(acc, {}, 0.0);
      x = lane.padAxis(x, shape, accType, 1, -(seq - 1), 0, padding);
    }
    return reshapeOn(acc, x, shape.size() == 3 ? std::vector<LongType>{R, 1, V} : shape, rv);
  }

  // The stage-1 boolean ([R, V]): a stop id the decode policy suppresses, or a column the allow-mask clears.
  void buildStage() {
    const std::vector<int32_t>& ids = token_stage::stopIds(d);
    const int minimum = sample ? d.tokenSampler.minNewTokens : d.tokenFilter.minNewTokens;
    if (!ids.empty() && minimum > 0) {
      const Value offset = toIndex(scalar(RuntimeStateContent::GENERATED_OFFSET), DataType::INT32, one);
      const Value gate = mapOn(ix, tokenBelowGraph(), {offset, fillOn(ix, one, static_cast<double>(minimum))}, one);
      const Value hit = mapOn(ix, tokenStopSetGraph(ids), {cols()}, rv);
      stageMask = bothOn(ix, broadcastOn(ix, gate, rv), hit, rv);
      hasStage = true;
    }
    if (token_stage::hasMask(d)) {
      const int input = sample ? d.tokenSampler.maskIdx : d.tokenFilter.maskIdx;
      const std::vector<LongType>& words = d.slot.inputs.at(static_cast<size_t>(input)).shape;
      const LongType perRow = words.back();
      const LongType rows = words.size() == 2 ? words[0] : 1;
      const std::vector<LongType> column{rows, perRow, 1}, cube{rows, perRow, 32}, flat{rows, perRow * 32};
      // Bit (col & 31) of word (col >> 5): each word repeated over its 32 columns, the repeat cropped to V.
      Value held = toIndex(io.read(input, {}), DataType::INT32, words);
      held = reshapeOn(ix, held, words, column);
      const Value spread = reshapeOn(ix, broadcastOn(ix, held, cube), cube, flat);
      const Value padding = fillOn(ix, {}, 0.0);
      const Value cropped = lane.padAxis(spread, flat, indexType, 1, 0, -(perRow * 32 - V), padding);
      const Value cleared = mapOn(ix, tokenMaskClearedGraph(), {cols(), broadcastOn(ix, cropped, rv)}, rv);
      stageMask = hasStage ? eitherOn(ix, stageMask, cleared, rv) : cleared;
      hasStage = true;
    }
  }

  // The stage-1 logit: the dtype sentinel where the stage clears the column, else `read`. token_sample reads a NaN as
  // the sentinel too (INC-513f's named exception to NaN-first); a filter leaves a NaN column untouched.
  Value staged(const Value& read) {
    buildStage();
    Value value = read;
    if (sample) value = mapOn(acc, tokenNanSentinelGraph(storage), {read}, rv);
    if (!hasStage) return value;
    return selectOn(acc, stageMask, fillOn(acc, rv, tokenSampleMaskSentinel(storage)), value, rv);
  }

  // ── the draw ──
  // The draw `which` at the Philox stream rows `row` (INDEX, of `shape`), acc of `shape`: (word0 >> 9) * 2^-23 of
  // tokenSampleUniform(root, row, which). `stepSeed`: the root is the live STEP_SEED's words whatever the row's seed
  // source -- the stored-rows readers' root (ADR-0188 decision 3), as their streamed arms read it.
  Value uniformAt(int64_t which, const Value& row, const std::vector<LongType>& shape, bool stepSeed) {
    Value rowLo, rowHi;
    if (indexType == DataType::INT64) {
      rowLo = narrowOn(word, mapOn(ix, token_stage::wordGraph(0), {row}, shape), DataType::UINT32, DataType::INT64,
                       shape);
      rowHi = narrowOn(word, mapOn(ix, token_stage::wordGraph(1), {row}, shape), DataType::UINT32, DataType::INT64,
                       shape);
    } else {
      // tokenIndexCarrierProof bounds every stream row below 2^31 - 1: its low word is the row itself and its high
      // word is 0, exactly wordGraph(0) / wordGraph(1) of the INT64 row.
      rowLo = narrowOn(word, row, DataType::UINT32, indexType, shape);
      rowHi = fillOn(word, shape, 0.0);
    }
    Value rootLo, rootHi;
    const auto source = sample ? d.tokenSampler.seedSource : d.tokenFilter.seedSource;
    if (stepSeed || source == TokenSamplerSeedSource::FIXED) {
      // STEP_SEED is staged as its two little-endian UINT32 words, lo then hi (RowDispatchRuntimeState.cpp scalarBytes:
      // the seed's own bytes, bit-identical to wordGraph(0) / wordGraph(1) of the INT64 seed for every INT64 value):
      // word i of the [2] operand, cropped as the generator's words are.
      const Value seed = scalar(RuntimeStateContent::STEP_SEED);
      const std::vector<LongType> two{2};
      const Value padding = fillOn(word, {}, 0.0);
      rootLo = lane.padAxis(seed, two, DataType::UINT32, 0, 0, -1, padding);
      rootHi = lane.padAxis(seed, two, DataType::UINT32, 0, -1, 0, padding);
    } else {
      const int state = token_stage::stateIndex(d, RuntimeStateContent::GENERATOR);
      if (state < 0) THROW_EXCEPTION("token context draw has no GENERATOR runtime operand");
      const Value generator = io.read(static_cast<int>(d.slot.inputs.size()) + state, {});
      const std::vector<LongType> four{4};
      std::vector<Value> words;
      for (LongType i = 0; i < 4; ++i) {
        const Value padding = fillOn(word, {}, 0.0);
        words.push_back(lane.padAxis(generator, four, DataType::UINT32, 0, -i, -(3 - i), padding));
      }
      const std::vector<Value> roots = mapAllOn(word, tokenContextRootGraph(), words, one);
      rootLo = roots.at(0);
      rootHi = roots.at(1);
    }
    const Value m = mapOn(word, tokenUniformWordGraph(which),
                          {rowLo, rowHi, broadcastOn(word, rootLo, shape), broadcastOn(word, rootHi, shape)}, shape);
    return mapOn(acc, tokenUniformScaleGraph(), {widenOn(acc, m, DataType::UINT32, shape)}, shape);
  }
  // The row's draw `which`, acc [R, 1], at stream row = the dispatch row.
  Value uniform(int64_t which) { return uniformAt(which, coordinate(r1, 0), r1, false); }

  // ── token_sample ──
  // greedyArgmaxKernel / tokenSample_'s greedy pick: the larger value, then the lower column; a masked or NaN column is
  // never a candidate, so a row without one yields V.
  Value greedyRow(const Value& x) {
    const Value value = mapOn(acc, tokenGreedyValueGraph(storage), {x}, rv);
    const Value top = columnAt(acc, sorted(value, accType, true), accType, 0);
    const Value isTop = mapOn(acc, isTopGraph(-std::numeric_limits<double>::infinity()),
                              {value, broadcastOn(acc, top, rv)}, rv);
    return firstOf(isTop);
  }

  Value tokenParamAt(int k) {
    const int index = token_stage::stateIndex(d, RuntimeStateContent::TOKEN_PARAMS);
    if (index < 0) THROW_EXCEPTION("token tensor program has no centrally declared TOKEN_PARAMS operand");
    const int operand = static_cast<int>(d.slot.inputs.size()) + index;
    const auto& shape = d.runtimeState.at(static_cast<size_t>(index)).shape;
    const Value raw = io.read(operand, {});
    return shape.size() == 1 && shape[0] == 1 ? raw : positionAt(acc, raw, shape, 0, accType, k);
  }

  // tokenSample_'s SAMPLE: temperature -> top-k -> softmax -> top-p -> inverse CDF over the kept mass.
  Value sampleRow(const Value& x) {
    const auto& c = d.tokenSampler;
    const Value invT = broadcastOn(acc, tokenParamAt(0), rv);
    const Value tv = mapOn(acc, tokenTemperatureGraph(accType), {x, invT}, rv);
    const Value sortedTv = sorted(tv, accType, true);
    const Value maxLogit = broadcastOn(acc, columnAt(acc, sortedTv, accType, 0), rv);
    Value w = mapOn(acc, tokenWeightGraph(storage), {x, tv, maxLogit}, rv);
    if (c.topK > 0 && c.topK < V) {
      const Value topKIdx = broadcastOn(ix, narrowOn(ix, tokenParamAt(3), indexType, accType, one), r1);
      const Value threshold = broadcastOn(acc, valueAt(sortedTv, topKIdx), rv);
      w = mapOn(acc, topKKeepGraph(), {tv, w, threshold}, rv);
    }
    const Value sumExp = serialSum(acc, w, accType);
    Value p = mapOn(acc, normalizeGraph(), {w, broadcastOn(acc, sumExp, rv)}, rv);
    // topP enters as (AccT)topP: a double that rounds to 1 in the accumulator is no nucleus at all.
    const double topP = accType == DataType::DOUBLE ? c.topP : static_cast<double>(static_cast<float>(c.topP));
    if (topP > 0.0 && topP < 1.0) {
      // The smallest descending prefix whose mass reaches topP; the weight that ends it is the cutoff, ties kept.
      const Value sortedP = sorted(p, accType, true);
      const Value cumulative = scan(sortedP, accType);
      const Value goal = broadcastOn(acc, tokenParamAt(2), rv);
      const Value reached = mapOn(acc, tokenPositiveAtLeastGraph(), {sortedP, cumulative, goal}, rv);
      const Value ending = firstOf(reached);
      const Value cutoff = valueAt(sortedP, ending);
      const Value reaches = mapOn(ix, tokenBelowGraph(), {ending, fillOn(ix, r1, static_cast<double>(V))}, r1);
      const Value positiveMass = mapOn(acc, tokenPositiveGraph(), {sumExp}, r1);
      const Value applies = bothOn(acc, reaches, positiveMass, r1);
      const Value cutoffs = broadcastOn(acc, selectOn(acc, applies, cutoff, fillOn(acc, r1, -1.0), r1), rv);
      const Value kept = mapOn(acc, tokenKeptWeightGraph(storage), {x, p, cutoffs}, rv);
      const Value keptSum = serialSum(acc, kept, accType);
      const Value renormalized = mapOn(acc, normalizeGraph(), {kept, broadcastOn(acc, keptSum, rv)}, rv);
      p = selectOn(acc, broadcastOn(acc, applies, rv), renormalized, p, rv);
    }
    // target = u * keptMass; the first kept column, in index order, whose running mass reaches it, else the kept argmax.
    const Value u = uniform(ops::helpers::kTokenSampleDrawTarget);
    const Value mass = serialSum(acc, p, accType);
    const Value target = mapOn(acc, tokenProductGraph(), {u, mass}, r1);
    const Value running = scan(p, accType);
    const Value hit = mapOn(acc, tokenPositiveAtLeastGraph(), {p, running, broadcastOn(acc, target, rv)}, rv);
    const Value picked = firstOf(hit);
    const Value best = columnAt(acc, sorted(p, accType, true), accType, 0);
    const Value isBest = mapOn(acc, isTopGraph(0.0), {p, broadcastOn(acc, best, rv)}, rv);
    const Value fallback = firstOf(isBest);
    const Value found = mapOn(ix, tokenBelowGraph(), {picked, fillOn(ix, r1, static_cast<double>(V))}, r1);
    return selectOn(ix, found, picked, fallback, r1);
  }

  // An INDEX value of `shape` stored whole as output `output`, narrowed to its type.
  void writeIndex(int output, const Value& value, const std::vector<LongType>& shape) {
    const auto& out = d.slot.outputs.at(static_cast<size_t>(output));
    const Value shaped = reshapeOn(ix, value, shape, out.shape);
    io.write(output, {}, narrowOn(ix, shaped, out.type, indexType, out.shape));
  }
  void writeToken(const Value& token) { writeIndex(0, token, r1); }

  // ── token_sample_probabilities ──
  // The whole [R, V] probability row (ADR-0188): the greedy one-hot of the kept argmax, or the
  // kept weights renormalized over the kept mass (kept > 0 ? kept / mass : 0,
  // cpu/token_sample.cpp:872, a plain divide). Same stages as token_sample's SAMPLE: the
  // sort-based row max / top-k / top-p of the whole-space lane (tokenSample_'s own sort order,
  // ties kept).
  Value probabilitiesRow(const Value& x) {
    const auto& c = d.tokenSampler;
    if (c.mode == TokenSamplerMode::GREEDY) {
      // The kept argmax ([R, 1] INT64, V where no column is a candidate) broadcast to [R, V] before the column
      // compare (valueAt's form), and the one-hot selected in the accumulator: writeProbabilities narrows the row
      // from the accumulator to the output type, as it does SAMPLE's kept / mass. A row without a candidate matches
      // no column and stores all zeros.
      const Value best = broadcastOn(ix, greedyRow(x), rv);
      const Value hit = mapOn(ix, tokenEqualGraph(), {cols(), best}, rv);
      return selectOn(acc, hit, fillOn(acc, rv, 1.0), fillOn(acc, rv, 0.0), rv);
    }
    const Value invT = broadcastOn(acc, tokenParamAt(0), rv);
    const Value tv = mapOn(acc, tokenTemperatureGraph(accType), {x, invT}, rv);
    const Value sortedTv = sorted(tv, accType, true);
    const Value maxLogit = broadcastOn(acc, columnAt(acc, sortedTv, accType, 0), rv);
    Value w = mapOn(acc, tokenWeightGraph(storage), {x, tv, maxLogit}, rv);
    if (c.topK > 0 && c.topK < V) {
      const Value topKIdx = broadcastOn(ix, narrowOn(ix, tokenParamAt(3), indexType, accType, one), r1);
      const Value threshold = broadcastOn(acc, valueAt(sortedTv, topKIdx), rv);
      w = mapOn(acc, topKKeepGraph(), {tv, w, threshold}, rv);
    }
    const Value sumExp = serialSum(acc, w, accType);
    Value p = mapOn(acc, normalizeGraph(), {w, broadcastOn(acc, sumExp, rv)}, rv);
    const double topP = accType == DataType::DOUBLE ? c.topP : static_cast<double>(static_cast<float>(c.topP));
    if (topP > 0.0 && topP < 1.0) {
      const Value sortedP = sorted(p, accType, true);
      const Value cumulative = scan(sortedP, accType);
      const Value goal = broadcastOn(acc, tokenParamAt(2), rv);
      const Value reached = mapOn(acc, tokenPositiveAtLeastGraph(), {sortedP, cumulative, goal}, rv);
      const Value ending = firstOf(reached);
      const Value cutoff = valueAt(sortedP, ending);
      const Value reaches = mapOn(ix, tokenBelowGraph(), {ending, fillOn(ix, r1, static_cast<double>(V))}, r1);
      const Value positiveMass = mapOn(acc, tokenPositiveGraph(), {sumExp}, r1);
      const Value applies = bothOn(acc, reaches, positiveMass, r1);
      const Value cutoffs = broadcastOn(acc, selectOn(acc, applies, cutoff, fillOn(acc, r1, -1.0), r1), rv);
      const Value kept = mapOn(acc, tokenKeptWeightGraph(storage), {x, p, cutoffs}, rv);
      const Value keptSum = serialSum(acc, kept, accType);
      const Value renormalized = mapOn(acc, normalizeGraph(), {kept, broadcastOn(acc, keptSum, rv)}, rv);
      p = selectOn(acc, broadcastOn(acc, applies, rv), renormalized, p, rv);
    }
    const Value mass = serialSum(acc, p, accType);
    return mapOn(acc, tokenProbabilityStoreGraph(), {p, broadcastOn(acc, mass, rv)}, rv);
  }

  // The [rows, vocab] FLOAT32 output, stored whole.
  void writeProbabilities(const Value& row) {
    const auto& out = d.slot.outputs[0];
    io.write(0, {}, narrowOn(acc, row, out.type, DataType::UNKNOWN, out.shape));
  }

  // ── the stored-rows readers (ADR-0188 decision 3) ──
  // Input `input` (any shape of `rows` x V elements) widened from its own type to acc: [rows, V]. A stored weight is
  // read as it is: no stage, no NaN-as-mask rule.
  Value storedRows(int input, LongType rows) {
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(input));
    const Value held = widenOn(acc, io.read(input, {}), operand.type, operand.shape);
    return reshapeOn(acc, held, operand.shape, {rows, V});
  }
  // The Philox stream rows rowBase + 0 .. n - 1: INDEX [n, 1] (the streamed arms' row + rowBase).
  Value streamRows(LongType n) {
    const std::vector<LongType> shape{n, 1};
    const Value row = coordinate(shape, 0);
    return mapOn(ix, tokenAddGraph(), {row, fillOn(ix, shape, static_cast<double>(d.tokenSampler.rowBase))}, shape);
  }
  // The index-order draw over every row of `w` (acc, [n, V]) at the uniforms `u` (acc, [n, 1]): native
  // indexOrderDrawCpu, the rule TokenPrograms.h's indexOrderDraw states per LOOP round, from the same graphs. The
  // strictly positive weights (tokenStoredRowsKeptGraph) summed in column order by the serial scan; the first kept
  // column whose running mass reaches u * mass (tokenPositiveAtLeastGraph); else the last positive column (the first
  // column at which the positive count reaches its total, an exact integer scan); else `fallback`
  // (tokenStoredRowsPickGraph): INDEX [n, 1].
  Value storedRowsDraw(const Value& w, const Value& u, LongType n, double fallback) {
    const std::vector<LongType> nv{n, V}, n1{n, 1};
    const Value positive = mapOn(acc, tokenPositiveGraph(), {w}, nv);
    const Value kept = mapOn(acc, tokenStoredRowsKeptGraph(), {w}, nv);
    const Value running = scanAlong(kept, nv, accType, 1);
    const Value mass = positionAt(acc, running, nv, 1, accType, V - 1);
    const Value target = mapOn(acc, tokenProductGraph(), {u, mass}, n1);
    const Value reaches = mapOn(acc, tokenPositiveAtLeastGraph(), {kept, running, broadcastOn(acc, target, nv)}, nv);
    const Value columns = coordinate(nv, 1);
    const Value picked = firstAt(reaches, columns, nv, 1);
    const Value ones = selectOn(ix, positive, fillOn(ix, nv, 1.0), fillOn(ix, nv, 0.0), nv);
    const Value count = scanAlong(ones, nv, indexType, 1);
    const Value total = positionAt(ix, count, nv, 1, indexType, V - 1);
    const Value atTotal = mapOn(ix, tokenEqualGraph(), {count, broadcastOn(ix, total, nv)}, nv);
    const Value last = firstAt(bothOn(ix, positive, atTotal, nv), columns, nv, 1);
    const Value none = fillOn(ix, n1, static_cast<double>(V));
    return mapOn(ix, tokenStoredRowsPickGraph(), {picked, last, none, fillOn(ix, n1, fallback)}, n1);
  }

  // probability_row_sample: one index-order draw per stored row at stream row rowBase + row; a row without positive
  // weight answers 0 (the op helper's rule).
  Value rowSampleRow() {
    const Value w = storedRows(d.tokenSampler.logitsIdx, R);
    const Value u = uniformAt(ops::helpers::kTokenSampleDrawTarget, streamRows(R), r1, true);
    return storedRowsDraw(w, u, R, 0.0);
  }

  // speculative_verify over the [1, K+1, V] block (rows = 1), native treeSpeculativeSamplingCpu_ -- the rule
  // emitSpeculativeVerifyProgram (TokenPrograms.h) states per LOOP round, here as tensor ops over the [K] draft axis,
  // never unrolled, so the program's structure is the same for every K (ADR-0194 section 6h):
  //   - round k is ok when its draft id is proposed (id >= 0) and accepted (tokenSpeculativeRoundGraph(p, q, u_k),
  //     p and q row k's weights at column id_k: a column mask summed over V, 0 for an id outside [0, V));
  //   - numAcc is the first round that is not ok, K when every round is: the prefix-AND of ok as an ordered firstOf;
  //   - the block was rejected when that round's id was proposed (a negative id ends the proposal unrejected);
  //   - the emitted token draws u_K (the CAPACITY row rowBase + K) over the residual of row numAcc, else over row
  //     numAcc itself (tokenSpeculativeEmitGraph);
  //   - tokens[k] = id_k before numAcc, the emitted token at numAcc, -1 after it; accepted = numAcc.
  void writeVerified() {
    const auto& c = d.tokenSampler;
    const LongType K = d.slot.inputs.at(static_cast<size_t>(c.logitsIdx)).shape.at(1) - 1;
    const LongType K1 = K + 1;
    const std::vector<LongType> k1{K, 1}, kv{K, V}, b1{K1, 1}, bv{K1, V}, one1{1, 1}, onev{1, V};
    const Value target = storedRows(c.logitsIdx, K1);
    const Value u = uniformAt(ops::helpers::kTokenSampleDrawTarget, streamRows(K1), b1, true);
    const Value uEmit = positionAt(acc, u, b1, 0, accType, K);
    Value numAcc, rejected, rejectedToken, ids, draft;
    if (K > 0) {
      const auto& idsOperand = d.slot.inputs.at(static_cast<size_t>(c.draftTokenIdsIdx));
      Value id = toIndex(io.read(c.draftTokenIdsIdx, {}), idsOperand.type, idsOperand.shape);
      id = reshapeOn(ix, id, idsOperand.shape, k1);
      const Value zerosK = fillOn(ix, k1, 0.0), onesK = fillOn(ix, k1, 1.0);
      // A UINT64 id >= 2^63 reads negative after the widening: it is beyond every vocab, so it becomes V (rejected
      // like native's saturated id, never an ended proposal), as the streamed rounds do.
      if (idsOperand.type == DataType::UINT64)
        id = selectOn(ix, mapOn(ix, tokenAtLeastGraph(), {id, zerosK}, k1), id,
                      fillOn(ix, k1, static_cast<double>(V)), k1);
      const Value proposed = mapOn(ix, tokenAtLeastGraph(), {id, zerosK}, k1);
      const Value hit = mapOn(ix, tokenEqualGraph(), {coordinate(kv, 1), broadcastOn(ix, id, kv)}, kv);
      const Value zerosKV = fillOn(acc, kv, 0.0);
      const Value accPadding = fillOn(acc, {}, 0.0);
      const Value targetK = lane.padAxis(target, bv, accType, 0, 0, -1, accPadding);
      const Value p = sumAlong(acc, selectOn(acc, hit, targetK, zerosKV, kv), kv, accType, 1);
      Value q;
      if (c.hasDraftProbs) {
        draft = storedRows(c.draftProbsIdx, K);
        q = sumAlong(acc, selectOn(acc, hit, draft, zerosKV, kv), kv, accType, 1);
      } else {
        q = fillOn(acc, k1, 1.0);
      }
      const Value uK = lane.padAxis(u, b1, accType, 0, 0, -1, accPadding);
      const Value accept = mapOn(acc, tokenSpeculativeRoundGraph(), {p, q, uK}, k1);
      const Value ok = bothOn(acc, proposed, accept, k1);
      const Value rounds = coordinate(k1, 0);
      numAcc = firstAt(ok, rounds, k1, 0, true);
      const Value atNum = mapOn(ix, tokenEqualGraph(), {rounds, broadcastOn(ix, numAcc, k1)}, k1);
      rejectedToken = sumAlong(ix, selectOn(ix, atNum, id, zerosK, k1), k1, indexType, 0);
      const Value proposedAt =
          sumAlong(ix, selectOn(ix, bothOn(ix, atNum, proposed, k1), onesK, zerosK, k1), k1, indexType, 0);
      rejected = mapOn(ix, tokenAtLeastGraph(), {proposedAt, fillOn(ix, one1, 1.0)}, one1);
      ids = lane.padAxis(id, k1, indexType, 0, 0, 1, fillOn(ix, {}, -1.0));
    } else {
      // No draft round: numAcc = 0, never rejected, slot 0 holds the emitted token.
      numAcc = fillOn(ix, one1, 0.0);
      rejected = mapOn(ix, tokenFalseGraph(), {numAcc}, one1);
      rejectedToken = fillOn(ix, one1, -1.0);
      ids = fillOn(ix, b1, -1.0);
    }
    // Row numAcc of the block (a row mask summed over [K + 1]; exactly one row matches): the emit row's weights and
    // the residual's p. The residual's q: row numAcc of the draft rows (none when numAcc == K, whose residual is not
    // drawn), or the point mass at the rejected token.
    const Value atRow = mapOn(ix, tokenEqualGraph(), {coordinate(bv, 0), broadcastOn(ix, numAcc, bv)}, bv);
    const Value pRow = sumAlong(acc, selectOn(acc, atRow, target, fillOn(acc, bv, 0.0), bv), bv, accType, 0);
    Value qRow;
    if (c.hasDraftProbs && K > 0) {
      const Value atDraft = mapOn(ix, tokenEqualGraph(), {coordinate(kv, 0), broadcastOn(ix, numAcc, kv)}, kv);
      qRow = sumAlong(acc, selectOn(acc, atDraft, draft, fillOn(acc, kv, 0.0), kv), kv, accType, 0);
    } else {
      const Value atToken =
          mapOn(ix, tokenEqualGraph(), {coordinate(onev, 1), broadcastOn(ix, rejectedToken, onev)}, onev);
      qRow = selectOn(acc, atToken, fillOn(acc, onev, 1.0), fillOn(acc, onev, 0.0), onev);
    }
    const Value residualW = mapOn(acc, tokenVerifyResidualGraph(), {pRow, qRow}, onev);
    const Value residual =
        selectOn(ix, rejected, storedRowsDraw(residualW, uEmit, 1, -1.0), fillOn(ix, one1, -1.0), one1);
    const Value emitted = mapOn(ix, tokenSpeculativeEmitGraph(), {residual, storedRowsDraw(pRow, uEmit, 1, -1.0)}, one1);
    const Value slots = coordinate(b1, 0);
    const Value before = mapOn(ix, tokenBelowGraph(), {slots, broadcastOn(ix, numAcc, b1)}, b1);
    const Value atSlot = mapOn(ix, tokenEqualGraph(), {slots, broadcastOn(ix, numAcc, b1)}, b1);
    const Value accepted = selectOn(ix, before, ids, fillOn(ix, b1, -1.0), b1);
    writeIndex(0, selectOn(ix, atSlot, broadcastOn(ix, emitted, b1), accepted, b1), b1);
    writeIndex(1, numAcc, one1);
  }

  // ── the filters ──
  // The row's token counts ([R, V], in the INDEX domain's type): how many history ids of each row name each column,
  // built over blocks of history positions so no one-hot value passes kCountBlockElements.
  Value counts() {
    const auto& c = d.tokenFilter;
    const std::vector<LongType>& shape = d.slot.inputs.at(static_cast<size_t>(c.historyIdx)).shape;
    const LongType length = shape.empty() ? 1 : shape.back();
    const LongType rows = shape.size() == 2 ? shape[0] : 1;
    const std::vector<LongType> table{rows, length};
    Value ids = toIndex(io.read(c.historyIdx, {}), c.historyType, shape);
    ids = reshapeOn(ix, ids, shape, table);
    const LongType block = std::max<LongType>(1, std::min<LongType>(length, kCountBlockElements / (R * V)));
    Value total = fillOn(ix, rv, 0.0);
    for (LongType start = 0; start < length; start += block) {
      const LongType width = std::min<LongType>(block, length - start);
      const std::vector<LongType> column{rows, width, 1}, cube{R, width, V};
      const Value padding = fillOn(ix, {}, 0.0);
      const Value slice = lane.padAxis(ids, table, indexType, 1, -start, -(length - start - width), padding);
      const Value named = broadcastOn(ix, reshapeOn(ix, slice, {rows, width}, column), cube);
      const Value equal = mapOn(ix, tokenEqualGraph(), {named, coordinate(cube, 2)}, cube);
      const Value onehot = selectOn(ix, equal, fillOn(ix, cube, 1.0), fillOn(ix, cube, 0.0), cube);
      const Value summed = lane.sequentialScanAxis(onehot, cube, indexType, 1, ScanMonoid::ADD, false, false);
      const Value closing = lane.padAxis(summed, cube, indexType, 1, -(width - 1), 0, padding);
      total = mapOn(ix, tokenAddGraph(), {total, reshapeOn(ix, closing, {R, 1, V}, rv)}, rv);
    }
    return total;
  }

  // The stored element of a filter: `value` where `modified` holds, else the staged logit, in the storage type.
  Value stored(const Value& x, const Value& modified, const Value& value) {
    return narrowOn(acc, selectOn(acc, modified, value, x, rv), storage, DataType::UNKNOWN, rv);
  }

  // The rewritten last position, in the logits' storage type: [R, V].
  Value filterRow(const Value& x) {
    const auto& c = d.tokenFilter;
    const double sentinel = tokenSampleMaskSentinel(storage);
    const TokenSamplerExpansion kind = token_stage::expansion(d);
    if (kind == TokenSamplerExpansion::PENALTIES) {
      Value element;
      if (c.hasHistory && c.historyLength > 0 && c.penaltiesActive) {
        // tokenSamplePenalize then tokenSampleStorePenalized; a masked column is never lifted off the sentinel.
        const Value count = widenOn(acc, counts(), indexType, rv);
        const Value repetition = broadcastOn(acc, tokenParamAt(0), rv);
        const Value frequency = broadcastOn(acc, tokenParamAt(1), rv);
        const Value presence = broadcastOn(acc, tokenParamAt(2), rv);
        const std::vector<Value> outs =
            mapAllOn(acc, tokenPenaltyGraph(storage, accType), {x, count, repetition, frequency, presence}, rv);
        const Value lifted = widenOn(acc, outs.at(0), accType, rv);
        const Value value = selectOn(acc, outs.at(1), lifted, fillOn(acc, rv, sentinel), rv);
        element = stored(x, hasStage ? eitherOn(acc, stageMask, outs.at(1), rv) : outs.at(1), value);
      } else {
        element = hasStage ? stored(x, stageMask, fillOn(acc, rv, sentinel))
                           : narrowOn(acc, x, storage, DataType::UNKNOWN, rv);
      }
      if (!c.minPActive) return element;
      // min-p (minPFilterKernel): its row max is over the stored row.
      const Value held = widenOn(acc, element, storage, rv);
      const Value maxValue = broadcastOn(acc, rowMax(held), rv);
      const Value logMinP = broadcastOn(acc, tokenParamAt(3), rv);
      const Value drop = mapOn(acc, tokenMinPDropGraph(accType), {held, maxValue, logMinP}, rv);
      return narrowOn(acc, selectOn(acc, drop, fillOn(acc, rv, sentinel), held, rv), storage, DataType::UNKNOWN, rv);
    }
    Value modified;
    bool changed = hasStage;
    if (hasStage) modified = stageMask;
    if (kind == TokenSamplerExpansion::TYPICAL_P && c.typicalPActive) {
      // typicalPFilterKernel / applyTypicalPFilter_: rowMax, the softmax, the entropy H, the deviation order, the first
      // prefix whose mass reaches typicalP, widened to its whole deviation class (+1e-6).
      const Value maxValue = broadcastOn(acc, rowMax(x), rv);
      const Value w = mapOn(acc, tokenWeightGraph(storage), {x, x, maxValue}, rv);
      const Value sumExp = broadcastOn(acc, serialSum(acc, w, accType), rv);
      const Value p = mapOn(acc, tokenProbabilityGraph(storage), {x, maxValue, sumExp}, rv);
      const Value entropy = broadcastOn(acc, serialSum(acc, mapOn(acc, entropyTermGraph(), {p}, rv), accType), rv);
      const Value deviation = mapOn(acc, deviationValueGraph(accType), {p, entropy}, rv);
      ambient = rv;
      const std::pair<Value, Value> ordered = lane.sortPairsAxis(deviation, p, rv, accType, accType, 1);
      const Value cumulative = scan(ordered.second, accType);
      const Value goal = broadcastOn(acc, tokenParamAt(0), rv);
      const Value reached = mapOn(acc, tokenAtLeastGraph(), {cumulative, goal}, rv);
      const Value ending = mapOn(ix, tokenClampGraph(V), {firstOf(reached)}, r1);
      const Value cutoff = mapOn(acc, tokenTypicalCutoffGraph(), {valueAt(ordered.first, ending)}, r1);
      const Value drop = mapOn(acc, typicalDropGraph(accType), {p, entropy, broadcastOn(acc, cutoff, rv)}, rv);
      modified = changed ? eitherOn(acc, modified, drop, rv) : drop;
      changed = true;
    } else if (kind == TokenSamplerExpansion::XTC && c.xtcActive) {
      // xtcFilterKernel / applyXtcFilter_: one gate draw per row; when it fires and at least two unmasked columns reach
      // the threshold, every qualifier but the lowest-probability one (ties to the lower column) is dropped.
      const Value u = uniform(ops::helpers::kTokenSampleDrawXtcGate);
      const Value fires = mapOn(acc, tokenXtcFiresGraph(),
                                {u, broadcastOn(acc, tokenParamAt(0), r1)}, r1);
      const Value maxValue = broadcastOn(acc, rowMax(x), rv);
      const Value w = mapOn(acc, tokenWeightGraph(storage), {x, x, maxValue}, rv);
      const Value sumExp = broadcastOn(acc, serialSum(acc, w, accType), rv);
      const Value p = mapOn(acc, tokenProbabilityGraph(storage), {x, maxValue, sumExp}, rv);
      const Value threshold = broadcastOn(acc, tokenParamAt(1), rv);
      const Value qualifies = mapOn(acc, tokenXtcQualifiesGraph(storage), {x, p, threshold}, rv);
      const Value ones = selectOn(ix, qualifies, fillOn(ix, rv, 1.0), fillOn(ix, rv, 0.0), rv);
      const Value qualified = columnAt(ix, scan(ones, indexType), indexType, V - 1);
      const Value twoOrMore = mapOn(ix, tokenAtLeastGraph(), {qualified, fillOn(ix, r1, 2.0)}, r1);
      const Value candidate = mapOn(acc, tokenXtcCandidateGraph(storage), {x, p, threshold}, rv);
      const Value least = columnAt(acc, sorted(candidate, accType, false), accType, 0);
      const Value isLeast = mapOn(acc, isLeastGraph(), {candidate, broadcastOn(acc, least, rv)}, rv);
      const Value keep = firstOf(isLeast);
      const Value other = mapOn(ix, tokenNotEqualGraph(), {cols(), broadcastOn(ix, keep, rv)}, rv);
      const Value acts = broadcastOn(acc, bothOn(acc, fires, twoOrMore, r1), rv);
      const Value drop = bothOn(acc, bothOn(acc, acts, other, rv), qualifies, rv);
      modified = changed ? eitherOn(acc, modified, drop, rv) : drop;
      changed = true;
    }
    if (!changed) return narrowOn(acc, x, storage, DataType::UNKNOWN, rv);
    return stored(x, modified, fillOn(acc, rv, sentinel));
  }

  // The filter's whole output tensor: the last sequence position `element` ([R, V], storage type), every leading
  // position copied from the input (`raw`, in its storage type).
  void writeFiltered(const Value& element, const Value& raw) {
    const auto& out = d.slot.outputs[0];
    const std::vector<LongType>& shape = d.slot.inputs.at(static_cast<size_t>(token_stage::logits(d))).shape;
    Value result;
    if (shape.size() == 3 && seq > 1) {
      const std::vector<LongType> last{R, 1, V}, full{R, seq, V};
      const Value spread = broadcastOn(acc, reshapeOn(acc, element, rv, last), full);
      const Value atLast = mapOn(ix, isAtGraph(seq - 1), {coordinate(full, 1)}, full);
      result = selectOn(acc, atLast, spread, raw, full, storage);
    } else {
      result = reshapeOn(acc, element, rv, out.shape);
    }
    io.write(0, {}, result);
  }
};

}  // namespace token_tensor

// The whole-space stage's emission: the one program of Program, stored whole.
template <typename Lane>
void emitTokenTensorStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                          DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  if constexpr (!token_tensor::HasTokenRegion<Lane>::value) {
    (void)lane;
    (void)tables;
    (void)d;
    (void)stage;
    (void)io;
    (void)epilogue;
    THROW_EXCEPTION("token program reached a whole-space lane without its admitted sorts and serial scan");
  } else {
    if (stage.part != 1)
      THROW_EXCEPTION("token program emission: a whole-space lane plans exactly the program's one stage");
    const std::vector<LongType> savedSpace = scan_stage::tensorized::ambientSpaceOf(lane);
    row_dispatch::storeMemberRegion(stage, io, [&]() {
      token_tensor::Program<Lane> program(lane, tables, d, stage, io);
      program.run();
    }, epilogue);
    scan_stage::tensorized::setAmbientSpace(lane, savedSpace);
    const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif
