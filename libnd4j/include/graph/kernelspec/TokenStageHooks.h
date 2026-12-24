/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_TOKEN_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_TOKEN_STAGE_HOOKS_H
#include <graph/kernelspec/LaneComputedScratch.h>
#include <graph/kernelspec/TokenPrograms.h>

namespace sd {
namespace kernelspec {
namespace token_stage {
inline bool sampler(const RowDispatch& d) { return d.kind == RowProgramKind::TOKEN_SAMPLER; }
inline LongType rows(const RowDispatch& d) { return sampler(d) ? d.tokenSampler.rows : d.tokenFilter.rows; }
inline LongType vocab(const RowDispatch& d) { return sampler(d) ? d.tokenSampler.vocabSize : d.tokenFilter.vocabSize; }
inline LongType sequence(const RowDispatch& d) { return sampler(d) ? d.tokenSampler.seqLen : d.tokenFilter.seqLen; }
inline int logits(const RowDispatch& d) { return sampler(d) ? d.tokenSampler.logitsIdx : d.tokenFilter.logitsIdx; }
inline int width(const RowDispatch& d, const LaneTableTraits& traits) {
  return traits.foldOrder == LaneFoldOrder::HOST_CHUNKS ? 1 :
      (sampler(d) ? d.tokenSampler.nativeLaneWidth : d.tokenFilter.nativeLaneWidth);
}
inline const std::vector<int32_t>& stopIds(const RowDispatch& d) {
  return sampler(d) ? d.tokenSampler.policyStopIds : d.tokenFilter.policyStopIds;
}
// The program a dispatch runs, as admitTokenProgram states it: a filter's kind; a sampler row's own expansion when the
// sampler family serves it with a program of its own (token_sample_probabilities, probability_row_sample,
// speculative_verify -- the programs emitTokenStage branches to), else TOKEN_SAMPLE. Admission (streamed and
// whole-space) and the program-primitive table read this one answer, so each asks the graphs its emission maps.
inline TokenSamplerExpansion expansion(const RowDispatch& d) {
  if (!sampler(d)) return d.tokenFilter.kind;
  const auto* row = d.tokenSampler.row;
  if (row != nullptr && (row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES ||
                         row->tokenSamplerExpansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE ||
                         row->tokenSamplerExpansion == TokenSamplerExpansion::SPECULATIVE_VERIFY))
    return row->tokenSamplerExpansion;
  return TokenSamplerExpansion::TOKEN_SAMPLE;
}
inline TokenSamplerMode mode(const RowDispatch& d) {
  return sampler(d) ? d.tokenSampler.mode : TokenSamplerMode::GREEDY;
}
inline bool hasMask(const RowDispatch& d) { return sampler(d) ? d.tokenSampler.hasMask : d.tokenFilter.hasMask; }
inline bool hasHistory(const RowDispatch& d) { return !sampler(d) && d.tokenFilter.hasHistory; }
// The history ids' row length: emission's TokenFilterParams::historyCapacity (c.historyLength).
inline LongType historyCapacity(const RowDispatch& d) { return sampler(d) ? 0 : d.tokenFilter.historyLength; }
// The stage never searches stop ids: emission leaves TokenStops::search OFF and capacity at its default 0.
inline bool stopSearch(const RowDispatch&) { return false; }
inline LongType stopCapacity(const RowDispatch&) { return 0; }
// The per-call seed is split into exact words only when the program draws.
inline bool drawsFromSeed(const RowDispatch& d) {
  if (!sampler(d)) return d.tokenFilter.xtcActive;
  // The stored-rows readers (probability_row_sample / speculative_verify)
  // ALWAYS draw, whatever their early-returning parameter decode left the mode
  // at: their uniforms are the point of the row, from the ROOT_SEED IArg wired
  // as the live STEP_SEED operand (ADR-0188 decision 3).
  if (d.tokenSampler.storedRows) return true;
  return d.tokenSampler.mode == TokenSamplerMode::SAMPLE;
}
// Whether the program stores through a PER_LANE WHEN: every filter (its TokenStore) and the distribution row
// (token_sample_probabilities, ADR-0188: the per-column store of its [rows, vocab] output). token_sample,
// probability_row_sample and speculative_verify write through row-uniform member regions. Admission asks the lane
// for the scope exactly where emission states it, so a lane without it declines instead of throwing at emission.
inline bool storesPerLane(const RowDispatch& d) {
  if (!sampler(d)) return true;
  return d.tokenSampler.row != nullptr &&
         d.tokenSampler.row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES;
}
// The types a token domain binds. `index` is the INDEX domain's type: INT64 on every position lane (the streamed
// program's TokenDomains state it), wholeSpaceIndexType's on a whole-space lane.
inline LaneTypes domainTypes(const RowDispatch& d, const KernelStage& stage, TokenDomainKind domain, DataType index) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.scalars.clear();
  switch (domain) {
    case TokenDomainKind::ACC: types.compute = d.compute; types.storage = d.storage; break;
    case TokenDomainKind::KEY: types.compute = types.storage = tokenKeyType(d.compute); break;
    case TokenDomainKind::WORD: types.compute = types.storage = DataType::UINT32; break;
    case TokenDomainKind::INDEX: types.compute = types.storage = index; break;
  }
  return types;
}
// Whether every value a whole-space token program holds in its INDEX domain (TokenTensorPrograms.h) lies within the
// narrow position carrier exactly (tokenKeysOnNarrowPositionCarrier, KernelExprEmitter.h). The vocabulary, the rows,
// the sequence and a filter's history length bound every key, and a history's ids -- the one data input held there
// beyond the INT32-declared mask words and runtime offset -- are of a type of at most 32 signed bits. INT64, UINT32
// and UINT64 history ids (INT64 is the common case) fail the proof ON PURPOSE: their range is data, not a
// dispatch-time fact, so such a row keeps the INT64 domain and a lane without 64-bit integer arithmetic declines it
// honestly. Never narrow the history ids to pass this proof: an id outside [0, vocab) would alias onto a column. The
// per-call seed is not in the domain: STEP_SEED is staged as its two UINT32 words and read on the WORD domain.
inline bool tokenIndexCarrierProof(const RowDispatch& d) {
  const auto narrowIds = [](DataType ids) {
    return ids == DataType::INT8 || ids == DataType::UINT8 || ids == DataType::INT16 || ids == DataType::UINT16 ||
           ids == DataType::INT32;
  };
  LongType historyLength = 0;
  LongType rowBound = rows(d);
  if (hasHistory(d)) {
    if (!narrowIds(d.tokenFilter.historyType)) return false;
    const auto& shape = d.slot.inputs.at(static_cast<size_t>(d.tokenFilter.historyIdx)).shape;
    historyLength = shape.empty() ? 1 : shape.back();
  }
  if (sampler(d) && d.tokenSampler.storedRows) {
    // The stored-rows readers hold their Philox stream rows (rowBase + 0 .. n - 1: n the rows, or K + 1 for
    // speculative_verify) in the INDEX domain, and speculative_verify its draft ids -- data, like a history's: an id
    // type beyond 32 signed bits keeps the INT64 domain (an id >= 2^31 would read negative there, an ended proposal
    // instead of a rejected round).
    const auto& c = d.tokenSampler;
    LongType streamRows = rows(d);
    if (expansion(d) == TokenSamplerExpansion::SPECULATIVE_VERIFY) {
      if (!narrowIds(d.slot.inputs.at(static_cast<size_t>(c.draftTokenIdsIdx)).type)) return false;
      streamRows = d.slot.inputs.at(static_cast<size_t>(c.logitsIdx)).shape.at(1);
    }
    if (c.rowBase < 0 || streamRows > std::numeric_limits<LongType>::max() - c.rowBase) return false;
    rowBound = std::max<LongType>(rowBound, c.rowBase + streamRows);
  }
  return tokenKeysOnNarrowPositionCarrier(vocab(d), rowBound, sequence(d), historyLength);
}
// The whole-space INDEX domain's type: INT32 on a lane that rests positions on its narrow carrier
// (LaneTableTraits::positionsOnNarrowCarrier) when tokenIndexCarrierProof holds, INT64 otherwise. No INT64 value is
// converted onto the narrow domain outside that proof.
inline DataType wholeSpaceIndexType(const RowDispatch& d, bool positionsOnNarrowCarrier) {
  return positionsOnNarrowCarrier && tokenIndexCarrierProof(d) ? DataType::INT32 : DataType::INT64;
}
inline int stateIndex(const RowDispatch& d, RuntimeStateContent content) {
  for (size_t i = 0; i < d.runtimeState.size(); ++i)
    if (runtimeStateContent(d, i) == content) return static_cast<int>(i);
  return -1;
}
inline ExprGraph wordGraph(int word) {
  ExprGraph g;
  const Expr value = word == 0 ? g.input(0) : g.binary(ExprOp::SHR, g.input(0), g.c(32));
  g.setRoot(g.binary(ExprOp::BIT_AND, value, g.c(4294967295.0)));
  return g;
}
// The graphs admitTokenStage asks beyond admitTokenProgram's: the draw row's two exact words (the Philox counter's
// row, split by wordGraph on the INT64 index domain), 1 input each, not boolean (`what` is informational: admission
// states these refusals bare). The per-call seed needs none: STEP_SEED is staged as its two UINT32 words
// (RowDispatchRuntimeState.cpp scalarBytes), read as they are on the WORD domain.
inline std::vector<TokenProgramCheck> tokenStageExtraChecks(const RowDispatch& d) {
  std::vector<TokenProgramCheck> checks;
  if (!drawsFromSeed(d)) return checks;
  checks.push_back({TokenDomainKind::INDEX, "row word", wordGraph(0), 1, false});
  checks.push_back({TokenDomainKind::INDEX, "row word", wordGraph(1), 1, false});
  return checks;
}
// Every graph a stage's admission asks, in ask order: admitTokenProgram's, then the extra ones. Empty for
// the raw copy stage (part 0, no formula) and, with the reason in `rejection`, for a row with no program.
// Whether the lane runs the stage at all (a whole-space lane, no index bridge, the filter's per-lane
// predicate scope) is not a graph and stays admission's.
inline std::vector<TokenProgramCheck> tokenStageChecks(const RowDispatch& d, const KernelStage& stage,
                                                       std::string& rejection) {
  rejection.clear();
  if (stage.part == 0) return std::vector<TokenProgramCheck>();
  std::vector<TokenProgramCheck> checks =
      tokenProgramChecks(expansion(d), mode(d), d.storage, d.compute, vocab(d), stage.lanes, stopIds(d),
                         stopSearch(d), stopCapacity(d), hasMask(d), hasHistory(d), historyCapacity(d), rejection);
  if (!rejection.empty()) return checks;
  for (TokenProgramCheck& extra : tokenStageExtraChecks(d)) checks.push_back(std::move(extra));
  return checks;
}
inline KernelStages stagesOf(const RowDispatch& d, const LaneTableTraits& traits) {
  KernelStages result;
  if (traits.wholeSpace) {
    // A whole-space lane holds the program as whole values (TokenTensorPrograms.h): one stage, `rows` rows of one
    // program that writes the whole output (a filter's leading sequence positions included), and no scratch.
    result.stages.push_back(KernelStage{1, -1, rows(d), 0, {}});
    return result;
  }
  if (!sampler(d) && d.tokenFilter.seqLen > 1) {
    // Preserve every leading sequence position verbatim. The row program
    // then overwrites only the last position, as the native filter does.
    result.stages.push_back(KernelStage{0, -1, d.slot.outputs[0].elements(), 0, {}});
  }
  std::vector<int> scratch;
  if (!sampler(d) && d.tokenFilter.hasHistory) {
    const LongType r = rows(d), v = vocab(d);
    if (r < 0 || v <= 0 || r > std::numeric_limits<LongType>::max() / v / sizeof(int32_t)) {
      result.rejection = "token counts scratch geometry/bytes exceed INT64";
      return result;
    }
    result.scratch.push_back(KernelScratch{r * v, DataType::INT32});
    scratch.push_back(0);
  }
  result.stages.push_back(KernelStage{1, -1, rows(d), width(d, traits), scratch});
  result.staged = result.stages.size() > 1;
  return result;
}
}

inline KernelStages familyStages(FamilyTag<RowProgramKind::TOKEN_SAMPLER>, const RowDispatch& d,
                                  const LaneTableTraits& traits) { return token_stage::stagesOf(d, traits); }
inline KernelStages familyStages(FamilyTag<RowProgramKind::TOKEN_FILTER>, const RowDispatch& d,
                                  const LaneTableTraits& traits) { return token_stage::stagesOf(d, traits); }

template <RowProgramKind K, typename Lane>
RouteVerdict admitTokenStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                            const KernelStage& stage) {
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (LaneWholeSpace<Lane>::value && carried::HasTensorizedCarriedRegion<Lane>::value) {
    // The whole-tensor token program (TokenTensorPrograms.h): the lane's tensorized carried region, its ordered sorts
    // and its serial scan stand where the per-row stream schedule and the scalar index bridge would.
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("token program admission: the program-primitive table states no answer for this dispatch");
    return admitTokenTensorStage(lane, tables, d, stage, answer.tokens);
  } else if constexpr (LaneWholeSpace<Lane>::value) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("token program admission: the program-primitive table admits a whole-space lane that declares no "
                      "tensorized carried region");
    return std::string(rowProgramKindName(K)) +
           " on a whole-space lane runs as whole tensors and needs the lane's tensorized carried region, which this "
           "lane does not declare";
  } else if constexpr (!LaneIndexBridge<Lane>::available) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("token program admission: the program-primitive table admits a lane without a per-row stream "
                      "schedule and exact scalar index/value bridges");
    return std::string(rowProgramKindName(K)) + " requires a per-row stream schedule with exact scalar index/value bridges";
  } else {
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("token program admission: the program-primitive table states no answer for this dispatch");
    if (stage.part == 0) return "";  // raw storage-preserving copy, no formula
    if (token_stage::storesPerLane(d)) {
      const auto why = tables.tensors.predicateRejection(PredicateScope::PER_LANE);
      if (!why.empty()) return why;
    }
    TokenAdmissionLanes<Lane> domains{lane, lane, lane, lane, [&](TokenDomainKind domain) -> RouteVerdict {
      const auto types = token_stage::domainTypes(d, stage, domain, DataType::INT64);
      const auto& device = row_dispatch::admissionDevice(d);
      if (!device.computesIn(types.compute))
        return RouteVerdict::decline(
            RouteCause::DEVICE_LIMIT,
            "token program device lacks " + DataTypeUtils::asString(types.compute) + " arithmetic");
      return bindLaneTypes(lane, types);
    }};
    RouteVerdict why = admitTokenProgram(domains, tables, answer.tokens, token_stage::expansion(d), token_stage::mode(d), d.storage,
        d.compute, token_stage::vocab(d), stage.lanes, token_stage::stopIds(d), token_stage::stopSearch(d),
        token_stage::stopCapacity(d), token_stage::hasMask(d), token_stage::hasHistory(d),
        token_stage::historyCapacity(d));
    if (why.empty()) {
      // The per-call seed is split into exact words, never projected from a
      // context root. These graphs are part of the same typed admission contract.
      const std::vector<TokenProgramCheck> extra = token_stage::tokenStageExtraChecks(d);
      bool bound = false;
      TokenDomainKind current = TokenDomainKind::ACC;
      for (const TokenProgramCheck& check : extra) {
        if (!why.empty()) break;
        if (!bound || current != check.domain) {
          why = bindLaneTypes(lane, token_stage::domainTypes(d, stage, check.domain, DataType::INT64));
          if (!why.empty()) break;
          bound = true;
          current = check.domain;
        }
        why = kernel_templates::admitGraph(lane, tables.exprs, check.graph, check.inputs, check.predicate);
      }
    }
    const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    return why.empty() ? restore : why;
  }
}
template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::TOKEN_SAMPLER>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return admitTokenStage<RowProgramKind::TOKEN_SAMPLER>(lane, tables, d, stages.stages.at(s));
}
template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::TOKEN_FILTER>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  return admitTokenStage<RowProgramKind::TOKEN_FILTER>(lane, tables, d, stages.stages.at(s));
}

template <typename Lane>
void emitTokenStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                     const KernelStage& stage, DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value && carried::HasTensorizedCarriedRegion<Lane>::value) {
    emitTokenTensorStage(lane, tables, d, stage, io, epilogue);
  } else if constexpr (LaneWholeSpace<Lane>::value || !LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("token program reached a lane without its admitted per-row storage/index interface");
  } else {
    using Value = typename Lane::Value;
    using Index = typename Lane::Index;
    using Gate = TokenGate<Value>;
    const bool sample = token_stage::sampler(d);
    const int logits = token_stage::logits(d);
    const auto& shape = d.slot.inputs.at(static_cast<size_t>(logits)).shape;
    if (stage.part == 0) {
      row_dispatch::storeMemberRegion(stage, io, [&]() {
        const auto coords = row_dispatch::coordinatesOf(shape, io.row(), 'c', io);
        io.write(0, coords, io.read(logits, coords));
      }, epilogue);
      return;
    }
    const auto domain = [&](TokenDomainKind kind) {
      return TokenDomain<Lane>{{lane, tables}, [&, kind]() {
        const RouteVerdict why = bindLaneTypes(lane, token_stage::domainTypes(d, stage, kind, DataType::INT64));
        if (!why.empty()) THROW_EXCEPTION(why.c_str());
      }};
    };
    TokenDomains<Lane> domains{domain(TokenDomainKind::ACC), domain(TokenDomainKind::KEY),
                              domain(TokenDomainKind::WORD), domain(TokenDomainKind::INDEX),
                              d.storage, d.compute, DataType::INT64, stage.lanes, token_stage::vocab(d),
                              sample ? d.tokenSampler.hasMask : d.tokenFilter.hasMask};
    auto& acc = domains.acc;
    auto& ix = domains.index;
    auto& word = domains.word;
    const LongType vocab = domains.vocab;
    const Index row = io.row();
    const auto logitsAt = [&](Index column) {
      const Index flat = io.add(io.multiply(io.add(io.multiply(row, io.constant(token_stage::sequence(d))),
                               io.constant(token_stage::sequence(d) - 1)), io.constant(vocab)), column);
      return row_dispatch::coordinatesOf(shape, flat, 'c', io);
    };
    lane.bindStream(kTokenLogitsStream, [&](Index column, char) {
      return io.read(logits, logitsAt(row_dispatch::clampBelow(column, vocab, io)));
    });
    if (domains.hasMask) {
      const int mask = sample ? d.tokenSampler.maskIdx : d.tokenFilter.maskIdx;
      const auto maskShape = d.slot.inputs.at(static_cast<size_t>(mask)).shape;
      lane.bindStream(kTokenMaskStream, [&, mask, maskShape](Index at, char) {
        std::vector<Index> coords;
        if (maskShape.size() == 2) coords.push_back(maskShape[0] == 1 ? io.constant(0) : row);
        coords.push_back(at);
        return io.read(mask, coords);
      });
    }
    if (!sample && d.tokenFilter.hasHistory) {
      const auto& c = d.tokenFilter;
      lane.bindStream(kTokenHistoryStream, [&](Index at, char) {
        const auto& hs = d.slot.inputs.at(static_cast<size_t>(c.historyIdx)).shape;
        std::vector<Index> coords;
        if (hs.size() == 2) coords.push_back(c.historyRows == 1 ? io.constant(0) : row);
        if (!hs.empty()) coords.push_back(at);
        return io.read(c.historyIdx, coords);
      });
      lane.bindStream(kTokenCountsStream, [&](Index at, char) {
        return LaneComputedScratch<Lane>::loadAt(lane, io.scratchBase, io.add(io.multiply(row, io.constant(vocab)), at));
      });
    }
    const auto scalar = [&](RuntimeStateContent content) {
      const int index = token_stage::stateIndex(d, content);
      if (index < 0) THROW_EXCEPTION("token program has no centrally declared runtime operand for this content");
      return io.read(static_cast<int>(d.slot.inputs.size()) + index, {io.constant(0)});
    };
    // The per-call seed's two words: STEP_SEED is staged as UINT32 [2], lo then hi (RowDispatchRuntimeState.cpp
    // scalarBytes: the seed's own little-endian bytes, so word 0 / word 1 are bit-identical to wordGraph(0) /
    // wordGraph(1) of the INT64 seed for every INT64 value, and to native's Philox key words), read on the WORD domain
    // as the generator's words are.
    const auto seedWords = [&]() {
      const int index = token_stage::stateIndex(d, RuntimeStateContent::STEP_SEED);
      if (index < 0) THROW_EXCEPTION("token program has no centrally declared STEP_SEED operand");
      word();
      const int operand = static_cast<int>(d.slot.inputs.size()) + index;
      return std::make_pair(io.read(operand, {io.constant(0)}), io.read(operand, {io.constant(1)}));
    };
    TokenStops<Value> stops;
    stops.ids = token_stage::stopIds(d);
    const int minimum = sample ? d.tokenSampler.minNewTokens : d.tokenFilter.minNewTokens;
    stops.idsGate = Gate::fixed(false);
    if (!stops.ids.empty() && minimum > 0) {
      const auto offset = ix.widen(scalar(RuntimeStateContent::GENERATED_OFFSET), DataType::INT32);
      stops.idsGate = Gate::runtime(ix.map(tokenBelowGraph(), {offset, ix.fill({1}, minimum)}, {1}));
      stops.idsGateW = ix.broadcast(stops.idsGate.value, {stage.lanes});
      stops.hasIdsGateW = true;
    }
    const auto draw = [&]() {
      TokenDraw<Value> result;
      ix();
      const Value rowValue = LaneIndexBridge<Lane>::value(lane, row);
      result.rowLo = word.narrow(ix.map(token_stage::wordGraph(0), {rowValue}, {1}), DataType::UINT32, DataType::INT64);
      result.rowHi = word.narrow(ix.map(token_stage::wordGraph(1), {rowValue}, {1}), DataType::UINT32, DataType::INT64);
      const auto source = sample ? d.tokenSampler.seedSource : d.tokenFilter.seedSource;
      if (source == TokenSamplerSeedSource::FIXED) {
        const auto words = seedWords();
        result.rootLo = words.first;
        result.rootHi = words.second;
      } else {
        const int state = token_stage::stateIndex(d, RuntimeStateContent::GENERATOR);
        if (state < 0) THROW_EXCEPTION("token context draw has no GENERATOR runtime operand");
        std::vector<Value> words;
        for (int i = 0; i < 4; ++i)
          words.push_back(io.read(static_cast<int>(d.slot.inputs.size()) + state, {io.constant(i)}));
        std::vector<uint8_t> boolean;
        const auto roots = word.mapAll(tokenContextRootGraph(), words, {1}, boolean);
        result.rootLo = roots.at(0); result.rootHi = roots.at(1);
      }
      return result;
    };
    const auto tokenParam = [&](int k) {
      const int index = token_stage::stateIndex(d, RuntimeStateContent::TOKEN_PARAMS);
      if (index < 0) THROW_EXCEPTION("token program has no centrally declared TOKEN_PARAMS operand");
      acc();
      return io.read(static_cast<int>(d.slot.inputs.size()) + index, {io.constant(k)});
    };
    if (sample) {
      const auto& c = d.tokenSampler;
      const bool distribution = c.row != nullptr &&
                                c.row->tokenSamplerExpansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES;
      const bool rowSample = c.row != nullptr &&
                             c.row->tokenSamplerExpansion == TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE;
      const bool verify = c.row != nullptr &&
                          c.row->tokenSamplerExpansion == TokenSamplerExpansion::SPECULATIVE_VERIFY;
      TokenSamplerParams<Value> params;
      params.stops = stops;
      if (c.mode == TokenSamplerMode::SAMPLE) {
        params.invTemperature = tokenParam(0);
        params.topK = tokenParam(1);
        params.topP = tokenParam(2);
        params.topKActive = Gate::fixed(c.topK > 0 && c.topK < vocab);
        params.topPActive = Gate::fixed(c.topP > 0 && c.topP < 1);
        // The distribution row draws nothing: its uniforms belong to the sampling
        // ops that consume its stored rows (ADR-0188).
        if (!distribution) params.draw = draw();
      }
      if (rowSample) {
        // ADR-0188 decision 3: the index-order inverse CDF over the caller's stored
        // probability row. The draw's stream row is firstRow + this row (the
        // contract's ROW_BASE IArg carries firstRow); the root seed is the live
        // STEP_SEED operand the dispatcher wires from the ROOT_SEED IArg.
        auto staged = [&](const token_programs::Affine<Value>& at, LongType width) {
          return token_programs::chunkAt(domains, params.stops, at, width, false);  // weights: no NaN-as-mask rule
        };
        auto rowDraw = [&]() {
          TokenDraw<Value> result;
          ix();
          const Value rowValue =
              ix.map(tokenAddGraph(), {LaneIndexBridge<Lane>::value(lane, row), ix.fill({1}, (double)c.rowBase)}, {1});
          result.rowLo = word.narrow(ix.map(token_stage::wordGraph(0), {rowValue}, {1}), DataType::UINT32, DataType::INT64);
          result.rowHi = word.narrow(ix.map(token_stage::wordGraph(1), {rowValue}, {1}), DataType::UINT32, DataType::INT64);
          const auto words = seedWords();
          result.rootLo = words.first;
          result.rootHi = words.second;
          return result;
        };
        // The staged chunker as the declared std::function: built explicitly,
        // so the callable-to-std::function conversion is not part of overload
        // resolution for the call itself.
        const std::function<token_programs::TokenChunk<Lane>(const token_programs::Affine<Value>&, LongType)>
            stagedFn = staged;
        const Value token = emitProbabilityRowSampleProgram(domains, rowDraw(), stagedFn);
        row_dispatch::storeMemberRegion(stage, io, [&]() {
          const auto target = d.slot.outputs[0].type;
          ix();
          const auto value = ix.narrow(token, target, DataType::INT64);
          io.write(0, row_dispatch::coordinatesOf(d.slot.outputs[0].shape, row, 'c', io), value);
        }, epilogue);
      } else if (verify) {
        // ADR-0188 decision 3: ONE invocation verifies the whole [1, K+1, V]
        // block. The three TAKE streams bind the block's flat coordinates
        // (rows = 1, so a row-relative position IS the flat offset); the
        // uniforms are the capacity window's Philox rows (rowBase + r per
        // round, the root from the live STEP_SEED operand); both outputs are
        // written: tokens [1, K+1] INT64 per round plus the emitted token at
        // numAcc, and accepted [1] INT64 once after the loop.
        const auto& idsShape = d.slot.inputs.at(static_cast<size_t>(c.draftTokenIdsIdx)).shape;
        // K from targetProbs [1, K+1, V] (the contract fixed its rank); the ids may be any rank of K elements.
        const LongType specLen = d.slot.inputs.at(static_cast<size_t>(c.logitsIdx)).shape.at(1) - 1;
        lane.bindStream(kTokenVerifyIdsStream, [&](Index at, char) {
          return io.read(c.draftTokenIdsIdx, row_dispatch::coordinatesOf(idsShape, at, 'c', io));
        });
        const auto& targetShape = d.slot.inputs.at(static_cast<size_t>(c.logitsIdx)).shape;
        lane.bindStream(kTokenVerifyTargetStream, [&](Index at, char) {
          return io.read(c.logitsIdx, row_dispatch::coordinatesOf(targetShape, at, 'c', io));
        });
        if (c.hasDraftProbs) {
          const auto& draftShape = d.slot.inputs.at(static_cast<size_t>(c.draftProbsIdx)).shape;
          lane.bindStream(kTokenVerifyDraftStream, [&](Index at, char) {
            return io.read(c.draftProbsIdx, row_dispatch::coordinatesOf(draftShape, at, 'c', io));
          });
        }
        auto verifyDraw = [&](const Value& streamRow) {
          TokenDraw<Value> result;
          ix();
          result.rowLo = word.narrow(ix.map(token_stage::wordGraph(0), {streamRow}, {1}), DataType::UINT32, DataType::INT64);
          result.rowHi = word.narrow(ix.map(token_stage::wordGraph(1), {streamRow}, {1}), DataType::UINT32, DataType::INT64);
          const auto words = seedWords();
          result.rootLo = words.first;
          result.rootHi = words.second;
          return result;
        };
        const auto& tokensShape = d.slot.outputs.at(0).shape;
        const auto storeToken = [&](const Value& position, const Value& value) {
          ix();
          const auto narrowed = ix.narrow(value, d.slot.outputs[0].type, DataType::INT64);
          const Index at = LaneComputedScratch<Lane>::address(lane, position);
          // rows == 1 (the verify contract): the row's own linear base is 0, so
          // the round's flat offset IS the token's linear position in the
          // [1, K+1] output; coordinatesOf decomposes it per rank.
          io.write(0, row_dispatch::coordinatesOf(tokensShape, at, 'c', io), narrowed);
        };
        const auto& acceptedShape = d.slot.outputs.at(1).shape;
        const auto storeAccepted = [&](const Value& numAcc) {
          ix();
          const auto narrowed = ix.narrow(numAcc, d.slot.outputs[1].type, DataType::INT64);
          io.write(1, row_dispatch::coordinatesOf(acceptedShape, row, 'c', io), narrowed);
        };
        emitSpeculativeVerifyProgram(domains, specLen, c.rowBase, c.hasDraftProbs,
                                     d.slot.inputs.at(static_cast<size_t>(c.draftTokenIdsIdx)).type, verifyDraw,
                                     storeToken, storeAccepted);
        if (epilogue) epilogue();
      } else if (distribution) {
        // ADR-0188: the shared distribution phases end in a per-column store of
        // kept * weight / mass (or the greedy one-hot) into the [rows, vocab]
        // FLOAT32 output slot, column `position` of this row's output.
        const TokenStore<Value> store = [&](int, const Value& position, const Value& value,
                                           const Value& mask, LongType) {
          ix();
          ix.when(mask, {}, [&](const std::vector<Value>&, const Value&) {
            const Index at = LaneComputedScratch<Lane>::address(lane, position);
            // The [rows, vocab] output's flat offset: this row's base (row *
            // vocab) plus the column, decomposed per rank by coordinatesOf.
            const Index linear = io.add(io.multiply(row, io.constant(static_cast<LongType>(c.vocabSize))), at);
            io.write(0, row_dispatch::coordinatesOf(d.slot.outputs[0].shape, linear, 'c', io), value);
            return std::vector<Value>{};
          }, PredicateScope::PER_LANE);
        };
        auto staged = [&](const token_programs::Affine<Value>& at, LongType width) {
          return token_programs::chunkAt(domains, params.stops, at, width, true);
        };
        // The staged chunker as the declared std::function (see the row-sample
        // arm's note above): built explicitly, outside overload resolution.
        const std::function<token_programs::TokenChunk<Lane>(const token_programs::Affine<Value>&, LongType)>
            stagedFn = staged;
        emitTokenSampleProbabilitiesProgram(domains, c.mode, params, stagedFn, store);
        if (epilogue) epilogue();
      } else {
        const auto result = emitTokenSampleProgram(domains, c.mode, params);
        row_dispatch::storeMemberRegion(stage, io, [&]() {
          const auto target = d.slot.outputs[0].type;
          ix();
          const auto value = ix.narrow(result.token, target, DataType::INT64);
          io.write(0, row_dispatch::coordinatesOf(d.slot.outputs[0].shape, row, 'c', io), value);
        }, epilogue);
      }
    } else {
      const auto& c = d.tokenFilter;
      TokenFilterParams<Value> params;
      params.stops = stops;
      const bool penaltiesParams = c.kind == TokenSamplerExpansion::PENALTIES && (c.penaltiesActive || c.minPActive);
      params.penalties = Gate::fixed(c.penaltiesActive);
      params.repetition = penaltiesParams ? tokenParam(0) : acc.fill({1}, c.repetitionPenalty);
      params.frequency = penaltiesParams ? tokenParam(1) : acc.fill({1}, c.frequencyPenalty);
      params.presence = penaltiesParams ? tokenParam(2) : acc.fill({1}, c.presencePenalty);
      params.minP = Gate::fixed(c.minPActive);
      params.logMinP = penaltiesParams ? tokenParam(3) : acc.fill({1}, c.logMinP);
      params.typicalP = Gate::fixed(c.typicalPActive);
      params.typicalTarget =
          (c.kind == TokenSamplerExpansion::TYPICAL_P && c.typicalPActive) ? tokenParam(0) : acc.fill({1}, c.typicalP);
      params.xtc = Gate::fixed(c.xtcActive);
      params.xtcProbability =
          (c.kind == TokenSamplerExpansion::XTC && c.xtcActive) ? tokenParam(0) : acc.fill({1}, c.xtcProbability);
      params.xtcThreshold =
          (c.kind == TokenSamplerExpansion::XTC && c.xtcActive) ? tokenParam(1) : acc.fill({1}, c.xtcThreshold);
      params.hasHistory = c.hasHistory && c.historyLength > 0; params.historyType = c.historyType;
      params.historyCapacity = c.historyLength; params.historyLength = ix.fill({1}, c.historyLength);
      params.countsReset = Gate::fixed(params.hasHistory);
      if (c.xtcActive) params.draw = draw();
      const TokenStore<Value> store = [&](int stream, const Value& position, const Value& value,
                                         const Value& mask, LongType) {
        ix();
        // This is explicitly PER_LANE, not a row-uniform WHEN. No store can escape
        // the logical vocabulary/history bound or owner-computes histogram.
        ix.when(mask, {}, [&](const std::vector<Value>&, const Value&) {
          const Index at = LaneComputedScratch<Lane>::address(lane, position);
          if (stream == kTokenCountsStream)
            LaneComputedScratch<Lane>::storeAt(lane, io.scratchBase, io.add(io.multiply(row, io.constant(vocab)), at), value);
          else io.write(0, logitsAt(at), value);
          return std::vector<Value>{};
        }, PredicateScope::PER_LANE);
      };
      emitTokenFilterProgram(domains, c.kind, params, store);
      if (epilogue) epilogue();
    }
    const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
  }
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::TOKEN_SAMPLER>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) { emitTokenStage(lane, tables, d, stages.stages.at(s), io, epilogue); }
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::TOKEN_FILTER>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) { emitTokenStage(lane, tables, d, stages.stages.at(s), io, epilogue); }

}  // namespace kernelspec
}  // namespace sd

// The whole-space lane's token program: admitTokenTensorStage / emitTokenTensorStage, reached above by argument-
// dependent lookup. Included after the namespaces close, at global scope, like every hook header.
#include <graph/kernelspec/TokenTensorPrograms.h>
#endif
