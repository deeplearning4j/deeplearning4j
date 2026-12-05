/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_SCAN_TEMPLATES_H
#define LIBND4J_KERNELSPEC_SCAN_TEMPLATES_H
#include <graph/kernelspec/RecurrentScanContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <array/DataType.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

// Lowering is derived from the KernelSpec, never redeclared per backend. This
// header holds the shared RECURRENT_SCAN lowering (mamba2_ssm,
// gated_delta_rule[_with_prefix], rwkv_wkv6/7): emitRecurrentScanProgram and
// the operand / graph-use tables its admission walks.
//
// The prefix-scan family (cumsum/cumprod/cumsum_bp/cumprod_bp) lowers through
// ScanStageHooks.h: scan_stage::planOf schedules the stages ScanBlock.h
// documents at the geometry kernelspec::resolveScanBlock derives -- the same
// deriveScanBlock native CUDA's prefixScanLaunch uses (INC-b74c4b64e8f9).

namespace sd { namespace kernelspec {

// ─────────────────────────────────────────────────────────────────────────
//  RECURRENT_SCAN  (mamba2_ssm, gated_delta_rule[_with_prefix], rwkv_wkv6/7)
// ─────────────────────────────────────────────────────────────────────────
//
// RecurrentScanContract.h's algorithm, once, for every lane. One invocation
// owns one column c of one (batch, head) [R, C] state tile: every program's
// update and both of its folds over r read column c alone, so the column's R
// state values are the invocation's carried region, kept in the program's
// compute type across the whole T loop (never re-read from a buffer), and
// rounded to storage only where native writes T: y, every qualifying prefix
// checkpoint, and the final stateOut.
//
// Every value comes from the program's ExprGraph pieces; this function only
// orders them, binds their documented INPUT(i) operands and folds over r in
// the program's reduceOrder:
//   LINEAR                    acc = start; acc = merge(acc, term(r)), r ascending
//   PAIRWISE_BINARY_COUNTER   gatedDeltaReproducibleDot's halving: adjacent
//                             pairs merge, an odd survivor carries unpaired
// then finalize(acc, R). With an actual length, the state update holds only
// while live(t, actualLen); y is still written for every t, and a prefix
// checkpoint is stored for t when live(t + 1, actualLen).
//
// The Region (CarriedStageHooks.h's CarriedRegion is the dispatcher's; its TensorizedRegion is a whole-space lane's):
//   typename Region::Value              one type for positions and values
//   static constexpr bool tensorized    false: one invocation's scalars; true: every invocation's tensors (below)
//   Value index(LongType v);  Value add / div / rem(Value, Value);  Value scale(Value, LongType)
//                                       position arithmetic
//   Value load(int input, const std::vector<Value>& coords)
//                                       an operand element, widened to compute
//   void store(int output, const std::vector<Value>& coords, const Value& v)
//                                       narrowed to that output's storage (a tensorized Region stores a whole output)
//   Value constant(double v);  Value apply(const ExprGraph&, const std::vector<Value>&)
//   Value select(const Value& mask, const Value& a, const Value& b)
//                                       the compute domain
//   Value gateLoad(int input, const std::vector<Value>& coords);  Value gateConstant(double v)
//   Value gate(const ExprGraph&, const std::vector<Value>&)
//                                       the integral position domain
//   std::vector<Value> loop(LongType rounds, std::vector<Value> carried,
//       const std::function<std::vector<Value>(const Value& round, const std::vector<Value>&)>& body,
//       LongType weight)                `round` is a position; `weight` the body copies a round traces
//   void when(const Value& condition, const std::function<void()>& body)
//                                       streamed Regions only
//   void storeInput(int input, const std::vector<Value>& coords, const Value& v)
//                                       streamed Regions only: narrowed to that in-place-written input's storage
// A tensorized Region adds (CarriedStageHooks.h's TensorizedRegion documents each):
//   Value coordinate(size_t axis)       the axis coordinate over its iteration domain
//   Value fullOutput(int output, double v)
//                                       an output-shaped tensor of `v`, in the output's storage type
//   Value scatterOutput(int output, const Value& base, coords, const Value& updates)
//   Value scatterOutputWhere(int output, const Value& base, coords, const Value& updates, const Value& mask)
//                                       base with `updates` written (where `mask` holds) at the unique `coords`

// The kernel operand each RecurrentScanContract source names (-1: absent),
// and the rank its coordinates are chosen by.
struct RecurrentScanOperands {
  int decay = -1, decayScale = -1, row = -1, col = -1, outWeight = -1, beta = -1, skip = -1;
  int stateIn = -1, actualLen = -1, stateFeed = -1, secondRow = -1, outputBonus = -1;
  int commitFlag = -1;  // gated_delta_rule's in-place commit flag (iArg 0 == 1): stateIn is then written
  int decayRank = 0, rowRank = 0, colRank = 0, outWeightRank = 0;
  int output = -1, stateOut = -1, prefix = -1;
  int outputRank = 0;
  LongType prefixCapacity = 0;  // the prefix output's leading extent
};

// One ExprGraph evaluation emitRecurrentScanProgram makes, with the INPUT
// count it binds. Admission walks exactly this list.
struct RecurrentScanGraphUse {
  const ExprGraph* graph = nullptr;
  int inputs = 0;
  bool gate = false;       // the integral position domain
  bool predicate = false;  // a boolean value
  const char* what = "";
};

inline std::vector<RecurrentScanGraphUse> recurrentScanGraphUses(const RecurrentScanProgram& p,
                                                                 const RecurrentScanOperands& o) {
  std::vector<RecurrentScanGraphUse> uses;
  const auto use = [&](const ExprGraph& graph, int inputs, const char* what) {
    uses.push_back(RecurrentScanGraphUse{&graph, inputs, false, false, what});
  };
  use(p.decay, p.hasDecayScale ? 2 : 1, "decay");
  use(p.rowVec, p.hasRowScale ? 2 : 1, "rowVec");
  if (p.hasPreReduce) {
    use(p.preReduce.map, 2, "preReduce map");
    use(p.preReduce.finalize, 2, "preReduce finalize");
  }
  if (p.hasStateFeedReduce) {
    use(p.stateFeedWeight, 1, "stateFeedWeight");
    use(p.stateFeedReduce.map, 2, "stateFeedReduce map");
    use(p.stateFeedReduce.finalize, 2, "stateFeedReduce finalize");
  }
  use(p.colVec, 1 + (p.hasPreReduce ? 1 : 0) + (p.decayPerRow ? 0 : 1) + (p.hasBeta ? 1 : 0), "colVec");
  if (p.hasSecondUpdateTerm) use(p.secondRowVec, 1, "secondRowVec");
  use(p.update, p.hasSecondUpdateTerm ? 6 : 4, "update");
  use(p.outWeight, 1, "outWeight");
  if (p.hasOutputBonus) use(p.outputBonusWeight, 1, "outputBonusWeight");
  use(p.outReduce.map, p.hasOutputBonus ? 5 : 2, "outReduce map");
  use(p.outReduce.finalize, 2, "outReduce finalize");
  if (p.hasSkip && o.skip >= 0) use(p.skip, 2, "skip");
  use(p.merge, 2, "merge");
  if (o.actualLen >= 0) {
    uses.push_back(RecurrentScanGraphUse{&p.live, 2, true, true, "live"});
    uses.push_back(RecurrentScanGraphUse{&p.advance, 1, true, false, "advance"});
  }
  if (o.commitFlag >= 0) uses.push_back(RecurrentScanGraphUse{&p.commit, 1, true, true, "commit"});
  return uses;
}

// Why the operands cannot carry `p`, or empty.
inline std::string recurrentScanOperandReason(const RecurrentScanProgram& p, const RecurrentScanContract& c,
                                              const RecurrentScanOperands& o) {
  if (o.decay < 0 || o.row < 0 || o.col < 0 || o.outWeight < 0) return "a recurrent-scan data operand is not a kernel input";
  if (o.output < 0 || o.stateOut < 0) return "y and stateOut are not both kernel outputs";
  if ((p.hasDecayScale || p.hasRowScale) && o.decayScale < 0) return "the decay scale is not a kernel input";
  if (p.hasBeta && o.beta < 0) return "beta is not a kernel input";
  if (p.hasStateFeedReduce && o.stateFeed < 0) return "the state-feed weight is not a kernel input";
  if (p.hasSecondUpdateTerm && o.secondRow < 0) return "the second update row is not a kernel input";
  if (p.hasOutputBonus && o.outputBonus < 0) return "the output bonus is not a kernel input";
  if (p.hasPrefix && (o.prefix < 0 || o.actualLen < 0)) return "a prefix checkpoint needs its output and actualLen";
  if (c.hasCommitFlag && (o.commitFlag < 0 || o.stateIn < 0))
    return "the in-place commit form needs its flag and stateIn as kernel inputs";
  if (o.prefix >= 0 && o.prefixCapacity < c.seqLen) return "the prefix output holds fewer than seqLen checkpoints";
  if (p.decayPerRow ? o.decayRank != 4 : (o.decayRank != 1 && o.decayRank != 3))
    return "the decay operand's rank does not match the program's decay granularity";
  if ((o.rowRank != 3 && o.rowRank != 4) || (o.outWeightRank != 3 && o.outWeightRank != 4))
    return "a per-row operand is neither [B, L, R] nor [B, L, H, R]";
  if ((o.colRank != 3 && o.colRank != 4) || o.outputRank != o.colRank)
    return "the column operand and y are neither both [B, L, H*C] nor both [B, L, H, C]";
  if ((o.rowRank == 3 || o.outWeightRank == 3) && c.qkGroup != 1)
    return "a head-shared [B, L, R] operand cannot be read through grouped heads";
  if (c.r <= 0 || c.c <= 0 || c.heads <= 0 || c.seqLen <= 0) return "the state tile is empty";
  return "";
}

// The tensorized Region (CarriedStageHooks.h's TensorizedRegion, `Region::tensorized`) runs every invocation at once: its
// iteration domain is [batch, qHeads, group, columns], so a coordinate is a tensor of that domain (Region::coordinate),
// the value head h = qHead * group + member needs only a scale and an add (Region::scale, Region::add: no index
// division), and `invocation` is unused. A value is a tensor of the domain, in the same compute type and through the same
// ExprGraphs as one invocation's scalar. What a streamed Region stores per step is a functional loop-carried tensor
// there: y, and the prefix checkpoints, ride the loop tuple behind the state rows (and the counter), each step
// scattering its slice (Region::scatterOutput), the checkpoint step selecting between the new slice and what the tensor
// already holds (Region::scatterOutputWhere) in place of the streamed `when`; stateOut is scattered from the final rows
// and every output is written once, whole, after the loop. Nothing else differs: the operation order, the fold's
// association and the accumulation type are this one function's.
//
// The in-place commit form (o.commitFlag >= 0, gated_delta_rule iArg 0 == 1): where commit(flag) holds the final state
// is also written into stateIn. A streamed Region, after stateOut, has each invocation write its final state rows back
// into the stateIn column it loaded before the loop (Region::storeInput under a `when`), so no invocation reads what
// another writes. A tensorized Region writes the whole stateIn once, after the loop: stateIn <- select(commit, F, L)
// element by element (W, ADR-0141), F the final state rows and L what stateIn holds (Region::heldInput,
// Region::scatterInputWhere), so a flag-0 call rewrites stateIn with its own bits. W depends on the landing order when
// stateIn and stateOut are the same view (native admits it): stateOut must land last. Admission takes the form only on a
// lane whose executor lands written inputs before outputs (LaneTableTraits::writtenInputsBeforeOutputs,
// kernelspec::wholeSpacePublishOrder; CarriedStageHooks.h carried::recurrentScanCommitReason).
template <typename Region>
void emitRecurrentScanProgram(Region& g, const RecurrentScanProgram& p, const RecurrentScanContract& c,
                              const RecurrentScanOperands& o, const typename Region::Index& invocation) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const LongType rows = c.r;
  const LongType group = std::max<LongType>(1, c.qkGroup);
  // The invocation's (batch, value head, query head, column).
  struct Unit {
    Index b, h, hq, col;
  };
  const Unit unit = [&]() -> Unit {
    if constexpr (Region::tensorized) {
      const Index qHead = g.coordinate(1);
      const Index member = g.coordinate(2);
      return Unit{g.coordinate(0), group > 1 ? g.add(g.scale(qHead, group), member) : qHead, qHead, g.coordinate(3)};
    } else {
      const Index col = g.rem(invocation, g.index(c.c));
      const Index bh = g.div(invocation, g.index(c.c));
      const Index h = g.rem(bh, g.index(c.heads));
      return Unit{g.div(bh, g.index(c.heads)), h, group > 1 ? g.div(h, g.index(group)) : h, col};
    }
  }();
  const Index& b = unit.b;
  const Index& h = unit.h;
  const Index& hq = unit.hq;
  const Index& col = unit.col;
  (void)invocation;  // only a streamed Region names its invocation: a tensorized one runs every invocation at once
  const auto at = [&](LongType v) { return g.index(v); };
  const auto perStep = [&](const Index& t) -> Indices { return Indices{b, t, h}; };
  const auto perHeadRow = [&](const Index& t, LongType r) -> Indices { return Indices{b, t, h, at(r)}; };
  const auto alongRow = [&](int rank, const Index& t, LongType r) -> Indices {
    return rank == 3 ? Indices{b, t, at(r)} : Indices{b, t, hq, at(r)};
  };
  const auto alongCol = [&](int rank, const Index& t) -> Indices {
    return rank == 3 ? Indices{b, t, g.add(g.scale(h, c.c), col)} : Indices{b, t, h, col};
  };
  const auto stateAt = [&](LongType r) -> Indices { return Indices{b, h, at(r), col}; };
  const auto decayAt = [&](const Index& t, LongType r) -> Indices {
    if (o.decayRank == 1) return Indices{h};
    if (o.decayRank == 3) return perStep(t);
    return perHeadRow(t, r);
  };
  const auto fold = [&](const ReducePass& pass, const std::function<Values(LongType)>& inputsOf) -> Value {
    Values terms;
    for (LongType r = 0; r < rows; ++r) terms.push_back(g.apply(pass.map, inputsOf(r)));
    Value acc;
    if (p.reduceOrder == RecurrentScanReduceOrder::LINEAR) {
      acc = g.constant(pass.start);
      for (const Value& term : terms) acc = g.apply(p.merge, Values{acc, term});
    } else {
      size_t active = terms.size();
      while (active > 1) {
        const size_t pairs = active / 2;
        for (size_t i = 0; i < pairs; ++i) terms[i] = g.apply(p.merge, Values{terms[2 * i], terms[2 * i + 1]});
        if ((active & 1) != 0) terms[pairs] = terms[active - 1];
        active = pairs + (active & 1);
      }
      acc = terms.at(0);
    }
    return g.apply(pass.finalize, Values{acc, g.constant(static_cast<double>(rows))});
  };

  const bool gated = o.actualLen >= 0;
  Values initial;
  for (LongType r = 0; r < rows; ++r)
    initial.push_back(o.stateIn >= 0 ? g.load(o.stateIn, stateAt(r)) : g.constant(0.0));
  Value length;
  if (gated) {
    length = g.gateLoad(o.actualLen, {});
    initial.push_back(g.gateConstant(0.0));
  }
  // A tensorized Region carries y and the prefix checkpoints behind the state rows and the counter (see the banner).
  [[maybe_unused]] const size_t yAt = initial.size();
  [[maybe_unused]] size_t prefixAt = 0;
  if constexpr (Region::tensorized) {
    initial.push_back(g.fullOutput(o.output, 0.0));
    if (o.prefix >= 0) {
      prefixAt = initial.size();
      initial.push_back(g.fullOutput(o.prefix, 0.0));
    }
  }

  // One round holds the row-unrolled body once: a lane that traces its loop (Region::loop) weighs it by the rows.
  const Values last = g.loop(c.seqLen, initial, [&](const Index& t, const Values& carried) -> Values {
    const Values pre(carried.begin(), carried.begin() + static_cast<std::ptrdiff_t>(rows));
    const Value scale = o.decayScale >= 0 ? g.load(o.decayScale, perStep(t)) : Value();
    const auto decayOf = [&](LongType r) {
      Values inputs{g.load(o.decay, decayAt(t, r))};
      if (p.hasDecayScale) inputs.push_back(scale);
      return g.apply(p.decay, inputs);
    };
    const Value sharedDecay = p.decayPerRow ? Value() : decayOf(0);

    Values rowVec;
    for (LongType r = 0; r < rows; ++r) {
      Values inputs{g.load(o.row, alongRow(o.rowRank, t, r))};
      if (p.hasRowScale) inputs.push_back(scale);
      rowVec.push_back(g.apply(p.rowVec, inputs));
    }
    Value prediction, feed;
    if (p.hasPreReduce)
      prediction = fold(p.preReduce, [&](LongType r) -> Values {
        return Values{rowVec[static_cast<size_t>(r)], pre[static_cast<size_t>(r)]};
      });
    if (p.hasStateFeedReduce)
      feed = fold(p.stateFeedReduce, [&](LongType r) -> Values {
        return Values{g.apply(p.stateFeedWeight, Values{g.load(o.stateFeed, perHeadRow(t, r))}),
                      pre[static_cast<size_t>(r)]};
      });

    const Value x = g.load(o.col, alongCol(o.colRank, t));
    Values colInputs{x};
    if (p.hasPreReduce) colInputs.push_back(prediction);
    if (!p.decayPerRow) colInputs.push_back(sharedDecay);
    if (p.hasBeta) colInputs.push_back(g.load(o.beta, perStep(t)));
    const Value colVec = g.apply(p.colVec, colInputs);

    Values post;
    for (LongType r = 0; r < rows; ++r) {
      Values inputs{p.decayPerRow ? decayOf(r) : sharedDecay, pre[static_cast<size_t>(r)],
                    rowVec[static_cast<size_t>(r)], colVec};
      if (p.hasSecondUpdateTerm) {
        inputs.push_back(g.apply(p.secondRowVec, Values{g.load(o.secondRow, perHeadRow(t, r))}));
        inputs.push_back(feed);
      }
      post.push_back(g.apply(p.update, inputs));
    }

    Value next;
    Value checkpoint;
    if (gated) {
      const Value counter = carried[static_cast<size_t>(rows)];
      const Value live = g.gate(p.live, Values{counter, length});
      for (LongType r = 0; r < rows; ++r)
        post[static_cast<size_t>(r)] = g.select(live, post[static_cast<size_t>(r)], pre[static_cast<size_t>(r)]);
      next = g.gate(p.advance, Values{counter});
      if (o.prefix >= 0) {
        checkpoint = g.gate(p.live, Values{next, length});
        if constexpr (!Region::tensorized)
          g.when(checkpoint, [&]() {
            for (LongType r = 0; r < rows; ++r)
              g.store(o.prefix, Indices{t, b, h, at(r), col}, post[static_cast<size_t>(r)]);
          });
      }
    }

    const Values& used = p.outputReadsPreUpdateState ? pre : post;
    Values outWeight, bonus;
    for (LongType r = 0; r < rows; ++r) {
      outWeight.push_back(g.apply(p.outWeight, Values{g.load(o.outWeight, alongRow(o.outWeightRank, t, r))}));
      if (p.hasOutputBonus)
        bonus.push_back(g.apply(p.outputBonusWeight, Values{g.load(o.outputBonus, Indices{h, at(r)})}));
    }
    Value y = fold(p.outReduce, [&](LongType r) -> Values {
      const size_t i = static_cast<size_t>(r);
      Values inputs{outWeight[i], used[i]};
      if (p.hasOutputBonus) {
        inputs.push_back(bonus[i]);
        inputs.push_back(rowVec[i]);
        inputs.push_back(colVec);
      }
      return inputs;
    });
    if (p.hasSkip && o.skip >= 0) y = g.apply(p.merge, Values{y, g.apply(p.skip, Values{g.load(o.skip, Indices{h}), x})});
    if constexpr (!Region::tensorized) g.store(o.output, alongCol(o.outputRank, t), y);

    Values carriedOut = post;
    if (gated) carriedOut.push_back(next);
    if constexpr (Region::tensorized) {
      carriedOut.push_back(g.scatterOutput(o.output, carried[yAt], alongCol(o.outputRank, t), y));
      if (o.prefix >= 0) {
        // The checkpoint step replaces the slice; every other step leaves the tensor what it held.
        Value checkpoints = carried[prefixAt];
        for (LongType r = 0; r < rows; ++r)
          checkpoints = g.scatterOutputWhere(o.prefix, checkpoints, Indices{t, b, h, at(r), col},
                                             post[static_cast<size_t>(r)], checkpoint);
        carriedOut.push_back(checkpoints);
      }
    }
    return carriedOut;
  }, rows);
  if constexpr (Region::tensorized) {
    Value state = g.fullOutput(o.stateOut, 0.0);
    for (LongType r = 0; r < rows; ++r)
      state = g.scatterOutput(o.stateOut, state, stateAt(r), last[static_cast<size_t>(r)]);
    // The in-place commit (W, see the banner above): the whole stateIn, the final state rows where commit(flag) holds
    // and what stateIn holds elsewhere; stateOut keeps the final state too, as native's CPU helper does.
    if (o.commitFlag >= 0) {
      const Value commit = g.gate(p.commit, Values{g.gateElement(o.commitFlag)});
      Value committed = g.heldInput(o.stateIn);
      for (LongType r = 0; r < rows; ++r)
        committed = g.scatterInputWhere(o.stateIn, committed, stateAt(r), last[static_cast<size_t>(r)], commit);
      g.storeInput(o.stateIn, Indices{}, committed);
    }
    g.store(o.stateOut, Indices{}, state);
    g.store(o.output, Indices{}, last[yAt]);
    if (o.prefix >= 0) g.store(o.prefix, Indices{}, last[prefixAt]);
  } else {
    for (LongType r = 0; r < rows; ++r) g.store(o.stateOut, stateAt(r), last[static_cast<size_t>(r)]);
    // The in-place commit (see the banner above): stateOut keeps the final state too, as native's CPU helper does.
    if (o.commitFlag >= 0) {
      const Value commit = g.gate(p.commit, Values{g.gateLoad(o.commitFlag, {})});
      g.when(commit, [&]() {
        for (LongType r = 0; r < rows; ++r) g.storeInput(o.stateIn, stateAt(r), last[static_cast<size_t>(r)]);
      });
    }
  }
}

}}  // namespace sd::kernelspec
#endif  // LIBND4J_KERNELSPEC_SCAN_TEMPLATES_H
