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

// The FamilyStageDispatch.h hooks of RowProgramKind::VISION_EMBEDDING_MERGE
// (fused_llm_ops.cpp:691-707, helpers/cpu/vision_embedding_merge.cpp:34-83
// visionEmbeddingMergeImpl): out[b,s,:] = vision[b, count(s), :] when
// tokenIds[b,s] == target AND count(s) < visionTokens, else text[b,s,:].
// count(s) is native's visionIdx: the running count of target-matching
// tokens strictly before position s, which only advances while it is still
// below visionTokens. Hand-verified by induction (see
// /tmp/cov-dm-cache-2-report.md) that native's visionIdx at the moment it
// processes position s equals min(prefixCount(s), visionTokens), where
// prefixCount(s) is the plain unbounded exclusive prefix sum of the 0/1
// match mask -- which reduces useVision(s) to exactly
// "tokenIds[b,s]==target AND prefixCount(s) < visionTokens", with the
// gather index equal to prefixCount(s) itself whenever useVision holds.
// Past visionTokens native silently falls back to text (no error, no
// throw); the SELECT below reproduces that directly, there is no separate
// "out of range" branch to emit.
//
// prefixCount(s) uses ExprOp::BOUNDED_LOOP with a seqLen cap and carried
// (count, iteration, stillOpen). The prefix state, selection predicate and
// gathered storage values share one expression walk. INPUT_GATHER and
// OUTPUT_COORD use the same primitive mappings inside and outside its body.
//
// Included only from FamilyStageHooks.h, inside RowDispatch.h's context.

#ifndef LIBND4J_KERNELSPEC_VISION_EMBEDDING_MERGE_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_VISION_EMBEDDING_MERGE_STAGE_HOOKS_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

inline KernelStages familyStages(FamilyTag<RowProgramKind::VISION_EMBEDDING_MERGE>, const RowDispatch& d,
                                  const LaneTableTraits&) {
  KernelStages plan;
  plan.staged = false;
  plan.stages.push_back(KernelStage{-1, -1, kernel_templates::elementsOf(d.slot.outputs.at(0).shape), 0, {}});
  return plan;
}

inline void familyLaneTypes(FamilyTag<RowProgramKind::VISION_EMBEDDING_MERGE>, const RowDispatch&,
                             const KernelStage&, LaneTypes& types) {
  types.row = nullptr;
  types.compute = DataType::INT64;
}

namespace vision_embedding_merge_stage {

// CONST_F holds doubles; two exact 32-bit words preserve an arbitrary token id.
inline Expr tokenIdLiteral(ExprGraph& graph, LongType value) {
  const auto bits = static_cast<uint64_t>(value);
  return bitOr(shiftLeft(graph.c(static_cast<double>(static_cast<uint32_t>(bits >> 32))), graph.c(32)),
               graph.c(static_cast<double>(static_cast<uint32_t>(bits))));
}

// IArg `index` of the dispatch's own slot, 0 when absent (fused_llm_ops.cpp's own INT_ARG(0) has no absent-default, so
// this is only a defensive fallback; every registered row supplies it). Read fresh every call, never snapshotted
// (top-of-file comment). The one definition Walk::freshIArg and the program-primitive table read.
inline LongType freshIArgOf(const RowDispatch& d, size_t index) {
  return d.slot.iArgs.size() > index ? static_cast<LongType>(d.slot.iArgs[index]) : 0;
}

// The extent of the vision operand's sequence axis (inputs[1].shape[1]): 0 selects the text-only form of the graph.
inline LongType visionTokensOf(const RowDispatch& d) { return d.slot.inputs.at(1).shape.at(1); }

// One ExprGraph the stage maps, with what its admission states for it: the operand count and boolean-root flag
// kernel_templates::admitGraph is asked, and the compute type the stage's lane is bound to while it is mapped.
// Walk::runGraph admits and emits exactly this record, and the program-primitive table reads the same record through
// visionEmbeddingMergeGraphOf.
struct StageGraph {
  ExprGraph graph;
  int inputs = 0;
  bool predicate = false;
  DataType compute = DataType::UNKNOWN;
};

// The merge graph of the stage `stage`, in one of two forms (visionTokensOf(d)):
//  - 0 vision tokens: out[b,s,h] = text[b,s,h]; one operand (the text), no predicate.
//  - otherwise: root = useVision (a boolean predicate), outputs 1 and 2 = the vision value and the text value; three
//    operands (text, vision, tokenIds). prefixCount(s) is a BOUNDED_LOOP over the sequence axis (see the top-of-file
//    comment); `targetTokenId` is freshIArgOf(d, 0).
inline StageGraph visionEmbeddingMergeGraphOf(const RowDispatch& d, const KernelStage& stage,
                                              LongType targetTokenId) {
  const LongType seqLen = d.slot.inputs.at(0).shape.at(1);
  const LongType visionTokens = visionTokensOf(d);
  StageGraph built;
  built.compute = dispatchLaneTypes(d, stage).compute;
  ExprGraph g;
  const Expr b = g.outputCoord(0);
  const Expr s = g.outputCoord(1);
  const Expr h = g.outputCoord(2);
  if (visionTokens == 0) {
    g.setRoot(g.inputGather(0, {b, s, h}));
    built.graph = std::move(g);
    built.inputs = 1;
    built.predicate = false;
    return built;
  }

  // Loop-local operand order: 2 = tokenIds (the only operand the loop body itself reads).
  ExprGraph body;
  const Expr cntIn = body.loopCarried(0);
  const Expr iIn = body.loopCarried(1);
  // The carried continue flag is a boolean (its initial value is `s > 0`, its next value a
  // logical AND), and is read as one: SELECT's condition and AND's operand below.
  const Expr openIn = body.loopCarried(2, /*isBoolean=*/true);
  const Expr bodyB = body.outputCoord(0);
  const Expr bodyS = body.outputCoord(1);
  const Expr safeI = select(iIn < body.c(static_cast<double>(seqLen)), iIn, body.c(0.0));
  const Expr tokenAtI = body.inputGather(2, {bodyB, safeI});
  const Expr matchAtI = eq(tokenAtI, tokenIdLiteral(body, targetTokenId));
  const Expr cntIfOpen = cntIn + select(matchAtI, body.c(1.0), body.c(0.0));
  const Expr cntNext = select(openIn, cntIfOpen, cntIn);
  const Expr iNext = iIn + body.c(1.0);
  const Expr openNext = logicalAnd(openIn, iNext < bodyS);
  body.setRoot(cntNext);
  body.addOutput(iNext);
  body.addOutput(openNext);
  body.addOutput(openNext);  // trailing boolean continue flag (BOUNDED_LOOP contract)

  const Expr openInitial = s > g.c(0.0);
  const Expr loop = g.boundedLoop(seqLen, {g.c(0.0), g.c(0.0), openInitial}, std::move(body));
  const Expr count = g.loopResult(loop, 0);

  const Expr matchHere = eq(g.inputGather(2, {b, s}), tokenIdLiteral(g, targetTokenId));
  const Expr useVision = logicalAnd(matchHere, count < g.c(static_cast<double>(visionTokens)));
  const std::vector<Expr> visionCoords{b, select(useVision, count, g.c(0.0)), h};
  const Expr textValue = g.inputGather(0, {b, s, h});
  const Expr visionValue = g.inputGather(1, visionCoords);
  g.setRoot(useVision);
  g.addOutput(visionValue);
  g.addOutput(textValue);
  built.graph = std::move(g);
  built.inputs = 3;
  built.predicate = true;  // the root is the boolean useVision
  return built;
}

template <typename Lane, bool Emitting>
class Walk {
 public:
  using Value = typename Lane::Value;

  Walk(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
       DispatchIO<Lane>* io)
      : lane_(lane), tables_(tables), d_(d), stage_(stage), io_(io), emitter_{lane, tables} {}

  const RouteVerdict& refusal() const { return refusal_; }

  void run(const std::function<void()>& epilogue = {}) {
    if (!requireIndexBridge()) return;
    const LongType targetTokenId = freshIArg(0);
    if (!bindStorage()) return;

    const StageGraph built = visionEmbeddingMergeGraphOf(d_, stage_, targetTokenId);
    const ExprGraph& g = built.graph;
    if (visionTokensOf(d_) == 0) {
      writeOutput(d_.slot.outputs.at(0).shape, runGraph(built, {readWhole(0)}), epilogue);
      return;
    }

    // Emission narrows the gathered vision value into storage when its type differs from the storage
    // type. The admission walk asks the NARROW token's own legality (mode, device) before the per-type
    // conversion, as RowDispatchTemplates.h does at its other NARROW sites; the emitting walk applies
    // the token itself and does not ask.
    if constexpr (!Emitting) {
      if (d_.slot.inputs[1].type != d_.storage) {
        const RouteVerdict narrowing = tables_.tensors.legality(TensorOp::NARROW);
        if (!narrowing.empty()) { refuse(narrowing); return; }
      }
    }
    const auto conversion = tables_.tensors.conversionRejection(
        TensorOp::NARROW, d_.slot.inputs[1].type, d_.storage);
    if (!conversion.empty()) { refuse(conversion); return; }
    std::vector<Value> inputs;
    for (int ordinal = 0; ordinal < built.inputs; ++ordinal) inputs.push_back(readWhole(ordinal));
    Value chooseVision{}, vision{}, text{};
    if constexpr (Emitting) {
      std::vector<uint8_t> boolean;
      const auto gathered = emitter_.mapAll(g, inputs, presented(), boolean);
      chooseVision = gathered.at(0);
      vision = gathered.at(1);
      text = gathered.at(2);
      // Native casts V directly into T, rounding once in output storage.
      if (d_.slot.inputs[1].type != d_.storage)
        vision = emitter_.narrow(vision, d_.storage, d_.slot.inputs[1].type);
    } else runGraph(built, inputs);  // the root is the boolean useVision (built.predicate)
    // z = useVision ? vision : text, selected between the two stored values. A graph input has
    // no boolean type (only a comparison, a logical op or a declared loop slot does), so the
    // mask cannot be a graph's select condition; SELECT is the token that takes one. Both arms
    // are held in the output storage type: the vision value is narrowed into it above (NARROW
    // holds its storage type on every lane) and the text value is gathered in it, so the one
    // form the select states is that storage.
    Value out{};
    if constexpr (Emitting) {
      out = emitter_.select(chooseVision, vision, text, d_.storage);
    } else {
      const RouteVerdict why = kernel_templates::requireTokens(tables_.tensors, {TensorOp::SELECT});
      if (!why.empty()) refuse(why);
    }
    writeOutput(d_.slot.outputs.at(0).shape, out, epilogue);
  }

 private:
  Lane& lane_;
  const KernelLane<Lane>& tables_;
  const RowDispatch& d_;
  const KernelStage& stage_;
  DispatchIO<Lane>* io_;
  kernel_templates::Emitter<Lane> emitter_;
  RouteVerdict refusal_;

  void refuse(const RouteVerdict& why) {
    if constexpr (Emitting) THROW_EXCEPTION(why.c_str());
    if (refusal_.empty()) refusal_ = why;
  }

  bool requireIndexBridge() {
    if constexpr (!LaneWholeSpace<Lane>::value && !LaneIndexBridge<Lane>::available) {
      refuse("vision_embedding_merge: this program's scalar index/value bridge is unavailable on this lane");
      return false;
    }
    return true;
  }

  // IArg `targetTokenId`, defaulting to 0 when absent (freshIArgOf).
  LongType freshIArg(size_t index) const { return freshIArgOf(d_, index); }

  bool bindStorage() {
    if constexpr (!Emitting) {
      if (!row_dispatch::admissionDevice(d_).computesIn(DataType::INT64)) {
        refuse("vision_embedding_merge: device lacks compute type " + DataTypeUtils::asString(d_.storage));
        return false;
      }
    }
    LaneTypes types = dispatchLaneTypes(d_, stage_);
    types.row = nullptr;
    types.compute = DataType::INT64;
    types.storage = d_.storage;
    types.scalars.clear();
    const RouteVerdict why = bindLaneTypes(lane_, types);
    if (!why.empty()) {
      refuse(why);
      return false;
    }
    return true;
  }

  Value readWhole(int ordinal) {
    if constexpr (Emitting) {
      std::vector<typename Lane::Index> origin;
      if constexpr (!LaneWholeSpace<Lane>::value)
        origin.assign(d_.slot.inputs.at(static_cast<size_t>(ordinal)).shape.size(), io_->constant(0));
      return io_->read(ordinal, origin);
    } else return Value{};
  }

  std::vector<LongType> presented() const {
    if constexpr (LaneWholeSpace<Lane>::value) return d_.slot.outputs[0].shape;
    else return {};
  }

  // Admits or emits one builder record. The operand count and the boolean-root flag (`predicate`: the graph's root is
  // boolean) admission states are the record's own (StageGraph); the operands the Walk read must be exactly that many,
  // so a drift between the builder and this caller fails loudly instead of admitting a different graph than the one
  // emitted.
  Value runGraph(const StageGraph& built, const std::vector<Value>& inputs) {
    if (static_cast<size_t>(built.inputs) != inputs.size())
      THROW_EXCEPTION("vision_embedding_merge: the graph's operand count differs from the operands the stage read");
    if constexpr (Emitting) {
      return emitter_.map(built.graph, inputs, presented());
    } else {
      const RouteVerdict why =
          kernel_templates::admitGraph(lane_, tables_.exprs, built.graph, built.inputs, built.predicate);
      if (!why.empty()) refuse(why);
      return Value{};
    }
  }

  void writeOutput(const std::vector<LongType>& outputShape, const Value& value,
                   const std::function<void()>& epilogue) {
    if constexpr (Emitting) {
      row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
        if constexpr (LaneWholeSpace<Lane>::value) {
          io_->write(0, {}, value);
        } else {
          io_->write(0, row_dispatch::coordinatesOf(outputShape, io_->row(), 'c', *io_), value);
        }
      }, epilogue);
    }
    const RouteVerdict why = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
    if (!why.empty()) refuse(why);
  }
};

}  // namespace vision_embedding_merge_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::VISION_EMBEDDING_MERGE>, Lane& lane,
                             const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages,
                             size_t s) {
  vision_embedding_merge_stage::Walk<Lane, false> walk(lane, tables, d, stages.stages.at(s), nullptr);
  walk.run();
  return walk.refusal();
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::VISION_EMBEDDING_MERGE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  vision_embedding_merge_stage::Walk<Lane, true> walk(lane, tables, d, stages.stages.at(s), &io);
  walk.run(epilogue);
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_VISION_EMBEDDING_MERGE_STAGE_HOOKS_H
