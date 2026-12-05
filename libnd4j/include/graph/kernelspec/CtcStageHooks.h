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

// The FamilyStageDispatch.h hooks of RowProgramKind::CTC (ctc_loss, ctc_loss_grad): the forward-backward lattice as a
// central carried-region program (CtcLatticeTemplates.h states the native algorithm and the composition once).
//
// ADR-0184 decision 3: the CTC kind is no longer delegation-only. The rows compose central primitives -- a carried
// region over the lattice's frames, gathers, selects, the declared log-sum-exp ExprGraphs -- and a vendor's CTC/1
// mapping would stay a lane's op-list entry beside them (none is registered: cuDNN's CTC loss applies a softmax
// native does not, CtcContract.h; the mapped-call route precedes stage planning in admitSlot and is untouched
// here). Two presentations run the one set of graphs:
//   a streamed lane (LaneIndexBridge)                 CarriedRegion: one invocation per batch element, alpha / beta
//                                                     rows and the per-class gradient fold in the stage's plan
//                                                     scratch, the T loop and the state loop as runtime LOOPs;
//   a whole-space lane (TensorizedCarriedRegionProvider)  TensorizedRegion: every sample's lattice row at once over the
//                                                     domain [batch, 2 * labels + 1], the histories as loop-carried
//                                                     tensors.
// A lane with neither (an acl / nnapi / onednn_graph whole-space lane without the provider, a streamed lane without the
// exact index bridge) declines with the carried-region reason, exactly as RECURRENT_SCAN does.
//
// This header must NOT include RowDispatch.h: it is included from FamilyStageHooks.h, itself included from
// FamilyStageDispatch.h after every RowDispatch.h type and the row_dispatch helpers are already visible at namespace
// scope. admitFamilyStage / emitFamilyStage are templates and stay defined here (lanes are anonymous-namespace
// types); familyStages and the geometry / reason queries are plain functions declared here and defined in
// impl/CtcStageHooks.cpp.

#ifndef LIBND4J_KERNELSPEC_CTCSTAGEHOOKS_H
#define LIBND4J_KERNELSPEC_CTCSTAGEHOOKS_H

#include <graph/kernelspec/CarriedStageHooks.h>
#include <graph/kernelspec/CtcLatticeTemplates.h>

#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The stage plan: one invocation per batch element (the lattice's frames are the region's own carried LOOP, never a
// stage). A streamed lane holds the lattice in one plan scratch slot (CtcLatticeGeometry::scratchPerInvocation compute
// elements per invocation); a whole-space lane carries it in its loop tuple and needs none.
KernelStages familyStages(FamilyTag<RowProgramKind::CTC>, const RowDispatch& d, const LaneTableTraits& traits);

namespace ctc_stage {

// The lattice geometry of a dispatch whose reasonOf is empty: the contract's extents and blank, and the operand
// ordinals the native op fixes (labels, logits, label lengths, input lengths -> one output).
CtcLatticeGeometry geometryOf(const RowDispatch& d);

// Why the dispatch has no central lattice program, or empty: the contract's own reason, an op without a lattice
// (beam search, greedy decoding), operands whose shapes or element types native's own checks would reject, labels with
// no columns (native's empty-input rule), and a lattice geometry beyond INT64. Decided from the dispatch alone, on
// every lane, before any token (DISPATCH_DECLINED).
std::string reasonOf(const RowDispatch& d);

// The decline of a lane that carries no region for the lattice, in the carried-region vocabulary (carriedReason), with
// the fact the lane lacks named: whole-space lanes need the TensorizedCarriedRegionProvider, streamed lanes the exact
// scalar index/value bridge.
template <typename Lane>
std::string laneReason() {
  if constexpr (LaneWholeSpace<Lane>::value) {
    return carried::carriedReason(RowProgramKind::CTC,
                                  "the whole-tensor lane declares no TensorizedCarriedRegionProvider, the functional "
                                  "loop-carried tensors its forward-backward lattice runs on");
  } else {
    return carried::carriedReason(RowProgramKind::CTC, "the lane has no exact scalar index/value representation bridge");
  }
}

}  // namespace ctc_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::CTC>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::CTC;
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (!carried::carriesRecurrenceRegion<Lane>()) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("CTC admission: the program-primitive table admits a lane that carries no region");
    return ctc_stage::laneReason<Lane>();
  } else {
    RouteVerdict why = ctc_stage::reasonOf(d);
    if (!why.empty()) return why;
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("CTC admission: the program-primitive table states no answer for this dispatch");
    const KernelStage& stage = stages.stages.at(s);
    // The table's answer for the lane's presentation (ADR-0151 §7). POSITION (a streamed region): LOOP, WIDEN, NARROW,
    // FILL, BROADCAST, SELECT. WHOLE (the tensorized region): the same plus TAKE and IOTA (the gathers and axis
    // coordinates its provider presents). The expression graphs (ctcLatticeGraphUses) ask no TensorOp.
    why = carried::requireCarriedTokens(kind, tables, answer.tokens);
    const LaneTypes values = dispatchLaneTypes(d, stage);
    const LaneTypes gates = carried::positionDomain(d, stage);
    const CtcLatticeGeometry geometry = ctc_stage::geometryOf(d);
    const CtcLatticeGraphs graphs = ctcLatticeGraphsOf(geometry);
    for (const CtcLatticeGraphUse& use : ctcLatticeGraphUses(graphs, geometry, LaneWholeSpace<Lane>::value)) {
      if (!why.empty()) break;
      why = carried::admitBoundGraph(lane, tables, use.gate ? gates : values, *use.graph, use.inputs, use.predicate,
                                     use.what);
    }
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::CTC>, Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                     const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesRecurrenceRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::CTC>();
  } else {
    const KernelStage& stage = stages.stages.at(s);
    const CtcLatticeGeometry geometry = ctc_stage::geometryOf(d);
    const CtcLatticeGraphs graphs = ctcLatticeGraphsOf(geometry);
    if constexpr (LaneWholeSpace<Lane>::value) {
      // Every sample's lattice row at once: the program names no invocation (a tensorized region holds each sample's
      // states as elements of its domain), so the index it is handed is the constant 0.
      carried::TensorizedRegion<Lane> region(lane, tables, io, d, stage,
                                             std::vector<LongType>{geometry.batch, geometry.rows()});
      row_dispatch::storeMemberRegion(
          stage, io, [&]() { emitCtcLatticeProgram(region, geometry, graphs, region.index(0)); }, epilogue);
    } else {
      auto region = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/0);
      row_dispatch::storeMemberRegion(
          stage, io, [&]() { emitCtcLatticeProgram(region, geometry, graphs, io.row()); }, epilogue);
    }
    carried::restoreTypes(lane, d, stage);
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CTCSTAGEHOOKS_H
