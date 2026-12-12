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

// The carried-region families' stage hooks (FamilyStageDispatch.h):
// RECURRENT_SCAN, DENSE_RECURRENCE, TRIANGULAR_SOLVE, EINSUM and LINALG.
//
// Each runs one invocation per independent output unit (a state column, a
// batch row, a solved column, an output element, a matrix of a batch) whose
// sequential work is a LOOP carrying its state as values (CarriedRegion
// below), plus the invocation's slice of plan scratch where a later step reads
// a value an earlier one produced at a run-time index. The algorithms are the
// central templates: ScanTemplates.h (emitRecurrentScanProgram),
// DenseRecurrenceTemplates.h, LinearSolveTemplates.h, LinalgTemplates.h,
// EinsumTemplates.h, and KernelTemplates.h's streamed contraction for an einsum
// contraction.
//
// TRIANGULAR_SOLVE, EINSUM and LINALG require a streamed lane with an exact
// position/value bridge and indexed scratch. RECURRENT_SCAN and DENSE_RECURRENCE
// additionally admit a whole-space lane when it declares the
// TensorizedCarriedRegion provider contract; that specialization (TensorizedRegion
// below) runs every invocation at once, carrying state and output tensors as
// functional SSA loop values, and does not use indexed scratch. Admission reads
// the lane's tables and bindTypes answer over the same graphs and tokens emission
// uses (the program-primitive table's answer for the presentation: WHOLE for the
// tensorized region, POSITION for the streamed one); unsupported lanes still
// decline the family rather than weakening it.
//
// Included only from FamilyStageHooks.h (through FamilyStageDispatch.h, from
// RowDispatchTemplates.h), at global scope, after every RowDispatch type and
// the row_dispatch helpers through missingCentralProgramReason.

#ifndef LIBND4J_KERNELSPEC_CARRIED_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_CARRIED_STAGE_HOOKS_H

#include <graph/kernelspec/DenseRecurrenceTemplates.h>
#include <graph/kernelspec/EinsumTemplates.h>
#include <graph/kernelspec/LaneComputedScratch.h>
#include <graph/kernelspec/LinalgTemplates.h>
#include <graph/kernelspec/LinearSolveTemplates.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/ScanTemplates.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>

#include <functional>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace sd {
namespace kernelspec {

// ── stage plans and type bindings (impl/CarriedStageHooks.cpp) ────────────

KernelStages familyStages(FamilyTag<RowProgramKind::RECURRENT_SCAN>, const RowDispatch& d,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, const RowDispatch& d,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, const RowDispatch& d,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::EINSUM>, const RowDispatch& d, const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::LINALG>, const RowDispatch& d, const LaneTableTraits& traits);

void familyLaneTypes(FamilyTag<RowProgramKind::RECURRENT_SCAN>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::EINSUM>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types);
void familyLaneTypes(FamilyTag<RowProgramKind::LINALG>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types);

namespace carried {

// carriedReason's return value is stamped with kLaneCarriedRegionPrefix
// (RowDispatch.h section 4, carried::), which classifyLaneCoverageCause reads.

// "<KIND> requires carried region and indexed scratch scheduling: <detail>".
std::string carriedReason(RowProgramKind kind, const std::string& detail);

// RECURRENT_SCAN: the program in the row's compute type, its kernel
// operands, and why the slot cannot run it (contract, operands, an in-place
// commit), or empty.
RecurrentScanProgram recurrentScanProgram(const RowDispatch& d);
RecurrentScanOperands recurrentScanOperands(const RowDispatch& d);
std::string recurrentScanReason(const RowDispatch& d);

// TRIANGULAR_SOLVE: the geometry, and why the shapes cannot be solved.
TriangularSolveGeometry triangularSolveGeometryOf(const RowDispatch& d);
std::string triangularSolveReason(const RowDispatch& d);

// LINALG: the geometry, and why the op or its shapes have no central program.
LinalgGeometry linalgGeometryOf(const RowDispatch& d);
std::string linalgReason(const RowDispatch& d);

// DENSE_RECURRENCE: the geometry, and why the slot cannot run either schedule.
DenseRecurrenceGeometry denseRecurrenceGeometryOf(const RowDispatch& d);
std::string denseRecurrenceReason(const RowDispatch& d);

// EINSUM: the native stages over the slot's operands.
EinsumPlan einsumPlan(const RowDispatch& d);
// The partition a reduction stage `part` folds in on a lane with `traits`
// (fills `chunks`: 0 one serial fold, > 1 native's contiguous host chunks),
// or why no fold on the lane reproduces native's association.
std::string einsumFoldChunks(const EinsumStagePlan& part, const LaneTableTraits& traits, LongType& chunks);
inline ContractOrder einsumContractOrder(const RowDispatch& d, const KernelStage& stage,
    const EinsumStagePlan& part, const LaneTableTraits& traits, bool expand) {
  RowDispatch geometry;
  geometry.matmulAddressing.k = part.contraction;
  auto order = dispatchContractOrder(geometry, expand, traits);
  ContractSignature signature;
  signature.left = part.operands.at(0).type; signature.right = part.operands.at(1).type;
  signature.compute = signature.accumulator = signature.result = dispatchLaneTypes(d, stage).compute;
  order.signatures = {signature};
  return order;
}

// Whether `Lane` can hold a carried region: streamed, positions and values
// one Value type.
template <typename Lane>
constexpr bool carriesRegion() {
  if constexpr (LaneWholeSpace<Lane>::value) return false;
  else return LaneIndexBridge<Lane>::available;
}

// HasTensorizedCarriedRegion<Lane> is defined in ProgramAdmission.h (included
// by FamilyStageHooks.h ahead of every family hook), because the
// program-primitive lane facts read it.
//
// Whether `Lane` can hold the carried region of RECURRENT_SCAN and
// DENSE_RECURRENCE: a streamed lane with the exact bridge (carriesRegion), or a
// whole-space lane that declares the TensorizedCarriedRegion provider, whose
// functional tensor specialization (TensorizedRegion) runs the same central
// program over every invocation at once. TRIANGULAR_SOLVE, EINSUM and LINALG
// have no such specialization and keep carriesRegion.
template <typename Lane>
constexpr bool carriesRecurrenceRegion() {
  if constexpr (LaneWholeSpace<Lane>::value) return HasTensorizedCarriedRegion<Lane>::value;
  else return carriesRegion<Lane>();
}
template <typename Lane>
constexpr bool carriesRecurrentScanRegion() {
  return carriesRecurrenceRegion<Lane>();
}
template <typename Lane>
constexpr bool carriesDenseRecurrenceRegion() {
  return carriesRecurrenceRegion<Lane>();
}

template <typename Lane>
std::string laneReason(RowProgramKind kind) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    if (kind == RowProgramKind::RECURRENT_SCAN || kind == RowProgramKind::DENSE_RECURRENCE)
      return carriedReason(kind, "the whole-tensor lane declares no TensorizedCarriedRegionProvider, the functional "
                                 "loop-carried tensors its recurrence runs on");
    return carriedReason(kind, "a whole-tensor lane holds no per-invocation carried state");
  } else {
    return carriedReason(kind, "the lane has no exact scalar index/value representation bridge");
  }
}

// The tokens a carried program reaches, each EMITted (CONTRACT / REDUCE may
// EXPAND), in the lane's own words.
template <typename Lane>
RouteVerdict requireCarriedTokens(RowProgramKind kind, const KernelLane<Lane>& tables,
                                 const std::vector<TensorOp>& ops) {
  for (TensorOp op : ops) {
    RouteVerdict why = tables.tensors.legality(op);
    if (why.empty() && op != TensorOp::REDUCE && op != TensorOp::CONTRACT &&
        tables.tensors.mode(op) != TensorTokenMode::EMIT)
      why = std::string(tables.tensors.laneName()) + " does not emit " + tensorOpName(op);
    if (!why.empty()) {
      // The token's own verdict inside the carried-region frame: a supply stays
      // a supply and a typed rejection keeps its primitive; prose is the
      // carried region's own decline.
      RouteVerdict framed = why.within(carriedReason(kind, ""));
      if (framed.cause() == RouteCause::UNCLASSIFIED)
        framed = framed.classifiedAs(RouteCause::CARRIED_REGION).withToken(rowProgramKindName(kind));
      return framed;
    }
  }
  return RouteVerdict::admit();
}

// Binds `types`, then admits `graph` over `inputs` INPUT values.
template <typename Lane>
RouteVerdict admitBoundGraph(Lane& lane, const KernelLane<Lane>& tables, const LaneTypes& types,
                            const ExprGraph& graph, int inputs, bool predicate, const char* what) {
  RouteVerdict why = bindLaneTypes(lane, types);
  if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, graph, inputs, predicate);
  return why.empty() ? why : std::string(what) + ": " + why;
}

// The type binding of the stage's integral position arithmetic: the stage's
// own binding (dispatchLaneTypes, whose familyLaneTypes resolves the stage's
// storage) computing in INT64. A carried family's KernelStage::part names its
// own program part (an einsum chain stage), never a slot output, so the
// output-indexed row_dispatch::positionTypes does not apply.
inline LaneTypes positionDomain(const RowDispatch& d, const KernelStage& stage) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = DataType::INT64;
  types.scalars.clear();
  return types;
}

// The type binding of a whole output's literal fill (TensorizedRegion::fullOutput) over the stage's binding `values`:
// the output's own storage type as both compute and storage, flagged storageOnly. A literal fill of the output's own
// storage type carries no arithmetic (RowDispatch.h's LaneTypes::storageOnly doc): the central rule that arithmetic
// never computes in HALF/BFLOAT16/FP8 (bindLaneTypes's CENTRAL_COMPUTE_TYPE check) does not apply here, the same way
// RowDispatch::storageOnly() already exempts INDEPENDENT_COPY. The one definition emission binds and admission asks
// (admitFamilyStage<DENSE_RECURRENCE>), so a lane that cannot hold it declines instead of throwing at emission.
inline LaneTypes fullOutputTypes(const LaneTypes& values, const SlotOperand& operand) {
  LaneTypes types = values;
  types.compute = operand.type;
  types.storage = operand.type;
  types.scalars.clear();
  types.storageOnly = true;
  return types;
}

// One streamed invocation's carried region over dispatcher IO: position
// arithmetic through the IO's index primitives, values in the stage's compute
// binding, indexed scratch in its declared physical storage type, and LOOP /
// WHEN through lane tokens. Every call rebinds its own domain, so nested regions
// never leak a binding. A whole-space lane's DENSE_RECURRENCE and RECURRENT_SCAN
// use the separately typed TensorizedRegion below instead of this scalar-index
// carrier.
template <typename Lane>
struct CarriedRegion {
  static constexpr bool tensorized = false;
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  using Body = std::function<Values(const Index&, const Values&)>;

  Lane& lane;
  const KernelLane<Lane>& tables;
  DispatchIO<Lane>& io;
  const RowDispatch& d;
  LaneTypes values;
  LaneTypes gates;
  int scratch = -1;  // the lane scratch slot scratchLoad / scratchStore address (carriedRegion resolves it)
  DataType scratchType = DataType::UNKNOWN;  // physical KernelScratch::type, independent of compute/output storage

  kernel_templates::Emitter<Lane> bound(const LaneTypes& types) const {
    const RouteVerdict why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    return kernel_templates::Emitter<Lane>{lane, tables};
  }

  Index index(LongType v) { return io.constant(v); }
  Index add(const Index& a, const Index& b) { return io.add(a, b); }
  Index mul(const Index& a, const Index& b) { return io.multiply(a, b); }
  // `a` scaled by the constant `k` (a head's columns: head * columns + column): the position arithmetic a tensorized
  // region (TensorizedRegion::scale) states with its provider's one scale primitive.
  Index scale(const Index& a, LongType k) { return io.multiply(a, io.constant(k)); }
  Index div(const Index& a, const Index& b) { return io.divide(a, b); }
  Index rem(const Index& a, const Index& b) { return io.remainder(a, b); }
  // Named distinctly from Value `select` below: for a unified-representation
  // lane (LaneIndexBridge's Value == Index identity case, e.g. Triton's
  // mlir::Value for both) an `Index select(const Index&, ...)` overload would
  // collide with `Value select(const Value&, ...)` -- the exact same
  // signature twice.
  Index indexLess(const Index& a, const Index& b) { return io.less(a, b); }
  Index indexSelect(const Index& c, const Index& a, const Index& b) { return io.select(c, a, b); }
  // A per-batch length loaded through gateLoad (seqLenMask, the integral gate
  // domain every denseRecurrenceLiveGraph/AdvanceGraph comparison already
  // uses) converted into the position-arithmetic Index domain, so a BACKWARD
  // walk can address the real buffer position its OWN valid length anchors
  // at (DenseRecurrenceTemplates.h's bidirectional-backward half) rather than
  // the fixed max sequence length. The SAME LaneIndexBridge this struct's own
  // loop() below already requires of every Lane to convert a loop ordinal --
  // no new per-Lane capability.
  Index indexFromLength(const Value& length) { return LaneIndexBridge<Lane>::index(lane, length); }
  // The position a compute-type Value holds as an exact integer: a program that carries a row number through a LOOP as
  // a number (LinalgTemplates.h's pivot search) makes the row it chose an address once. NARROW converts to INT64 as
  // static_cast does; the lane's exact bridge then makes the Index.
  Index indexOfValue(const Value& number) {
    return LaneIndexBridge<Lane>::index(lane, bound(values).narrow(number, DataType::INT64, values.compute));
  }
  Value valueOfIndex(const Index& idx) {
    return bound(values).widen(LaneIndexBridge<Lane>::value(lane, idx), DataType::INT64);
  }

  Value load(int input, const Indices& coords) {
    const auto e = bound(values);
    return e.widen(io.read(input, coords), d.slot.inputs.at(static_cast<size_t>(input)).type);
  }
  // Reads back a value this SAME invocation already stored to output `output`
  // at `coords` (DenseRecurrenceTemplates.h's BIDIRECTIONAL_SUM combine:
  // pass 0's forward h is read back and added to pass 1's backward h at the
  // same coordinates). `load()` above resolves its ordinal through
  // `io.inputSources` -- an OUTPUT ordinal through that path silently
  // aliases whatever input happens to sit at that ordinal (e.g. output 0
  // reading input 0, `x`, instead of the just-written output), not a
  // decline or a throw. `io.readOutput` (RowDispatch.h) resolves through
  // `io.outputTargets` instead, the same real sink `store()` writes through.
  // Lanes without per-element output read-back (RowDispatch.h's
  // `HasOutputRead`, the same trait KvCacheStageHooks.h gates
  // `LaneInputWrite::available` on) must not reach this: every lane this
  // family actually emits for (CPU/CUDA-MLIR, Triton, NVRTC, PTX, Vulkan's
  // SpirvSimtLane/JitSimtLane) defines `loadOutputTensor`.
  Value loadOutput(int output, const Indices& coords) {
    if constexpr (HasOutputRead<Lane>::value) {
      const auto e = bound(values);
      return e.widen(io.readOutput(output, coords), d.slot.outputs.at(static_cast<size_t>(output)).type);
    } else {
      THROW_EXCEPTION("carried region output read-back is not supported by this lane");
    }
  }
  void store(int output, const Indices& coords, const Value& value) {
    const auto e = bound(values);
    io.write(output, coords, e.narrow(value, d.slot.outputs.at(static_cast<size_t>(output)).type, values.compute));
  }
  // `value` written into the in-place-written INPUT `input` through DispatchIO::writeInput, narrowed to the input's
  // storage as store() narrows an output (ScanTemplates.h emitRecurrentScanProgram's in-place commit). Admission
  // (carried::recurrentScanCommitReason) declines a lane without LaneInputWrite before emission reaches this; the
  // `if constexpr` keeps the call out of a lane with no storeInputTensor.
  void storeInput(int input, const Indices& coords, const Value& value) {
    if constexpr (LaneInputWrite<Lane>::available) {
      const auto e = bound(values);
      io.writeInput(input, coords,
                    e.narrow(value, d.slot.inputs.at(static_cast<size_t>(input)).type, values.compute));
    } else {
      THROW_EXCEPTION("carried region in-place input write is not supported by this lane");
    }
  }
  Value constant(double v) { return bound(values).fill({}, v); }
  Value apply(const ExprGraph& graph, const Values& inputs) { return bound(values).map(graph, inputs, {}); }
  Value apply(const ExprGraph& graph, const Values& inputs, const std::vector<double>& scalars) {
    LaneTypes types = values;
    types.scalars = scalars;
    return bound(types).map(graph, inputs, {});
  }
  Value select(const Value& mask, const Value& a, const Value& b) { return bound(values).select(mask, a, b); }

  Value gateLoad(int input, const Indices& coords) {
    const auto e = bound(gates);
    return e.widen(io.read(input, coords), d.slot.inputs.at(static_cast<size_t>(input)).type);
  }
  Value gateConstant(double v) { return bound(gates).fill({}, v); }
  Value gate(const ExprGraph& graph, const Values& inputs) { return bound(gates).map(graph, inputs, {}); }

  // `weight` (the body copies a round traces) matters only to a region that traces its loop (TensorizedRegion::loop):
  // a streamed lane's LOOP token already holds its own trip count.
  Values loop(LongType rounds, Values carried, const Body& body, LongType /*weight*/ = 1) {
    return bound(values).loop(rounds, std::move(carried), [&](const Values& in, const Value& ordinal) -> Values {
      return body(LaneIndexBridge<Lane>::index(lane, ordinal), in);
    });
  }
  // `body` where `condition` holds. ROW_UNIFORM (the default): the condition is the same in every invocation of the
  // row, so the region may contain row collectives. PER_LANE: each invocation tests its own condition and the region
  // is a masked side-effect region (the lane must declare the scope: TensorLaneTable::predicateRejection).
  void when(const Value& condition, const std::function<void()>& body,
            PredicateScope scope = PredicateScope::ROW_UNIFORM) {
    bound(values).when(condition, {}, [&](const Values&, const Value&) -> Values {
      body();
      return Values{};
    }, scope);
  }

  Value scratchLoad(const Index& element) {
    if (scratch < 0 || scratchType == DataType::UNKNOWN)
      THROW_EXCEPTION("carried scratch load has no declared physical storage type");
    const auto e = bound(values);
    return e.widen(LaneComputedScratch<Lane>::loadAt(lane, scratch, element), scratchType);
  }
  void scratchStore(const Index& element, const Value& value) {
    if (scratch < 0 || scratchType == DataType::UNKNOWN)
      THROW_EXCEPTION("carried scratch store has no declared physical storage type");
    const auto e = bound(values);
    LaneComputedScratch<Lane>::storeAt(lane, scratch, element, e.narrow(value, scratchType, values.compute));
  }
};

inline int localScratch(const KernelStage& stage, int ordinal) {
  const auto found = std::find(stage.scratch.begin(), stage.scratch.end(), ordinal);
  if (found == stage.scratch.end()) THROW_EXCEPTION("carried stage references an unbound intermediate");
  return static_cast<int>(found - stage.scratch.begin());
}

template <typename Lane>
CarriedRegion<Lane> carriedRegion(Lane& lane, const KernelLane<Lane>& tables, DispatchIO<Lane>& io,
                                  const RowDispatch& d, const KernelStage& stage, const KernelStages& allStages,
                                  int scratch = -1) {
  // `scratch` is a place in the stage's binding list. A carried stage binds its program's own pool in pool order
  // (singleInvocationStage, CtcStageHooks.cpp's familyStages), so place k is pool entry k of `allStages`: that entry
  // states the physical type. The list's entry at that place is the ordinal the emitting kernel stage binds -- the
  // program's own, or, for a part flattened into a composing row, the composing pool's ordinal
  // (rebaseFlattenedPartScratch), which is no index into the part's own pool. The lane slot is that ordinal's place
  // in the emitting stage's bindings (DispatchIO::scratchSlot): for a row of its own the place itself, for a
  // flattened part the place after the composing stage's `touched` ordinals (appendPartStages).
  DataType scratchType = DataType::UNKNOWN;
  int slot = -1;
  if (scratch >= 0) {
    const size_t place = static_cast<size_t>(scratch);
    if (place >= stage.scratch.size()) THROW_EXCEPTION("carried stage scratch index is outside its binding list");
    if (place >= allStages.scratch.size())
      THROW_EXCEPTION("carried stage scratch binding is outside its physical allocation list");
    scratchType = allStages.scratch.at(place).type;
    if (scratchType == DataType::UNKNOWN || scratchType == DataType::INHERIT)
      THROW_EXCEPTION("carried stage scratch has no declared physical storage type");
    slot = io.stageScratch.empty() ? io.scratchBase + scratch : io.scratchSlot(stage.scratch.at(place));
  }
  return CarriedRegion<Lane>{lane, tables, io, d, dispatchLaneTypes(d, stage), positionDomain(d, stage), slot,
                             scratchType};
}

// The tensorized carried region of a whole-space lane (TensorizedCarriedRegion.h):
// the family's independent invocations (a batch row's hidden units, a state column)
// run at once as the tensors of one iteration domain, so a runtime coordinate is an
// INT64 tensor of that domain, a value is a tensor of it in the stage's compute type,
// and LOOP ordinals remain scalar INT64 Values. What a streamed region keeps per
// invocation is functional here: recurrent state and every output the program
// scatters into are loop-carried tensors (an output is written once, whole, after the
// loop), and the program's cross-invocation reads are gathers (load, column,
// readCarried). This path never uses Lane::Index for runtime coordinates or
// emitter-host scratch. The region carries the two families that run on it,
// DENSE_RECURRENCE (domain [batch, hidden]) and RECURRENT_SCAN (domain [batch, qHeads,
// group, columns]); the family's own template (DenseRecurrenceTemplates.h,
// ScanTemplates.h) is the algorithm, this struct only the primitives it names.
template <typename Lane>
struct TensorizedRegion {
  static constexpr bool tensorized = true;
  using Value = typename Lane::Value;
  using Index = Value;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  using Body = std::function<Values(const Index&, const Values&)>;

  Lane& lane;
  const KernelLane<Lane>& tables;
  DispatchIO<Lane>& io;
  const RowDispatch& d;
  LaneTypes values;  // the stage's compute binding
  LaneTypes gates;   // the integral position domain (positionDomain): counters, lengths, predicates
  kernelspec::TensorizedCarriedRegion<Lane> indexed;
  std::vector<LongType> domain;

  TensorizedRegion(Lane& lane, const KernelLane<Lane>& tables, DispatchIO<Lane>& io, const RowDispatch& d,
                   const KernelStage& stage, std::vector<LongType> domain)
      : lane(lane),
        tables(tables),
        io(io),
        d(d),
        values(dispatchLaneTypes(d, stage)),
        gates(positionDomain(d, stage)),
        indexed(lane),
        domain(std::move(domain)) {}

  kernel_templates::Emitter<Lane> bound(const LaneTypes& types) const {
    const RouteVerdict why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    return kernel_templates::Emitter<Lane>{lane, tables};
  }

  Index index(LongType value) const { return indexed.indexConstant({}, value); }
  Index add(const Index& lhs, const Index& rhs) const {
    const auto leftShape = indexed.indexShape(lhs);
    const auto rightShape = indexed.indexShape(rhs);
    if (leftShape == rightShape) return indexed.addIndex(lhs, rhs);
    if (leftShape.empty()) return indexed.addIndex(indexed.broadcastIndex(lhs, rightShape), rhs);
    if (rightShape.empty()) return indexed.addIndex(lhs, indexed.broadcastIndex(rhs, leftShape));
    THROW_EXCEPTION("tensorized carried region index addition has incompatible domains");
  }
  // `position` * the constant `k`, per element (the provider's one scale primitive).
  Index scale(const Index& position, LongType k) const { return indexed.scaleIndex(position, k); }
  // `a` where the gate-domain predicate `mask` holds, else `b`: index arithmetic a data-dependent walk needs
  // (a per-batch time position). All three are INT64 tensors of one shape, selected in the integral gate domain.
  Index selectIndex(const Value& mask, const Index& a, const Index& b) const { return bound(gates).select(mask, a, b); }
  // A constant of the domain, in the stage's compute type: the same value at every invocation.
  Value constant(double value) const { return bound(values).fill(domain, value); }
  Value zero(const std::vector<LongType>& shape) const { return bound(values).fill(shape, 0.0); }
  // The output's storage-only fill binding (carried::fullOutputTypes). Without it, every HALF/BFLOAT16-storage SRU row
  // threw CENTRAL_COMPUTE_TYPE on a whole-space lane merely initializing its carried h/c accumulators.
  Value fullOutput(int output, double value) const {
    const SlotOperand& operand = d.slot.outputs.at(static_cast<size_t>(output));
    return bound(fullOutputTypes(values, operand)).fill(operand.shape, value);
  }
  Value apply(const ExprGraph& graph, const Values& inputs) const { return bound(values).map(graph, inputs, domain); }
  Value apply(const ExprGraph& graph, const Values& inputs, const std::vector<double>& scalars) const {
    LaneTypes types = values;
    types.scalars = scalars;
    return bound(types).map(graph, inputs, domain);
  }
  Value select(const Value& mask, const Value& a, const Value& b) const { return bound(values).select(mask, a, b); }

  // The integral gate domain (counters, lengths, liveness predicates), every Value a tensor of the domain.
  Value gateConstant(double value) const { return bound(gates).fill(domain, value); }
  Value gate(const ExprGraph& graph, const Values& inputs) const { return bound(gates).map(graph, inputs, domain); }
  Value gateLoad(int input, const Indices& coordinates) {
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
    const Value source = io.read(input, {});
    Value value = source;
    if (!coordinates.empty()) {
      if (coordinates.size() != operand.shape.size())
        THROW_EXCEPTION("tensorized carried region input coordinate rank mismatch");
      value = indexed.gather(source, operand.shape, operand.type, coordinates, domain);
    }
    const auto e = bound(gates);
    const Value widened = e.widen(value, operand.type);
    // A scalar operand (a recurrent scan's actual length) holds one value for every invocation: presented over the
    // domain like every other gate-domain value.
    return coordinates.empty() && operand.shape.empty() ? e.broadcast(widened, domain) : widened;
  }
  // A one-element operand's value at every element of the domain, whatever its rank (gated_delta_rule's commit flag:
  // native reads its element 0, commitFlag->e<int>(0)): a scalar broadcasts, any other rank gathers element [0, ...].
  Value gateElement(int input) {
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
    if (operand.shape.empty()) return gateLoad(input, {});
    return gateLoad(input, Indices(operand.shape.size(), indexed.broadcastIndex(index(0), domain)));
  }

  // The loop as the stages one trace of the lane holds (TensorizedCarriedRegion.h, the trace extent). A lane whose loop
  // is a device loop traces the body once whatever the trip count: one stage. A lane that unrolls its loop into the graph
  // it traces holds kTraceRounds copies of the body, and a round traces `weight` of them (the inner loop rounds and
  // row-unrolled terms it holds), so the loop is cut into stages of kTraceRounds / weight rounds and the tensors that
  // cross a stage go through the provider's tensorizedRealize. The program is never shortened and never declined for
  // its size: the extent decides where the stages end, not how many rounds the loop runs.
  Values loop(LongType rounds, Values carried, const Body& body, LongType weight = 1) const {
    if constexpr (TensorizedTraceRounds<Lane>::bounded) {
      const LongType perStage =
          std::max<LongType>(1, TensorizedTraceRounds<Lane>::value / std::max<LongType>(1, weight));
      for (LongType first = 0; first < rounds; first += perStage) {
        const LongType count = std::min<LongType>(perStage, rounds - first);
        carried = indexed.loop(count, std::move(carried), [&](const Values& in, const Index& ordinal) {
          return body(first == 0 ? ordinal : indexed.addIndex(ordinal, indexed.indexConstant({}, first)), in);
        });
        if (first + count < rounds) carried = indexed.realize(std::move(carried));
      }
      return carried;
    } else {
      (void)weight;
      return indexed.loop(rounds, std::move(carried), [&](const Values& in, const Index& ordinal) {
        return body(ordinal, in);
      });
    }
  }
  Index coordinate(size_t axis) const { return indexed.coordinate(domain, axis); }
  Index batchCoordinate() const { return coordinate(0); }
  Index featureCoordinate() const { return coordinate(1); }
  const std::vector<LongType>& domainShape() const { return domain; }
  Index broadcastIndex(const Index& index, const std::vector<LongType>& shape) const {
    return indexed.broadcastIndex(index, shape);
  }

  Value load(int input, const Indices& coordinates) {
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
    const Value source = io.read(input, {});
    Value value = source;
    if (!coordinates.empty()) {
      if (coordinates.size() != operand.shape.size())
        THROW_EXCEPTION("tensorized carried region input coordinate rank mismatch");
      value = indexed.gather(source, operand.shape, operand.type, coordinates, domain);
    }
    return bound(values).widen(value, operand.type);
  }
  // state[batch, k] at every element of a [batch, hidden] domain: the carried recurrent state's column k, which every
  // hidden unit reads (a gather from a computed tensor, held in the compute type the Values are).
  Value column(const Value& state, const Index& k) const {
    const auto e = bound(values);
    (void)e;
    return indexed.gather(state, domain, lane.boundCompute(), Indices{batchCoordinate(), indexed.broadcastIndex(k, domain)},
                          domain);
  }
  // Output `output`'s element at `coordinates`, read back from the loop-carried tensor `base` (not the output buffer:
  // it is written once, whole, after the loop), widened to compute.
  Value readCarried(int output, const Value& base, const Indices& coordinates) {
    const SlotOperand& operand = d.slot.outputs.at(static_cast<size_t>(output));
    if (coordinates.size() != operand.shape.size())
      THROW_EXCEPTION("tensorized carried region output coordinate rank mismatch");
    return bound(values).widen(indexed.gather(base, operand.shape, operand.type, coordinates, domain), operand.type);
  }
  void store(int output, const Indices& coordinates, const Value& value) {
    if (!coordinates.empty())
      THROW_EXCEPTION("tensorized carried region publishes complete output values only");
    const SlotOperand& operand = d.slot.outputs.at(static_cast<size_t>(output));
    indexed.checkValue(value, operand.shape, operand.type);
    io.write(output, {}, value);
  }
  // `base` with `updates` (compute values of the domain, narrowed to the output's storage type) written at the unique
  // in-bounds `coordinates`.
  Value scatterOutput(int output, const Value& base, const Indices& coordinates, const Value& updates) {
    const SlotOperand& operand = d.slot.outputs.at(static_cast<size_t>(output));
    if (coordinates.size() != operand.shape.size())
      THROW_EXCEPTION("tensorized carried region output coordinate rank mismatch");
    const Value stored = bound(values).narrow(updates, operand.type, values.compute);
    return indexed.scatterUnique(base, operand.shape, operand.type, coordinates, domain, stored);
  }
  // scatterOutput where the gate-domain predicate `mask` holds, `base` unchanged elsewhere: the functional form of a
  // predicated store. Both arms of the select are held in the output's storage type (Emitter::select's `held`), so the
  // lane selects between two stored values and converts neither.
  Value scatterOutputWhere(int output, const Value& base, const Indices& coordinates, const Value& updates,
                           const Value& mask) {
    const SlotOperand& operand = d.slot.outputs.at(static_cast<size_t>(output));
    if (coordinates.size() != operand.shape.size())
      THROW_EXCEPTION("tensorized carried region output coordinate rank mismatch");
    const auto e = bound(values);
    const Value stored = e.narrow(updates, operand.type, values.compute);
    const Value held = indexed.gather(base, operand.shape, operand.type, coordinates, domain);
    return indexed.scatterUnique(base, operand.shape, operand.type, coordinates, domain,
                                 e.select(mask, stored, held, operand.type));
  }

  // The whole-space in-place commit (W, ScanTemplates.h emitRecurrentScanProgram): the in-place-written INPUT `input` as
  // it holds it, in its storage type -- the base the commit selects into.
  Value heldInput(int input) {
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
    const Value source = io.read(input, {});
    indexed.checkValue(source, operand.shape, operand.type);
    return source;
  }
  // scatterOutputWhere for the written INPUT `input`: `updates` (compute values of the domain) narrowed to the input's
  // storage type at the unique in-bounds `coordinates` where the gate-domain predicate `mask` holds, `base` unchanged
  // elsewhere. Both arms of the select are held in the input's storage type, so every element is the narrowed update or
  // the input's own bits, never a blend.
  Value scatterInputWhere(int input, const Value& base, const Indices& coordinates, const Value& updates,
                          const Value& mask) {
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
    if (coordinates.size() != operand.shape.size())
      THROW_EXCEPTION("tensorized carried region written-input coordinate rank mismatch");
    const auto e = bound(values);
    const Value stored = e.narrow(updates, operand.type, values.compute);
    const Value held = indexed.gather(base, operand.shape, operand.type, coordinates, domain);
    return indexed.scatterUnique(base, operand.shape, operand.type, coordinates, domain,
                                 e.select(mask, stored, held, operand.type));
  }
  // The whole value of the written INPUT `input`, through DispatchIO::writeInput: the lane's executor lands it in the
  // input's own array before any output (LaneTableTraits::writtenInputsBeforeOutputs, which admission requires of the
  // form, carried::recurrentScanCommitReason). The `if constexpr` keeps the call out of a lane with no storeInputTensor.
  void storeInput(int input, const Indices& coordinates, const Value& value) {
    if (!coordinates.empty())
      THROW_EXCEPTION("tensorized carried region publishes complete written-input values only");
    if constexpr (LaneInputWrite<Lane>::available) {
      const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(input));
      indexed.checkValue(value, operand.shape, operand.type);
      io.writeInput(input, {}, value);
    } else {
      THROW_EXCEPTION("tensorized carried region in-place input write is not supported by this lane");
    }
  }
};

template <typename Lane>
TensorizedRegion<Lane> tensorizedDenseRecurrenceRegion(Lane& lane, const KernelLane<Lane>& tables,
                                                       DispatchIO<Lane>& io, const RowDispatch& d,
                                                       const KernelStage& stage,
                                                       const DenseRecurrenceGeometry& geometry) {
  return TensorizedRegion<Lane>(lane, tables, io, d, stage, std::vector<LongType>{geometry.batch, geometry.hidden});
}

// One invocation per state column of a (batch, head): the domain splits the value head into (query head, member of its
// group), so the grouped heads' index arithmetic is a scale and an add (ScanTemplates.h), never an index division.
template <typename Lane>
TensorizedRegion<Lane> tensorizedRecurrentScanRegion(Lane& lane, const KernelLane<Lane>& tables, DispatchIO<Lane>& io,
                                                     const RowDispatch& d, const KernelStage& stage) {
  const RecurrentScanContract& c = d.recurrentScan;
  const LongType group = std::max<LongType>(1, c.qkGroup);
  return TensorizedRegion<Lane>(lane, tables, io, d, stage,
                                std::vector<LongType>{c.batch, c.heads / group, group, c.c});
}

template <typename Lane>
void restoreTypes(Lane& lane, const RowDispatch& d, const KernelStage& stage) {
  const RouteVerdict why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
}

template <RowProgramKind K>
void unadmittedCarried() {
  const std::string message = "RowDispatch: " + carriedReason(K, "an unadmitted lane reached emission");
  THROW_EXCEPTION(message.c_str());
}

// An einsum contraction stage's streamed program: one GEMM accumulator, no
// epilogue parameters, in the stage's compute type.
inline MatmulProgram einsumContractProgram(const RowDispatch& d, const KernelStage& stage) {
  return matmulGemmProgram(1.0, 0.0, dispatchLaneTypes(d, stage).compute);
}

// gated_delta_rule's in-place commit form (RecurrentScanOperands::commitFlag, iArg 0 == 1): where the runtime flag is
// nonzero the final state is also written into stateIn (gated_delta_rule.h). Either region writes stateIn through
// DispatchIO::writeInput, so the lane must write an input in place (LaneInputWrite). A streamed region stores it under
// a WHEN on the flag (ScanTemplates.h emitRecurrentScanProgram). A whole-space region writes the whole stateIn once,
// stateIn <- select(flag, F, L) (W, ADR-0141): with stateIn and stateOut the same view (native admits it) a flag-0
// call leaves native's F there only if stateOut lands after stateIn, so the lane's executor must land written inputs
// before outputs (LaneTableTraits::writtenInputsBeforeOutputs, kernelspec::wholeSpacePublishOrder). Empty when the
// dispatch has no commit form or the lane carries it. The program-primitive table states the same
// (RECURRENT_SCAN_COMMIT: WHOLE declines unless LANE_WRITTEN_INPUTS_FIRST lifts it and requires LANE_INPUT_WRITE;
// POSITION requires LANE_INPUT_WRITE).
template <typename Lane>
RouteVerdict recurrentScanCommitReason(const RowDispatch& d, const KernelLane<Lane>& tables) {
  if (recurrentScanOperands(d).commitFlag < 0) return RouteVerdict();
  if constexpr (LaneWholeSpace<Lane>::value) {
    if (!tables.traits.writtenInputsBeforeOutputs)
      return std::string(tables.tensors.laneName()) +
             ": gated_delta_rule's in-place commit form (iArg 0 == 1) writes the whole stateIn <- select(flag, F, L), "
             "and this whole-space lane's executor does not land written inputs before outputs "
             "(LaneTableTraits::writtenInputsBeforeOutputs): with stateIn and stateOut on one buffer a flag-0 call "
             "would depend on the order of the two writes";
  }
  if constexpr (!LaneInputWrite<Lane>::available) {
    return std::string(tables.tensors.laneName()) +
           ": gated_delta_rule's in-place commit form (iArg 0 == 1) writes stateIn, and this lane has no "
           "in-place-written-input write primitive";
  } else {
    return RouteVerdict();
  }
}

}  // namespace carried

// ── RECURRENT_SCAN ─────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::RECURRENT_SCAN>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::RECURRENT_SCAN;
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (!carried::carriesRecurrentScanRegion<Lane>()) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("RECURRENT_SCAN admission: the program-primitive table admits a lane that carries no region");
    return carried::laneReason<Lane>(kind);
  } else {
    RouteVerdict why = carried::recurrentScanReason(d);
    if (!why.empty()) return why;
    // The in-place commit form, before any token or graph (the table's RECURRENT_SCAN_COMMIT blocks).
    why = carried::recurrentScanCommitReason<Lane>(d, tables);
    if (!why.empty()) return why;
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("RECURRENT_SCAN admission: the program-primitive table states no answer for this dispatch");
    const KernelStage& stage = stages.stages.at(s);
    const RecurrentScanProgram program = carried::recurrentScanProgram(d);
    const RecurrentScanOperands operands = carried::recurrentScanOperands(d);
    // The table's answer for the lane's presentation (ADR-0151 §7). POSITION (a streamed region): LOOP, WIDEN, NARROW,
    // FILL, BROADCAST, with SELECT for an actual-length operand and WHEN for a prefix output. WHOLE (the tensorized
    // region): the same without WHEN, plus TAKE and IOTA (the gathers and axis coordinates its provider presents), with
    // SELECT also for the prefix output's checkpoint select (conditionsOfRecurrentScan over the same
    // recurrentScanOperands).
    why = carried::requireCarriedTokens(kind, tables, answer.tokens);
    const LaneTypes values = dispatchLaneTypes(d, stage);
    const LaneTypes gates = carried::positionDomain(d, stage);
    for (const RecurrentScanGraphUse& use : recurrentScanGraphUses(program, operands)) {
      if (!why.empty()) break;
      why = carried::admitBoundGraph(lane, tables, use.gate ? gates : values, *use.graph, use.inputs, use.predicate,
                                     use.what);
    }
    // The tensorized program's whole-output fills (TensorizedRegion::fullOutput, ScanTemplates.h emitRecurrentScanProgram:
    // y, the prefix checkpoints when present, stateOut): each binds its output's storage-only type
    // (carried::fullOutputTypes), asked here exactly as emission binds it (admission == emission, ADR-0141). Only a
    // whole-space lane runs the tensorized region (emitFamilyStage below).
    if constexpr (LaneWholeSpace<Lane>::value) {
      for (const int output : {operands.output, operands.prefix, operands.stateOut}) {
        if (!why.empty()) break;
        if (output < 0) continue;
        why = bindLaneTypes(lane, carried::fullOutputTypes(values, d.slot.outputs.at(static_cast<size_t>(output))));
      }
    }
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::RECURRENT_SCAN>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesRecurrentScanRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::RECURRENT_SCAN>();
  } else {
    const KernelStage& stage = stages.stages.at(s);
    const RecurrentScanProgram program = carried::recurrentScanProgram(d);
    const RecurrentScanOperands operands = carried::recurrentScanOperands(d);
    if constexpr (LaneWholeSpace<Lane>::value) {
      // The in-place commit form reaches only a lane that lands written inputs before outputs
      // (carried::recurrentScanCommitReason).
      if (operands.commitFlag >= 0 && !tables.traits.writtenInputsBeforeOutputs)
        carried::unadmittedCarried<RowProgramKind::RECURRENT_SCAN>();
      // Every invocation at once: the program names no invocation (a tensorized region holds each column as an element
      // of its domain), so the index it is handed is the constant 0.
      auto region = carried::tensorizedRecurrentScanRegion(lane, tables, io, d, stage);
      row_dispatch::storeMemberRegion(
          stage, io,
          [&]() { emitRecurrentScanProgram(region, program, d.recurrentScan, operands, region.index(0)); }, epilogue);
    } else {
      auto region = carried::carriedRegion(lane, tables, io, d, stage, stages);
      row_dispatch::storeMemberRegion(
          stage, io, [&]() { emitRecurrentScanProgram(region, program, d.recurrentScan, operands, io.row()); },
          epilogue);
    }
    carried::restoreTypes(lane, d, stage);
  }
}

// ── TRIANGULAR_SOLVE ───────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::TRIANGULAR_SOLVE;
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (!carried::carriesRegion<Lane>()) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("TRIANGULAR_SOLVE admission: the program-primitive table admits a lane that carries no region");
    return carried::laneReason<Lane>(kind);
  } else {
    RouteVerdict why = carried::triangularSolveReason(d);
    if (!why.empty()) return why;
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("TRIANGULAR_SOLVE admission: the program-primitive table states no answer for this dispatch");
    const KernelStage& stage = stages.stages.at(s);
    // The table's answer (ADR-0151 §7): LOOP, WIDEN, NARROW, BROADCAST, unconditionally.
    why = carried::requireCarriedTokens(kind, tables, answer.tokens);
    const LaneTypes values = dispatchLaneTypes(d, stage);
    if (why.empty())
      why = carried::admitBoundGraph(lane, tables, values, triangularSolveStepGraph(), 3, false, "substitution step");
    if (why.empty())
      why = carried::admitBoundGraph(lane, tables, values, triangularSolveDivideGraph(), 2, false, "diagonal divide");
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::TRIANGULAR_SOLVE>();
  } else {
    const KernelStage& stage = stages.stages.at(s);
    const TriangularSolveGeometry geometry = carried::triangularSolveGeometryOf(d);
    auto region = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/0);
    row_dispatch::storeMemberRegion(
        stage, io, [&]() { emitTriangularSolveProgram(region, d.triangularSolve, geometry, io.row()); }, epilogue);
    carried::restoreTypes(lane, d, stage);
  }
}

// ── LINALG ─────────────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::LINALG>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::LINALG;
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if constexpr (!carried::carriesRegion<Lane>()) {
    if (!programAnswerDeclined(answer.state))
      THROW_EXCEPTION("LINALG admission: the program-primitive table admits a lane that carries no region");
    return carried::laneReason<Lane>(kind);
  } else {
    RouteVerdict why = carried::linalgReason(d);
    if (!why.empty()) return why;
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("LINALG admission: the program-primitive table states no answer for this dispatch");
    const KernelStage& stage = stages.stages.at(s);
    // The table's answer (ADR-0151 §7): LOOP, WHEN, WIDEN, NARROW, BROADCAST, FILL, unconditionally.
    why = carried::requireCarriedTokens(kind, tables, answer.tokens);
    if (why.empty()) why = tables.tensors.predicateRejection(PredicateScope::PER_LANE);
    const LaneTypes values = dispatchLaneTypes(d, stage);
    const LinalgGeometry geometry = carried::linalgGeometryOf(d);
    const LinalgGraphs graphs = linalgGraphsOf(geometry);
    for (const LinalgGraphUse& use : linalgGraphUses(geometry, graphs)) {
      if (!why.empty()) break;
      why = carried::admitBoundGraph(lane, tables, values, use.graph, use.inputs, use.predicate, use.what);
    }
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::LINALG>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::LINALG>();
  } else {
    const KernelStage& stage = stages.stages.at(s);
    const LinalgGeometry geometry = carried::linalgGeometryOf(d);
    auto region = carried::carriedRegion(lane, tables, io, d, stage, stages, /*scratch=*/0);
    row_dispatch::storeMemberRegion(
        stage, io, [&]() { emitLinalgProgram(region, geometry, io.row(), stage.part); }, epilogue);
    carried::restoreTypes(lane, d, stage);
  }
}

// ── DENSE_RECURRENCE ───────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::DENSE_RECURRENCE;
  if constexpr (!carried::carriesDenseRecurrenceRegion<Lane>()) {
    if (!programAnswerDeclined(programAdmissionOn<Lane>(d, tables).state))
      THROW_EXCEPTION("DENSE_RECURRENCE admission: the program-primitive table admits a lane that carries no region");
    return carried::laneReason<Lane>(kind);
  } else {
    RouteVerdict why = carried::denseRecurrenceReason(d);
    if (!why.empty()) return why;
    const KernelStage& stage = stages.stages.at(s);
    // The table's answer for the lane's presentation (ADR-0151 §7). POSITION (a streamed region): LOOP, WIDEN, NARROW,
    // FILL, BROADCAST. WHOLE (the tensorized region, every kind): the same plus TAKE and IOTA (the gathers and axis
    // coordinates its provider presents), with SELECT for a seqLen / maxTimeStep operand
    // (conditionsOfDenseRecurrence over the same denseRecurrenceGeometryOf).
    const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
    if (answer.state != ProgramAnswerState::DECLARED)
      THROW_EXCEPTION("DENSE_RECURRENCE admission: the program-primitive table states no answer for this dispatch");
    why = carried::requireCarriedTokens(kind, tables, answer.tokens);
    const LaneTypes values = dispatchLaneTypes(d, stage);
    const LaneTypes gates = carried::positionDomain(d, stage);
    const ExprGraph mac = denseRecurrenceMacGraph();
    const ExprGraph add = denseRecurrenceAddGraph();
    const ExprGraph mul = denseRecurrenceMulGraph();
    const ExprGraph round = denseRecurrenceRoundGraph();
    const ExprGraph live = denseRecurrenceLiveGraph();
    const ExprGraph advance = denseRecurrenceAdvanceGraph();
    const std::vector<double> none;
    const bool hasSeqLenMask = d.denseRecurrence.seqLenMaskSrc >= 0;
    for (const DenseRecurrenceGraphUse& use : denseRecurrenceGraphUses(
             d.denseRecurrence.program, mac, add, mul, round, none, d.denseRecurrence.maskSrc >= 0, hasSeqLenMask,
             &live, &advance)) {
      if (!why.empty()) break;
      LaneTypes types = use.gate ? gates : values;
      types.scalars = *use.scalars;
      why = carried::admitBoundGraph(lane, tables, types, *use.graph, use.inputs, use.predicate, use.what);
    }
    // The tensorized program's whole-output fills (TensorizedRegion::fullOutput, DenseRecurrenceTemplates.h): each binds
    // its output's storage-only type (carried::fullOutputTypes), asked here exactly as emission binds it
    // (admission == emission, ADR-0141). Only a whole-space lane runs the tensorized region (emitFamilyStage below).
    if constexpr (LaneWholeSpace<Lane>::value) {
      const DenseRecurrenceGeometry geometry = carried::denseRecurrenceGeometryOf(d);
      for (const int output : {geometry.hSeq, geometry.cSeq, geometry.hLast, geometry.cLast}) {
        if (!why.empty()) break;
        if (output < 0) continue;
        why = bindLaneTypes(lane, carried::fullOutputTypes(values, d.slot.outputs.at(static_cast<size_t>(output))));
      }
    }
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesDenseRecurrenceRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::DENSE_RECURRENCE>();
  } else {
    const KernelStage& stage = stages.stages.at(s);
    const DenseRecurrenceGeometry geometry = carried::denseRecurrenceGeometryOf(d);
    const ExprGraph mac = denseRecurrenceMacGraph();
    const ExprGraph add = denseRecurrenceAddGraph();
    const ExprGraph mul = denseRecurrenceMulGraph();
    const ExprGraph round = denseRecurrenceRoundGraph();
    if constexpr (LaneWholeSpace<Lane>::value) {
      auto region = carried::tensorizedDenseRecurrenceRegion(lane, tables, io, d, stage, geometry);
      row_dispatch::storeMemberRegion(
          stage, io,
          [&]() {
            emitDenseRecurrenceProgram(region, d.denseRecurrence.program, geometry, mac, add, mul, round,
                                       region.batchCoordinate());
          },
          epilogue);
    } else {
      auto region = carried::carriedRegion(lane, tables, io, d, stage, stages,
                                           geometry.runtimeLoop(d.denseRecurrence.program) ? 0 : -1);
      row_dispatch::storeMemberRegion(
          stage, io,
          [&]() {
            emitDenseRecurrenceProgram(region, d.denseRecurrence.program, geometry, mac, add, mul, round, io.row());
          },
          epilogue);
    }
    carried::restoreTypes(lane, d, stage);
  }
}

// ── EINSUM ─────────────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::EINSUM>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  constexpr RowProgramKind kind = RowProgramKind::EINSUM;
  if constexpr (!carried::carriesRegion<Lane>()) {
    return carried::laneReason<Lane>(kind);
  } else {
    const EinsumPlan plan = carried::einsumPlan(d);
    if (!plan.ok()) return plan.reason;
    if (s >= plan.stages.size()) return "einsum stage outside its plan";
    const KernelStage& stage = stages.stages.at(s);
    const EinsumStagePlan& part = plan.stages[s];
    const LaneTypes values = dispatchLaneTypes(d, stage);
    RouteVerdict why = carried::requireCarriedTokens(kind, tables,
                                                    {TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST});
    if (why.empty() && part.operands.size() == 1) {
      LongType chunks = 0;
      why = carried::einsumFoldChunks(part, tables.traits, chunks);
      if (why.empty() && !part.contracted.empty())
        why = carried::requireCarriedTokens(kind, tables, {TensorOp::LOOP, TensorOp::FILL});
      if (why.empty()) why = carried::admitBoundGraph(lane, tables, values, einsumSumGraph(), 2, false, "einsum sum");
    } else if (why.empty()) {
      why = bindLaneTypes(lane, values);
      if (why.empty())
        why = admitStreamedContract(lane, tables, carried::einsumContractProgram(d, stage), 0, {part.contraction}, 0,
                                    carried::einsumContractOrder(d, stage, part, tables.traits,
                                                                 dispatchExpandsContract(
                                                                     tables, d, ContractGeometry::POSITION_VECTORS)));
    }
    const RouteVerdict restore = bindLaneTypes(lane, values);
    return why.empty() ? restore : why;
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::EINSUM>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (!carried::carriesRegion<Lane>()) {
    carried::unadmittedCarried<RowProgramKind::EINSUM>();
  } else {
    using Value = typename Lane::Value;
    using Index = typename Lane::Index;
    using Labels = std::map<char, Index>;
    const KernelStage& stage = stages.stages.at(s);
    const EinsumPlan plan = carried::einsumPlan(d);
    const EinsumStagePlan& part = plan.stages.at(s);
    auto region = carried::carriedRegion(lane, tables, io, d, stage, stages);
    const Index position = io.row();
    // An operand element of the bound labels: a kernel input, or an earlier
    // stage's intermediate (scratch holds it in the output type).
    const auto readOperand = [&region, &lane, &io, &stage](const EinsumOperandView& view, const Labels& labels) -> Value {
      if (view.input >= 0) return io.read(view.input, einsumCoordinates(region, view, labels));
      return lane.loadScratch(io.scratchBase + carried::localScratch(stage, view.scratch),
                              einsumFlatElement(region, view.sub, view.shape, labels));
    };
    const auto storeResult = [&](const Labels& labels, const Value& value) {
      if (part.output >= 0) {
        std::vector<Index> coords;
        for (char label : part.outSub) coords.push_back(labels.at(label));
        io.write(part.output, coords, value);
      } else {
        lane.storeScratch(io.scratchBase + carried::localScratch(stage, part.scratch),
                          einsumFlatElement(region, part.outSub, part.outShape, labels),
                          value);
      }
    };
    const Labels labels = einsumOutputLabels(region, part, position);
    if (part.operands.size() == 1) {
      const EinsumOperandView& view = part.operands[0];
      const ExprGraph sum = einsumSumGraph();
      LongType chunks = 0;
      const std::string order = carried::einsumFoldChunks(part, tables.traits, chunks);
      if (!order.empty()) {
        const std::string message = "RowDispatch: " + carried::carriedReason(RowProgramKind::EINSUM, order) +
                                    " (an unadmitted fold reached emission)";
        THROW_EXCEPTION(message.c_str());
      }
      const Value folded = emitEinsumReduceProgram(region, part, sum, position, chunks, [&](const Labels& bound) {
        return region.bound(region.values).widen(readOperand(view, bound), view.type);
      });
      row_dispatch::storeMemberRegion(
          stage, io,
          [&]() {
            const auto e = region.bound(region.values);
            storeResult(labels, e.narrow(folded, part.outType, region.values.compute));
          },
          epilogue);
    } else {
      DispatchIO<Lane>* pio = &io;
      const LongType k = part.contraction;
      for (size_t j = 0; j < 2; ++j) {
        const EinsumOperandView view = part.operands[j];
        lane.bindStream(static_cast<int>(j), [&region, &readOperand, pio, view, labels, k, &part](Index at, char) {
          Labels bound = labels;
          einsumBindContracted(region, part, row_dispatch::clampBelow(at, k, *pio), bound);
          return readOperand(view, bound);
        });
      }
      carried::restoreTypes(lane, d, stage);
      const ContractOrder order =
          carried::einsumContractOrder(d, stage, part, tables.traits,
                                       dispatchExpandsContract(tables, d, ContractGeometry::POSITION_VECTORS));
      const std::vector<LongType> tile{order.tile};
      const Value value = emitStreamedContract(
          lane, tables, carried::einsumContractProgram(d, stage), 0, {k}, 0,
          {part.operands[0].type, part.operands[1].type}, part.outType, tile, {tile}, tile, {}, order);
      row_dispatch::storeMemberRegion(stage, io, [&]() { storeResult(labels, value); }, epilogue);
    }
    carried::restoreTypes(lane, d, stage);
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CARRIED_STAGE_HOOKS_H
