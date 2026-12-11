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

#ifndef LIBND4J_KERNELSPEC_KERNELTEMPLATES_H
#define LIBND4J_KERNELSPEC_KERNELTEMPLATES_H

#include <graph/kernelspec/KernelLaneTables.h>


// The one REDUCE template and the one normalization template (ADR-0141 §3).
//
// A reduction or normalization is written once, here, against neutral tensor
// tokens; the elementwise parts (maps, finalizes, prologue, epilogue, the
// native fold's step and merge) are KernelExpr graphs emitted through the one
// KernelExpr meta emitter. A backend lane contributes only statements: its
// ExprLaneTable for the ExprOps and a TensorLaneTable for the tensor tokens.
// No lane owns a reduction or normalization kernel of its own, and nothing
// here is keyed by an op name: the op's row says which program runs, the
// contract says over what.
//
// The order a reduction accumulates in is data. A lane whose backend reduces
// with its own primitive EMITs the REDUCE token; a lane that must reproduce
// the native association (Triton against native CUDA, raw-bit exact) lets the
// template EXPAND it from the other tokens in a ReduceOrder: the shape of the
// native block reduction, not code.
//
// A lane type provides, beyond the ExprLaneTable concept:
//   void bind(const ExprGraph& graph, std::vector<Value> inputs);
// which makes `inputs` the INPUT values of the next walk over `graph`. The
// template binds default-constructed values to admit a graph before any IR or
// array exists. Every input of one binding has the same shape.
//
// The vocabulary these templates read (TensorOp, TensorLaneTable, LaneTableTraits, KernelLane,
// KernelStage(s), the stage planners and native fold orders) is KernelLaneTables.h.

namespace sd {
namespace kernelspec {

namespace kernel_templates {

// Where a program's passes run: the shape every operand is presented in, the
// reduced axes in it, and the logical element count of each reduced slice. The
// presented extent of the reduced axes may exceed the count only along the
// last axis (a power-of-two row tensor); positions past the count are padding.
// `shape` / `extent` are the width the passes fold at. When padsOperands, the
// operands the caller holds are narrower on the last axis (operandExtent
// positions, the lane's logical row) and runPasses PADs them to `shape` once,
// before any pass: admitGeometry set it, from expandedPresentedExtent.
struct PassGeometry {
  std::vector<LongType> shape;
  std::vector<int> axes;
  std::vector<LongType> kept;  // shape with the reduced axes kept as size 1
  LongType count = 0;
  LongType extent = 0;
  LongType operandExtent = 0;
  bool padded = false;
  bool padsOperands = false;
  bool lastAxisOnly = false;
};

// Empty when `lane` emits `graph` over `inputs` INPUT values as a numeric value
// (`predicate`: as a boolean, the lane's own mask a SELECT reads).
// `inputBounds`, when given, is the interval each INPUT is proven to lie in.
// `scalars`/`convertedInputs`, when given, are orderedPickRejection's own
// bound-scalar-value and converted-input facts for `graph` (MapTemplates.h's
// own precise ones, say); a caller that has neither still gets the hazard
// check with the conservative (empty) defaults, never no check at all.
//
// This is the ONE place every RowProgramKind family's admission reaches a
// pick contract lane (oneDNN today; any future ACL/NNAPI/OpenVINO lane that
// declares one) through: after checkExprLane admits every node's own
// legality, a non-null exprs.pickContract() also runs orderedPickRejection
// (FusionHazards.h) over the same graph, mapping a rejection through
// exprs.orderedPickSupplyReason the same way MapTemplates.h's own call used
// to, so every caller's existing "return tables.exprs.legality(...)-shaped
// reason" plumbing keeps working unchanged. A lane with no pick contract
// (pickContract() == nullptr, true for every lane but oneDNN today) returns
// immediately, before orderedPickRejection's own composedBody/planExprWalk/
// planExprIdioms recompute of `graph` -- a lowering lane's admitGraph answer
// and cost are both unchanged. Before this, only MapTemplates.h's own
// admitKernelExprMap ran this check; every other family admitting a body
// through admitGraph (REDUCE step/merge/map/finalize, NORM prologue/
// epilogue/terms, CONTRACT leftPrologue/epilogue, optimizer/updater, scan,
// attention/attention-bp, indexed write, random, token, and LOSS_REDUCTION's
// own former special case in LossStageHooks.h) was blind to it, while
// OneDnnGraphBackend.cpp's oneDnnOrderedOperandSupply -- which walks the
// real emitted dg::op graph regardless of which family produced it --
// always caught it. Admission and production must agree for every family,
// not just MAP's.

template <typename Lane>
RouteVerdict admitGraph(Lane& lane, const ExprLaneTable<Lane>& exprs, const ExprGraph& graph, int inputs,
                        bool predicate = false, const std::vector<ExprBound>* inputBounds = nullptr,
                        const std::vector<double>* scalars = nullptr,
                        const std::vector<uint8_t>* convertedInputs = nullptr,
                        const ExprInputTypes* inputTypes = nullptr) {
  lane.bind(graph, std::vector<typename Lane::Value>(static_cast<size_t>(inputs)));
  const ExprWalkPlan plan = planExprWalk(graph);
  if (!plan.ok()) return plan.error;
  const bool boolean = plan.booleanValue[static_cast<size_t>(graph.rootIndex())] != 0;
  if (boolean != predicate) return boolean ? "its value is boolean" : "its value is not boolean";
  // `inputTypes` declares the type each input is held in where the caller states one (Emitter::map's), so
  // admission types the walk with the declarations emission binds.
  // A lane's ordered-pick NaN/tie convention is a report fact, never an admission input (user ruling
  // 2026-11-25); `scalars` and `convertedInputs` are accepted for callers that still pass them.
  (void)scalars;
  (void)convertedInputs;
  const RouteVerdict why = checkExprLane(lane, exprs, graph, plan, inputBounds, nullptr, nullptr, inputTypes);
  if (!why.empty()) return why;
  return RouteVerdict::admit();
}

template <typename Lane>
RouteVerdict requireTokens(const TensorLaneTable<Lane>& tensors, std::initializer_list<TensorOp> ops);

// ADR-0194: the lane emits LOOP and lowers its run-time trip count
// (Emitter::loopRuntime).
template <typename Lane>
RouteVerdict requireRuntimeLoop(const TensorLaneTable<Lane>& tensors) {
  const RouteVerdict loop = requireTokens(tensors, {TensorOp::LOOP});
  if (!loop.empty()) return loop;
  if (!tensors.lowersRuntimeLoopRounds())
    return std::string(tensors.laneName()) + " lowers no run-time LOOP trip count (ADR-0194)";
  return RouteVerdict::admit();
}

// A TAKE of `type`'s storage bits as `bits` (Emitter::takeBits): `bits` an integer of the storage's width, read by the
// lane's own bits TAKE (TensorLaneTable::takesStorageBits) or by its TAKE followed by its ADR-0141 retypeScratch.
template <typename Lane>
RouteVerdict admitTakeBits(const TensorLaneTable<Lane>& tensors, DataType type, DataType bits) {
  const RouteVerdict take = requireTokens(tensors, {TensorOp::TAKE});
  if (!take.empty()) return take;
  if (!DataTypeUtils::isZ(bits) || bits == DataType::BOOL ||
      DataTypeUtils::sizeOfElement(bits) != DataTypeUtils::sizeOfElement(type))
    return std::string(tensors.laneName()) + " TAKE of storage bits: " + DataTypeUtils::asString(bits) +
           " is not an integer of " + DataTypeUtils::asString(type) + "'s width";
  if (tensors.takesStorageBits() || HasScratchRetype<Lane>::value) return RouteVerdict::admit();
  return std::string(tensors.laneName()) +
         " neither takes storage bits in its TAKE nor reinterprets a taken value (retypeScratch, ADR-0141)";
}

template <typename Lane>
RouteVerdict requireTokens(const TensorLaneTable<Lane>& tensors, std::initializer_list<TensorOp> ops) {
  for (TensorOp op : ops) {
    const RouteVerdict reason = tensors.legality(op);
    if (!reason.empty()) return reason;
    // REDUCE and CONTRACT, and the structural READ / OFFSET / BELOW, are the
    // tokens a lane may EXPAND instead of emitting (TensorLaneTable::expand;
    // legality() above already checked an expansion's primitives); every
    // other token must be EMIT.
    if (op != TensorOp::REDUCE && op != TensorOp::CONTRACT && !tensorOpExpandsStructurally(op) &&
        tensors.mode(op) != TensorTokenMode::EMIT)
      return std::string(tensors.laneName()) + " does not emit " + tensorOpName(op);
  }
  return "";
}

// The ExprGraph an expanded OFFSET walks: Σ_i INPUT(i) · termScales[i] +
// bound, INPUT(i) the i-th varying axis's IOTA (Emitter::offset).
inline ExprGraph affineOffsetGraph(const std::vector<LongType>& termScales, LongType bound) {
  return exprGraphOf([&](ExprGraph& g) {
    Expr sum;
    for (size_t i = 0; i < termScales.size(); ++i) {
      Expr term = g.input(static_cast<int32_t>(i));
      if (termScales[i] != 1) term = term * g.c(static_cast<double>(termScales[i]));
      sum = i == 0 ? term : sum + term;
    }
    if (bound != 0) sum = sum + g.c(static_cast<double>(bound));
    return sum;
  });
}

// The ExprGraph an expanded BELOW maps over its IOTA: the position (INPUT(0)) below `point`, the bound
// already clamped to [0, width] (Emitter::below). admitBelow walks this same graph.
inline ExprGraph belowLessGraph(LongType point) {
  return exprGraphOf([point](ExprGraph& g) { return g.input(0) < g.c(static_cast<double>(point)); });
}

// The typed integer region the position-building tokens run in. A BELOW's IOTA and compare, and an
// OFFSET's affine walk, are index work: whenever the bound compute is not an integer holding every
// span (a float row), they run in an integer region the lane binds through its own bindTypes, never in
// the row's float type. `enter(type)` binds the row's types with compute `type` (INT32, then INT64),
// `leave` rebinds the row's own; each returns empty or why the lane cannot bind them. A
// needsReducePosition pass folds its carrier in the same region at INT64 (ExprOp::REDUCE_POSITION is
// always INT64, ADR-0154): its accumulator, step update, merge and finalize are INT64 values whatever
// the row's own compute type, and only the pass's map runs in the row's types. The dispatcher supplies
// the INT64 form (row_dispatch::positionRegion); bindLaneTypes records the typed form of every lane
// binding (laneIndexRegion).
struct PositionRegion {
  std::function<RouteVerdict(DataType)> enter;
  std::function<RouteVerdict()> leave;
  bool bound() const { return static_cast<bool>(enter) && static_cast<bool>(leave); }
};

// The index region of the types a lane is bound to. bindLaneTypes -- the one entry every central binding
// makes (a stage's own types, an index or position rebind, a restore) -- records here, once the lane's own
// bindTypes accepted `types`, the region that rebinds those same types with another integer compute
// (RowDispatch.h indexRegionOf). Admission (admitBelow, admitOffset) and emission (Emitter::below,
// Emitter::offset) read the record of the lane they run on, so every Emitter and every admission path
// reaches the region of the binding it runs under, however it was constructed. A lane never bound through
// bindLaneTypes has none: its expanded positions keep the in-place rule they had before the region existed
// (choosePositionType step 3), so the region only ever widens what a lane admits.
struct LaneIndexBinding {
  const void* lane = nullptr;
  PositionRegion region;
};

inline LaneIndexBinding& activeLaneIndexBinding() {
  static thread_local LaneIndexBinding binding;
  return binding;
}

inline void recordLaneIndexBinding(const void* lane, PositionRegion region) {
  LaneIndexBinding& binding = activeLaneIndexBinding();
  binding.lane = lane;
  binding.region = std::move(region);
}

// A copy, never a reference: entering the region rebinds the lane and so replaces the record.
template <typename Lane>
PositionRegion laneIndexRegion(const Lane& lane) {
  const LaneIndexBinding& binding = activeLaneIndexBinding();
  return binding.lane == static_cast<const void*>(&lane) ? binding.region : PositionRegion{};
}

inline bool positionTypeIsInteger(DataType type) {
  switch (type) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::INT64:
    case DataType::UINT64:
      return true;
    default:
      return false;
  }
}

// The integer types an expanded position's region is tried in, in order.
inline constexpr DataType kPositionIndexTypes[] = {DataType::INT32, DataType::INT64};

// Whether `type` holds every integer of every span exactly (positionSpanRejection).
inline bool positionSpansFit(DataType type, const std::vector<PositionSpan>& spans) {
  for (const PositionSpan& span : spans)
    if (!positionSpanRejection(type, span.first, span.second).empty()) return false;
  return true;
}

// The lane-independent half of choosePositionType: the type an expanded position over `spans` runs in for
// a lane bound to `compute` -- `compute` itself when an integer holds every span, else the first of
// kPositionIndexTypes that does, else `compute` (nothing fits: the existing in-place rule decides). The
// program-primitive table's mirror of admitBelow / admitOffset (ProgramPrimitives.cpp) reads it, so the
// binding it states for a walked graph is the binding admission walks it at.
inline DataType centralPositionType(DataType compute, const std::vector<PositionSpan>& spans) {
  if (positionTypeIsInteger(compute) && positionSpansFit(compute, spans)) return compute;
  for (DataType type : kPositionIndexTypes)
    if (positionSpansFit(type, spans)) return type;
  return compute;
}

// THE span rule of an expanded position-building token (OFFSET, BELOW, the
// IOTA they build from), shared verbatim by admission and emission so the two
// cannot disagree: every span against the position type the lane reports
// (LaneAccumulator -- its bound compute type), or, for a lane reporting none,
// against every type its IOTA covers (TensorLaneTable::seal requires one of
// the two). `compute` is the type the positions are computed in. Inside an
// integer position region (`inRegion`) the lane computes in exactly the
// region's type -- `compute` -- so that type alone is checked: the type the
// lane reported before the region, and the types its IOTA covers beyond it,
// are not where the positions are held. Emission (Emitter::requirePositionSpan,
// through choosePositionType) throws on a non-empty result; with the lane bound
// to the same types at both points, an admitted dispatch never reaches that
// throw.
template <typename Lane>
std::string expandedPositionRejection(const Lane& lane, const TensorLaneTable<Lane>& tensors, const char* token,
                                      const std::vector<PositionSpan>& spans,
                                      DataType compute = DataType::UNKNOWN, bool inRegion = false) {
  std::vector<DataType> types;
  if (compute != DataType::UNKNOWN) types.push_back(compute);
  const bool regionType = inRegion && compute != DataType::UNKNOWN;
  const DataType reported = LaneAccumulator<Lane>::of(lane);
  if (regionType) {
    // The region's type is the only one the positions are held in.
  } else if (reported != DataType::UNKNOWN) {
    if (reported != compute) types.push_back(reported);
  } else {
    for (DataType covered : tensors.coveredTypes(TensorOp::IOTA))
      if (covered != compute) types.push_back(covered);
  }
  for (DataType type : types)
    for (const PositionSpan& span : spans) {
      const std::string why = positionSpanRejection(type, span.first, span.second);
      if (!why.empty()) return std::string(tensors.laneName()) + " " + token + ": " + why;
    }
  return "";
}

// The ONE structural-coverage rule of an expanded OFFSET / BELOW (admitOffset, admitBelow): every
// primitive the expansion EMITS (TensorLaneTable::structuralPrimitives(token), the list seal()
// requires the lane to emit) holds the compute type the expansion binds, per the covers()
// declaration of the lane's table (an undeclared covers() holds every type). Emitted means: BELOW
// builds its IOTA and broadcasts its mask (Emitter::below); an OFFSET with varying axes builds
// each axis's IOTA and BROADCASTs it (Emitter::offset), one with none is a single FILL.
template <typename Lane>
std::string structuralCoverageRejection(const TensorLaneTable<Lane>& tensors, TensorOp token, DataType compute,
                                        bool varies) {
  for (TensorOp primitive : TensorLaneTable<Lane>::structuralPrimitives(token)) {
    if (token == TensorOp::OFFSET && (primitive == TensorOp::FILL ? varies : !varies)) continue;
    if (!tensors.coversType(primitive, compute))
      return std::string(tensors.laneName()) + " " + tensorOpName(primitive) + " does not hold " +
             elementTypeInfo(compute).name + " positions";
  }
  return "";
}

// The outcome of choosePositionType: the type an expanded position-building token computes in, and
// whether that is the integer position region (`region`, entered at `type` and left entered for the
// caller, who walks or builds inside it and then `finish`es) or the row's own binding (nothing entered).
// `why` is non-empty when no type holds the positions: the lane is then in the types it was bound to.
struct PositionChoice {
  DataType type = DataType::UNKNOWN;
  bool inRegion = false;
  PositionRegion region;
  std::string why;
  // `result`, once the lane is back in the types it was bound to before the choice.
  RouteVerdict finish(RouteVerdict result) const {
    if (!inRegion) return result;
    const RouteVerdict restore = region.leave();
    return result.empty() ? restore : result;
  }
};

// THE type rule of an expanded position-building token (BELOW, OFFSET, the IOTA they build from), the one
// sequence admission (admitBelow, admitOffset) and emission (Emitter::requirePositionSpan) both run. A
// candidate type is accepted only when EVERYTHING the expansion does at that type holds: the span rule,
// the structural coverage, and the lane's walk of the graph the expansion maps (`walk`: the BELOW `less`
// graph or the OFFSET affine graph; empty when the expansion maps none):
//   1. the bound `compute` is an integer and every check holds at it: the work is index work already,
//      in place;
//   2. otherwise the integer position region (laneIndexRegion): INT32, then INT64, the first whose spans
//      fit, whose region the lane binds (`enter(type)` is empty) and where every check holds at that type
//      (the span rule inRegion). The lane stays entered; the caller builds inside it and then `finish`es.
//      A failed candidate is left before the next one is tried;
//   3. no candidate -- including a lane with no region recorded (never bound through bindLaneTypes) --:
//      the in-place rule at `compute` decides exactly as it did before the region existed (its
//      admission, or its decline with its own words). So the rule only ever widens what is admitted:
//      every cell the in-place rule admitted is still admitted, in the region when the lane holds one.
template <typename Lane>
PositionChoice choosePositionType(Lane& lane, const TensorLaneTable<Lane>& tensors, TensorOp op, const char* token,
                                  const std::vector<PositionSpan>& spans, bool varies, DataType compute,
                                  const std::function<RouteVerdict()>& walk) {
  // Every check the expansion needs at `type`, in the order it builds: spans, structural coverage, walk.
  const auto holdsAt = [&](DataType type, bool inRegion) -> std::string {
    std::string why = expandedPositionRejection(lane, tensors, token, spans, type, inRegion);
    if (why.empty()) why = structuralCoverageRejection(tensors, op, type, varies);
    if (why.empty() && walk) why = walk().text();
    return why;
  };
  PositionChoice choice;
  const bool integral = positionTypeIsInteger(compute);
  std::string inPlace;
  if (integral) {
    inPlace = holdsAt(compute, false);
    if (inPlace.empty()) {
      choice.type = compute;
      return choice;
    }
  }
  const PositionRegion region = laneIndexRegion(lane);
  if (region.bound()) {
    for (DataType type : kPositionIndexTypes) {
      if (!positionSpansFit(type, spans)) continue;
      const RouteVerdict bound = region.enter(type);
      const std::string why = bound.empty() ? holdsAt(type, true) : bound.text();
      if (why.empty()) {
        choice.type = type;
        choice.inRegion = true;
        choice.region = region;
        return choice;
      }
      const RouteVerdict restore = region.leave();
      if (!restore.empty()) {
        choice.why = restore.text();
        return choice;
      }
    }
  }
  // Step 3: the in-place rule, unchanged (an integer compute already ran it above).
  choice.why = integral ? inPlace : holdsAt(compute, false);
  if (choice.why.empty()) choice.type = compute;
  return choice;
}

// The walk an expanded position runs at the candidate type: `graph` over `inputs` default inputs, through
// the lane's table -- the walk admitBelow / admitOffset always ran, now run per candidate.
template <typename Lane>
std::function<RouteVerdict()> positionWalk(Lane& lane, const ExprLaneTable<Lane>& exprs, const ExprGraph& graph,
                                           size_t inputs) {
  return [&lane, &exprs, &graph, inputs]() {
    lane.bind(graph, std::vector<typename Lane::Value>(inputs));
    return checkExprLane(lane, exprs, graph);
  };
}

// Empty when `lane` builds BELOW over `shape`, otherwise why not: the token's
// legality and -- an EXPANDed BELOW -- everything Emitter::below builds, in
// the order it builds it: the position type (choosePositionType: the bound
// compute when an integer holds the spans, else the integer position region
// at INT32 then INT64 the lane binds and holds them in), the span rule over
// the IOTA and point it computes (belowComputedSpans) and the IOTA coverage
// the lane's table declares, both at that type, and the lane's walk of the
// `less` graph (belowLessGraph, the one graph Emitter::below maps over that
// IOTA) inside the region, the row's own types rebound after.
// Every reachable expanded BELOW admits here: a lane expanding BELOW rejects
// CHUNK (TensorLaneTable::seal), so the streamed folds that mask chunks never
// reach it, and a presented-whole reduction admits its mask through
// admitGeometry's lane overload.
template <typename Lane>
RouteVerdict admitBelow(Lane& lane, const KernelLane<Lane>& tables, const std::vector<LongType>& shape) {
  RouteVerdict illegal = requireTokens(tables.tensors, {TensorOp::BELOW});
  if (!illegal.empty() || tables.tensors.mode(TensorOp::BELOW) != TensorTokenMode::EXPAND) return illegal;
  const LongType width = shape.empty() ? 1 : shape.back();
  const ExprGraph less = belowLessGraph(width);
  const PositionChoice choice =
      choosePositionType(lane, tables.tensors, TensorOp::BELOW, "BELOW", belowComputedSpans(shape), true,
                         lane.boundCompute(), positionWalk(lane, tables.exprs, less, 1));
  if (!choice.why.empty()) return choice.why;
  return choice.finish(RouteVerdict::admit());
}

// Empty when `lane` builds OFFSET over `shape` / `scales` / `bound` with its
// positions computed in `compute`, otherwise why not: the token's legality,
// and -- an EXPANDed OFFSET -- the one central span rule over every value the
// expansion computes (offsetComputedSpans), the IOTA coverage the lane's
// table declares, and the lane's walk of the affine graph. Every OFFSET
// producer admits through here with the compute type it binds at emission
// (MapTemplates index reads, RowDispatchTemplates whole-matmul addressing and
// positions, the random / attention / shape-constant stage hooks), so
// Emitter::offset's span check is unreachable for an admitted dispatch.
template <typename Lane>
RouteVerdict admitOffset(Lane& lane, const KernelLane<Lane>& tables, const std::vector<LongType>& shape,
                         const std::vector<LongType>& scales, LongType bound, DataType compute) {
  RouteVerdict illegal = requireTokens(tables.tensors, {TensorOp::OFFSET});
  if (!illegal.empty() || tables.tensors.mode(TensorOp::OFFSET) != TensorTokenMode::EXPAND) return illegal;
  std::vector<PositionSpan> spans;
  if (!offsetComputedSpans(shape, scales, bound, spans)) return "the OFFSET positions overflow INT64";
  std::vector<LongType> termScales;
  for (size_t d = 0; d < shape.size() && d < scales.size(); ++d)
    if (shape[d] > 1 && scales[d] != 0) termScales.push_back(scales[d]);
  // An OFFSET with no varying axis is one FILL: no graph to walk.
  const ExprGraph affine = termScales.empty() ? ExprGraph() : affineOffsetGraph(termScales, bound);
  const PositionChoice choice = choosePositionType(
      lane, tables.tensors, TensorOp::OFFSET, "OFFSET", spans, !termScales.empty(), compute,
      termScales.empty() ? std::function<RouteVerdict()>() : positionWalk(lane, tables.exprs, affine, termScales.size()));
  if (!choice.why.empty()) return choice.why;
  return choice.finish(RouteVerdict::admit());
}

// The graphs one pass runs through, by how the lane takes REDUCE: an emitted
// REDUCE maps every element, reduces and joins a non-identity start once
// through the merge; an expanded one folds with the step and merges partials.
struct PassGraphs {
  ExprGraph step;
  ExprGraph merge;
};

inline PassGraphs passGraphsOf(ReduceMonoid monoid, const ExprGraph& map, bool nanFirst = false) {
  PassGraphs graphs;
  if (reduceMonoidIsIndex(monoid)) return graphs;
  graphs.step = reduceStepOf(monoid, map, 0, 1, false, nanFirst);
  graphs.merge = reduceMergeOf(monoid, 0, 1, nanFirst);
  return graphs;
}

inline PassGraphs passGraphsOf(const ReducePass& pass) { return passGraphsOf(pass.monoid, pass.map, pass.nanFirst); }
inline PassGraphs passGraphsOf(const ReduceExtra& extra) { return passGraphsOf(extra.monoid, extra.map); }

// MOMENTS's 3 coupled slots -- count (slot 0, the pass's own accumulator),
// mean and M2 (slot 1 and 2, its extras) -- built with
// reduceStepOf/reduceMergeOf's (mySlot, totalSlots) overloads and
// ReduceContract's momentsUpdateMean/momentsUpdateM2, in the SAME slot order
// momentsVarianceProgram (impl/ReduceContract.cpp) lays its ReducePass +
// extras out, which is also the order foldStart/foldStep/foldMerge/foldFinish
// already index any pass's FoldState by. Every slot's step reads INPUT(0..2)
// = (count, mean, M2) before this element, INPUT(3) = the element; every
// slot's merge reads INPUT(0..2) = the lower partial's (count, mean, M2),
// INPUT(3..5) = the upper partial's -- count's graphs, built generically,
// never read mean or M2's positions; mean's and M2's read whichever of the
// others their own update needs (see momentsUpdateMean/M2's doc comments).
inline std::vector<PassGraphs> momentsPassGraphs() {
  std::vector<PassGraphs> slots(3);
  slots[0].step = reduceStepOf(ReduceMonoid::SUM, exprGraphOf([](ExprGraph& g) { return g.c(1.0); }), 0, 3);
  slots[0].merge = reduceMergeOf(ReduceMonoid::SUM, 0, 3);
  slots[1].step = exprGraphOf(
      [](ExprGraph& g) { return momentsUpdateMean(g.input(0), g.input(1), g.c(1.0), g.input(3)); });
  slots[1].merge = exprGraphOf(
      [](ExprGraph& g) { return momentsUpdateMean(g.input(0), g.input(1), g.input(3), g.input(4)); });
  slots[2].step = exprGraphOf([](ExprGraph& g) {
    return momentsUpdateM2(g.input(0), g.input(1), g.input(2), g.c(1.0), g.input(3), g.c(0.0));
  });
  slots[2].merge = exprGraphOf([](ExprGraph& g) {
    return momentsUpdateM2(g.input(0), g.input(1), g.input(2), g.input(3), g.input(4), g.input(5));
  });
  return slots;
}

// ONLINE_SOFTMAX's coupled slots -- max (slot 0, the pass's own accumulator)
// and one "mass-shaped" slot per entry of `extras` (slot 1 + x) -- built the
// same way momentsPassGraphs() builds count/mean/M2 above: every slot's step
// and merge read the WHOLE tuple (foldStep/foldMerge's convention), not just
// their own slot, because a mass-shaped slot's update needs the max both
// before and after this element folds in (ReduceContract.h's
// onlineSoftmaxMergeMax / onlineSoftmaxMergeMass doc comments). Unlike
// MOMENTS, whose slots fold the raw input unchanged (a fixed g.c(1.0) /
// g.input(0) map), ONLINE_SOFTMAX folds a row-specific expression -- the
// masked, scaled score for one key position -- so `scoreMap` is a parameter
// (the pass's own `map`) rather than a map rebuilt inline. A new element
// folds in as a singleton partial: its own max is its score, its own
// mass-shaped value is that slot's own contribution (exactly 1.0 for mass --
// exp(score - score) -- or, for a coupled accumulator beside mass, that
// accumulator's own per-element contribution, e.g. ATTENTION's headDim-wide
// P@V accumulator's per-feature V value); onlineSoftmaxMergeMass needs no
// special case for either (see its doc comment).
//
// `extras[0]` is the running mass itself: an unread placeholder exactly the
// way a MOMENTS ReducePass's own `extras[].monoid/map` are unread
// placeholders (momentsPassGraphs() above) -- its per-element contribution is
// always the literal 1.0, never derived from `extras[0].map`. `extras[1..]`
// are additional coupled accumulators folded beside mass with the identical
// rescale-and-accumulate shape (ReduceContract.h's onlineSoftmaxRescaleToward
// doc comment names this exact use: "the headDim-wide P@V accumulator slot
// ATTENTION's row program couples to the (max, mass) pair"); each
// `extras[x].map` (x >= 1) must be a single-input graph (`g.input(0)`) that
// evaluates to that slot's own per-element contribution for the SAME key
// position `scoreMap` scores -- the caller (e.g. AttentionStageHooks.h's
// device-block fold) precomputes that value itself (a V read at this slot's
// feature) and passes it through the chunk position this function reserves
// for extras[x], never re-deriving addressing inside this graph. Called with
// `extras` empty, this degenerates to a plain running MAX of `scoreMap`
// (slot 0 only) -- a caller that wants mass must supply at least one extra.
//
// Slot 0 (max) reuses the public reduceStepOf/reduceMergeOf(MAX, ...): a
// plain running max of independent partials' max fields is exactly a MAX
// reduction (reduceUpdate(MAX, acc, m) = sdMax(m, acc), the same max VALUE
// onlineSoftmaxMergeMax's softmaxRowMax computes -- both pick whichever
// operand is strictly greater and are tie-indifferent, since neither keeps a
// position, only a value), the same precedent logSumExpProgram's own row-max
// pass already uses. Every other slot cannot reuse reduceStepOf: its update
// needs the WHOLE tuple, which reduceUpdate's 2-operand (acc, element)
// signature cannot express (it throws for ONLINE_SOFTMAX), so its step/merge
// are built directly, shifting scoreMap's (and, for x >= 1, extras[x].map's)
// own inputs past the `totalSlots` state slots with the same
// copySubtreeInto() reduceStepOf uses internally (ReduceContract.h declares
// it for exactly this). scoreMap is always shifted to land at chunk position
// 0 (every slot recomputes the SAME score); extras[x].map (x >= 1) is shifted
// to land at chunk position x, so a caller's chunk is laid out as
// [score, extras[1]'s value, extras[2]'s value, ...] (extras[0]/mass needs no
// chunk position at all, being the literal constant 1.0).
//
// A MASKED element (its score is softmaxMaskedScore(), the lane's -inf) weighs
// zero: it adds no mass and no accumulator contribution. A singleton partial
// whose max is -inf would otherwise keep its own mass/value whole --
// onlineSoftmaxFrame's rescale is the literal 1.0 for a side still at the
// masked score, the guard that is right for an EMPTY partial (mass 0) but not
// for a fresh element whose own mass is 1 -- so a causal/window/-inf-biased key
// would count as a visible one.
//
// A coupled accumulator extra (x >= 1) folds in one of two forms, chosen by
// its own ReduceExtra::monoid:
//   - SUM: the deferred numerator (sum of weight * value in the running max's
//     frame, rescaled with the mass); the caller's finalize divides by mass.
//   - ONLINE_SOFTMAX: the NORMALIZED running mean (numerator / mass, kept
//     invariant to the max-frame rescale), merged by onlineSoftmaxMergeMean
//     below, so no reciprocal is ever applied to an unnormalized numerator --
//     native's FlashNormalizeBeforePv contract (attentionNormalizeBeforePv,
//     AttentionContract.h) for every storage type whose accumulator has no
//     headroom over its own range. Its finalize reads the slot as it is.
inline Expr onlineSoftmaxMergeMean(Expr xMax, Expr xMass, Expr xMean, Expr yMax, Expr yMass, Expr yMean) {
  ExprGraph& g = *xMax.graph();
  const Expr newMax = onlineSoftmaxMergeMax(xMax, yMax);
  // The SAME per-side weights onlineSoftmaxMergeMass sums into the merged mass.
  const Expr xWeight = xMass * onlineSoftmaxRescaleToward(xMax, newMax);
  const Expr yWeight = yMass * onlineSoftmaxRescaleToward(yMax, newMax);
  // Both sums below are the same two-product shape onlineSoftmaxMergeMass
  // states a boundary for above, and for the identical reason: native's
  // sequential fold (FlashAttentionHelper.cu) never evaluates two products
  // feeding one add here either -- the normalized P@V accumulator's actual
  // update is sharedOutput[d] = sharedOutput[d] * tileOldWeight + acc, one
  // product (tileOldWeight, itself already materialized through the same
  // __syncthreads round-trip Step 3 uses for mass) added to a plain
  // completed sum (acc). materializedSum states that identical boundary
  // here so this row's own device-block emission never needs to guess which
  // of the two weighted means the lane may fuse.
  const Expr mass = materializedSum(xWeight, yWeight);
  const Expr empty = eq(mass, g.c(0.0));
  const Expr divisor = select(empty, g.c(1.0), mass);
  // Each side keeps its share (<= 1) of the merged mass: no intermediate
  // exceeds the larger mean's magnitude.
  return select(empty, g.c(0.0), materializedSum(xMean * (xWeight / divisor), yMean * (yWeight / divisor)));
}

inline std::vector<PassGraphs> onlineSoftmaxPassGraphs(const ExprGraph& scoreMap,
                                                        const std::vector<ReduceExtra>& extras = {}) {
  const int totalSlots = 1 + static_cast<int>(extras.size());
  std::vector<PassGraphs> slots(static_cast<size_t>(std::max(totalSlots, 1)));
  slots[0].step = reduceStepOf(ReduceMonoid::MAX, scoreMap, 0, std::max(totalSlots, 1));
  slots[0].merge = reduceMergeOf(ReduceMonoid::MAX, 0, std::max(totalSlots, 1));
  auto recomputeScore = [&scoreMap, totalSlots](ExprGraph& g) {
    std::vector<int32_t> shifted(static_cast<size_t>(scoreMap.inputArity()));
    for (size_t i = 0; i < shifted.size(); ++i) shifted[i] = static_cast<int32_t>(i) + totalSlots;
    return copySubtreeInto(g, scoreMap, scoreMap.rootIndex(), shifted);
  };
  for (int slot = 1; slot < totalSlots; ++slot) {
    // slot 1 is extras[0] (mass): its per-element contribution is always the
    // literal 1.0, extras[0].map unread. slot s >= 2 is extras[s - 1] (a
    // coupled accumulator beside mass, e.g. one P@V feature): its map's
    // single input is shifted to chunk position (s - 1), chunk position 0
    // being reserved for the re-derived score every slot shares.
    const bool isMass = (slot == 1);
    const bool normalized = !isMass && extras[static_cast<size_t>(slot - 1)].monoid == ReduceMonoid::ONLINE_SOFTMAX;
    const ExprGraph* valueMap = isMass ? nullptr : &extras[static_cast<size_t>(slot - 1)].map;
    slots[static_cast<size_t>(slot)].step = exprGraphOf([&recomputeScore, slot, totalSlots, isMass, normalized,
                                                          valueMap](ExprGraph& g) {
      const Expr score = recomputeScore(g);
      // softmaxMaskedScore() is the lane's -inf (OnlineSoftmaxTemplates.h).
      const Expr masked = eq(score, g.c(-std::numeric_limits<double>::infinity()));
      const Expr live = select(masked, g.c(0.0), g.c(1.0));
      if (isMass) return onlineSoftmaxMergeMass(g.input(0), g.input(slot), score, live);
      std::vector<int32_t> shiftedValue(static_cast<size_t>(valueMap->inputArity()));
      for (size_t i = 0; i < shiftedValue.size(); ++i)
        shiftedValue[i] = static_cast<int32_t>(i) + totalSlots + slot - 1;
      const Expr value = select(masked, g.c(0.0), copySubtreeInto(g, *valueMap, valueMap->rootIndex(), shiftedValue));
      // A fresh element is the singleton partial (score, live, value): its
      // mean IS its value, its deferred numerator weight * value = value.
      if (normalized) return onlineSoftmaxMergeMean(g.input(0), g.input(1), g.input(slot), score, live, value);
      return onlineSoftmaxMergeMass(g.input(0), g.input(slot), score, value);
    });
    slots[static_cast<size_t>(slot)].merge = exprGraphOf([slot, totalSlots, normalized](ExprGraph& g) {
      if (normalized)
        return onlineSoftmaxMergeMean(g.input(0), g.input(1), g.input(slot), g.input(totalSlots),
                                      g.input(totalSlots + 1), g.input(totalSlots + slot));
      return onlineSoftmaxMergeMass(g.input(0), g.input(slot), g.input(totalSlots), g.input(totalSlots + slot));
    });
  }
  return slots;
}

// Every FoldState slot's PassGraphs, in the order foldStart/foldStep/foldMerge/
// foldFinish index a pass's FoldState by: slot 0 the pass's own, slot 1 + e
// extras[e]'s. Empty for every row but MOMENTS today. MOMENTS's 3 slots are
// coupled (mean and M2's own updates read other slots' values), unlike any
// extras[] a non-MOMENTS pass could have (independent accumulators folded in
// the same sweep, e.g. Jaccard's primary MIN beside a MAX extra) -- it builds
// its PassGraphs through momentsPassGraphs() above rather than
// passGraphsOf(extra.monoid, extra.map), so a MOMENTS ReducePass's own
// extras[].monoid/map are unread placeholders.
//
// For every other pass, each independent slot still maps and merges through
// reduceStepOf/reduceMergeOf's (mySlot, totalSlots) overloads over the SAME
// whole-tuple INPUT convention MOMENTS uses -- a single-slot monoid's graph
// only ever references its own INPUT(mySlot) (and shifts its map/merge's own
// operands past totalSlots), so it maps slot-wise and ignores the rest of
// the tuple foldStep/foldMerge now always hands it. No row gives a pass
// non-empty extras today (reduceMonoidIsIndex passes never carry extras;
// MOMENTS is the one user of ReducePass::extras so far), so totalSlots == 1
// and this is exactly passGraphsOf(pass.monoid, pass.map)'s existing graph --
// built directly here instead so a future multi-slot, non-MOMENTS pass (e.g.
// a MIN pass with a MAX extra) needs no further change to this function.
inline std::vector<PassGraphs> passGraphsPerSlotOf(const ReducePass& pass) {
  if (pass.monoid == ReduceMonoid::MOMENTS) return momentsPassGraphs();
  if (pass.monoid == ReduceMonoid::ONLINE_SOFTMAX) return onlineSoftmaxPassGraphs(pass.map, pass.extras);
  const int totalSlots = 1 + static_cast<int>(pass.extras.size());
  std::vector<PassGraphs> graphsPerSlot;
  if (!reduceMonoidIsIndex(pass.monoid))
    graphsPerSlot.push_back(PassGraphs{
        reduceStepOf(pass.monoid, pass.map, 0, totalSlots, pass.mapMaterialized, pass.nanFirst),
        reduceMergeOf(pass.monoid, 0, totalSlots, pass.nanFirst)});
  else
    graphsPerSlot.push_back(PassGraphs{});
  for (size_t x = 0; x < pass.extras.size(); ++x) {
    const ReduceExtra& extra = pass.extras[x];
    const int mySlot = 1 + static_cast<int>(x);
    graphsPerSlot.push_back(PassGraphs{reduceStepOf(extra.monoid, extra.map, mySlot, totalSlots),
                                        reduceMergeOf(extra.monoid, mySlot, totalSlots)});
  }
  return graphsPerSlot;
}

// LaneExpandsOrderedReduce (the lane-declared kExpandsOrderedReduce fact reduceExpands below reads)
// is admission vocabulary: KernelLaneTables.h.

inline bool reduceOrderIsTrivial(const ReduceOrder& o) { return o.lanes <= 1 && o.chunks <= 1 && o.blocks <= 1; }

// ONE predicate used by BOTH admission and emission (so they cannot diverge). True for a real
// EXPAND lane unconditionally (unchanged); true for an EMIT lane that declares
// kExpandsOrderedReduce only when the dispatcher resolved a non-trivial order -- a lane without the
// trait, or an EMIT lane handed a null/trivial order, takes exactly the branch it took before this
// predicate existed.
template <typename Lane>
bool reduceExpands(const TensorLaneTable<Lane>& tensors, const ReduceOrder* order) {
  const TensorTokenMode mode = tensors.mode(TensorOp::REDUCE);
  if (mode == TensorTokenMode::EXPAND) return true;
  return mode == TensorTokenMode::EMIT && LaneExpandsOrderedReduce<Lane>::value && order != nullptr &&
         !reduceOrderIsTrivial(*order);
}
template <typename Lane>
bool reduceExpands(const KernelLane<Lane>& tables, const ReduceOrder* order) {
  return reduceExpands<Lane>(tables.tensors, order);
}

// The typed region a needsReducePosition pass's fold state lives in. ExprOp::REDUCE_POSITION is
// always INT64 (ADR-0154), so FIRST_MATCH / LAST_MATCH's accumulator, its step update, merge and
// finalize are INT64 values whatever the row's own compute type; only the pass's map (the match
// condition over the row's data) runs in the row's type. `enter` binds the INT64 region, `leave`
// rebinds the row's own types; each returns empty or why the lane cannot bind them. The dispatcher
// supplies both (row_dispatch::positionRegion); a pass that needs one and has none is declined.
// (PositionRegion itself is declared above expandedPositionRejection: the position-building tokens
// share it, with `enter` taking the integer type.)

// The typed region a pass accumulating apart from the program's compute type
// (ReducePass::accumulator) runs in -- its map, fold and finalize, every one
// in that type over the row's own storage and scalars. `enter(type)` binds the
// row's types with compute `type`, `leave` rebinds the row's own; each returns
// empty or why the lane cannot bind them. `ambient` is the row's compute type,
// the one the pass's operands cross in from and its value crosses back to.
// The dispatcher supplies it (row_dispatch::accumulatorRegion); a pass that
// needs one and has none is declined.
struct AccumulatorRegion {
  std::function<RouteVerdict(DataType)> enter;
  std::function<RouteVerdict()> leave;
  DataType ambient = DataType::UNKNOWN;
  bool bound() const {
    return static_cast<bool>(enter) && static_cast<bool>(leave) && ambient != DataType::UNKNOWN;
  }
};

// Whether `pass` accumulates apart from `ambient`, the program's compute type.
inline bool passAccumulatesApart(const ReducePass& pass, DataType ambient) {
  return pass.accumulator != DataType::UNKNOWN && pass.accumulator != ambient;
}

// The order `pass` folds in under its program's `order`. A MOMENTS pass folds
// each slice as native SummaryStatsReduce does on the host -- one serial Welford
// walk (summarystatsreduce.cpp's execScalar and per-TAD loop), never the
// threaded chunks a host SUM over every axis takes -- so host chunks drop to the
// serial order; the same rule nativeCpuReduceOrder applies to a whole MOMENTS
// program, here per pass for a program that mixes the two (layer_norm_bp).
inline ReduceOrder passFoldOrder(const ReducePass& pass, const ReduceOrder& order) {
  if (pass.monoid != ReduceMonoid::MOMENTS || order.chunks <= 1) return order;
  ReduceOrder serial = order;
  serial.chunks = 1;
  return serial;
}

// Rebinds a region's `leave` on scope exit: one pass's admission inside its
// accumulator region returns from many points, every one of them back in the
// row's own types.
struct AccumulatorScope {
  const AccumulatorRegion* region = nullptr;
  AccumulatorScope() = default;
  AccumulatorScope(const AccumulatorScope&) = delete;
  AccumulatorScope& operator=(const AccumulatorScope&) = delete;
  ~AccumulatorScope() {
    if (region != nullptr) region->leave();
  }
};

// A needsReducePosition pass's fold update alone: the kept accumulator (INPUT 0) against one already
// mapped candidate (INPUT 1) -- reduceStepOf over the identity map, so the pass's own map runs apart in
// the row's types and only this update runs in the position region.
inline ExprGraph positionStepOf(ReduceMonoid monoid) {
  return reduceStepOf(monoid, exprGraphOf([](ExprGraph& g) { return g.input(0); }));
}

// The one-node graph of a position carrier's fold-state literal: a CONST_F tagged as the INT64 position
// carrier (markPositionCarrierConst), exactly as matchPositionProgram tags its own sentinel. Emission maps it
// through the position region (positionCarrierFoldValue); admission walks the same graph there (admitPasses).
inline ExprGraph positionCarrierGraph(double value) {
  return exprGraphOf([value](ExprGraph& g) {
    const Expr literal = g.c(value);
    g.markPositionCarrierConst(literal);
    return literal;
  });
}

// Every graph in `graphs` admitted (each over its own input count) inside `region`, the row's own
// types rebound after; empty or the first rejection.
template <typename Lane>
RouteVerdict admitPositionGraphs(Lane& lane, const KernelLane<Lane>& tables, const PositionRegion* region,
                                const std::vector<std::pair<const ExprGraph*, int>>& graphs, bool lastPredicate) {
  if (region == nullptr || !region->bound())
    return std::string(tables.tensors.laneName()) +
           " folds an INT64 position carrier, and the invocation binds no position region";
  RouteVerdict illegal = region->enter(DataType::INT64);
  for (size_t i = 0; illegal.empty() && i < graphs.size(); ++i)
    illegal = admitGraph(lane, tables.exprs, *graphs[i].first, graphs[i].second,
                         lastPredicate && i + 1 == graphs.size());
  const RouteVerdict restore = region->leave();
  return illegal.empty() ? restore : illegal;
}

// Empty when `lane` emits every graph `passes` needs, each pass's map (and its
// extras') over `numStreams` data operands. Pass p reads the p earlier values;
// an index pass must be the last and keep its position (index passes carry no
// extras: ReducePass::extras is only ever non-empty on a value-monoid pass).
// `finalizeIsPredicate`: the row's own declared output is BOOL (reduce_bool's
// All/Any/IsFinite/... family), so the LAST pass's finalize is admitted as a
// predicate -- its value is the lane's own boolean, exactly like a MAP body
// whose signature describes BOOL (MapTemplates.h's `plan.outputs[k].boolean`)
// -- rather than a numeric value. Every earlier pass's finalize stays
// numeric: a subsequent pass reads it arithmetically (the `earlier` INPUT
// slots below), never as a mask. `order`: the row's own dispatched ReduceOrder, when the caller has
// one (nullptr everywhere a fold's own order isn't yet threaded this far) -- read only through
// reduceExpands, so a lane without kExpandsOrderedReduce never changes behavior. `position`: the
// INT64 region a needsReducePosition pass folds in (PositionRegion); such a pass is declined without.
// `accumulation`: the region a pass accumulating apart from the row's compute type
// (ReducePass::accumulator) is admitted in, its graphs and fold under that type; such a pass is
// declined without.
template <typename Lane>
RouteVerdict admitPasses(Lane& lane, const KernelLane<Lane>& tables, const std::vector<ReducePass>& passes,
                        int numStreams = 1, bool finalizeIsPredicate = false, const ReduceOrder* order = nullptr,
                        const PositionRegion* position = nullptr, const AccumulatorRegion* accumulation = nullptr) {
  RouteVerdict illegal = tables.tensors.legality(TensorOp::REDUCE);
  if (!illegal.empty()) return illegal;
  const bool regionBound = accumulation != nullptr && accumulation->bound();
  const DataType ambient = regionBound ? accumulation->ambient : LaneAccumulator<Lane>::of(lane);
  for (size_t p = 0; p < passes.size(); ++p) {
    const ReducePass& pass = passes[p];
    const std::string where = "pass " + std::to_string(p) + " ";
    const int earlier = static_cast<int>(p);
    // Each pass in its own fold order (passFoldOrder), as runPasses emits it.
    ReduceOrder ownOrder;
    if (order != nullptr) ownOrder = passFoldOrder(pass, *order);
    const bool expanded = reduceExpands(tables, order != nullptr ? &ownOrder : nullptr);
    // A pass accumulating apart is admitted inside its region, where the lane
    // reports the region's type; its operands and value cross by NARROW/WIDEN.
    AccumulatorScope scope;
    if (passAccumulatesApart(pass, ambient)) {
      if (!regionBound)
        return where + "accumulates in " + elementTypeInfo(pass.accumulator).name +
               ", and the invocation binds no accumulator region";
      illegal = requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
      if (illegal.empty()) illegal = accumulation->enter(pass.accumulator);
      if (!illegal.empty()) return where + "accumulator region: " + illegal;
      scope.region = accumulation;
    }
    // A per-monoid supply makes the whole slot a native region; a per-monoid
    // accumulator coverage declines an emitted fold the lane does not cover. A pass
    // whose own REDUCE expands (`expanded`) never reaches the lane's library REDUCE,
    // so only the generic supply of its monoid applies (TensorLaneTable::foldLegality).
    // A position carrier's fold accumulates its INT64 position, never the row's type.
    const DataType accumulator = pass.needsReducePosition ? DataType::INT64 : LaneAccumulator<Lane>::of(lane);
    illegal = tables.tensors.foldLegality(pass.monoid, accumulator, expanded, pass.nanFirst, reduceMapDropsNaN(pass.map));
    for (size_t x = 0; illegal.empty() && x < pass.extras.size(); ++x)
      illegal = tables.tensors.foldLegality(pass.extras[x].monoid, accumulator, expanded, /*nanFirst=*/false,
                                            reduceMapDropsNaN(pass.extras[x].map));
    if (!illegal.empty()) return where + illegal;
    if (reduceMonoidIsIndex(pass.monoid)) {
      if (p + 1 != passes.size()) return where + "is a position a subsequent pass reads";
      const ExprNode& root = pass.finalize.nodes()[static_cast<size_t>(pass.finalize.rootIndex())];
      if (root.op != ExprOp::INPUT || root.index != 0) return where + "finalizes a position with arithmetic";
      const IndexPick pick = indexPickOf(pass.monoid);
      if (expanded) {
        // The template folds (value, position) pairs: foldStep / foldMerge keep
        // a pair through indexBeatsOf / indexTiesOf masks and PRECEDES, and a
        // noneUnlessPositive finish masks the position through indexHoldsOf.
        illegal = requireTokens(tables.tensors, {TensorOp::POSITIONS, TensorOp::PRECEDES, TensorOp::SELECT});
        if (!illegal.empty()) return where + "reduces to a position: " + illegal;
        illegal = admitGraph(lane, tables.exprs, indexBeatsOf(pass.monoid), 2, true);
        if (illegal.empty()) illegal = admitGraph(lane, tables.exprs, indexTiesOf(), 2, true);
        if (illegal.empty() && pick.noneUnlessPositive) illegal = admitGraph(lane, tables.exprs, indexHoldsOf(), 1, true);
        if (!illegal.empty()) return where + "picks a position: " + illegal;
      } else if (!indexPickIsFirstExtreme(pass.monoid)) {
        // An emitted REDUCE keeps the first extreme position and nothing else.
        return where + "picks a " + reduceMonoidName(pass.monoid) + " position, which " +
               tables.tensors.laneName() + "'s emitted " + tensorOpName(TensorOp::REDUCE) +
               " (a first-extreme argmax / argmin) does not";
      }
      illegal = admitGraph(lane, tables.exprs, pass.map, numStreams + earlier);
      if (!illegal.empty()) return where + "map: " + illegal;
      continue;
    }
    if (pass.needsReducePosition) {
      // FIRST_MATCH / LAST_MATCH (matchPositionProgram): the map in the row's own types, the fold
      // update, merge and finalize in the INT64 position region -- exactly the split emission runs
      // (foldStep, foldMerge, finalizePass, emittedPass).
      if (!pass.extras.empty()) return where + "folds a position carrier beside extras";
      illegal = admitGraph(lane, tables.exprs, pass.map, numStreams + earlier);
      if (!illegal.empty()) return where + "map: " + illegal;
      const ExprGraph step = positionStepOf(pass.monoid);
      const ExprGraph merge = reduceMergeOf(pass.monoid);
      std::vector<std::pair<const ExprGraph*, int>> graphs;
      if (expanded) graphs.push_back({&step, 2});
      if (expanded || pass.start != reduceMonoidIdentity(pass.monoid)) graphs.push_back({&merge, 2});
      // The fold state's start literal (foldStart, emittedPass) and the identity literal a padded fold
      // masks to are INT64 carrier values mapped in the position region (positionCarrierFoldValue): the
      // lane walks the very graphs emission maps.
      const ExprGraph startLiteral = positionCarrierGraph(pass.start);
      const ExprGraph identityLiteral = positionCarrierGraph(reduceMonoidIdentity(pass.monoid));
      graphs.push_back({&startLiteral, 0});
      graphs.push_back({&identityLiteral, 0});
      graphs.push_back({&pass.finalize, 2 + earlier});
      illegal = admitPositionGraphs(lane, tables, position, graphs, p + 1 == passes.size() && finalizeIsPredicate);
      if (!illegal.empty()) return where + "position fold: " + illegal;
      // Every expanded fold of a position carrier (foldStep) reads each chunk's positions through
      // POSITIONS (Emitter::positions); an emitted REDUCE (emittedPass) binds the reduced shape and axes
      // instead and applies no POSITIONS. `expanded` is the reduceExpands decision runPasses makes for
      // this pass. admitStreamedReduce passes no order and requires an EXPAND REDUCE, so it is true there.
      if (expanded) {
        illegal = requireTokens(tables.tensors, {TensorOp::POSITIONS});
        if (!illegal.empty()) return where + "folds a position carrier: " + illegal;
      }
      continue;
    }
    // MOMENTS has no monoid identity (SummaryStatsData's own merge, update(),
    // short-circuits on n == 0 rather than joining through a fixed value --
    // see ReduceContract.h's doc comment on ReduceMonoid::MOMENTS) --
    // reduceMonoidIdentity() throws for it, so identityStart is forced true
    // (its 3 slots legitimately all start at their own 0.0, which is exactly
    // what lets EXPAND join every partial from the same start once).
    const bool momentsPass = pass.monoid == ReduceMonoid::MOMENTS;
    const bool onlineSoftmaxPass = pass.monoid == ReduceMonoid::ONLINE_SOFTMAX;
    const bool coupledPass = momentsPass || onlineSoftmaxPass;
    const bool identityStart = coupledPass || pass.start == reduceMonoidIdentity(pass.monoid);
    const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
    // MOMENTS's 3 slots (and ONLINE_SOFTMAX's 2: max, mass) are coupled
    // through the whole-tuple foldStep/foldMerge convention
    // (KernelTemplates.h's momentsPassGraphs()/onlineSoftmaxPassGraphs() doc
    // comments) the EXPAND template's fold runner builds. An emitted MOMENTS
    // pass is instead one REDUCE statement returning all three slots
    // (Emitter::reduceMoments, emittedPass), its accumulator coverage already
    // checked above; ONLINE_SOFTMAX has no such statement.
    if (onlineSoftmaxPass && !expanded)
      return where + "is a " + reduceMonoidName(pass.monoid) +
             " pass, which only the EXPAND template folds (its coupled slots have no single-join REDUCE form)";
    if (momentsPass && !expanded && pass.extras.size() != 2)
      return where + "is a MOMENTS pass without its (mean, M2) extras";
    if (expanded) {
      // Every partial starts at the pass's start: once per partial, which is the
      // program's single join only for an idempotent MAX / MIN.
      if ((pass.monoid == ReduceMonoid::SUM || pass.monoid == ReduceMonoid::PROD) && !identityStart)
        return where + "starts a " + reduceMonoidName(pass.monoid) +
               " away from its identity, which an expanded REDUCE joins once per partial";
      const int slotCount = static_cast<int>(graphsPerSlot.size());
      illegal = admitGraph(lane, tables.exprs, graphsPerSlot[0].step, slotCount + numStreams + earlier);
      if (!illegal.empty()) return where + "step: " + illegal;
      illegal = admitGraph(lane, tables.exprs, graphsPerSlot[0].merge, 2 * slotCount);
      if (!illegal.empty()) return where + "merge: " + illegal;
    } else {
      illegal = admitGraph(lane, tables.exprs, pass.map, numStreams + earlier);
      if (!illegal.empty()) return where + "map: " + illegal;
      if (!identityStart) {
        illegal = admitGraph(lane, tables.exprs, graphsPerSlot[0].merge, 2);
        if (!illegal.empty()) return where + "merge: " + illegal;
      }
    }
    for (size_t x = 0; x < pass.extras.size(); ++x) {
      const ReduceExtra& extra = pass.extras[x];
      const std::string whereExtra = where + "extras[" + std::to_string(x) + "] ";
      // Same reduceMonoidIdentity() guard as the pass's own slot above: a
      // MOMENTS pass's extras (mean, M2) carry ReduceMonoid::MOMENTS too, and
      // an ONLINE_SOFTMAX pass's one extra (mass) carries ReduceMonoid::
      // ONLINE_SOFTMAX the same way.
      const bool extraIdentityStart = extra.monoid == ReduceMonoid::MOMENTS ||
                                       extra.monoid == ReduceMonoid::ONLINE_SOFTMAX ||
                                       extra.start == reduceMonoidIdentity(extra.monoid);
      if (expanded) {
        if ((extra.monoid == ReduceMonoid::SUM || extra.monoid == ReduceMonoid::PROD) && !extraIdentityStart)
          return whereExtra + "starts a " + reduceMonoidName(extra.monoid) +
                 " away from its identity, which an expanded REDUCE joins once per partial";
        const int slotCount = static_cast<int>(graphsPerSlot.size());
        illegal = admitGraph(lane, tables.exprs, graphsPerSlot[1 + x].step, slotCount + numStreams + earlier);
        if (!illegal.empty()) return whereExtra + "step: " + illegal;
        illegal = admitGraph(lane, tables.exprs, graphsPerSlot[1 + x].merge, 2 * slotCount);
        if (!illegal.empty()) return whereExtra + "merge: " + illegal;
      } else {
        illegal = admitGraph(lane, tables.exprs, extra.map, numStreams + earlier);
        if (!illegal.empty()) return whereExtra + "map: " + illegal;
        if (!extraIdentityStart) {
          illegal = admitGraph(lane, tables.exprs, graphsPerSlot[1 + x].merge, 2);
          if (!illegal.empty()) return whereExtra + "merge: " + illegal;
        }
      }
    }
    const bool lastPass = p + 1 == passes.size();
    illegal = admitGraph(lane, tables.exprs, pass.finalize, 2 + static_cast<int>(pass.extras.size()) + earlier,
                         lastPass && finalizeIsPredicate);
    if (!illegal.empty()) return where + "finalize: " + illegal;
  }
  return "";
}

// Empty when the passes run over operands presented in `shape`, reducing
// `axes`, `count` logical elements per slice; fills `geometry`.
template <typename Lane>
RouteVerdict admitGeometry(const TensorLaneTable<Lane>& tensors, const std::vector<ReducePass>& passes,
                          const std::vector<LongType>& shape, const std::vector<int>& axes, LongType count,
                          const ReduceOrder* order, PassGeometry& geometry) {
  const int rank = static_cast<int>(shape.size());
  geometry.shape = shape;
  geometry.axes = axes;
  geometry.kept = shape;
  geometry.count = count;
  geometry.extent = 1;
  for (size_t i = 0; i < axes.size(); ++i) {
    const int axis = axes[i];
    if (axis < 0 || axis >= rank || (i > 0 && axis <= axes[i - 1]))
      return "the reduced axes are not ascending, distinct axes of the presented rank-" + std::to_string(rank) +
             " shape";
    geometry.extent *= shape[static_cast<size_t>(axis)];
    geometry.kept[static_cast<size_t>(axis)] = 1;
  }
  if (count < 0 || geometry.extent < count)
    return "the presented shape " + shapeText(shape) + " holds " + std::to_string(geometry.extent) +
           " elements of each reduced slice, the contract reduces " + std::to_string(count);
  geometry.lastAxisOnly = axes.size() == 1 && axes[0] == rank - 1;
  geometry.padded = geometry.extent > count;
  geometry.operandExtent = geometry.extent;
  geometry.padsOperands = false;
  bool index = false;
  for (const ReducePass& pass : passes) index = index || reduceMonoidIsIndex(pass.monoid);

  RouteVerdict illegal = requireTokens(tensors, {TensorOp::FILL, TensorOp::BROADCAST});
  if (!illegal.empty()) return illegal;
  if (reduceExpands<Lane>(tensors, order)) {
    if (!geometry.lastAxisOnly) return std::string(tensors.laneName()) + " expands REDUCE over the last axis only";
    if (geometry.extent < 1)
      return std::string(tensors.laneName()) + " expands REDUCE over a non-empty axis, the presented one holds " +
             std::to_string(geometry.extent);
    if (order == nullptr || !powerOfTwo(order->lanes) || !powerOfTwo(order->group))
      return std::string(tensors.laneName()) + " expands REDUCE, and the invocation gives no power-of-two order";
    // Chunk k of a grid is positions kS .. kS + S - 1, which halving a
    // presented axis does not cut for S not a power of two.
    if (order->blocks != 1)
      return std::string(tensors.laneName()) + " presents the slice whole, and the order spreads it across " +
             std::to_string(order->blocks) + " blocks, which only a streamed reduction (CHUNK) folds";
    // The fold halves its axis, so it runs over the next power of two: a presented extent short of one is
    // PADded to it (expandedPresentedExtent, the width emission pads to), its positions past the count masked
    // to the pass identity by the same SELECT / BELOW an already padded axis uses -- the identity-padded halving
    // tree native's partials (all starting at the identity) form over a short slice.
    const LongType presented = expandedPresentedExtent(geometry.extent);
    if (presented != geometry.extent) {
      illegal = requireTokens(tensors, {TensorOp::PAD});
      if (!illegal.empty()) return illegal;
      geometry.shape.back() = presented;
      geometry.extent = presented;
      geometry.padded = true;
      geometry.padsOperands = true;
    }
    return requireTokens(tensors, {TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
  }
  if (geometry.padded) {
    if (!geometry.lastAxisOnly) return "a padded reduction pads the last axis only";
    if (index) return "a position is not taken over a padded axis";
    return requireTokens(tensors, {TensorOp::SELECT, TensorOp::BELOW});
  }
  return "";
}

// admitGeometry, then -- every geometry whose reduction masks with BELOW (a
// padded emitted REDUCE, an expanded one) -- that BELOW's central admission
// (admitBelow) over the widest mask the passes take: the presented last axis,
// or the order's lanes. An emitted padded pass over a position carrier masks its
// INT64 positions with BELOW in the position region (emittedPass), so that
// BELOW is admitted there too. Every admission path uses this overload; the
// tensors-only form remains for emission recomputing the admitted geometry.
template <typename Lane>
RouteVerdict admitGeometry(Lane& lane, const KernelLane<Lane>& tables, const std::vector<ReducePass>& passes,
                          const std::vector<LongType>& shape, const std::vector<int>& axes, LongType count,
                          const ReduceOrder* order, PassGeometry& geometry,
                          const PositionRegion* position = nullptr) {
  RouteVerdict illegal = admitGeometry(tables.tensors, passes, shape, axes, count, order, geometry);
  if (!illegal.empty()) return illegal;
  if (!geometry.padded && !reduceExpands(tables, order)) return "";
  std::vector<LongType> masked = geometry.shape.empty() ? std::vector<LongType>{1} : geometry.shape;
  if (order != nullptr) masked.back() = std::max<LongType>(masked.back(), order->lanes);
  illegal = admitBelow(lane, tables, masked);
  if (!illegal.empty() || !geometry.padded) return illegal;
  bool masksPositions = false;
  for (const ReducePass& pass : passes) {
    ReduceOrder ownOrder;
    if (order != nullptr) ownOrder = passFoldOrder(pass, *order);
    if (pass.needsReducePosition && !reduceExpands(tables, order != nullptr ? &ownOrder : nullptr))
      masksPositions = true;
  }
  if (!masksPositions) return "";
  if (position == nullptr || !position->bound())
    return std::string(tables.tensors.laneName()) +
           " folds an INT64 position carrier, and the invocation binds no position region";
  illegal = position->enter(DataType::INT64);
  if (illegal.empty()) illegal = admitBelow(lane, tables, geometry.shape.empty() ? std::vector<LongType>{1} : geometry.shape);
  const RouteVerdict restore = position->leave();
  return illegal.empty() ? restore : illegal;
}

// A position affine in LOOP rounds: offset + Σ scales[i] · rounds[i]. Where a
// streamed token's chunk starts, or where BELOW bounds.
template <typename Value>
struct Affine {
  std::vector<Value> rounds;
  std::vector<LongType> scales;
  LongType offset = 0;

  static Affine at(LongType offset) {
    Affine a;
    a.offset = offset;
    return a;
  }
  Affine plus(const Value& round, LongType scale) const {
    Affine a = *this;
    a.rounds.push_back(round);
    a.scales.push_back(scale);
    return a;
  }
};

// The ONE pass a value a lane already presents whole folds through: `monoid` over the identity
// map (the element itself) with the identity start and the identity finalize. Admission
// (admitPresentedFold), emission (Emitter::reduce, which runs the pass admission hands back in
// PresentedFold::pass) and any fact source that names this fold build it here, never by
// restating the construction.
inline ReducePass presentedFoldPass(ReduceMonoid monoid) {
  return reducePass(monoid, reduceMonoidIdentity(monoid), exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                    exprGraphOf([](ExprGraph& g) { return g.input(0); }));
}

// The fold of a value a lane already presents whole: one pass of `monoid`, in
// one block over the full reduced extent.
struct PresentedFold {
  ReducePass pass;
  ReduceOrder order;
  PassGeometry geometry;
};

// Empty when `lane` folds a value it presents whole in `shape` over `axes` by
// `monoid`: through its own REDUCE, or -- a lane that EXPANDs REDUCE -- through
// the in-register ReduceOrder fold the forward REDUCE template runs, which
// `fold` then describes. Not the last axis, a lane with no PAD for an extent
// that is not a power of two (admitGeometry pads it to the next one), or no
// synthetic order the geometry can run is a rejection.
template <typename Lane>
RouteVerdict admitPresentedFold(Lane& lane, const KernelLane<Lane>& tables, const std::vector<LongType>& shape,
                               const std::vector<int>& axes, ReduceMonoid monoid, PresentedFold& fold,
                               const ReduceOrder* order = nullptr) {
  const DataType accumulator = LaneAccumulator<Lane>::of(lane);
  // The one predicate emission reads (Emitter::reduce): whether this call's own REDUCE expands.
  const bool expanded = reduceExpands(tables, order);
  const RouteVerdict supplied = tables.tensors.foldLegality(monoid, accumulator, expanded);
  LongType extent = 1;
  for (int axis : axes) extent *= shape.at(static_cast<size_t>(axis));
  if (!supplied.empty()) return supplied;
  // `order`: the site's own centrally dispatched ReduceOrder (nullptr where a caller has none,
  // which reduces reduceExpands to exactly the mode == EXPAND test this replaces) -- read only
  // through reduceExpands and the blocks check below, so a lane without kExpandsOrderedReduce, or
  // a caller with no order, takes exactly the branch it took before this parameter existed.
  if (!expanded) return tables.tensors.foldCarrierRejection(monoid, accumulator, extent);
  // This fold always presents `value` whole, in one block -- a dispatched order that spreads the
  // same reduction across more than one block (a streamed/CHUNK-only association) cannot be
  // reproduced by folding it here; decline exactly as admitGeometry's own expanded-REDUCE check
  // does, instead of silently folding it whole with the wrong association.
  if (order != nullptr && order->blocks != 1)
    return std::string(tables.tensors.laneName()) + " presents the value whole, and the order spreads it across " +
           std::to_string(order->blocks) + " blocks, which only a streamed reduction (CHUNK) folds";
  fold.pass = presentedFoldPass(monoid);
  // lanes/group/blocks stay the presented-whole, one-block shape regardless of `order`; `chunks`
  // carries the real dispatched chunk count forward so runPasses' presentedChunkedPass/expandedPass
  // choice (below) matches the same association native's own chunked merge runs.
  // The width is the one admitGeometry pads the presented axis to (expandedPresentedExtent): a short extent folds
  // as the halving tree over its identity-padded slots, never a width the axis cannot supply.
  const int width = static_cast<int>(expandedPresentedExtent(extent));
  fold.order = ReduceOrder{width, width, 1, order != nullptr ? order->chunks : 0};
  // runPasses folds under fold.order, whose own expansion it decides (an extent of one has the trivial
  // order, which a lane with kExpandsOrderedReduce emits through its own REDUCE): admitted the same way.
  if (!reduceExpands(tables, &fold.order)) {
    const RouteVerdict inexact = tables.tensors.foldCarrierRejection(monoid, accumulator, extent);
    if (!inexact.empty()) return inexact;
  }
  RouteVerdict illegal = admitPasses(lane, tables, {fold.pass}, /*numStreams=*/1, false, &fold.order);
  if (illegal.empty()) illegal = admitGeometry(lane, tables, {fold.pass}, shape, axes, extent, &fold.order, fold.geometry);
  return illegal;
}

// The tokens and the KernelExpr walk, as the templates call them. A statement
// runs only after admission, so a failure here is a lane defect.
template <typename Lane>
struct Emitter {
  using Value = typename Lane::Value;

  Lane& lane;
  const KernelLane<Lane>& tables;
  // Optional typed-region re-entry. Shared folds may call a source/LOOP
  // body in another domain; every emitted primitive must restore its own
  // compute/storage binding, including when used through this base adapter.
  std::function<void()> enter;
  // The INT64 region a needsReducePosition pass folds in, when the dispatcher binds one.
  PositionRegion position;
  // The region a pass accumulating apart from the row's compute type runs in, when the dispatcher
  // binds one (ReducePass::accumulator).
  AccumulatorRegion accumulation;

  // The emitter of `position`: each primitive it emits binds the INT64 region first. This emitter's
  // own primitives rebind the row's types through `enter`, which the binding dispatcher sets.
  Emitter positionRegion() const {
    if (!position.bound() || !enter)
      THROW_EXCEPTION("a needsReducePosition pass reached its fold template with no INT64 position region bound");
    const auto bind = position.enter;
    return Emitter{lane, tables,
                   [bind]() {
                     const RouteVerdict why = bind(DataType::INT64);
                     if (!why.empty()) THROW_EXCEPTION(why.c_str());
                   },
                   position};
  }

  // The emitter of a pass accumulating in `type`: each primitive it emits binds the accumulator
  // region at `type` first. This emitter's own primitives rebind the row's types through `enter`
  // (accumulationEmitter sets it).
  Emitter accumulatorRegion(DataType type) const {
    if (!accumulation.bound() || !enter)
      THROW_EXCEPTION("a pass accumulating apart from its row's type reached its fold template with no "
                      "accumulator region bound");
    const auto bind = accumulation.enter;
    return Emitter{lane, tables,
                   [bind, type]() {
                     const RouteVerdict why = bind(type);
                     if (!why.empty()) THROW_EXCEPTION(why.c_str());
                   },
                   PositionRegion{}, accumulation};
  }

  static void at(TensorTokenArgs<Value>& args, const Affine<Value>& where) {
    args.operands = where.rounds;
    args.scales = where.scales;
    args.bound = where.offset;
  }

  std::vector<Value> apply(TensorTokenArgs<Value> args) const {
    if (enter) enter();
    // After `enter`: a position rebind changes the binding the constant
    // resolves against.
    if (args.op == TensorOp::FILL || args.op == TensorOp::PAD) {
      if (args.hasIntegerConstant && lane.integerWidth() != 0) {
        args.literal.present = true;
        args.literal.integral = true;
        args.literal.type = lane.boundCompute();
        const int width = lane.integerWidth();
        const uint64_t raw = static_cast<uint64_t>(args.integerConstant);
        args.literal.bits = width >= 64 ? raw : (raw & ((uint64_t{1} << width) - 1));
        args.literal.value = static_cast<double>(args.integerConstant);
      } else {
        args.literal = resolveExprLiteral(args.constant, lane.boundCompute(), lane.integerWidth() != 0);
      }
    }
    const ProgramPresentation& presentation = activeProgramPresentation();
    args.perPosition = heldPerPosition(presentation, args.shape);
    args.publish = args.op == TensorOp::BROADCAST && publishesRowValue(presentation, args.shape);
    if (enter && args.body) {
      const auto body = args.body;
      const auto reenter = enter;
      args.body = [body, reenter](const std::vector<Value>& carried, const Value& round) {
        reenter();
        auto result = body(carried, round);
        reenter();
        return result;
      };
    }
    const EmittingPrimitiveScope emitting("TENSOR", tensorOpName(args.op), lane.boundCompute(), lane.integerWidth());
    return tables.tensors.apply(lane, args);
  }

  Value one(TensorTokenArgs<Value> args) const {
    const TensorOp op = args.op;
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != 1) {
      const std::string message = std::string(tables.tensors.laneName()) + " " + tensorOpName(op) + " returned " +
                                  std::to_string(values.size()) + " values";
      THROW_EXCEPTION(message.c_str());
    }
    return values[0];
  }

  Value widen(const Value& value, DataType type) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::WIDEN;
    args.operands = {value};
    args.type = type;
    return one(std::move(args));
  }

  Value narrow(const Value& value, DataType type, DataType from = DataType::UNKNOWN) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::NARROW;
    args.operands = {value};
    args.type = type;
    args.from = from;
    return one(std::move(args));
  }

  Value fill(const std::vector<LongType>& shape, double constant) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::FILL;
    args.shape = shape;
    args.constant = constant;
    return one(std::move(args));
  }

  Value fillInt(const std::vector<LongType>& shape, LongType integerConstant) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::FILL;
    args.shape = shape;
    args.constant = static_cast<double>(integerConstant);
    args.hasIntegerConstant = true;
    args.integerConstant = integerConstant;
    return one(std::move(args));
  }

  // `value` extended along its last axis with `constant` up to the last extent of `shape` (TensorOp::PAD).
  Value pad(const Value& value, const std::vector<LongType>& shape, double constant) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::PAD;
    args.operands = {value};
    args.shape = shape;
    args.constant = constant;
    return one(std::move(args));
  }

  // The four whole-space norm tokens (U26 unit 2): a lane maps them in its
  // own table before any row reaches one, and admission (admitNorm's gated
  // declines, when the whole-space lowerings land) requires them of the rows
  // that state the matching primitive.

  // A clipped, zero-filled window of `value` along `axis`: every position's
  // window [p - before, p + after] clipped to the axis extent, zero-filled
  // outside it (TensorOp::WINDOW; the windowed NORM's per-position fold).
  Value window(const Value& value, const std::vector<LongType>& shape, int axis, LongType before, LongType after) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::WINDOW;
    args.operands = {value};
    args.shape = shape;
    args.axes = {axis};
    args.bound = before;
    args.scales = {after};
    return one(std::move(args));
  }

  // `value` folded through the declared {lanes, group} tree (TensorOp::
  // TREE_FOLD; the row-statistics NORM's per-row fold), accumulating in
  // `type`.
  Value treeFold(const Value& value, const std::vector<LongType>& shape, ReduceMonoid monoid, int lanes, int group,
                 DataType type) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::TREE_FOLD;
    args.operands = {value};
    args.shape = shape;
    args.monoid = monoid;
    args.scales = {static_cast<LongType>(lanes), static_cast<LongType>(group)};
    args.type = type;
    return one(std::move(args));
  }

  // The elements of `value` at one per-row data-dependent position along
  // `axis` (TensorOp::GATHER_ROW; the hard-label term's gathered row term);
  // `position` is the already-computed per-row position value.
  Value gatherRow(const Value& value, const Value& position, const std::vector<LongType>& shape, int axis) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::GATHER_ROW;
    args.operands = {value, position};
    args.shape = shape;
    args.axes = {axis};
    return one(std::move(args));
  }

  // The class position of `value`'s element along `axis` as a value
  // (TensorOp::CLASS_POSITION; the gradient's hard-label target).
  Value classPosition(const Value& value, const std::vector<LongType>& shape, int axis) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::CLASS_POSITION;
    args.operands = {value};
    args.shape = shape;
    args.axes = {axis};
    return one(std::move(args));
  }

  Value broadcast(const Value& value, const std::vector<LongType>& shape) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::BROADCAST;
    args.operands = {value};
    args.shape = shape;
    return one(std::move(args));
  }

  Value reshape(const Value& value, const std::vector<LongType>& shape) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::RESHAPE;
    args.operands = {value};
    args.shape = shape;
    return one(std::move(args));
  }

  std::pair<Value, Value> halves(const Value& value, int axis, const std::vector<LongType>& shape) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::HALVES;
    args.operands = {value};
    args.axes = {axis};
    args.shape = shape;
    std::vector<Value> parts = apply(std::move(args));
    if (parts.size() != 2) {
      const std::string message =
          std::string(tables.tensors.laneName()) + " HALVES returned " + std::to_string(parts.size()) + " values";
      THROW_EXCEPTION(message.c_str());
    }
    return {parts[0], parts[1]};
  }

  // Whether the lane folds a tree's levels in one fixed-width loop
  // (TensorOp::HALVING_LOOP) instead of one HALVES per level.
  bool loopsHalvingTrees() const { return tables.tensors.mode(TensorOp::HALVING_LOOP) == TensorTokenMode::EMIT; }

  // `carried` folded along the last axis of `shape` by the halving tree, every
  // level through `merge` (the lower halves then the upper halves, to the next
  // level's values) stated over `shape` (TensorOp::HALVING_LOOP): the values
  // kept over that axis as size 1.
  std::vector<Value> halvingLoop(std::vector<Value> carried, const std::vector<LongType>& shape,
                                 typename TensorTokenArgs<Value>::Body merge) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::HALVING_LOOP;
    args.operands = std::move(carried);
    args.shape = shape;
    args.axes = {static_cast<int>(shape.size()) - 1};
    args.body = std::move(merge);
    const size_t count = args.operands.size();
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != count) {
      const std::string message = std::string(tables.tensors.laneName()) + " HALVING_LOOP carried " +
                                  std::to_string(count) + " values out as " + std::to_string(values.size());
      THROW_EXCEPTION(message.c_str());
    }
    return values;
  }

  Value below(const std::vector<LongType>& shape, const Affine<Value>& bound) const {
    if (tables.tensors.mode(TensorOp::BELOW) == TensorTokenMode::EXPAND) {
      noteEmittedTensorOp(tensorOpName(TensorOp::BELOW), true);
      // IOTA < bound along the last axis, the bound clamped to [0, width]
      // (BELOW's point may be negative or past the axis). The expanding lane
      // rejects CHUNK (TensorLaneTable::seal), so no streamed fold moves the
      // bound with LOOP rounds.
      if (!bound.rounds.empty())
        THROW_EXCEPTION("an expanded BELOW reached a bound that moves with LOOP rounds");
      const LongType width = shape.empty() ? 1 : shape.back();
      const LongType point = std::max<LongType>(0, std::min<LongType>(bound.offset, width));
      // The IOTA and the compare are index work: choosePositionType (the rule admitBelow ran) picks
      // the integer type they run in -- a float row's mask is built in the integer position region,
      // its BOOL result crossing back to the row's types when the region is left.
      // The walk admitBelow ran per candidate: belowLessGraph(width), the same graph and inputs.
      const ExprGraph admitted = belowLessGraph(width);
      const PositionChoice choice = requirePositionSpan(TensorOp::BELOW, "BELOW", belowComputedSpans(shape), true,
                                                        positionWalk(lane, tables.exprs, admitted, 1));
      const Emitter r = positionEmitter(choice);
      // The mask varies along the last axis only: compared there, then the
      // map broadcasts it over `shape` (one input, so one binding shape).
      const std::vector<LongType> rankOf = shape.empty() ? std::vector<LongType>{1} : shape;
      const Value positions = r.iota(rankOf, static_cast<int>(rankOf.size()) - 1, width);
      const ExprGraph less = belowLessGraph(point);
      const Value mask = r.map(less, {positions}, shape);
      finishPosition(choice);
      return mask;
    }
    TensorTokenArgs<Value> args;
    args.op = TensorOp::BELOW;
    at(args, bound);
    args.shape = shape;
    return one(std::move(args));
  }

  // The positions 0 .. extent - 1 along `axis` of a shape that is 1
  // elsewhere, in the lane's compute type (TensorOp::IOTA). Its callers
  // (below, offset) run it inside the type choosePositionType picked, after the
  // central span rule over every span they compute, this IOTA's included.
  Value iota(const std::vector<LongType>& shape, int axis, LongType extent) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::IOTA;
    args.shape.assign(shape.size(), 1);
    args.shape[static_cast<size_t>(axis)] = extent;
    args.axes = {axis};
    return one(std::move(args));
  }

  // The central type rule at emission of an expanded position: the same
  // choosePositionType admitOffset / admitBelow run at admission over the same
  // spans (the integer compute in place, else the integer position region at
  // INT32 then INT64), so this throw is an invariant, unreachable for an
  // admitted dispatch -- reaching it means a producer skipped its central
  // admission. The lane is left entered in the region when the choice is one;
  // finishPosition leaves it. The Emitter's own `enter` runs first, so the
  // choice is made under the types this emitter binds.
  // `walk` is the walk admission ran per candidate (the same graph: belowLessGraph(width) / the affine graph).
  PositionChoice requirePositionSpan(TensorOp op, const char* token, const std::vector<PositionSpan>& spans,
                                     bool varies, const std::function<RouteVerdict()>& walk) const {
    if (enter) enter();
    PositionChoice choice =
        choosePositionType(lane, tables.tensors, op, token, spans, varies, lane.boundCompute(), walk);
    if (!choice.why.empty())
      THROW_EXCEPTION(("an unadmitted expanded position reached emission: " + choice.why).c_str());
    return choice;
  }

  // The emitter the position-building primitives of `choice` run through: each binds the integer
  // position region at the chosen type before it emits (this emitter's own `enter` would rebind the
  // row's types over it); this emitter itself when the choice is the row's own binding.
  Emitter positionEmitter(const PositionChoice& choice) const {
    if (!choice.inRegion) return *this;
    const auto bind = choice.region.enter;
    const DataType type = choice.type;
    return Emitter{lane, tables,
                   [bind, type]() {
                     const RouteVerdict why = bind(type);
                     if (!why.empty()) THROW_EXCEPTION(why.c_str());
                   },
                   position, accumulation};
  }

  // Leaves the region `choice` entered: the lane is back in the types the emitter's primitives run under.
  void finishPosition(const PositionChoice& choice) const {
    if (!choice.inRegion) return;
    const RouteVerdict why = choice.region.leave();
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    if (enter) enter();
  }
  Value below(const std::vector<LongType>& shape, LongType bound) const {
    return below(shape, Affine<Value>::at(bound));
  }

  // `a` where `mask` holds, else `b`. Both arms are held in ONE form, `held` (TensorTokenArgs::type): the storage
  // type a narrowed 16-bit float or an index read's TAKE value is held in, an integer type for a position,
  // DataType::UNKNOWN for the form the arms share (the lane's compute type). The program states it and builds its
  // arms in it (NARROW, TAKE and WIDEN each hold one type on every lane); the lane's SELECT selects between the
  // arms and converts neither, and a lane that holds values in typed registers names an arm that is not in the
  // stated form.
  Value select(const Value& mask, const Value& a, const Value& b, DataType held = DataType::UNKNOWN) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::SELECT;
    args.operands = {mask, a, b};
    args.type = held;
    return one(std::move(args));
  }

  // `value`, presented whole in `shape`, folded over `axes` by `monoid`: an
  // EMIT lane's own REDUCE statement, or (an EXPAND lane, Triton) the same
  // in-register ReduceOrder fold the forward REDUCE template runs, over the
  // full reduced extent in one block -- so a MAP's sumsBroadcastAxes outputs
  // (MapTemplates.h) and a streamed CONTRACT's per-round tile reduction share one
  // fold with every genuine ReduceContract row, instead of a second
  // reduction mechanism. Throws (admission failure, same as every other
  // unadmitted template in this file) when the lane cannot expand this
  // axes/shape: not the last axis, an extent that is not a power of two on a
  // lane with no PAD (runPasses pads it otherwise), or no synthetic order the
  // geometry can run.
  // `value` folded over `axes` by an EMIT lane's own MOMENTS REDUCE statement:
  // its (n, mean, M2) accumulators in ReduceContract.h's slot order. The three
  // are coupled (ReduceMonoid::MOMENTS), so one statement returns them all.
  std::vector<Value> reduceMoments(const Value& value, const std::vector<int>& axes,
                                   const ReduceOrder* order = nullptr) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::REDUCE;
    args.operands = {value};
    args.axes = axes;
    args.monoid = ReduceMonoid::MOMENTS;
    if (order != nullptr) args.reduceOrder = *order;
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != 3) {
      const std::string message = std::string(tables.tensors.laneName()) + " REDUCE MOMENTS returned " +
                                  std::to_string(values.size()) + " values, not (n, mean, M2)";
      THROW_EXCEPTION(message.c_str());
    }
    return values;
  }

  Value reduce(const Value& value, const std::vector<LongType>& shape, const std::vector<int>& axes,
               ReduceMonoid monoid, const ReduceOrder* order = nullptr) const {
    if (!reduceExpands(tables, order)) {
      TensorTokenArgs<Value> args;
      args.op = TensorOp::REDUCE;
      args.operands = {value};
      args.axes = axes;
      args.monoid = monoid;
      // The dispatcher's own resolved association (dispatchFoldOrder), so an
      // EMIT lane's own REDUCE token (RefWholeLane's tokenReduceWhole) can
      // fold in the SAME order an EXPANDed REDUCE honors instead of its own
      // flat order (ADR-0141 Cluster E). Identity default when the caller
      // passed none, exactly as before this field existed.
      if (order != nullptr) args.reduceOrder = *order;
      args.reduceShape = shape;
      return one(std::move(args));
    }
    PresentedFold fold;
    const RouteVerdict illegal = admitPresentedFold(lane, tables, shape, axes, monoid, fold, order);
    if (!illegal.empty()) {
      const std::string message = std::string(tables.tensors.laneName()) +
                                  " cannot fold an already-presented value over " +
                                  std::string(tensorOpName(TensorOp::REDUCE)) + ": " + illegal.text();
      THROW_EXCEPTION(message.c_str());
    }
    return runPasses(*this, {fold.pass}, fold.geometry, &fold.order, {value})[0];
  }

  // The GEMM accumulator of `left` (already through a MatmulProgram's
  // leftPrologue, when it has one) contracted against `right` over their
  // shared K axis, presented in `shape`: an EMIT lane's own primitive
  // (Triton: tl.dot), or an EXPANDed SERIAL_FMA LOOP in the ContractOrder an
  // invocation gives. `rightK` is the right operand's K axis from its end
  // (-2: [..., K, N]; -1: [..., N, K]), `rightType` its storage type.
  // `partialLanes` is native's own K association for this contraction when it is not the plain
  // ascending chain (TensorTokenArgs::contractLanes): the host attention row kernel's q . k folds
  // attentionDotLanes() interleaved partials. A lane whose CONTRACT is a vendor primitive (TILED_DOT:
  // its K order is its own) ignores it; the lane that folds the contraction itself honors it.
  // The four optional association fields beyond the lane count are the CUDA warp/block reduction
  // trees native folds through (TensorTokenArgs::AssociationTree; MatmulProgram's plain-int
  // spellings): WARP_BUTTERFLY joins the k % lanes partials through the one 32-lane butterfly,
  // BLOCK_TREE the blocked-mod chains through blockReduceSum's two-level tree, blockDim fixed
  // (`assocBlockDim` > 0) or read at plan time from the LaunchDims key `assocKey`. Only
  // `partialLanes > 1` carries them; every existing call site keeps the plain chain.
  Value contract(const Value& left, const Value& right, const std::vector<LongType>& shape, int rightK = -2,
                 DataType rightType = DataType::UNKNOWN, const ContractSignature& signature = {},
                 int partialLanes = 1, int assocTree = 0, const char* assocKey = nullptr,
                 int assocBlockDim = 0, int assocElemsPerBlock = 0) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::CONTRACT;
    args.contract = signature;
    args.contractLanes = partialLanes;
    if (partialLanes > 1) {
      args.associationTree = static_cast<typename TensorTokenArgs<Value>::AssociationTree>(assocTree);
      args.associationKey = assocKey;
      args.associationBlockDim = assocBlockDim;
      args.associationElementsPerBlock = assocElemsPerBlock;
    }
    args.operands = {left, right};
    args.shape = shape;
    args.axes = {-1, rightK};
    args.type = rightType;
    return one(std::move(args));
  }

  // `stream` 0 is the one source REDUCE/NORM ever bind. A streamed CONTRACT
  // binds the left operand at stream 0 and each right/weight operand at
  // stream 1 + j; the lane's own CHUNK statement reads `args.stream` to pick
  // which bound source to load from (ADR-0141 M4).
  // A MAP's fold reads each input through its ChunkRead.
  Value chunk(const Affine<Value>& start, const std::vector<LongType>& shape, int stream = 0,
              const ChunkRead& read = {}) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::CHUNK;
    at(args, start);
    args.shape = shape;
    args.stream = stream;
    args.read = read;
    return one(std::move(args));
  }

  Value positions(const Affine<Value>& start, const std::vector<LongType>& shape) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::POSITIONS;
    at(args, start);
    args.shape = shape;
    return one(std::move(args));
  }

  // `source`: the bound input's logical shape, when known (an expanded READ
  // reads it, TensorLaneTable::expandRead).
  Value read(int stream, const std::vector<LongType>& shape, const std::vector<LongType>& scales, char order,
             DataType type, const std::vector<LongType>* source = nullptr) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::READ;
    args.stream = stream;
    args.shape = shape;
    args.scales = scales;
    args.order = order;
    args.type = type;
    if (source != nullptr) {
      args.source = *source;
      args.hasSource = true;
    }
    return one(std::move(args));
  }

  Value offset(const std::vector<LongType>& shape, const std::vector<LongType>& scales, LongType bound) const {
    if (tables.tensors.mode(TensorOp::OFFSET) == TensorTokenMode::EXPAND) {
      noteEmittedTensorOp(tensorOpName(TensorOp::OFFSET), true);
      // bound + Σ_d IOTA_d · scales[d] in the lane's (integral) compute type:
      // each varying axis's iota, broadcast over `shape`, scaled and summed
      // through the lane's own ExprOps. admitOffset admitted these very spans.
      std::vector<PositionSpan> spans;
      if (!offsetComputedSpans(shape, scales, bound, spans))
        THROW_EXCEPTION((std::string(tables.tensors.laneName()) + " OFFSET: the positions overflow INT64").c_str());
      std::vector<LongType> termScales;
      std::vector<size_t> varying;
      for (size_t d = 0; d < shape.size() && d < scales.size(); ++d) {
        if (shape[d] <= 1 || scales[d] == 0) continue;
        varying.push_back(d);
        termScales.push_back(scales[d]);
      }
      // The walk admitOffset ran per candidate: the same affine graph (none for a single FILL).
      const ExprGraph affine = termScales.empty() ? ExprGraph() : affineOffsetGraph(termScales, bound);
      const PositionChoice choice = requirePositionSpan(
          TensorOp::OFFSET, "OFFSET", spans, !termScales.empty(),
          termScales.empty() ? std::function<RouteVerdict()>() : positionWalk(lane, tables.exprs, affine, termScales.size()));
      const Emitter r = positionEmitter(choice);
      std::vector<Value> terms;
      for (size_t d : varying) terms.push_back(r.broadcast(r.iota(shape, static_cast<int>(d), shape[d]), shape));
      const Value positions = terms.empty() ? r.fill(shape, static_cast<double>(bound))
                                            : r.map(affine, std::move(terms), shape);
      finishPosition(choice);
      return positions;
    }
    TensorTokenArgs<Value> args;
    args.op = TensorOp::OFFSET;
    args.shape = shape;
    args.scales = scales;
    args.bound = bound;
    return one(std::move(args));
  }

  Value take(int stream, const Value& position, const std::vector<LongType>& shape, DataType type) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::TAKE;
    args.stream = stream;
    args.operands = {position};
    args.shape = shape;
    args.type = type;
    return one(std::move(args));
  }

  // The element's storage bits as `bits`, an integer of `type`'s width, never its value: a lane whose table takes
  // storage bits (TensorLaneTable::takesStorageBits) reads them in its TAKE statement (TensorTokenArgs::bitsOf); every
  // other lane TAKEs the storage and reinterprets it through its ADR-0141 retypeScratch. admitTakeBits admitted one of
  // the two, so the throw is unreachable after admission.
  Value takeBits(int stream, const Value& position, const std::vector<LongType>& shape, DataType type,
                 DataType bits) const {
    if (tables.tensors.takesStorageBits()) {
      TensorTokenArgs<Value> args;
      args.op = TensorOp::TAKE;
      args.stream = stream;
      args.operands = {position};
      args.shape = shape;
      args.type = type;
      args.bitsOf = bits;
      return one(std::move(args));
    }
    if constexpr (HasScratchRetype<Lane>::value) {
      return lane.retypeScratch(take(stream, position, shape, type), bits);
    } else {
      THROW_EXCEPTION((std::string(tables.tensors.laneName()) +
                       " TAKE of storage bits: the lane neither takes storage bits nor retypes a value "
                       "(admitTakeBits declines it)")
                          .c_str());
    }
  }

  std::vector<Value> loop(LongType rounds, std::vector<Value> carried, typename TensorTokenArgs<Value>::Body body,
                          int pipelineStages = 0) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::LOOP;
    args.operands = std::move(carried);
    args.bound = rounds;
    args.body = std::move(body);
    args.pipelineStages = pipelineStages;
    const size_t count = args.operands.size();
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != count) {
      const std::string message = std::string(tables.tensors.laneName()) + " LOOP carried " + std::to_string(count) +
                                  " values out as " + std::to_string(values.size());
      THROW_EXCEPTION(message.c_str());
    }
    return values;
  }

  // ADR-0194: `rounds` rounds of `body`, the count a run-time Value (shape
  // [1], integral: a runtime shape-table word or index arithmetic over such
  // words) rather than a constant of the program's text. Admission checks
  // requireRuntimeLoop first.
  std::vector<Value> loopRuntime(const Value& rounds, std::vector<Value> carried,
                                 typename TensorTokenArgs<Value>::Body body, int pipelineStages = 0) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::LOOP;
    args.operands = std::move(carried);
    args.rounds = {rounds};
    args.body = std::move(body);
    args.pipelineStages = pipelineStages;
    const size_t count = args.operands.size();
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != count) {
      const std::string message = std::string(tables.tensors.laneName()) + " LOOP carried " + std::to_string(count) +
                                  " values out as " + std::to_string(values.size());
      THROW_EXCEPTION(message.c_str());
    }
    return values;
  }

  Value precedes(const Value& position, const Value& other) const {
    TensorTokenArgs<Value> args;
    args.op = TensorOp::PRECEDES;
    args.operands = {position, other};
    return one(std::move(args));
  }

  // `body` over `carried` where `condition` (a boolean of shape [1], the same
  // in every lane) holds, else `carried` unchanged.
  std::vector<Value> when(const Value& condition, std::vector<Value> carried,
                          typename TensorTokenArgs<Value>::Body body,
                          PredicateScope scope = PredicateScope::ROW_UNIFORM) const {
    const auto why = tables.tensors.predicateRejection(scope);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    TensorTokenArgs<Value> args;
    args.op = TensorOp::WHEN;
    args.predicateScope = scope;
    const size_t count = carried.size();
    args.operands.reserve(count + 1);
    args.operands.push_back(condition);
    for (Value& value : carried) args.operands.push_back(std::move(value));
    args.body = std::move(body);
    std::vector<Value> values = apply(std::move(args));
    if (values.size() != count) {
      const std::string message = std::string(tables.tensors.laneName()) + " WHEN carried " + std::to_string(count) +
                                  " values out as " + std::to_string(values.size());
      THROW_EXCEPTION(message.c_str());
    }
    return values;
  }

  // A gathered stored value as a family's walk computes on it
  // (ExprGatherSources::gatherWidening over the dispatcher's sources);
  // empty outside a dispatch, where a gather fails closed in emitExpr. A MAP
  // row converts its gathers through its own plan instead (MapTemplates.h).
  ExprGatherConversion<Value> gatherConversion() const {
    const ExprGatherSources* sources = activeExprGatherSources();
    if (sources == nullptr) return {};
    return [this, sources](int32_t ordinal, const Value& stored, DataType target) {
      if (target != DataType::UNKNOWN && target != lane.boundCompute()) {
        const DataType storedType = sources->of(ordinal);
        if (storedType == DataType::UNKNOWN || storedType == target) return stored;
        return narrow(stored, target, storedType);
      }
      const DataType source = sources->gatherWidening(ordinal, lane.integerWidth(), lane.boundCompute());
      return source == DataType::UNKNOWN ? stored : widen(stored, source);
    };
  }

  // `graph` over `inputs` (one shape), broadcast to `shape`. `rawInputs` names
  // the inputs held in their own storage type rather than the compute type --
  // a predicate another map produced, which the graph tests with truthy()
  // (ExprOp::TRUTH reads a raw BOOL as itself; read as a widened value its
  // 1-bit storage has no compute-width bit pattern). `inputTypes` declares the
  // type each other input is held in where the caller states one (an input
  // not in the compute type); the typed walk takes a declaration as decided
  // and the emission cross-checks the lane's value against it.
  Value map(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape,
            const ExprRawInputs* rawInputs = nullptr, const ExprInputTypes* inputTypes = nullptr) const {
    if (enter) enter();
    lane.bind(graph, std::move(inputs));
    const ExprGatherConversion<Value> gathered = gatherConversion();
    const auto emission =
        emitExpr(lane, tables.exprs, graph, nullptr, rawInputs, nullptr, &gathered, nullptr, inputTypes);
    if (!emission.success) {
      const std::string message = std::string(tables.exprs.laneName()) + " failed an admitted graph: " + emission.error;
      THROW_EXCEPTION(message.c_str());
    }
    return broadcast(emission.value, shape);
  }

  // Every output of `graph` over `inputs`, output 0 first, each broadcast to
  // `shape`, and each one's booleanness.
  std::vector<Value> mapAll(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape,
                            std::vector<uint8_t>& boolean, const std::vector<ExprBound>* inputBounds = nullptr,
                            const ExprInputTypes* inputTypes = nullptr) const {
    if (enter) enter();
    lane.bind(graph, std::move(inputs));
    const ExprGatherConversion<Value> gathered = gatherConversion();
    const auto emission =
        emitExpr(lane, tables.exprs, graph, nullptr, nullptr, inputBounds, &gathered, nullptr, inputTypes);
    if (!emission.success) {
      const std::string message = std::string(tables.exprs.laneName()) + " failed an admitted graph: " + emission.error;
      THROW_EXCEPTION(message.c_str());
    }
    std::vector<Value> results;
    for (const Value& value : emission.outputs) results.push_back(broadcast(value, shape));
    boolean = emission.outputBoolean;
    return results;
  }
};

// Whether a reduction program folds an INT64 position carrier (a needsReducePosition pass).
inline bool reduceProgramFoldsPosition(const ReduceProgram& program) {
  for (const ReducePass& pass : program.passes)
    if (pass.needsReducePosition) return true;
  return false;
}

// The emitter a reduction program folds through. A program with a position carrier rebinds the
// row's own types before each of its own primitives (`enter` = PositionRegion::leave), so every
// primitive after one emitted in the INT64 region (Emitter::positionRegion) is back in the row's types.
template <typename Lane>
Emitter<Lane> reduceEmitter(Lane& lane, const KernelLane<Lane>& tables, const ReduceProgram& program,
                            const PositionRegion* position) {
  if (position == nullptr || !position->bound() || !reduceProgramFoldsPosition(program))
    return Emitter<Lane>{lane, tables};
  const auto leave = position->leave;
  return Emitter<Lane>{lane, tables,
                       [leave]() {
                         const RouteVerdict why = leave();
                         if (!why.empty()) THROW_EXCEPTION(why.c_str());
                       },
                       *position};
}

// The emitter a program's passes fold through when some pass accumulates apart from the row's
// compute type: its own primitives rebind the row's types (`enter` = AccumulatorRegion::leave), so
// every primitive after one emitted in the region (Emitter::accumulatorRegion) is back in the row's.
template <typename Lane>
Emitter<Lane> accumulationEmitter(Lane& lane, const KernelLane<Lane>& tables, const std::vector<ReducePass>& passes,
                                  const AccumulatorRegion* accumulation) {
  if (accumulation == nullptr || !accumulation->bound()) return Emitter<Lane>{lane, tables};
  bool apart = false;
  for (const ReducePass& pass : passes) apart = apart || passAccumulatesApart(pass, accumulation->ambient);
  // No pass accumulates apart from the dispatcher's ambient: nothing rebinds (`enter` stays
  // empty), but the region is kept so passAmbientType reads that same ambient. Dropping it let the
  // passes re-classify against the lane's own report instead -- UNKNOWN on a lane with no
  // accumulatorType() (the SPIR-V lanes) -- so a pass whose accumulator equals the row's compute
  // (layer_norm_bp's DOUBLE MOMENTS pass at F64) looked apart there and reached
  // Emitter::accumulatorRegion with nothing bound, though admission (admitPasses) had read the
  // dispatcher's ambient and admitted it. One ambient decides both.
  if (!apart) return Emitter<Lane>{lane, tables, {}, PositionRegion{}, *accumulation};
  const auto leave = accumulation->leave;
  return Emitter<Lane>{lane, tables,
                       [leave]() {
                         const RouteVerdict why = leave();
                         if (!why.empty()) THROW_EXCEPTION(why.c_str());
                       },
                       PositionRegion{}, *accumulation};
}

// The program's compute type a pass's operands cross from: the region's ambient, else the lane's.
template <typename Lane>
DataType passAmbientType(const Emitter<Lane>& e) {
  return e.accumulation.bound() ? e.accumulation.ambient : LaneAccumulator<Lane>::of(e.lane);
}

// A value of the row's compute type carried into region `r`: NARROWed to that type in the row's
// binding (exact, it is that type), then WIDENed from it in the region's -- the two tokens every lane
// converts by, no lane-local cast.
template <typename Lane>
typename Lane::Value intoAccumulatorRegion(const Emitter<Lane>& e, const Emitter<Lane>& r,
                                           const typename Lane::Value& value) {
  const DataType ambient = e.accumulation.ambient;
  return r.widen(e.narrow(value, ambient), ambient);
}

// A region value carried back to the row's compute type: NARROWed (rounded once) in the region,
// WIDENed in the row's binding.
template <typename Lane>
typename Lane::Value outOfAccumulatorRegion(const Emitter<Lane>& e, const Emitter<Lane>& r,
                                            const typename Lane::Value& value) {
  const DataType ambient = e.accumulation.ambient;
  return e.widen(r.narrow(value, ambient), ambient);
}

// A needsReducePosition pass's own start (matchPositionProgram's `sentinel`, ReduceContract.cpp --
// the monoid identity FIRST_MATCH/LAST_MATCH folds its map against) is merged against
// ExprOp::REDUCE_POSITION's own always-INT64 value (ADR-0154), exactly like the map's sentinel
// CONST_F literal beside it -- so this literal needs the SAME position-carrier width, never the
// row's ambient native float/integral compute width a plain e.fill(shape, value) renders a bare
// double at (laneConstant's/each lane's own equivalent ambient-typed constant path, the one every
// OTHER reduce pass's start correctly uses). Folding it through a one-node ExprGraph tagged exactly
// like matchPositionProgram tags its own sentinel, then e.map() instead of e.fill(), reaches every
// lane's existing positionCarrierConst-aware CONST_F statement (kexprConstant and its per-lane
// equivalents) -- the single place each lane already renders that tag correctly -- so no lane needs
// a fill-time special case of its own. The literal is a value of the pass's fold state, so it is
// emitted in the INT64 position region (PositionRegion) like the rest of that state.
template <typename Lane>
typename Lane::Value positionCarrierFoldValue(const Emitter<Lane>& e, const ReducePass& pass, double value,
                                              const std::vector<LongType>& shape) {
  if (!pass.needsReducePosition) return e.fill(shape, value);
  const Emitter<Lane> r = e.positionRegion();
  const typename Lane::Value mapped = r.map(positionCarrierGraph(value), {}, shape);
  LongType elements = 1;
  for (LongType extent : shape) elements *= extent;
  if (elements > 1 && e.tables.tensors.mode(TensorOp::RESHAPE) == TensorTokenMode::EMIT) return r.reshape(mapped, shape);
  return mapped;
}

// The finalize of a value pass over its accumulator (kept shape) and its
// extras' accumulators, in INPUT(2 + e) order (ReduceContract.h's convention).
// A needsReducePosition pass finalizes its INT64 accumulator in the position region.
template <typename Lane>
typename Lane::Value finalizePass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                  const typename Lane::Value& accumulator,
                                  const std::vector<typename Lane::Value>& extraAccumulators,
                                  const std::vector<typename Lane::Value>& earlier) {
  const Emitter<Lane> r = pass.needsReducePosition ? e.positionRegion() : e;
  // Empty-slice reduce_mean (sum / 0): native CUDA/CPU reduce_float explicitly writes canonical
  // quiet NaN (DataTypeUtils::nanOrZero<Z>(): 0x7fc00000 for FLOAT32, 0x7ff8000000000000 for DOUBLE,
  // 0x7fff for HALF), whereas runtime GPU 0.0 / 0.0 evaluates to hardware NaN bits (0x7fffffff /
  // 0xfff8000000000000). Emit canonical quiet_NaN() directly when g.count == 0.
  if (g.count == 0 && pass.monoid == ReduceMonoid::SUM && pass.extras.empty() && !pass.finalize.empty()) {
    const int rootIdx = pass.finalize.rootIndex();
    const auto& nodes = pass.finalize.nodes();
    if (rootIdx >= 0 && static_cast<size_t>(rootIdx) < nodes.size()) {
      const ExprNode& root = nodes[static_cast<size_t>(rootIdx)];
      if (root.op == ExprOp::DIV && root.a >= 0 && root.b >= 0 &&
          static_cast<size_t>(root.a) < nodes.size() && static_cast<size_t>(root.b) < nodes.size()) {
        const ExprNode& num = nodes[static_cast<size_t>(root.a)];
        const ExprNode& den = nodes[static_cast<size_t>(root.b)];
        if (num.op == ExprOp::INPUT && num.index == 0 && den.op == ExprOp::INPUT && den.index == 1) {
          return r.fill(g.kept, std::numeric_limits<double>::quiet_NaN());
        }
      }
    }
  }
  std::vector<typename Lane::Value> inputs{accumulator, r.fill(g.kept, static_cast<double>(g.count))};
  inputs.insert(inputs.end(), extraAccumulators.begin(), extraAccumulators.end());
  inputs.insert(inputs.end(), earlier.begin(), earlier.end());
  return r.map(pass.finalize, std::move(inputs), g.kept);
}

// A pass through an emitted REDUCE: map every element (and every extra's),
// pad with the identity, reduce, join a non-identity start once, finalize.
// `x` is one value per contract.dataSrcs stream (size 1 for every row but
// REDUCE3, whose x/y streams make it 2, reduce3Pair/ADR-0141 extension).
template <typename Lane>
typename Lane::Value emittedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                 const std::vector<typename Lane::Value>& x,
                                 const std::vector<typename Lane::Value>& earlier,
                                 const ReduceOrder* order = nullptr) {
  using Value = typename Lane::Value;
  const bool index = reduceMonoidIsIndex(pass.monoid);
  if (g.count == 0) {
    // An empty slice reduces to the start; an index pass has no position, and
    // admitReduce admits one only when no output element reads it (admitPasses
    // keeps a match's none-found -1 to the expanded fold).
    const Value start = index ? e.fill(g.kept, 0.0) : positionCarrierFoldValue(e, pass, pass.start, g.kept);
    if (index) return start;
    std::vector<Value> extraStarts;
    for (const ReduceExtra& extra : pass.extras) extraStarts.push_back(e.fill(g.kept, extra.start));
    return finalizePass(e, pass, g, start, extraStarts, earlier);
  }
  std::vector<Value> inputs = x;
  for (const Value& value : earlier) inputs.push_back(e.broadcast(value, g.shape));
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): a lane that presents a reduction
  // whole has no per-element loop position to read, so it binds the pass's own reduced shape/axes here --
  // for the duration of this pass's .map() call only -- and builds its own position tensor from them (an
  // arange broadcast over the reduced axes, e.g. mx::arange, ov::op::v4::Range), exactly like OUTPUT_COORD
  // already does from lane.outputExtent/lane.kernelOutputs.
  if (pass.needsReducePosition) {
    e.lane.reduceFoldShape = g.shape;
    e.lane.reduceFoldAxes = g.axes;
    e.lane.reduceFoldBound = true;
  }
  // A MOMENTS pass: both extras map the element; one statement folds it into
  // the coupled (n, mean, M2) the finalize reads as accumulator and extras.
  // Welford counts every folded element, so an identity pad has no MOMENTS form.
  if (pass.monoid == ReduceMonoid::MOMENTS) {
    if (g.padded) THROW_EXCEPTION("an emitted MOMENTS pass folds a presented extent, never an identity pad");
    const Value element = e.map(pass.extras.at(0).map, inputs, g.shape);
    const std::vector<Value> moments = e.reduceMoments(element, g.axes, order);
    return finalizePass(e, pass, g, moments[0], {moments[1], moments[2]}, earlier);
  }
  // The map runs in the row's types; a position carrier's mapped INT64 positions reduce in its region.
  auto mapAndReduce = [&](ReduceMonoid monoid, const ExprGraph& map, bool position) {
    Value mapped = e.map(map, inputs, g.shape);
    const Emitter<Lane> r = position ? e.positionRegion() : e;
    if (g.padded)
      mapped = r.select(r.below(g.shape, g.count), mapped,
                        positionCarrierFoldValue(e, pass, reduceMonoidIdentity(monoid), g.shape));
    return r.reduce(mapped, g.shape, g.axes, monoid, order);
  };
  Value accumulator = mapAndReduce(pass.monoid, pass.map, pass.needsReducePosition);
  if (pass.needsReducePosition) e.lane.reduceFoldBound = false;
  if (index) return accumulator;
  if (pass.start != reduceMonoidIdentity(pass.monoid)) {
    const ExprGraph merge = reduceMergeOf(pass.monoid, 0, 1, pass.nanFirst);
    const Emitter<Lane> r = pass.needsReducePosition ? e.positionRegion() : e;
    accumulator = r.map(merge, {positionCarrierFoldValue(e, pass, pass.start, g.kept), accumulator}, g.kept);
  }
  std::vector<Value> extraAccumulators;
  for (const ReduceExtra& extra : pass.extras) {
    Value extraAccumulator = mapAndReduce(extra.monoid, extra.map, false);
    if (extra.start != reduceMonoidIdentity(extra.monoid)) {
      const ExprGraph extraMerge = reduceMergeOf(extra.monoid);
      extraAccumulator = e.map(extraMerge, {e.fill(g.kept, extra.start), extraAccumulator}, g.kept);
    }
    extraAccumulators.push_back(extraAccumulator);
  }
  return finalizePass(e, pass, g, accumulator, extraAccumulators, earlier);
}

// An expanded pass folds W partials, one per position j of the last axis of
// lead + [W]: partial j takes positions j, j + W, ... of the reduced axis in
// index order from the start. A value pass's partial is its accumulator; an
// index pass's is a (value, position) pair, starting at position j with
// indexFoldStart's value, which every element beats or ties. The pair a step
// or merge keeps is ReduceContract.h's pick (indexPickOf), composed here from
// the indexBeatsOf / indexTiesOf masks, SELECT and PRECEDES -- one composition
// for every lane.
template <typename Value>
using FoldState = std::vector<Value>;

struct FoldShape {
  std::vector<LongType> lead;
  LongType width = 0;

  std::vector<LongType> with(std::initializer_list<LongType> tail) const {
    std::vector<LongType> shape = lead;
    shape.insert(shape.end(), tail.begin(), tail.end());
    return shape;
  }
  std::vector<LongType> lanes() const { return with({width}); }
};

// The (value, position) pair of `pass`'s pick between the kept pair and a
// candidate's, both of `shape`. `candidateLater`: the candidate's position
// follows the kept one's (a fold step), else either may precede (a merge).
template <typename Lane>
FoldState<typename Lane::Value> indexKeep(const Emitter<Lane>& e, const ReducePass& pass,
                                          const typename Lane::Value& value, const typename Lane::Value& position,
                                          const typename Lane::Value& candidate,
                                          const typename Lane::Value& candidatePosition,
                                          const std::vector<LongType>& shape, bool candidateLater) {
  using Value = typename Lane::Value;
  // Every index-monoid (argmax/argmin) fold step or merge reaches here to
  // decide which position survives -- the ExprOp::REDUCE_POSITION semantic
  // itself, fulfilled through this beats/ties compare-and-select composition
  // rather than ever building a literal REDUCE_POSITION node (that mapped
  // statement exists for a different caller: a non-index pass whose own
  // step formula reads its running loop position, foldStep's other branch).
  noteEmittedExprOp(ExprOp::REDUCE_POSITION, true);
  const IndexPick pick = indexPickOf(pass.monoid);
  const Value beats = e.map(indexBeatsOf(pass.monoid), {value, candidate}, shape);
  const Value ties = e.map(indexTiesOf(), {value, candidate}, shape);
  Value onTie = position;
  if (candidateLater && pick.laterOnTie)
    onTie = candidatePosition;
  else if (!candidateLater)
    onTie = e.select(pick.laterOnTie ? e.precedes(position, candidatePosition)
                                     : e.precedes(candidatePosition, position),
                     candidatePosition, position);
  return {e.select(beats, candidate, value),
          e.select(beats, candidatePosition, e.select(ties, onTie, position))};
}

template <typename Lane>
FoldState<typename Lane::Value> foldStart(const Emitter<Lane>& e, const ReducePass& pass, const FoldShape& f) {
  using Value = typename Lane::Value;
  if (!reduceMonoidIsIndex(pass.monoid)) {
    FoldState<Value> state{positionCarrierFoldValue(e, pass, pass.start, f.lanes())};
    for (const ReduceExtra& extra : pass.extras) state.push_back(e.fill(f.lanes(), extra.start));
    return state;
  }
  return {e.fill(f.lanes(), indexFoldStart(pass.monoid)), e.positions(Affine<Value>::at(0), f.lanes())};
}

// Every partial takes the element of the chunk starting at `start` at its
// position: `chunk`, one value per stream in the compute type, each of
// lead + [W]. `graphsPerSlot` is passGraphsPerSlotOf(pass): slot 0 the pass's
// own step, slot 1 + x extras[x]'s. Every slot's step graph reads the WHOLE
// `state` tuple before its own chunk + spread, not just its own slot -- a
// single-slot monoid's step graph only ever references INPUT(0) (see
// reduceStepOf(monoid, map)'s (mySlot=0, totalSlots=1) case) and so ignores
// the rest, but MOMENTS's mean and M2 slots read count/mean/M2 together
// (momentsPassGraphs()), and this is the one place that tuple has to reach
// them from.
template <typename Lane>
FoldState<typename Lane::Value> foldStep(const Emitter<Lane>& e, const ReducePass& pass,
                                         const std::vector<PassGraphs>& graphsPerSlot, const FoldShape& f,
                                         const FoldState<typename Lane::Value>& state,
                                         const std::vector<typename Lane::Value>& chunk,
                                         const Affine<typename Lane::Value>& start,
                                         const std::vector<typename Lane::Value>& spread) {
  using Value = typename Lane::Value;
  if (reduceMonoidIsIndex(pass.monoid)) {
    std::vector<Value> inputs = chunk;
    inputs.insert(inputs.end(), spread.begin(), spread.end());
    const Value position = e.positions(start, f.lanes());
    // An index monoid's own step map (pass.map, e.g. indexreduce FirstIndex/
    // LastIndex's tie-break-by-position rule) may read ExprOp::REDUCE_POSITION
    // itself, exactly like the non-index branch below already allows every
    // other monoid's step to -- bind the SAME Affine position this branch
    // already computes for indexKeep's own separate position argument, for
    // the duration of this one e.map() call only.
    if (pass.needsReducePosition) e.lane.reduceFoldPosition = position;
    const Value value = e.map(pass.map, std::move(inputs), f.lanes());
    if (pass.needsReducePosition) e.lane.reduceFoldPosition.reset();
    return indexKeep(e, pass, state[0], state[1], value, position, f.lanes(), true);
  }
  FoldState<Value> stepped;
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): an EXPAND lane's own chunk already
  // carries its positions as `start` + f.lanes() -- the SAME Affine e.positions() below builds for the
  // index-pair fold's own position slot (indexKeep above) -- so binding that one Value here, for the
  // duration of this step's .map() calls only, is exactly "an EXPAND lane's own loop index" (KernelExpr.h's
  // ExprOp::REDUCE_POSITION doc comment).
  if (pass.needsReducePosition) e.lane.reduceFoldPosition = e.positions(start, f.lanes());
  if (pass.needsReducePosition) {
    // The map (the match over the chunk, in the row's types) apart from the update of the INT64
    // accumulator (positionStepOf, in the position region) -- admitPasses admits exactly this split.
    std::vector<Value> inputs = chunk;
    inputs.insert(inputs.end(), spread.begin(), spread.end());
    const Value mapped = e.map(pass.map, std::move(inputs), f.lanes());
    e.lane.reduceFoldPosition.reset();
    return {e.positionRegion().map(positionStepOf(pass.monoid), {state.at(0), mapped}, f.lanes())};
  }
  for (size_t s = 0; s < graphsPerSlot.size(); ++s) {
    std::vector<Value> inputs = state;
    inputs.insert(inputs.end(), chunk.begin(), chunk.end());
    inputs.insert(inputs.end(), spread.begin(), spread.end());
    stepped.push_back(e.map(graphsPerSlot[s].step, std::move(inputs), f.lanes()));
  }
  if (pass.needsReducePosition) e.lane.reduceFoldPosition.reset();
  return stepped;
}

// `stepped` where the chunk holds one of the reduced axis' positions (the
// partials below `valid`), `state` past the axis.
template <typename Lane>
FoldState<typename Lane::Value> foldKeep(const Emitter<Lane>& e, const FoldShape& f,
                                         const FoldState<typename Lane::Value>& stepped,
                                         const FoldState<typename Lane::Value>& state,
                                         const Affine<typename Lane::Value>& valid) {
  if (state.empty() || (valid.rounds.empty() && valid.offset >= f.width)) return stepped;
  const typename Lane::Value mask = e.below(f.lanes(), valid);
  FoldState<typename Lane::Value> kept;
  for (size_t s = 0; s < state.size(); ++s) kept.push_back(e.select(mask, stepped[s], state[s]));
  return kept;
}

// `graphsPerSlot` is passGraphsPerSlotOf(pass): each slot merges with its own
// monoid's merge graph (extras[x] may have a different monoid than the pass's
// own, e.g. Jaccard's primary MIN beside its extra's MAX). Every slot's merge
// graph reads the WHOLE `lower` tuple followed by the WHOLE `upper` tuple
// (reduceMergeOf(monoid, mySlot, totalSlots)'s INPUT(0..totalSlots-1) /
// INPUT(totalSlots..2*totalSlots-1) convention), not just its own slot's pair
// -- the same whole-tuple convention foldStep uses, so MOMENTS's mean and M2
// merges can read both partials' count/mean/M2 together.
template <typename Lane>
FoldState<typename Lane::Value> foldMerge(const Emitter<Lane>& e, const ReducePass& pass,
                                          const std::vector<PassGraphs>& graphsPerSlot,
                                          const FoldState<typename Lane::Value>& lower,
                                          const FoldState<typename Lane::Value>& upper,
                                          const std::vector<LongType>& shape) {
  if (reduceMonoidIsIndex(pass.monoid))
    return indexKeep(e, pass, lower[0], lower[1], upper[0], upper[1], shape, false);
  std::vector<typename Lane::Value> inputs = lower;
  inputs.insert(inputs.end(), upper.begin(), upper.end());
  // A position carrier's partials are INT64 positions, merged in their own region.
  const Emitter<Lane> r = pass.needsReducePosition ? e.positionRegion() : e;
  FoldState<typename Lane::Value> merged;
  for (size_t s = 0; s < graphsPerSlot.size(); ++s)
    merged.push_back(r.map(graphsPerSlot[s].merge, inputs, shape));
  return merged;
}

// The partials merged in `order`: each run of min(order.group, W) partials by
// its binary tree, every lower partial with its upper one, then the run
// results by theirs; kept over the last axis as size 1. W is a power of two,
// so every split is even. A lane that loops a tree's levels at a fixed width
// (Emitter::loopsHalvingTrees) folds each tree of more than one level in one
// HALVING_LOOP, the merge emitted once; the association is the same.
template <typename Lane>
FoldState<typename Lane::Value> foldTrees(const Emitter<Lane>& e, const ReducePass& pass,
                                          const std::vector<PassGraphs>& graphsPerSlot, const FoldShape& f,
                                          const ReduceOrder& order, FoldState<typename Lane::Value> state) {
  using Value = typename Lane::Value;
  const int rank = static_cast<int>(f.lead.size()) + 1;
  const LongType group = std::min<LongType>(order.group, f.width);
  const LongType groups = f.width / group;
  auto halve = [&](const FoldState<Value>& tree, int axis, const std::vector<LongType>& shape,
                   const std::vector<LongType>& halved) {
    FoldState<Value> lower, upper;
    for (const Value& value : tree) {
      auto parts = e.halves(value, axis, shape);
      lower.push_back(parts.first);
      upper.push_back(parts.second);
    }
    return foldMerge(e, pass, graphsPerSlot, lower, upper, halved);
  };
  // One tree over `axis`, the last axis of `shape`.
  auto tree = [&](FoldState<Value> values, int axis, const std::vector<LongType>& shape) -> FoldState<Value> {
    const LongType extent = shape.back();
    if (e.loopsHalvingTrees() && extent > 2) {
      const size_t k = values.size();
      return e.halvingLoop(std::move(values), shape, [&](const std::vector<Value>& halves, const Value&) {
        const FoldState<Value> lower(halves.begin(), halves.begin() + static_cast<std::ptrdiff_t>(k));
        const FoldState<Value> upper(halves.begin() + static_cast<std::ptrdiff_t>(k), halves.end());
        return foldMerge(e, pass, graphsPerSlot, lower, upper, shape);
      });
    }
    std::vector<LongType> at = shape;
    for (LongType span = extent; span > 1; span /= 2) {
      std::vector<LongType> halved = at;
      halved.back() = span / 2;
      values = halve(values, axis, at, halved);
      at = halved;
    }
    return values;
  };
  for (Value& value : state) value = e.reshape(value, f.with({groups, group}));
  state = tree(std::move(state), rank, f.with({groups, group}));
  for (Value& value : state) value = e.reshape(value, f.with({groups}));
  state = tree(std::move(state), rank - 1, f.with({groups}));
  return state;
}

// The pass's value from its merged partials: an index pass's position (a
// noneUnlessPositive pick's -1 unless indexHoldsOf its kept value), a value
// pass's finalize over merged[0] (its accumulator) and merged[1 + x]
// (extras[x]'s), the same FoldState order foldStart lays out.
template <typename Lane>
typename Lane::Value foldFinish(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                const FoldState<typename Lane::Value>& merged,
                                const std::vector<typename Lane::Value>& earlier) {
  if (reduceMonoidIsIndex(pass.monoid)) {
    if (!indexPickOf(pass.monoid).noneUnlessPositive) return merged[1];
    return e.select(e.map(indexHoldsOf(), {merged[0]}, g.kept), merged[1],
                    e.positions(Affine<typename Lane::Value>::at(-1), g.kept));
  }
  const std::vector<typename Lane::Value> extraAccumulators(merged.begin() + 1, merged.end());
  return finalizePass(e, pass, g, merged[0], extraAccumulators, earlier);
}

// A pass through an expanded REDUCE over a presented power-of-two last axis
// (g.extent: admitGeometry's padded width, runPasses having PADded a shorter
// operand to it), in `order`, W = min(order.lanes, extent): chunk k of the axis is positions
// kW .. kW + W - 1, the partials past the count keep their state. A partial
// holding the start merges as the identity does, so the presented width stands
// in for the order's lane count.
// `x` is one value per contract.dataSrcs stream (size 1 for every row but
// REDUCE3's 2, reduce3Pair/ADR-0141 extension), each presented like the
// original single operand.
template <typename Lane>
typename Lane::Value expandedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                  const ReduceOrder& order, const std::vector<typename Lane::Value>& x,
                                  const std::vector<typename Lane::Value>& earlier) {
  using Value = typename Lane::Value;
  const int rank = static_cast<int>(g.shape.size());
  const FoldShape f{std::vector<LongType>(g.shape.begin(), g.shape.end() - 1),
                    std::min<LongType>(order.lanes, g.extent)};
  const LongType chunks = g.extent / f.width;
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));
  FoldState<Value> state = foldStart(e, pass, f);
  if (g.count > 0) {
    // Halve the chunk axis down to single chunks, in order, independently for
    // each stream.
    std::vector<std::vector<Value>> frontiers(x.size());
    for (size_t s = 0; s < x.size(); ++s) {
      std::vector<Value> frontier{e.reshape(x[s], f.with({chunks, f.width}))};
      for (LongType span = chunks; span > 1; span /= 2) {
        std::vector<Value> next;
        for (const Value& block : frontier) {
          auto parts = e.halves(block, rank - 1, f.with({span, f.width}));
          next.push_back(parts.first);
          next.push_back(parts.second);
        }
        frontier = std::move(next);
      }
      frontiers[s] = std::move(frontier);
    }
    for (LongType k = 0; k < chunks; ++k) {
      const LongType valid = std::min<LongType>(f.width, g.count - k * f.width);
      if (valid <= 0) break;
      std::vector<Value> chunk;
      for (size_t s = 0; s < frontiers.size(); ++s)
        chunk.push_back(e.reshape(frontiers[s][static_cast<size_t>(k)], f.lanes()));
      state =
          foldKeep(e, f, foldStep(e, pass, graphsPerSlot, f, state, chunk, Affine<Value>::at(k * f.width), spread),
                   state, Affine<Value>::at(valid));
    }
  }
  return foldFinish(e, pass, g, foldTrees(e, pass, graphsPerSlot, f, order, std::move(state)), earlier);
}

// The elements a streamed fold takes at the chunk starting at `start`: one
// value per stream, each of lead + [W], in the compute type.
template <typename Lane>
using ChunkElements = std::function<std::vector<typename Lane::Value>(const Affine<typename Lane::Value>&)>;

// The W partials of one streamed fold from `state`: chunk k of the run starts
// at base + k·stride, `full` whole chunks in a LOOP when there are two or more,
// then the chunk starting at base + full·stride, its positions at or past
// `valid` keeping their state (no such chunk when `rest` is 0). `elements`
// gives each chunk's elements -- a stream's CHUNK widened, or a value a
// program stages from several streams (TokenPrograms.h).
//
// When the run has whole chunks before that last one and its chunks do not
// overlap the partials (stride >= W), the last chunk is the LOOP's final round
// rather than a second copy of the step after it: round k keeps the positions
// below valid + (full - k)·stride, which is every partial for k < full (the
// whole chunks keep their step exactly, a select of the stepped value) and
// `valid` for k = full. The step -- for an attention walk, its exponentials --
// is then emitted once.
template <typename Lane>
FoldState<typename Lane::Value> streamedFold(const Emitter<Lane>& e, const ReducePass& pass,
                                             const std::vector<PassGraphs>& graphsPerSlot, const FoldShape& f,
                                             const ChunkElements<Lane>& elements,
                                             const std::vector<typename Lane::Value>& spread,
                                             FoldState<typename Lane::Value> state,
                                             const Affine<typename Lane::Value>& base, LongType stride,
                                             LongType full, LongType rest,
                                             const Affine<typename Lane::Value>& valid) {
  using Value = typename Lane::Value;
  auto step = [&](const FoldState<Value>& carried, const Affine<Value>& start) {
    return foldStep(e, pass, graphsPerSlot, f, carried, elements(start), start, spread);
  };
  // The round's mask moves with the LOOP round. Every streamed fold reads
  // through CHUNK, and a lane that expands BELOW from a constant IOTA rejects
  // CHUNK (TensorLaneTable::seal), so every lane reaching here emits BELOW.
  if (rest > 0 && full >= 1 && stride >= f.width) {
    Affine<Value> last = valid;
    last.offset += full * stride;
    return e.loop(full + 1, std::move(state), [&](const std::vector<Value>& carried, const Value& round) {
      return foldKeep(e, f, step(carried, base.plus(round, stride)), carried, last.plus(round, -stride));
    });
  }
  if (full == 1) {
    state = step(state, base);
  } else if (full > 1) {
    state = e.loop(full, std::move(state), [&](const std::vector<Value>& carried, const Value& round) {
      return step(carried, base.plus(round, stride));
    });
  }
  if (rest > 0) {
    Affine<Value> last = base;
    last.offset += full * stride;
    state = foldKeep(e, f, step(state, last), state, valid);
  }
  return state;
}

// The elements a pass runner's folds take at the chunk starting at `start`,
// laid out in `shape` (the runner's lead + [W]): one value per stream, in the
// compute type. A program whose streams are not the data operand's own -- a
// MAP fold's terms, computed from its inputs' CHUNKs (MapTemplates.h) --
// gives the runners its source; without one each stream's CHUNK is widened.
template <typename Lane>
using StreamElements = std::function<std::vector<typename Lane::Value>(const Affine<typename Lane::Value>&,
                                                                       const std::vector<LongType>&)>;

// The fold over the data operand's own streams: each chunk is stream s's CHUNK
// widened from `inputType`, or `source`'s elements when it is set.
template <typename Lane>
FoldState<typename Lane::Value> streamedFold(const Emitter<Lane>& e, const ReducePass& pass,
                                             const std::vector<PassGraphs>& graphsPerSlot, const FoldShape& f,
                                             DataType inputType, int numStreams,
                                             const std::vector<typename Lane::Value>& spread,
                                             FoldState<typename Lane::Value> state,
                                             const Affine<typename Lane::Value>& base, LongType stride,
                                             LongType full, LongType rest,
                                             const Affine<typename Lane::Value>& valid,
                                             const StreamElements<Lane>* source = nullptr) {
  using Value = typename Lane::Value;
  const ChunkElements<Lane> elements = [&](const Affine<Value>& start) {
    if (source != nullptr) return (*source)(start, f.lanes());
    std::vector<Value> chunk;
    for (int s = 0; s < numStreams; ++s) chunk.push_back(e.widen(e.chunk(start, f.lanes(), s), inputType));
    return chunk;
  };
  return streamedFold(e, pass, graphsPerSlot, f, elements, spread, std::move(state), base, stride, full, rest, valid);
}

// A pass over a streamed data operand (CHUNK), W = order.lanes on one block:
// chunk k is positions kW .. kW + W - 1, the chunk the count ends in keeping
// the state of its positions past the count.
template <typename Lane>
typename Lane::Value streamedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                  const ReduceOrder& order, DataType inputType, int numStreams,
                                  const std::vector<typename Lane::Value>& earlier,
                                  const StreamElements<Lane>* source = nullptr) {
  using Value = typename Lane::Value;
  const FoldShape f{std::vector<LongType>(g.shape.begin(), g.shape.end() - 1), static_cast<LongType>(order.lanes)};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));
  const LongType full = g.count / f.width;
  const LongType rest = g.count % f.width;
  FoldState<Value> state =
      streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, foldStart(e, pass, f),
                  Affine<Value>::at(0), f.width, full, rest, Affine<Value>::at(rest), source);
  return foldFinish(e, pass, g, foldTrees(e, pass, graphsPerSlot, f, order, std::move(state)), earlier);
}

// foldFinish's sibling for a caller that wants SEVERAL finalized outputs
// from the one walk's accumulators instead of pass.finalize's single one --
// "one streamed walk, several finalized outputs" (ADR-0141): softmax's own
// max+mass pair is the 2-output case every ONLINE_SOFTMAX row already runs;
// attention's device-block fold (AttentionStageHooks.h) needs D, one per
// output feature (pv_d / mass), from the SAME walk instead of D independent
// ones. foldStart/foldStep/foldTrees are untouched and run exactly once;
// only the finalize step repeats, once per graph in `finalizes`, over the
// SAME merged accumulators and the SAME INPUT convention finalizePass uses
// (own slot, count, each extra in order, then `earlier`) -- every graph
// just picks a different extra to divide, select, etc.
template <typename Lane>
std::vector<typename Lane::Value> foldFinishSlots(const Emitter<Lane>& e, const ReducePass& pass,
                                                   const PassGeometry& g,
                                                   const FoldState<typename Lane::Value>& merged,
                                                   const std::vector<typename Lane::Value>& earlier,
                                                   const std::vector<ExprGraph>& finalizes) {
  using Value = typename Lane::Value;
  if (reduceMonoidIsIndex(pass.monoid))
    THROW_EXCEPTION("foldFinishSlots: an index pass has one position, never several finalized slots");
  const std::vector<Value> extraAccumulators(merged.begin() + 1, merged.end());
  std::vector<Value> inputs{merged[0], e.fill(g.kept, static_cast<double>(g.count))};
  inputs.insert(inputs.end(), extraAccumulators.begin(), extraAccumulators.end());
  inputs.insert(inputs.end(), earlier.begin(), earlier.end());
  std::vector<Value> results;
  results.reserve(finalizes.size());
  for (const ExprGraph& finalize : finalizes) results.push_back(e.map(finalize, inputs, g.kept));
  return results;
}

// streamedPass's sibling: the IDENTICAL one walk (foldStart, streamedFold,
// foldTrees -- not duplicated, not reimplemented), finalized through
// foldFinishSlots instead of foldFinish. Declines a chunked or blocked order
// (order.chunks > 1 / order.blocks > 1): no caller needs either yet, and
// contiguousChunkedPass's / a blocked runner's cross-chunk/cross-block merge
// would need the identical multi-output treatment before this could cover
// them honestly instead of silently folding the wrong association.
template <typename Lane>
std::vector<typename Lane::Value> streamedPassSlots(const Emitter<Lane>& e, const ReducePass& pass,
                                                     const std::vector<ExprGraph>& finalizes, const PassGeometry& g,
                                                     const ReduceOrder& order, DataType inputType, int numStreams,
                                                     const std::vector<typename Lane::Value>& earlier,
                                                     const StreamElements<Lane>* source = nullptr) {
  using Value = typename Lane::Value;
  if (order.blocks > 1 || order.chunks > 1)
    THROW_EXCEPTION("streamedPassSlots: a chunked or blocked order has no multi-output fold yet");
  const FoldShape f{std::vector<LongType>(g.shape.begin(), g.shape.end() - 1), static_cast<LongType>(order.lanes)};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));
  const LongType full = g.count / f.width;
  const LongType rest = g.count % f.width;
  FoldState<Value> state =
      streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, foldStart(e, pass, f),
                  Affine<Value>::at(0), f.width, full, rest, Affine<Value>::at(rest), source);
  return foldFinishSlots(e, pass, g, foldTrees(e, pass, graphsPerSlot, f, order, std::move(state)), earlier,
                         finalizes);
}

// A native two-level warp fold whose physical block has a non-power-of-two
// number of warps. Keep its REAL lane stride for every input partial, and
// give inactive partials their identity before the two exact warp trees.
// The launch must declare group*group lanes: the extra lanes are collective
// identity storage, not additional input owners. Source callbacks must clamp
// addresses (as for every padded CHUNK) before this fold masks inactive state.
template <typename Lane>
typename Lane::Value paddedWarpStreamedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                            const ReduceOrder& order, DataType inputType, int numStreams,
                                            const StreamElements<Lane>& source) {
  using Value = typename Lane::Value;
  const LongType padded = static_cast<LongType>(order.group) * order.group;
  if (order.blocks != 1 || order.lanes <= 0 || order.group <= 1 || !powerOfTwo(order.group) ||
      order.lanes % order.group != 0 || order.lanes > padded)
    THROW_EXCEPTION("padded warp fold has an invalid native two-level group geometry");
  const FoldShape f{std::vector<LongType>(g.shape.begin(), g.shape.end() - 1), padded};
  const auto graphs = passGraphsPerSlotOf(pass);
  const auto start = foldStart(e, pass, f);
  auto state = streamedFold(e, pass, graphs, f, inputType, numStreams, {}, start, Affine<Value>::at(0),
                            order.lanes, g.count / order.lanes, g.count % order.lanes,
                            Affine<Value>::at(g.count % order.lanes), &source);
  state = foldKeep(e, f, state, start, Affine<Value>::at(order.lanes));
  ReduceOrder trees = order;
  trees.lanes = static_cast<int>(padded);
  return foldFinish(e, pass, g, foldTrees(e, pass, graphs, f, trees, std::move(state)), {});
}

// A value pass over a streamed data operand spread across G = order.blocks
// blocks of B = order.lanes partials, S = GB (ReduceOrder). Block b, a LOOP
// round, folds chunks b·B + kS (the one the count ends in keeping its
// positions past the count) and merges its partials by its trees into result
// b; results b .. P - 1 take it, so after the last block those at or past G
// hold r_{G-1} and are put back to the start (P = G rounded up to a power of
// two). The results then merge as the native last block merges them: partial t
// folds results t, t + B, ... in order (a start merged first changes no bit,
// so result t stands for it) and the trees merge those; with P <= B the
// results are those partials, the ones past G holding the start.
// gridPass is only ever called for a non-index pass (runStreamedPasses routes
// an index monoid through streamedPass on one block instead), so every
// FoldState here has 1 + pass.extras.size() slots throughout -- the per-block
// carried state and the final row merge must track every slot, not just the
// pass's own (an earlier version of this fold tracked slot 0 only, which
// silently dropped every extra across a multi-block grid reduction).
//
// Perf/JIT gap: the `e.loop(blocks, ...)` below folds every block
// SEQUENTIALLY inside one program/workgroup instance, unlike native CUDA's
// actual grid (up to ReduceBlockSpec::maxBlocks = 512 concurrent blocks,
// resolveReduceBlock's ReduceLaunch::GRID). That costs real throughput
// (no cross-SM parallelism) and, independently, appears to cost pathological
// PTX-JIT time on at least the Triton lane once `blocks` is large -- a tight
// loop whose per-iteration carried state is itself a `padded`-wide tensor
// (not a scalar) putting real register pressure on ptxas, scaling with
// `blocks` and not with the reduced length itself. A Lane may now provide a
// `gridPrograms(blocks, width, foldBlock, finish, identity)` hook (detected below by
// LaneHasGridPrograms, the same SFINAE pattern LaneHasParallelChunks uses for
// contiguousChunkedPass) to dispatch each block to a genuinely separate grid
// program/workgroup instead:
//   - `foldBlock(block)` is exactly this function's own per-iteration body
//     (streamedFold + foldTrees below), unchanged arithmetic, just driven by
//     an externally supplied block-index Value (the lane's own program-id,
//     not e.loop's induction variable) instead of being folded into e.loop.
//     This is an INDEX coordinate, not AccT: preserve the lane's integer
//     index width even for BOOL/INT8 accumulators. CHUNK addresses b*lanes
//     + lane + round*(blocks*lanes), relative to each bound buffer's base.
//     Scratch tuple element (b,s) is at b*width+s, never a byte offset and
//     never NDArray::offset() (the bound pointer is already view-adjusted).
//   - finish(load) is the shared last-block program: load(base) supplies
//     `lanes` partials, identity-padded past `blocks`, in AccT. It folds
//     t, t + lanes, ... in native order and applies the SAME foldTrees and
//     foldFinish as the sequential implementation. A lane only implements
//     scratch movement and dispatch/visibility, never reduction arithmetic.
//     Non-winning programs must not read unpublished scratch; they may
//     return identity values because their output stores are suppressed.
//   - the hook alone owns picking exactly one program instance whose result
//     may reach the pass's real output store (its own arrival-ticket/atomic
//     protocol) and owns propagating that decision to wherever its own
//     lane's emitter issues that store; this contract never threads that
//     decision through gridPass or FoldState. It returns the pass's finished
//     value, meaningful only for the output-owning program/phase.
// A Lane without the hook still compiles -- the `if constexpr` below
// discards the call entirely -- and gridPass keeps running the existing
// sequential e.loop path exactly as before; unlike contiguousChunkedPass's
// hook, lacking gridPrograms is not an error, since gridPass's own sequential
// path is itself a legitimate, already-shipping, bit-exact fold, not a
// placeholder.
template <typename Value>
using GridPartialLoad = std::function<FoldState<Value>(LongType)>;
template <typename Value>
using GridFinish = std::function<Value(const GridPartialLoad<Value>&)>;

// The GRID finalizer's coordinate/tuple contract, independent of the lane's
// scratch representation. Each load supplies `lanes` block partials beginning
// at a BLOCK coordinate (not a flattened tuple or byte offset); the lane
// identity-pads positions >= blocks. Merge t,t+lanes,... in native order,
// retaining every state member before the caller applies its trees/finalize.
template <typename Value, typename Merge, typename Finish>
Value finishGridPartials(LongType blocks, LongType lanes, int width, const GridPartialLoad<Value>& load,
                         Merge&& merge, Finish&& finish) {
  if (blocks < 1 || lanes < 1 || width < 1)
    THROW_EXCEPTION("GRID finalizer requires positive blocks, lanes and tuple width");
  auto loadState = [&](LongType base) {
    FoldState<Value> state = load(base);
    if (state.size() != static_cast<size_t>(width))
      THROW_EXCEPTION("GRID partial load does not match the admitted tuple width");
    return state;
  };
  FoldState<Value> merged = loadState(0);
  for (LongType base = lanes; base < blocks; base += lanes)
    merged = merge(merged, loadState(base));
  return finish(merged);
}

template <typename Lane, typename = void>
struct LaneHasGridPrograms : std::false_type {};
template <typename Lane>
struct LaneHasGridPrograms<
    Lane, std::void_t<decltype(std::declval<Lane&>().gridPrograms(
              std::declval<LongType>(), std::declval<int>(),
              std::declval<const std::function<std::vector<typename Lane::Value>(const typename Lane::Value&)>&>(),
              std::declval<const GridFinish<typename Lane::Value>&>(),
              std::declval<const FoldState<typename Lane::Value>&>())),
                           decltype(std::declval<Lane&>().gridProgramsAvailable())>>
    : std::true_type {};

template <typename Lane>
typename Lane::Value gridPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                              const ReduceOrder& order, DataType inputType, int numStreams,
                              const std::vector<typename Lane::Value>& earlier,
                              const StreamElements<Lane>* source = nullptr) {
  using Value = typename Lane::Value;
  const std::vector<LongType> lead(g.shape.begin(), g.shape.end() - 1);
  const LongType lanes = order.lanes;
  const LongType blocks = order.blocks;
  const LongType grid = lanes * blocks;
  LongType padded = 1;
  while (padded < blocks) padded *= 2;
  const FoldShape f{lead, lanes};
  const FoldShape r{lead, padded};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
  const int width = 1 + static_cast<int>(pass.extras.size());

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));
  const LongType full = g.count / grid;
  const LongType rest = g.count - full * grid;
  const FoldState<Value> startState = foldStart(e, pass, r);
  FoldState<Value> partials;
  if constexpr (LaneHasGridPrograms<Lane>::value) {
    if (e.lane.gridProgramsAvailable()) {
      auto foldBlock = [&](const Value& block) -> std::vector<Value> {
        const Affine<Value> base = Affine<Value>::at(0).plus(block, lanes);
        const FoldState<Value> state =
            streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, foldStart(e, pass, f), base, grid,
                         full, rest, Affine<Value>::at(rest).plus(block, -lanes), source);
        FoldState<Value> folded = foldTrees(e, pass, graphsPerSlot, f, order, state);
        if (folded.size() != static_cast<size_t>(width))
          THROW_EXCEPTION("GRID producer state does not match the admitted tuple width");
        return folded;
      };
      GridFinish<Value> finish = [&](const GridPartialLoad<Value>& load) -> Value {
        return finishGridPartials<Value>(blocks, lanes, width, load,
            [&](const FoldState<Value>& a, const FoldState<Value>& b) {
              return foldMerge(e, pass, graphsPerSlot, a, b, f.lanes());
            },
            [&](const FoldState<Value>& merged) {
              return foldFinish(e, pass, g, foldTrees(e, pass, graphsPerSlot, f, order, merged), earlier);
            });
      };
      return e.lane.gridPrograms(blocks, width, foldBlock, finish, foldStart(e, pass, f));
    }
  }
  {
    FoldState<Value> results = startState;
    results = e.loop(blocks, std::move(results), [&](const std::vector<Value>& carried, const Value& block) {
      const Affine<Value> base = Affine<Value>::at(0).plus(block, lanes);
      const FoldState<Value> state =
          streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, foldStart(e, pass, f), base, grid,
                       full, rest, Affine<Value>::at(rest).plus(block, -lanes), source);
      const FoldState<Value> merged = foldTrees(e, pass, graphsPerSlot, f, order, state);
      const Value mask = e.below(r.lanes(), Affine<Value>::at(0).plus(block, 1));
      FoldState<Value> next;
      for (size_t s = 0; s < carried.size(); ++s)
        next.push_back(e.select(mask, carried[s], e.broadcast(merged[s], r.lanes())));
      return next;
    });
    partials = results;
    if (padded != blocks) {
      const Value mask = e.below(r.lanes(), blocks);
      FoldState<Value> masked;
      for (size_t s = 0; s < partials.size(); ++s) masked.push_back(e.select(mask, partials[s], startState[s]));
      partials = masked;
    }
  }

  FoldShape last = r;
  if (padded > lanes) {
    // Halve each slot's result rows down to single rows independently, then
    // fold the per-slot frontiers in order through foldMerge.
    const LongType rows = padded / lanes;
    const int rowAxis = static_cast<int>(lead.size());
    std::vector<std::vector<Value>> frontiers(partials.size());
    for (size_t s = 0; s < partials.size(); ++s) {
      std::vector<Value> frontier{e.reshape(partials[s], f.with({rows, lanes}))};
      for (LongType span = rows; span > 1; span /= 2) {
        std::vector<Value> next;
        for (const Value& value : frontier) {
          auto parts = e.halves(value, rowAxis, f.with({span, lanes}));
          next.push_back(parts.first);
          next.push_back(parts.second);
        }
        frontier = std::move(next);
      }
      frontiers[s] = std::move(frontier);
    }
    FoldState<Value> merged;
    for (size_t s = 0; s < frontiers.size(); ++s) merged.push_back(e.reshape(frontiers[s][0], f.lanes()));
    const size_t rowCount = frontiers.empty() ? 0 : frontiers[0].size();
    for (size_t k = 1; k < rowCount; ++k) {
      FoldState<Value> upper;
      for (size_t s = 0; s < frontiers.size(); ++s) upper.push_back(e.reshape(frontiers[s][k], f.lanes()));
      merged = foldMerge(e, pass, graphsPerSlot, merged, upper, f.lanes());
    }
    partials = merged;
    last = f;
  }
  return foldFinish(e, pass, g, foldTrees(e, pass, graphsPerSlot, last, order, partials), earlier);
}

// LaneHasParallelChunks, LaneFoldsChunksInProgram and their admission predicate LaneChunkedFold
// (the two chunked-fold realizations chunkedFold below dispatches between) are admission
// vocabulary: KernelLaneTables.h.

// nativeCpuReduceOrder's counterpart fold: `order.chunks` CONTIGUOUS partials
// -- chunk t is exactly samediff::ThreadsHelper::threadRange(0, g.count, 1, t,
// order.chunks, from, to)'s [from, to), the same partition native's threaded
// execScalar 5-arg whole-array reduction uses -- each folded independently in
// native's own thread-registration order (t = 0 .. order.chunks - 1) via the
// same streamedFold primitive streamedPass uses for its single unchunked
// fold, then merged LEFT TO RIGHT with foldMerge (LINEAR, matching native's
// `for (e = 1; e < maxThreads; e++) intermediate[0] = merge(intermediate[0],
// intermediate[e])`; never gridPass's power-of-two TREE, which folds a
// strided grid of lanes·blocks interleaved partials, not native's contiguous
// per-thread chunks). order.lanes is always 1 wherever order.chunks is set
// (nativeCpuReduceOrder only ever resolves {1, 1, 1, chunks}), so each
// streamedFold call below steps one element at a time within its chunk.
// Never called for an index pass -- runStreamedPasses below gives those
// streamedPass on one block instead, exactly as gridPass does.
//
// Perf gap: each chunk's fold (foldStart + streamedFold, unchanged below -- `from`/
// `len` are resolved from the same threadRange call as always, still a compile-time trip count
// for streamedFold's full/rest split) realizes one of two ways, depending on what the lane
// declares:
//   - LaneHasParallelChunks: the lane's own `parallelChunks(chunks, width, foldBody)` hook gets
//     `chunks` real dispatches -- CPU-MLIR's a second, nested level of MLIR function outlining
//     via sd_mlir_parallel_for (CpuKernelExprLane.cpp's CpuExprLane::parallelChunks) -- because
//     the plain whole-array REDUCE this hook was first built for (nativeCpuReduceOrder: no lead,
//     count == the whole array) has no other source of cross-output parallelism to spend.
//   - LaneFoldsChunksInProgram: `chunks` calls to `foldBody` run directly, in order, right here
//     (a host loop over compile-time `t`, no lane dispatch at all). This is
//     nativeNormParamOrder's case: order.lanes is forced to 1 everywhere order.chunks > 1 is set.
//     A per-lead-position program (one Triton program / one Vulkan workgroup / one CUDA block
//     per row, confirmed per-lane) already gets every bit of its own cross-output parallelism
//     from the grid over `lead`; folding its own `chunks` sequentially inside that one program
//     does not serialize anything the grid was providing. A whole-space tensor invocation
//     (StableHLO) gets the same parallelism a different way: `lead` is carried as tensor
//     dimensions on every op inside its one invocation, so the sequential folds stay vectorized
//     over every output position exactly as its own unchunked streamedPass fold already is.
//     Either shape of context only calls the shared e.* Emitter primitives every EXPAND(REDUCE)
//     lane already needs for the plain unchunked streamedPass case, so no new lane-specific
//     machinery is required.
// Either way, the LINEAR foldMerge over t=0..chunks-1 below the dispatch is unchanged and still
// runs after the join, so results stay bit-identical to native's own linear-chain merge
// regardless of which realization ran. A Lane with neither capability still gets a hard THROW,
// never a silent sequential fallback.
// The part contiguousChunkedPass and presentedChunkedPass (below) share: order.chunks CONTIGUOUS
// partials, chunk t exactly samediff::ThreadsHelper::threadRange(0, count, 1, t, order.chunks,
// from, to)'s [from, to), each produced by the caller's own `foldChunk(from, to)` -- the streamed
// caller's closes over streamedFold reading its CHUNK source, the presented caller's over a
// sequential walk of a value it already holds whole -- dispatched through the SAME
// LaneHasParallelChunks / LaneFoldsChunksInProgram choice, then merged LEFT TO RIGHT with
// foldMerge (LINEAR, matching native's own `for (e = 1; e < maxThreads; e++) intermediate[0] =
// merge(intermediate[0], intermediate[e])`). `width` is 1 + pass.extras.size(), the per-chunk
// accumulator arity parallelChunks dispatches with.
template <typename Lane>
typename Lane::Value chunkedFold(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                 const ReduceOrder& order, const FoldShape& f, int width,
                                 const std::vector<typename Lane::Value>& earlier,
                                 const std::function<std::vector<typename Lane::Value>(LongType, LongType)>& foldChunk) {
  using Value = typename Lane::Value;
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
  const LongType chunks = order.chunks;

  auto foldBody = [&](LongType t) -> std::vector<Value> {
    int64_t from = 0, to = 0;
    samediff::ThreadsHelper::threadRange(0, g.count, 1, static_cast<uint64_t>(t), static_cast<uint64_t>(chunks),
                                         from, to);
    return foldChunk(static_cast<LongType>(from), static_cast<LongType>(to));
  };

  std::vector<std::vector<Value>> perChunk;
  if constexpr (LaneHasParallelChunks<Lane>::value) {
    perChunk = e.lane.parallelChunks(chunks, width, foldBody);
  } else if constexpr (LaneFoldsChunksInProgram<Lane>::value) {
    perChunk.reserve(static_cast<size_t>(chunks));
    for (LongType t = 0; t < chunks; ++t) perChunk.push_back(foldBody(t));
  } else {
    (void)foldBody;
    THROW_EXCEPTION(
        "chunkedFold: this lane's ReduceOrder set chunks > 1 (the whole-array "
        "SUM/PROD-class native-thread-partitioned REDUCE path) but the lane has neither a "
        "parallelChunks hook nor declares kFoldsChunksInProgram -- add one rather than "
        "leaving this path silently sequential");
  }

  FoldState<Value> merged;
  for (LongType t = 0; t < chunks; ++t) {
    const FoldState<Value> state(perChunk[static_cast<size_t>(t)].begin(), perChunk[static_cast<size_t>(t)].end());
    merged = (t == 0) ? state : foldMerge(e, pass, graphsPerSlot, merged, state, f.lanes());
  }
  return foldFinish(e, pass, g, merged, earlier);
}

template <typename Lane>
typename Lane::Value contiguousChunkedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                           const ReduceOrder& order, DataType inputType, int numStreams,
                                           const std::vector<typename Lane::Value>& earlier,
                                           const StreamElements<Lane>* source = nullptr) {
  using Value = typename Lane::Value;
  const std::vector<LongType> lead(g.shape.begin(), g.shape.end() - 1);
  const FoldShape f{lead, static_cast<LongType>(order.lanes)};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
  const int width = 1 + static_cast<int>(pass.extras.size());

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));

  const std::function<std::vector<Value>(LongType, LongType)> foldChunk = [&](LongType from,
                                                                               LongType to) -> std::vector<Value> {
    const LongType len = to - from;
    FoldState<Value> state = foldStart(e, pass, f);
    if (len > 0) {
      state = streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, state,
                           Affine<Value>::at(from), f.width, len / f.width, len % f.width,
                           Affine<Value>::at(len % f.width), source);
    }
    return state;
  };
  return chunkedFold(e, pass, g, order, f, width, earlier, foldChunk);
}

// The presented counterpart of contiguousChunkedPass: `x` already holds the whole reduced axis (a
// row's own READ+WIDEN of its presented operand, g.extent wide and a power of two -- admitGeometry
// pads a shorter one to that width, and chunk t's [from, to) lies inside g.count, so a padded leaf is
// never folded). Chunk t's own [from, to) sequential fold reuses
// exactly the leaves expandedPass's own frontier already builds by halving x down to single
// elements; grouped by chunk here instead of folded straight through: chunk t starts its own state
// at the pass's identity (foldStart) and folds leaves [from, to) into it one at a time, in order
// (order.lanes is always 1 wherever order.chunks is set, :3975's own fact), so the `chunks` chunks
// merge LINEARLY afterward through chunkedFold -- bit-identical to native's own per-thread
// accumulate-then-merge, never expandedPass's own lanes/group tree (which this lane never reaches
// for a chunked order: runPasses, below, picks one or the other, never both for the same pass).
template <typename Lane>
typename Lane::Value presentedChunkedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                          const ReduceOrder& order, const std::vector<typename Lane::Value>& x,
                                          const std::vector<typename Lane::Value>& earlier) {
  using Value = typename Lane::Value;
  // This whole-space lane (kExpandsOrderedReduce, e.g. MLX) has no device-side
  // CHUNK tile read at all -- it realizes the same chunked partition order
  // through e.halves' recursive split plus a host C++ fold below, never
  // through TensorOp::CHUNK's own apply() dispatch. Deliberately left
  // unwitnessed here: tagging CHUNK on this host-side partition would not be
  // proof that TensorOp::CHUNK's own primitive ran, only that a different,
  // parallel realization of "chunked order" ran. That is not a coverage gap
  // for KernelPrimitiveValueTest's reduce_sum {"REDUCE","CHUNK"} case: CHUNK's
  // own dispatch is already genuinely exercised for that op by the streaming
  // lanes (triton, cpu_mlir) through MapTemplates.h's emitKernelExprMapFold,
  // whose e.chunk() reads hit TensorLaneTable::apply()'s unconditional
  // witness -- the exact mechanism that case's own comment names. A
  // kExpandsOrderedReduce lane that never takes that streaming path (MLX) has
  // no other genuine source of a CHUNK witness and is expected to leave that
  // one grid cell honestly unexercised.
  const int rank = static_cast<int>(g.shape.size());
  const std::vector<LongType> lead(g.shape.begin(), g.shape.end() - 1);
  const FoldShape f{lead, 1};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);
  const int width = 1 + static_cast<int>(pass.extras.size());

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));

  // Every single-element leaf of every stream, built by the SAME recursive halving expandedPass's
  // own frontier uses -- g.extent leaves, in C order.
  std::vector<std::vector<Value>> frontiers(x.size());
  for (size_t s = 0; s < x.size(); ++s) {
    std::vector<Value> frontier{x[s]};
    for (LongType span = g.extent; span > 1; span /= 2) {
      std::vector<Value> next;
      next.reserve(frontier.size() * 2);
      for (const Value& block : frontier) {
        auto parts = e.halves(block, rank - 1, f.with({span}));
        next.push_back(parts.first);
        next.push_back(parts.second);
      }
      frontier = std::move(next);
    }
    frontiers[s] = std::move(frontier);
  }

  const std::function<std::vector<Value>(LongType, LongType)> foldChunk = [&](LongType from,
                                                                               LongType to) -> std::vector<Value> {
    FoldState<Value> state = foldStart(e, pass, f);
    for (LongType i = from; i < to; ++i) {
      std::vector<Value> element;
      element.reserve(frontiers.size());
      for (size_t s = 0; s < frontiers.size(); ++s) element.push_back(e.reshape(frontiers[s][static_cast<size_t>(i)], f.lanes()));
      state = foldStep(e, pass, graphsPerSlot, f, state, element, Affine<Value>::at(i), spread);
    }
    return state;
  };
  return chunkedFold(e, pass, g, order, f, width, earlier, foldChunk);
}

// LaneFoldsOrderedWhole (the lane-declared kFoldsOrderedWhole fact runPass reads below, with its canFoldOrderedWhole /
// foldOrderedWhole contract) is admission vocabulary: KernelLaneTables.h, beside LaneExpandsOrderedReduce.

// Every slot's map over the whole presented operands (each earlier pass's value broadcast to g.shape, as spread is), the
// lane's fold of each in `order`, foldTrees over a lane tree's partials, then the pass's finish: the same value
// presentedChunkedPass / expandedPass produce, with the per-element frontier replaced by the lane's O(1) fold.
template <typename Lane>
typename Lane::Value wholeOrderedPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                      const ReduceOrder& order, const std::vector<typename Lane::Value>& x,
                                      const std::vector<typename Lane::Value>& earlier) {
  using Value = typename Lane::Value;
  // An empty slice folds to the pass's start (every partial holds it, and they merge to it): emittedPass's fill.
  if (g.count == 0) return emittedPass(e, pass, g, x, earlier, &order);
  std::vector<Value> inputs = x;
  for (const Value& value : earlier) inputs.push_back(e.broadcast(value, g.shape));
  // The lane's fold is no Emitter primitive: the emitter's types are bound before it, as every primitive binds them.
  const auto foldSlot = [&](ReduceMonoid monoid, const Value& mapped, const Value* start, bool nanFirst) {
    if (e.enter) e.enter();
    return e.lane.foldOrderedWhole(monoid, nanFirst, start, mapped, g.shape, g.count, order);
  };
  FoldState<Value> state;
  if (pass.monoid == ReduceMonoid::MOMENTS) {
    // Both extras map the element; the lane folds the coupled (n, mean, M2) from the zero state.
    state = foldSlot(pass.monoid, e.map(pass.extras.at(0).map, inputs, g.shape), nullptr, false);
  } else {
    const Value mapped = e.map(pass.map, inputs, g.shape);
    const Value start = e.fill(g.kept, pass.start);
    state.push_back(foldSlot(pass.monoid, mapped, &start, pass.nanFirst).at(0));
    // An extra's step reads only its own accumulator, and extras never carry the NaN-first flag.
    for (const ReduceExtra& extra : pass.extras) {
      const Value extraMapped = e.map(extra.map, inputs, g.shape);
      const Value extraStart = e.fill(g.kept, extra.start);
      state.push_back(foldSlot(extra.monoid, extraMapped, &extraStart, false).at(0));
    }
  }
  if (order.lanes > 1) {
    const FoldShape f{std::vector<LongType>(g.shape.begin(), g.shape.end() - 1),
                      std::min<LongType>(order.lanes, g.extent)};
    state = foldTrees(e, pass, passGraphsPerSlotOf(pass), f, order, std::move(state));
  }
  return foldFinish(e, pass, g, state, earlier);
}

// rms_norm/skip_rms_norm's native CPU sum-of-squares (rms_norm.cpp::rowSumOfSquares, kSumLanes =
// 32, RmsAccT = double): lane j in [0, lanes) takes positions j, j+lanes, j+2*lanes, ... --
// `full` = rowLength/lanes whole strided steps, then one more element at j+full*lanes for every
// lane j < rowLength%lanes (the row-length-mod-lanes remainder, distributed to the first
// `remainder` lanes, "ordered as the CUDA kernels order it") -- each lane folded independently in
// its own natural order, then merged pairwise in a power-of-two tree (lanes/2, lanes/4, ..., 1),
// never contiguousChunkedPass's linear merge (that answers a different native kernel,
// reduce_float.hpp's threaded SUM/PROD). `lanes` must be a power of two (always 32 for rms_norm);
// never called for an index pass, the same restriction contiguousChunkedPass documents. CPU's
// Value is a bare scalar, so FoldShape's width is fixed at 1: every streamedFold call below touches
// exactly one element per step, `lanes` itself supplying the stride between a lane's successive
// elements (streamedFold's `stride` parameter, independent of FoldShape::width).
template <typename Lane>
typename Lane::Value laneTreeSumPass(const Emitter<Lane>& e, const ReducePass& pass, const PassGeometry& g,
                                     DataType inputType, int numStreams, int lanes, LongType rowLength,
                                     const std::vector<typename Lane::Value>& earlier) {
  using Value = typename Lane::Value;
  const std::vector<LongType> lead(g.shape.begin(), g.shape.end() - 1);
  const FoldShape f{lead, 1};
  const std::vector<PassGraphs> graphsPerSlot = passGraphsPerSlotOf(pass);

  std::vector<Value> spread;
  for (const Value& value : earlier) spread.push_back(e.broadcast(value, f.lanes()));

  const LongType full = rowLength / lanes;
  const LongType remainder = rowLength % lanes;
  std::vector<FoldState<Value>> perLane(static_cast<size_t>(lanes));
  for (int j = 0; j < lanes; ++j) {
    const LongType rest = j < remainder ? 1 : 0;
    perLane[static_cast<size_t>(j)] =
        streamedFold(e, pass, graphsPerSlot, f, inputType, numStreams, spread, foldStart(e, pass, f),
                    Affine<Value>::at(j), static_cast<LongType>(lanes), full, rest, Affine<Value>::at(rest));
  }
  for (int width = lanes / 2; width > 0; width /= 2)
    for (int j = 0; j < width; ++j)
      perLane[static_cast<size_t>(j)] = foldMerge(e, pass, graphsPerSlot, perLane[static_cast<size_t>(j)],
                                                   perLane[static_cast<size_t>(j + width)], f.lanes());
  return foldFinish(e, pass, g, perLane[0], earlier);
}

// Every pass's value, kept over the reduced axes as size 1. `x` is one value
// per contract.dataSrcs stream (size 1 for every row but REDUCE3's 2,
// reduce3Pair/ADR-0141 extension); the single-Value
// overload below wraps the one-stream case so existing callers are unchanged.
template <typename Lane>
std::vector<typename Lane::Value> runPasses(const Emitter<Lane>& e, const std::vector<ReducePass>& passes,
                                            const PassGeometry& g, const ReduceOrder* order,
                                            const std::vector<typename Lane::Value>& x) {
  using Value = typename Lane::Value;
  // Each pass in its own fold order (passFoldOrder), as admitPasses admitted it.
  const auto runPass = [&](const Emitter<Lane>& r, const ReducePass& pass, const std::vector<Value>& operands,
                           const std::vector<Value>& earlier) {
    ReduceOrder ownOrder;
    if (order != nullptr) ownOrder = passFoldOrder(pass, *order);
    const ReduceOrder* passOrder = order != nullptr ? &ownOrder : nullptr;
    if (!reduceExpands(e.tables, passOrder)) {
      noteEmittedTensorOp(tensorOpName(TensorOp::REDUCE), false);
      return emittedPass(r, pass, g, operands, earlier, passOrder);
    }
    noteEmittedTensorOp(tensorOpName(TensorOp::REDUCE), true);
    if constexpr (LaneFoldsOrderedWhole<Lane>::value)
      if (e.lane.canFoldOrderedWhole(pass, *passOrder))
        return wholeOrderedPass(r, pass, g, *passOrder, operands, earlier);
    if (passOrder->chunks > 1 && !reduceMonoidIsIndex(pass.monoid))
      return presentedChunkedPass(r, pass, g, *passOrder, operands, earlier);
    return expandedPass(r, pass, g, *passOrder, operands, earlier);
  };
  // A fold admitGeometry presents at a padded width (padsOperands): every operand is PADded to it ONCE, here,
  // before any pass reads it. The positions past the count hold the constant, and the fold's mask (expandedPass's
  // per-chunk valid count, presentedChunkedPass's [from, to) over the count, emittedPass's BELOW) keeps them out.
  std::vector<Value> padded;
  if (g.padsOperands)
    for (const Value& value : x) padded.push_back(e.pad(value, g.shape, 0.0));
  const std::vector<Value>& presented = g.padsOperands ? padded : x;
  std::vector<Value> values;
  for (const ReducePass& pass : passes) {
    if (!passAccumulatesApart(pass, passAmbientType(e))) {
      values.push_back(runPass(e, pass, presented, values));
      continue;
    }
    // The whole pass in its accumulator region: operands and earlier values in, its value out.
    const Emitter<Lane> r = e.accumulatorRegion(pass.accumulator);
    std::vector<Value> operands, earlier;
    for (const Value& value : presented) operands.push_back(intoAccumulatorRegion(e, r, value));
    for (const Value& value : values) earlier.push_back(intoAccumulatorRegion(e, r, value));
    values.push_back(outOfAccumulatorRegion(e, r, runPass(r, pass, operands, earlier)));
  }
  return values;
}

template <typename Lane>
std::vector<typename Lane::Value> runPasses(const Emitter<Lane>& e, const std::vector<ReducePass>& passes,
                                            const PassGeometry& g, const ReduceOrder* order,
                                            const typename Lane::Value& x) {
  return runPasses(e, passes, g, order, std::vector<typename Lane::Value>{x});
}

// The geometry of a streamed reduction: each slice of `lead` folds `count`
// elements W = order.lanes at a time.
inline PassGeometry streamedGeometry(const std::vector<LongType>& lead, LongType count, const ReduceOrder& order) {
  PassGeometry g;
  g.shape = lead;
  g.shape.push_back(order.lanes);
  g.axes = {static_cast<int>(lead.size())};
  g.kept = lead;
  g.kept.push_back(1);
  g.count = count;
  g.extent = order.lanes;
  g.padded = g.extent > count;
  g.lastAxisOnly = true;
  return g;
}

// Every pass's value of a streamed fold, in compute form (not narrowed),
// kept over the folded axis as size 1 -- the streamed counterpart of
// runPasses, shared by a streamed REDUCE (emitStreamedReduce) and a streamed
// normalization's passes (emitStreamedNormPasses, below): both fold the same
// ReducePass list over a CHUNKed operand in the invocation's order.
// `numStreams` is contract.dataSrcs.size() (1 for every row but REDUCE3's 2,
// reduce3Pair/ADR-0141 extension); the
// 4-argument overload below keeps every existing one-stream caller unchanged.
// `source`, when set, gives every chunk's elements (StreamElements).
template <typename Lane>
std::vector<typename Lane::Value> runStreamedPasses(const Emitter<Lane>& e, const std::vector<ReducePass>& passes,
                                                     const PassGeometry& g, const ReduceOrder& order,
                                                     DataType inputType, int numStreams,
                                                     const StreamElements<Lane>* source = nullptr,
                                                     TensorOp semanticOp = TensorOp::REDUCE) {
  using Value = typename Lane::Value;
  // Each pass in its own fold order (passFoldOrder), as admitPasses admitted it. This is REDUCE's
  // own streamed composition -- the counterpart, for a stream of chunk-sized terms, of runPasses'
  // runPass below for an already-materialized operand -- so it witnesses the TensorOp it realizes
  // here, once, for every caller (emitStreamedReduce, emitStreamedNormPasses, the attention mass
  // and loss-reduction streamed folds, and MapTemplates.h's emitKernelExprMapFold, which passes
  // CONTRACT for its own MATMUL-category rows instead of the REDUCE default): always the expanded
  // form, since a streamed fold is by construction a composition through FILL/LOOP/CHUNK/WIDEN,
  // never a lane's single native statement for the semantic op.
  const auto runPass = [&](const Emitter<Lane>& r, const ReducePass& pass, const std::vector<Value>& earlier,
                           const StreamElements<Lane>* elements) {
    noteEmittedTensorOp(tensorOpName(semanticOp), true);
    const ReduceOrder own = passFoldOrder(pass, order);
    return own.chunks > 1 && !reduceMonoidIsIndex(pass.monoid)
               ? contiguousChunkedPass(r, pass, g, own, inputType, numStreams, earlier, elements)
           : own.blocks > 1 && !reduceMonoidIsIndex(pass.monoid)
               ? gridPass(r, pass, g, own, inputType, numStreams, earlier, elements)
               : streamedPass(r, pass, g, own, inputType, numStreams, earlier, elements);
  };
  std::vector<Value> values;
  for (const ReducePass& pass : passes) {
    if (!passAccumulatesApart(pass, passAmbientType(e))) {
      values.push_back(runPass(e, pass, values, source));
      continue;
    }
    // The whole pass in its accumulator region. Each chunk's elements are read in the row's own
    // types -- the stream's CHUNK widened, or `source`'s -- and carried in, so a prologue or a
    // staged term still evaluates in the row's types.
    const Emitter<Lane> r = e.accumulatorRegion(pass.accumulator);
    const StreamElements<Lane> carried = [&](const Affine<Value>& start, const std::vector<LongType>& shape) {
      std::vector<Value> elements;
      if (source != nullptr) {
        elements = (*source)(start, shape);
      } else {
        for (int s = 0; s < numStreams; ++s) elements.push_back(e.widen(e.chunk(start, shape, s), inputType));
      }
      for (Value& value : elements) value = intoAccumulatorRegion(e, r, value);
      return elements;
    };
    std::vector<Value> earlier;
    for (const Value& value : values) earlier.push_back(intoAccumulatorRegion(e, r, value));
    values.push_back(outOfAccumulatorRegion(e, r, runPass(r, pass, earlier, &carried)));
  }
  return values;
}

template <typename Lane>
std::vector<typename Lane::Value> runStreamedPasses(const Emitter<Lane>& e, const std::vector<ReducePass>& passes,
                                                     const PassGeometry& g, const ReduceOrder& order,
                                                     DataType inputType) {
  return runStreamedPasses(e, passes, g, order, inputType, 1);
}

// runStreamedPasses' sibling for ONE pass, SEVERAL finalized outputs (one
// streamed walk, several finalized outputs -- see foldFinishSlots/
// streamedPassSlots above): the entry point a caller reaches instead of
// looping runStreamedPasses per output, which would re-walk the whole
// streamed fold once per output and recompute every shared accumulator
// (e.g. a shared running max/mass) that many times over. Only the
// non-chunked, non-blocked order streamedPassSlots covers; a chunked or
// blocked order throws there with a clear reason.
template <typename Lane>
std::vector<typename Lane::Value> runStreamedPassSlots(const Emitter<Lane>& e, const ReducePass& pass,
                                                        const std::vector<ExprGraph>& finalizes,
                                                        const PassGeometry& g, const ReduceOrder& order,
                                                        DataType inputType, int numStreams,
                                                        const StreamElements<Lane>* source = nullptr) {
  return streamedPassSlots(e, pass, finalizes, g, order, inputType, numStreams, {}, source);
}

// The SUM of stream 0 as it is: a streamed parameter gradient's fold of its
// terms (admitStreamedNormParamOutput), and a MAP's summed output's
// (admitKernelExprMapFold, MapTemplates.h).
inline ReducePass termSumPass() {
  return reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                    exprGraphOf([](ExprGraph& g) { return g.input(0); }));
}

// termSumPass's sum of ONE term (input 0): its step from the identity,
// start + term -- the value native's fold stores for a gradient element that
// sums one position (helpers/cpu/layer_norm.cpp columnFunc: 0 + (0 + term)),
// so a -0 term stores +0. Copying the term instead keeps its sign.
inline ExprGraph oneTermSumGraph() {
  const double start = termSumPass().start;
  return exprGraphOf([start](ExprGraph& g) { return g.c(start) + g.input(0); });
}

// ── The whole-space row-statistics norm tokens, composed (U26 unit 2) ─────────
// A lane that presents whole tensors and has no statement of its own for TREE_FOLD, GATHER_ROW or
// CLASS_POSITION EXPANDs it (tensorOpExpandsStructurally; TensorLaneTable::structuralPrimitives names what
// each composition emits), and the template composes the token below from the lane's other tokens: a central
// composition over the vendor's ops, never a lane's own (ADR-0184). A lane that EMITs the token keeps its
// statement (Emitter::treeFold / gatherRow / classPosition). Admission (admitNorm's admitNormTokenExpansions,
// through the rejections below) and emission read the same predicates.

// The group a declared {lanes, group} tree's partials merge in: the declared group, or -- group 0 (one tree
// over the block) or a group of every lane -- the lanes themselves (tokenTreeFold's one tree); 1 for the serial
// fold (lanes == 1), which holds one partial.
inline int treeFoldGroup(int lanes, int group) {
  if (lanes <= 1) return 1;
  return group <= 0 || group >= lanes ? lanes : group;
}

// Empty when TREE_FOLD's composition folds by `monoid` through the declared {lanes, group} tree into an
// accumulator of `type`, its walk running in `ambient` (the emitter's compute type, passAmbientType);
// otherwise why not. The composition is the expanded REDUCE's own walk (expandedPass, foldTrees): the central
// step and merge graphs, every partial from the monoid's identity, chunk k of the axis the positions
// kW .. kW + W - 1 (partial t folds t, t + W, ... in order), then each group's tree and the tree over the group
// totals -- the association tokenTreeFold states, for a plain SUM / PROD / MAX / MIN over power-of-two lanes
// and groups, folded in the type the walk runs in.
inline std::string treeFoldExpansionRejection(ReduceMonoid monoid, int lanes, int group, DataType type,
                                              DataType ambient) {
  if (monoid != ReduceMonoid::SUM && monoid != ReduceMonoid::PROD && monoid != ReduceMonoid::MAX &&
      monoid != ReduceMonoid::MIN)
    return std::string("an expanded TREE_FOLD folds a plain SUM, PROD, MAX or MIN, and this fold is ") +
           reduceMonoidName(monoid);
  if (!powerOfTwo(lanes))
    return "an expanded TREE_FOLD halves its partials, and the declared tree's " + std::to_string(lanes) +
           " lanes are no power of two";
  const int merged = treeFoldGroup(lanes, group);
  if (!powerOfTwo(merged))
    return "an expanded TREE_FOLD halves each group of partials, and the declared tree's group of " +
           std::to_string(merged) + " is no power of two";
  if (type != ambient)
    return std::string("an expanded TREE_FOLD accumulates in the type its walk runs in (") +
           elementTypeInfo(ambient).name + "), and the fold accumulates in " + elementTypeInfo(type).name;
  return "";
}

// Empty when `lane` walks TREE_FOLD's composition by `monoid`: the presented fold pass's step and merge
// (foldStep / foldMerge, each over one partial and one element or two partials) and its finalize over the
// accumulator and the count (finalizePass) -- the graphs expandedPass maps.
template <typename Lane>
RouteVerdict treeFoldWalkRejection(Lane& lane, const KernelLane<Lane>& tables, ReduceMonoid monoid) {
  const ReducePass pass = presentedFoldPass(monoid);
  const std::vector<PassGraphs> graphs = passGraphsPerSlotOf(pass);
  RouteVerdict illegal = admitGraph(lane, tables.exprs, graphs.at(0).step, 2);
  if (illegal.empty()) illegal = admitGraph(lane, tables.exprs, graphs.at(0).merge, 2);
  if (illegal.empty()) illegal = admitGraph(lane, tables.exprs, pass.finalize, 2);
  return illegal;
}

// TREE_FOLD (`value` folded over the last axis of `shape` through the declared {lanes, group} tree,
// accumulating in `type`, the axis dropped): the lane's own statement, or -- an EXPANDing lane -- the expanded
// REDUCE's walk over the axis PADded with the monoid's identity to the width the walk halves
// (expandedPresentedExtent). A padded position joins its partial as a no-op: a SUM partial from +0 is never -0,
// so adding +0 keeps it bit for bit; x * 1 is x; and a MAX / MIN partial from the identity never lies beyond
// it, so comparing against the identity keeps the partial. Every chunk the walk folds is therefore whole, and
// no mask is built (foldKeep).
template <typename Lane>
typename Lane::Value treeFoldOf(const Emitter<Lane>& e, const typename Lane::Value& value,
                                const std::vector<LongType>& shape, ReduceMonoid monoid, int lanes, int group,
                                DataType type) {
  using Value = typename Lane::Value;
  if (e.tables.tensors.mode(TensorOp::TREE_FOLD) != TensorTokenMode::EXPAND)
    return e.treeFold(value, shape, monoid, lanes, group, type);
  noteEmittedTensorOp(tensorOpName(TensorOp::TREE_FOLD), true);
  const std::string why = treeFoldExpansionRejection(monoid, lanes, group, type, passAmbientType(e));
  if (!why.empty()) THROW_EXCEPTION(("an unadmitted expanded TREE_FOLD reached emission: " + why).c_str());
  if (shape.empty() || shape.back() < 1) THROW_EXCEPTION("an expanded TREE_FOLD reached a value with no folded axis");
  const LongType extent = shape.back();
  const LongType width = expandedPresentedExtent(extent);
  const ReducePass pass = presentedFoldPass(monoid);
  std::vector<LongType> presentedShape = shape;
  presentedShape.back() = width;
  const Value presented = width != extent ? e.pad(value, presentedShape, pass.start) : value;
  PassGeometry g;
  g.shape = presentedShape;
  g.axes = {static_cast<int>(presentedShape.size()) - 1};
  g.kept = presentedShape;
  g.kept.back() = 1;
  g.count = width;
  g.extent = width;
  g.operandExtent = width;
  g.lastAxisOnly = true;
  const ReduceOrder order{lanes, treeFoldGroup(lanes, group), 1, 0};
  // The same choice runPasses' runPass makes for an expanded fold: a lane that folds an ordered whole value in a node
  // count independent of the extent (LaneFoldsOrderedWhole, MLX) takes its own fold of the partials and the central
  // foldTrees (wholeOrderedPass, INC-831c); every other lane walks the chunk frontier (expandedPass).
  const auto fold = [&]() -> Value {
    if constexpr (LaneFoldsOrderedWhole<Lane>::value)
      if (e.lane.canFoldOrderedWhole(pass, order)) return wholeOrderedPass(e, pass, g, order, {presented}, {});
    return expandedPass(e, pass, g, order, {presented}, {});
  };
  const Value folded = fold();
  std::vector<LongType> foldedShape = shape;
  foldedShape.pop_back();
  return e.reshape(folded, foldedShape);
}

// The predicate GATHER_ROW's composition picks a slot by: the slot's class position (INPUT(0)) is the row's
// position (INPUT(1)).
inline ExprGraph gatherRowHoldsGraph() {
  return exprGraphOf([](ExprGraph& g) { return eq(g.input(0), g.input(1)); });
}

// Empty when `token`'s composition (GATHER_ROW: its slots, the `extent` classes padded to the width the slot
// pick halves; CLASS_POSITION: the `extent` classes) names its positions exactly in `ambient`, every primitive
// the composition emits holds that type, and -- GATHER_ROW -- the lane walks the slot pick's predicate;
// otherwise why not.
template <typename Lane>
RouteVerdict classPositionsExpansionRejection(Lane& lane, const KernelLane<Lane>& tables, TensorOp token,
                                              LongType extent, DataType ambient) {
  const LongType width = token == TensorOp::GATHER_ROW ? expandedPresentedExtent(extent) : extent;
  if (width < 1) return std::string("an expanded ") + tensorOpName(token) + " names the classes of a row of none";
  const std::string span = positionSpanRejection(ambient, 0, width - 1);
  if (!span.empty())
    return std::string("an expanded ") + tensorOpName(token) + " names " + std::to_string(width) +
           " positions in " + elementTypeInfo(ambient).name + ": " + span;
  for (TensorOp primitive : TensorLaneTable<Lane>::structuralPrimitives(token))
    if (!tables.tensors.coversType(primitive, ambient))
      return std::string(tables.tensors.laneName()) + " " + tensorOpName(primitive) + " does not hold " +
             elementTypeInfo(ambient).name + " values, which an expanded " + tensorOpName(token) + " emits it in";
  if (token != TensorOp::GATHER_ROW) return "";
  return admitGraph(lane, tables.exprs, gatherRowHoldsGraph(), 2, true);
}

// GATHER_ROW (`value`'s element at the per-row `position` along `axis`, the presented shape's last; the result
// keeps the axis at extent 1): the lane's own statement, or -- an EXPANDing lane -- a pick down a halving tree.
// The row is PADded to a power-of-two width and every slot holds its class position (IOTA). Each level halves
// both, and merged slot j takes the lower slot j where that slot holds the row's position, else the upper slot
// j + half -- a SELECT of the stored bits, no arithmetic. Merged slot j stands for the positions congruent to j
// modulo the halved width, so the slot standing for the row's position holds it at every level, and the one
// slot left holds the element there. A padded slot names a position past the row, which no admitted position
// equals.
template <typename Lane>
typename Lane::Value gatherRowOf(const Emitter<Lane>& e, const typename Lane::Value& value,
                                 const typename Lane::Value& position, const std::vector<LongType>& shape, int axis) {
  using Value = typename Lane::Value;
  if (e.tables.tensors.mode(TensorOp::GATHER_ROW) != TensorTokenMode::EXPAND)
    return e.gatherRow(value, position, shape, axis);
  noteEmittedTensorOp(tensorOpName(TensorOp::GATHER_ROW), true);
  if (shape.empty() || axis != static_cast<int>(shape.size()) - 1 || shape.back() < 1)
    THROW_EXCEPTION("an expanded GATHER_ROW gathers along a non-empty last axis of the presented shape");
  const LongType extent = shape.back();
  const LongType width = expandedPresentedExtent(extent);
  const std::string span = positionSpanRejection(passAmbientType(e), 0, width - 1);
  if (!span.empty()) THROW_EXCEPTION(("an unadmitted expanded GATHER_ROW reached emission: " + span).c_str());
  std::vector<LongType> current = shape;
  current.back() = width;
  Value values = width != extent ? e.pad(value, current, 0.0) : value;
  Value slots = e.broadcast(e.iota(current, axis, width), current);
  const ExprGraph holds = gatherRowHoldsGraph();
  for (LongType slotCount = width; slotCount > 1; slotCount /= 2) {
    std::vector<LongType> halved = current;
    halved.back() = slotCount / 2;
    const std::pair<Value, Value> valueHalves = e.halves(values, axis, current);
    const std::pair<Value, Value> slotHalves = e.halves(slots, axis, current);
    const Value lowerHolds = e.map(holds, {slotHalves.first, e.broadcast(position, halved)}, halved);
    values = e.select(lowerHolds, valueHalves.first, valueHalves.second);
    slots = e.select(lowerHolds, slotHalves.first, slotHalves.second);
    current = halved;
  }
  return values;
}

// CLASS_POSITION (every element's own position along `axis` as a value): the lane's own statement, or -- an
// EXPANDing lane -- the IOTA along the axis in the compute type, BROADCAST to `shape`.
template <typename Lane>
typename Lane::Value classPositionOf(const Emitter<Lane>& e, const typename Lane::Value& value,
                                     const std::vector<LongType>& shape, int axis) {
  if (e.tables.tensors.mode(TensorOp::CLASS_POSITION) != TensorTokenMode::EXPAND)
    return e.classPosition(value, shape, axis);
  noteEmittedTensorOp(tensorOpName(TensorOp::CLASS_POSITION), true);
  if (axis < 0 || axis >= static_cast<int>(shape.size()) || shape.at(static_cast<size_t>(axis)) < 1)
    THROW_EXCEPTION("an expanded CLASS_POSITION names the positions of a non-empty axis of the presented shape");
  const LongType extent = shape.at(static_cast<size_t>(axis));
  const std::string span = positionSpanRejection(passAmbientType(e), 0, extent - 1);
  if (!span.empty()) THROW_EXCEPTION(("an unadmitted expanded CLASS_POSITION reached emission: " + span).c_str());
  return e.broadcast(e.iota(shape, axis, extent), shape);
}

}  // namespace kernel_templates

// ── REDUCE ──────────────────────────────────────────────────────────────────

// Empty when `lane` emits every graph of a reduction program, each pass's map
// over `numStreams` data operands (contract.dataSrcs.size(), 1 for every row
// but REDUCE3's 2, reduce3Pair/ADR-0141 extension). Scalar params are bound
// by the lane (lane.scalarCount()). `finalizeIsPredicate`: see admitPasses.
template <typename Lane>
RouteVerdict admitReduceProgram(Lane& lane, const KernelLane<Lane>& tables, const ReduceProgram& program,
                               int numStreams = 1, bool finalizeIsPredicate = false,
                               const ReduceOrder* order = nullptr,
                               const kernel_templates::PositionRegion* position = nullptr) {
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  if (!program.ok()) return program.error;
  if (program.passes.empty()) return "the reduction program has no pass";
  return kernel_templates::admitPasses(lane, tables, program.passes, numStreams, finalizeIsPredicate, order,
                                       position);
}

// The type a reduction program's result is held in before its output NARROW: a position (an index
// monoid's, or a position carrier's) is the lane's signed 64-bit position whatever the compute type.
inline DataType reduceResultHeldType(const ReduceProgram& program) {
  const ReducePass& last = program.passes.back();
  return reduceMonoidIsIndex(last.monoid) || last.needsReducePosition ? DataType::INT64 : DataType::UNKNOWN;
}

// A reduction's data element `stored`, held in the contract's input type, as
// its program reads it: WIDENed from that type, or -- an input the op converts
// to the output's type first (ReduceContract::inputViaOutput) -- NARROWed to
// the value the output's type holds and WIDENed from that. normOperandValue is
// the same read of a normalization operand. Every reduce read site goes through
// here: emitReduce's presented data and emitStreamedReduce's chunks.
template <typename Lane>
typename Lane::Value reduceElementValue(const kernel_templates::Emitter<Lane>& e, const ReduceContract& contract,
                                        const typename Lane::Value& stored) {
  return contract.inputViaOutput
             ? e.widen(e.narrow(stored, contract.outputType, contract.inputType), contract.outputType)
             : e.widen(stored, contract.inputType);
}

// Why `tables` cannot run the conversions reduceElementValue adds into
// `compute`, or "": the input type's WIDEN, or -- a converted input -- its
// NARROW into the output's type and that type's WIDEN, as the lane's conversion
// pairs (TensorLaneTable::conversionRejection; admitNormOperandConversions is
// the normalization's).
template <typename Lane>
RouteVerdict admitReduceElementConversions(const KernelLane<Lane>& tables, const ReduceContract& contract,
                                           DataType compute) {
  if (!contract.inputViaOutput) return tables.tensors.conversionRejection(TensorOp::WIDEN, contract.inputType, compute);
  RouteVerdict illegal = tables.tensors.conversionRejection(TensorOp::NARROW, contract.inputType, contract.outputType);
  if (illegal.empty()) illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, contract.outputType, compute);
  return illegal;
}

// Whether a reduction's result is stored as the lane's own boolean: a BOOL output whose last pass finalizes to a
// predicate (reduce_bool's All/Any/IsFinite/...). A BOOL output of a position is not one -- an index or
// needsReducePosition last pass (ARGMAX/ARGMIN and kin, FIRST_MATCH/LAST_MATCH, a count) holds an INT64 position
// (reduceResultHeldType) -- and converts into BOOL through the lane's NARROW, as native's argmax writes a position
// into a BOOL output: static_cast<bool>(position), position != 0 (helpers/cpu/indexReductions.cpp argIndexInto). The
// one predicate admitReduce, admitStreamedReduce, emitReduce and emitStreamedReduce ask.
inline bool reduceFinalizeIsPredicate(const ReduceContract& contract, const ReduceProgram& program) {
  return contract.outputType == DataType::BOOL && reduceResultHeldType(program) != DataType::INT64;
}

// Empty when the reduction runs on `lane` with its data operand presented in
// `shape`, the contract's axes at `axes` there. A wired empty axes input needs
// nothing of the lane. `position`: see admitPasses.
template <typename Lane>
RouteVerdict admitReduce(Lane& lane, const KernelLane<Lane>& tables, const ReduceContract& contract,
                        const std::vector<LongType>& shape, const std::vector<int>& axes,
                        const ReduceOrder* order = nullptr,
                        const kernel_templates::PositionRegion* position = nullptr) {
  if (!contract.supported()) return contract.reason;
  if (contract.identity) return "";
  const ReduceProgram program = reduceProgramOf(contract);
  const int numStreams = static_cast<int>(contract.dataSrcs.size());
  // A row whose declared output is BOOL (reduce_bool's All/Any/IsFinite/...
  // family) finalizes to a predicate, exactly like a BOOL-output MAP body --
  // admitPasses must admit the last pass's finalize as the lane's own
  // boolean, not decline it as an unexpected numeric mismatch. A
  // needsReducePosition or index-monoid last pass (FIRST_MATCH/LAST_MATCH/
  // count, ARGMAX/ARGMIN and kin) finalizes to a position/count instead --
  // reduceResultHeldType already reports that as INT64 -- so it is
  // structurally never a predicate even when contract.outputType reads BOOL
  // (an index reduction's own probed/compared value dtype, not its fixed
  // position output). Excluding it here, generically for every reduction
  // program that shares this pass, is the one place this decides.
  const bool finalizeIsPredicate = reduceFinalizeIsPredicate(contract, program);
  RouteVerdict illegal =
      admitReduceProgram(lane, tables, program, numStreams, finalizeIsPredicate, order, position);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  // An emitted fold through a float carrier, over the contract's own
  // accumulator and per-result element count. A map that is the bare stream
  // INPUT(0) folds the operand's own storage values: their type bounds what
  // the fold holds, where a mapped element (abs, a square) spans the accumulator.
  // A converted input (inputViaOutput) holds the output type's values.
  const auto elementOf = [&contract](const ExprGraph& map) {
    const auto& nodes = map.nodes();
    if (map.rootIndex() < 0 || static_cast<size_t>(map.rootIndex()) >= nodes.size()) return DataType::UNKNOWN;
    const ExprNode& root = nodes[static_cast<size_t>(map.rootIndex())];
    if (root.op != ExprOp::INPUT || root.index != 0) return DataType::UNKNOWN;
    return contract.inputViaOutput ? contract.outputType : contract.inputType;
  };
  for (const ReducePass& pass : program.passes) {
    // A pass whose own fold expands never reaches the lane's library REDUCE: its fold carrier is not in play.
    ReduceOrder ownOrder;
    if (order != nullptr) ownOrder = kernel_templates::passFoldOrder(pass, *order);
    if (kernel_templates::reduceExpands(tables, order != nullptr ? &ownOrder : nullptr)) continue;
    illegal = tables.tensors.foldCarrierRejection(pass.monoid, contract.accumulatorType, contract.count,
                                                  elementOf(pass.map));
    for (size_t x = 0; illegal.empty() && x < pass.extras.size(); ++x)
      illegal = tables.tensors.foldCarrierRejection(pass.extras[x].monoid, contract.accumulatorType, contract.count,
                                                    elementOf(pass.extras[x].map));
    if (!illegal.empty()) return contract.row->name + ": " + illegal;
  }
  // A match's empty slice finds none (-1); an extreme's has no position.
  const ReduceMonoid last = program.passes.back().monoid;
  if (reduceMonoidIsIndex(last) && !indexPickOf(last).noneUnlessPositive && contract.count == 0 &&
      kernel_templates::elementsOf(contract.outputShape) != 0)
    return "an empty reduction has no position";
  // A whole-array reduction over a multi-rank tensor (axes = {0, 1, ..., rank - 1}) folds every element
  // in C-order into a single output, so when the fold expands (e.g. nativeCpuReduceOrder chunks > 1)
  // it presents identically as a 1D [count] tensor reduced over its sole last axis {0} via RESHAPE.
  auto wholeExpandedAllAxes = [&]() -> bool {
    if (!kernel_templates::reduceExpands(tables, order) || axes.size() != shape.size() || shape.size() <= 1 ||
        contract.count != kernel_templates::elementsOf(shape))
      return false;
    for (size_t i = 0; i < axes.size(); ++i)
      if (axes[i] != static_cast<int>(i)) return false;
    return true;
  };
  const bool flattenWholeExpanded = wholeExpandedAllAxes();
  const std::vector<LongType> flatShape = flattenWholeExpanded ? std::vector<LongType>{contract.count} : shape;
  const std::vector<int> flatAxes = flattenWholeExpanded ? std::vector<int>{0} : axes;
  kernel_templates::PassGeometry geometry;
  illegal = kernel_templates::admitGeometry(lane, tables, program.passes, flatShape, flatAxes, contract.count, order,
                                            geometry, position);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW, TensorOp::RESHAPE});
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  // Every storage conversion emitReduce runs, as the lane's conversion pairs (TensorLaneTable::conversionRejection),
  // the same check MapTemplates.h's admission makes: each data stream read into the compute the lane is bound to
  // (reduceElementValue: WIDENed from the contract's input type, or NARROWed to the output's type and WIDENed from
  // it), and the result NARROWed from its held type (a position's INT64, else that compute) into the output type. A
  // predicate BOOL output is the lane's own boolean and is never narrowed; a position into BOOL is
  // (reduceFinalizeIsPredicate).
  const DataType compute = lane.boundCompute();
  illegal = admitReduceElementConversions(tables, contract, compute);
  if (illegal.empty() && !finalizeIsPredicate) {
    const DataType held = reduceResultHeldType(program);
    illegal = tables.tensors.conversionRejection(TensorOp::NARROW, held != DataType::UNKNOWN ? held : compute,
                                                 contract.outputType);
  }
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  return "";
}

// The reduction's value in the contract's output type and shape, from `data`
// (its storage form, presented as admitReduce admitted) -- one value per
// contract.dataSrcs stream (size 1 for every row today). A wired empty axes
// input returns data[0].
template <typename Lane>
typename Lane::Value emitReduce(Lane& lane, const KernelLane<Lane>& tables, const ReduceContract& contract,
                                const std::vector<typename Lane::Value>& data, const std::vector<LongType>& shape,
                                const std::vector<int>& axes, const ReduceOrder* order = nullptr,
                                const kernel_templates::PositionRegion* position = nullptr) {
  const RouteVerdict illegal = admitReduce(lane, tables, contract, shape, axes, order, position);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted reduction reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  if (contract.identity) return data[0];
  const ReduceProgram program = reduceProgramOf(contract);
  auto wholeExpandedAllAxes = [&]() -> bool {
    if (!kernel_templates::reduceExpands(tables, order) || axes.size() != shape.size() || shape.size() <= 1 ||
        contract.count != kernel_templates::elementsOf(shape))
      return false;
    for (size_t i = 0; i < axes.size(); ++i)
      if (axes[i] != static_cast<int>(i)) return false;
    return true;
  };
  const bool flattenWholeExpanded = wholeExpandedAllAxes();
  const std::vector<LongType> flatShape = flattenWholeExpanded ? std::vector<LongType>{contract.count} : shape;
  const std::vector<int> flatAxes = flattenWholeExpanded ? std::vector<int>{0} : axes;
  kernel_templates::PassGeometry geometry;
  kernel_templates::admitGeometry(tables.tensors, program.passes, flatShape, flatAxes, contract.count, order, geometry);
  const kernel_templates::Emitter<Lane> e = kernel_templates::reduceEmitter(lane, tables, program, position);
  std::vector<typename Lane::Value> x;
  for (const typename Lane::Value& d : data) {
    typename Lane::Value v = reduceElementValue(e, contract, d);
    x.push_back(flattenWholeExpanded ? e.reshape(v, flatShape) : v);
  }
  const auto values = kernel_templates::runPasses(e, program.passes, geometry, order, x);
  // A position is the lane's signed 64-bit position, whatever the compute type.
  const DataType from = reduceResultHeldType(program);
  // A predicate BOOL output's finalize is already the lane's own boolean (admitted
  // as a predicate above): NARROW is a storage-width conversion between
  // numeric types and is not defined over that value, exactly as
  // MapTemplates.h's emission skips it for `output.boolean` (MapTemplates.h:357).
  // A position NARROWs into every output type, BOOL included (reduceFinalizeIsPredicate).
  const typename Lane::Value result = reduceFinalizeIsPredicate(contract, program)
                                          ? values.back()
                                          : e.narrow(values.back(), contract.outputType, from);
  return e.reshape(result, contract.outputShape);
}

// A lane that cannot present a reduced slice whole streams the data operand
// (CHUNK) through the same expanded fold: one value per slice of `lead`, the
// contract's count elements of each in the invocation's `order`. An order over
// more than one block folds a value pass block by block (a LOOP whose rounds
// the chunks' starts and BELOW's bound take); an index pass keeps the first
// extreme position in any association, so it streams on one block.
template <typename Lane>
RouteVerdict admitStreamedReduce(Lane& lane, const KernelLane<Lane>& tables, const ReduceContract& contract,
                                const std::vector<LongType>& lead, const ReduceOrder& order,
                                const kernel_templates::PositionRegion* position = nullptr) {
  if (!contract.supported()) return contract.reason;
  // VARIANCE and STANDARD_DEVIATION now route through reduceProgramOf's
  // momentsVarianceProgram: one MOMENTS pass over the SAME (count, mean, M2)
  // online association native's own SummaryStatsReduce::update() folds (see
  // ReduceContract.h's doc comment on ReduceMonoid::MOMENTS), admitted and
  // folded through the identical admitReduceProgram / foldStep / foldMerge
  // path every other monoid uses below. There is no separate two-pass
  // expansion left to diverge from native's association, so these two rows
  // need no exclusion here any more.
  if (contract.identity) return "a wired empty axes input returns the data operand, which a streaming lane never holds";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " streams a reduction only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group))
    return std::string(tables.tensors.laneName()) + " streams a reduction, and the invocation gives no power-of-two order";
  if (order.blocks < 1)
    return std::string(tables.tensors.laneName()) + " streams a reduction, and the invocation's order spreads it across " +
           std::to_string(order.blocks) + " blocks";
  const ReduceProgram program = reduceProgramOf(contract);
  // nativeCpuReduceOrder's chunked association (threadRange's contiguous
  // ranges, a LINEAR merge) reaches this lane's emission through
  // runStreamedPasses' contiguousChunkedPass -> chunkedFold, which THROWs if
  // the lane has neither a parallelChunks hook (LaneHasParallelChunks) nor
  // declares kFoldsChunksInProgram (LaneFoldsChunksInProgram). Only a pass
  // runStreamedPasses sends there counts: an index pass streams on one block
  // and a MOMENTS pass folds serially (passFoldOrder), so neither reaches the
  // chunk fold whatever order.chunks says.
  for (const ReducePass& pass : program.passes) {
    if (kernel_templates::passFoldOrder(pass, order).chunks > 1 && !reduceMonoidIsIndex(pass.monoid) &&
        !kernel_templates::LaneChunkedFold<Lane>::value)
      return std::string(tables.tensors.laneName()) + " streams a reduction whose native order folds " +
             std::to_string(order.chunks) +
             " threadRange chunks merged linearly (nativeCpuReduceOrder), and this lane has neither a "
             "parallelChunks hook nor declares kFoldsChunksInProgram to fold them in-program";
  }
  // See admitReduce: a BOOL-output row (reduce_bool) finalizes to a
  // predicate, but a needsReducePosition/index-monoid last pass never does.
  const bool finalizeIsPredicate = reduceFinalizeIsPredicate(contract, program);
  RouteVerdict illegal = admitReduceProgram(lane, tables, program, static_cast<int>(contract.dataSrcs.size()),
                                           finalizeIsPredicate, nullptr, position);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  // A match's empty slice finds none (-1); an extreme's has no position.
  const ReduceMonoid last = program.passes.back().monoid;
  if (reduceMonoidIsIndex(last) && !indexPickOf(last).noneUnlessPositive && contract.count == 0 &&
      kernel_templates::elementsOf(contract.outputShape) != 0)
    return "an empty reduction has no position";
  illegal = kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  // Each chunk's read (reduceElementValue) into the compute the lane is bound to, as admitReduce asks it.
  illegal = admitReduceElementConversions(tables, contract, lane.boundCompute());
  // The result NARROWed from its held type into the output type, unless it is a predicate (emitStreamedReduce).
  if (illegal.empty() && !finalizeIsPredicate) {
    const DataType held = reduceResultHeldType(program);
    illegal = tables.tensors.conversionRejection(TensorOp::NARROW, held != DataType::UNKNOWN ? held : lane.boundCompute(),
                                                 contract.outputType);
  }
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  return "";
}

// The reduction's value of each slice of `lead`, in the contract's output
// type. Every stream is loaded by CHUNK inside streamedFold/gridPass
// (numStreams = contract.dataSrcs.size(), 1 for every row today); unlike
// emitReduce, there is no `data` parameter to widen here. A converted input
// (inputViaOutput) reads each chunk through reduceElementValue, as the
// passes' `source`; any other input keeps the passes' own WIDEN of its CHUNK.
template <typename Lane>
typename Lane::Value emitStreamedReduce(Lane& lane, const KernelLane<Lane>& tables, const ReduceContract& contract,
                                        const std::vector<LongType>& lead, const ReduceOrder& order,
                                        const kernel_templates::PositionRegion* position = nullptr) {
  const RouteVerdict illegal = admitStreamedReduce(lane, tables, contract, lead, order, position);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted streamed reduction reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  const ReduceProgram program = reduceProgramOf(contract);
  const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(lead, contract.count, order);
  const kernel_templates::Emitter<Lane> e = kernel_templates::reduceEmitter(lane, tables, program, position);
  const int numStreams = static_cast<int>(contract.dataSrcs.size());
  // Shares runStreamedPasses' dispatch with emitStreamedNormPasses below --
  // this is the one place order.chunks (nativeCpuReduceOrder's contiguous,
  // linearly-merged CPU partition) takes effect for a REDUCE contract.
  const kernel_templates::StreamElements<Lane> converted =
      [&](const kernel_templates::Affine<typename Lane::Value>& start, const std::vector<LongType>& shape) {
        std::vector<typename Lane::Value> chunk;
        for (int s = 0; s < numStreams; ++s) chunk.push_back(reduceElementValue(e, contract, e.chunk(start, shape, s)));
        return chunk;
      };
  const std::vector<typename Lane::Value> values =
      kernel_templates::runStreamedPasses(e, program.passes, geometry, order, contract.inputType, numStreams,
                                          contract.inputViaOutput ? &converted : nullptr);
  // A position is the lane's signed 64-bit position, whatever the compute type.
  const DataType from = reduceResultHeldType(program);
  // See emitReduce: a predicate BOOL output's finalize is already the lane's own
  // boolean, which NARROW is not defined over; a position NARROWs into BOOL.
  const typename Lane::Value result = reduceFinalizeIsPredicate(contract, program)
                                          ? values.back()
                                          : e.narrow(values.back(), contract.outputType, from);
  return e.reshape(result, lead);
}

// ── native slot regions ─────────────────────────────────────────────────────

namespace kernel_templates {

// The first op `exprs` supplies that a graph of `passes` reaches: each pass's
// map, merge and finalize and each extra's map and merge. A MOMENTS pass has no
// single-slot merge (reduceMergeOf(MOMENTS) throws); its coupled count/mean/M2
// slots reach through momentsPassGraphs(), which also covers its extras. An
// ONLINE_SOFTMAX pass is the same shape: reduceMergeOf(ONLINE_SOFTMAX) throws
// too, so its coupled slots reach through onlineSoftmaxPassGraphs() instead,
// which also covers every extra (mass, and any coupled accumulator beside it,
// e.g. ATTENTION's P@V features -- ADR-0141's "ONLINE_SOFTMAX gets a
// REDUCE-shaped admission" entry's item 2).
template <typename Lane>
const char* passesSuppliedReach(const ExprLaneTable<Lane>& exprs, const std::vector<ReducePass>& passes) {
  for (const ReducePass& pass : passes) {
    if (const char* op = exprs.suppliedReach(pass.map)) return op;
    if (const char* op = exprs.suppliedReach(pass.finalize)) return op;
    if (pass.monoid == ReduceMonoid::MOMENTS) {
      for (const PassGraphs& slot : momentsPassGraphs()) {
        if (const char* op = exprs.suppliedReach(slot.step)) return op;
        if (const char* op = exprs.suppliedReach(slot.merge)) return op;
      }
      continue;
    }
    if (pass.monoid == ReduceMonoid::ONLINE_SOFTMAX) {
      for (const PassGraphs& slot : onlineSoftmaxPassGraphs(pass.map, pass.extras)) {
        if (const char* op = exprs.suppliedReach(slot.step)) return op;
        if (const char* op = exprs.suppliedReach(slot.merge)) return op;
      }
      continue;
    }
    if (!reduceMonoidIsIndex(pass.monoid))
      if (const char* op = exprs.suppliedReach(reduceMergeOf(pass.monoid, 0, 1, pass.nanFirst))) return op;
    for (const ReduceExtra& extra : pass.extras) {
      if (const char* op = exprs.suppliedReach(extra.map)) return op;
      if (const char* op = exprs.suppliedReach(reduceMergeOf(extra.monoid))) return op;
    }
  }
  return nullptr;
}

}  // namespace kernel_templates

// The first op `exprs` supplies from the native kernel that the row's math
// reaches -- an elementwise body, a reduction's passes, a normalization's
// prologue, passes and epilogue, or a matmul program's leftPrologue, passes
// and epilogue -- or null when it reaches none. A slot of such a row is the
// backend's native slot region (graph/NativeSlotRegion.h). A normalization's
// parameter operands only add products and sums to its graphs, so its widest
// program reaches every op any arity of it does.
//
// `computeType` (default UNKNOWN, meaning "not checked") is consulted first,
// against `exprs`' lane-wide ExprLaneTable::supplyType() declarations,
// ahead of any row/op-specific walk: a row computing in a type the lane
// declared wholesale-supplied (e.g. DOUBLE on a TPU lane, which has no f64
// execution unit for any op) is a native slot region regardless of row or
// category, including rows -- like a matmul's structural recipe -- whose
// admission bypasses the generic per-op graphs walked below. Callers that
// never pass a type keep the prior row-only behavior exactly.
template <typename Lane>
const char* rowSuppliedOp(const ExprLaneTable<Lane>& exprs, const KernelSpec* row,
                          DataType computeType = DataType::UNKNOWN) {
  if (computeType != DataType::UNKNOWN && exprs.suppliesType(computeType)) return "<supplied-dtype>";
  if (row == nullptr) return nullptr;
  if (isKexprCoveredRow(row)) return exprs.suppliedReach(row->body);
  // A row-statistics normalization (NormExpansion::DISTILLATION_KL: a REDUCTION row; DISTILLATION_KL_BP: a FUSED_LLM
  // one) has the NORM family's program, so its reach is the norm program's below, never the reduce family's (which
  // has no triple for it).
  const bool rowStatistics = normExpansionIsRowStatistics(row->normExpansion);
  if (row->category == KernelCategory::REDUCTION && !rowStatistics) {
    const ReduceProgram program = reduceProgramOf(*row);
    return program.ok() ? kernel_templates::passesSuppliedReach(exprs, program.passes) : nullptr;
  }
  if ((row->category == KernelCategory::NORMALIZATION || rowStatistics) &&
      (row->normExpansion != NormExpansion::NONE || row->normAuthored.present())) {
    // A row-authored NormProgram (NormAuthoredSpec) states its own fixed
    // numParams; a closed NormExpansion row's is the expansion's max, exactly
    // as before.
    const int numParams =
        row->normAuthored.present() ? row->normAuthored.numParams : normExpansionMaxParams(row->normExpansion);
    const NormProgram program = normProgramOf(*row, numParams);
    if (!program.ok()) return nullptr;
    if (program.hasPrologue())
      if (const char* op = exprs.suppliedReach(program.prologue)) return op;
    if (const char* op = kernel_templates::passesSuppliedReach(exprs, program.passes)) return op;
    for (const NormParamOutput& output : program.paramOutputs)
      if (const char* op = exprs.suppliedReach(output.term)) return op;
    // A row-statistics program's own graphs: the gathered row term (its index and its term) and the epilogue of the
    // statistics summed across the rows (NormProgram::gatherIndex / gatherTerm / rowsEpilogue).
    if (program.hasGather()) {
      if (const char* op = exprs.suppliedReach(program.gatherIndex)) return op;
      if (const char* op = exprs.suppliedReach(program.gatherTerm)) return op;
    }
    if (program.hasRowFolds())
      if (const char* op = exprs.suppliedReach(program.rowsEpilogue)) return op;
    return exprs.suppliedReach(program.epilogue);
  }
  if (row->category == KernelCategory::MATMUL) {
    const MatmulProgram program = matmulProgramOf(*row);
    if (!program.ok()) return nullptr;
    if (program.hasLeftPrologue())
      if (const char* op = exprs.suppliedReach(program.leftPrologue)) return op;
    if (const char* op = kernel_templates::passesSuppliedReach(exprs, program.passes)) return op;
    return exprs.suppliedReach(program.epilogue);
  }
  return nullptr;
}

template <typename Lane, typename Slot>
const char* slotSuppliedOp(const ExprLaneTable<Lane>& exprs, const Slot& slot,
                           DataType computeType = DataType::UNKNOWN) {
  return rowSuppliedOp(exprs, metaOpRow(slot), computeType);
}

// ── normalization ───────────────────────────────────────────────────────────

// A normalization operand's stored elements `stored`, of type `storage`, as
// the program computes on them: WIDENed from the stored type, or -- an operand
// its op converts first (NormParam::viaOutput) -- NARROWed to the value the
// output's type holds and WIDENed from that. MapTemplates.h's bodyInputValue
// is the same read of a MAP input.
template <typename Lane>
typename Lane::Value normOperandValue(const kernel_templates::Emitter<Lane>& e, const NormContract& contract,
                                      const typename Lane::Value& stored, DataType storage, bool viaOutput) {
  return viaOutput ? e.widen(e.narrow(stored, contract.outputType, storage), contract.outputType)
                   : e.widen(stored, storage);
}

// Why `tables` cannot run the conversions a normalization emits, or "", as the
// lane's conversion pairs (TensorLaneTable::conversionRejection):
//   * normOperandValue's read of the data operand and of every parameter: an
//     operand read directly WIDENs from its stored type into the accumulator;
//     one the op converts first NARROWs into the output's type, which then
//     WIDENs into the accumulator;
//   * every store: output 0, the hidden pre-norm row (in the type the data
//     operand is read in) and each parameter gradient NARROW from the
//     accumulator into their own types.
// The same conversions emission states, so a lane that cannot hold one
// declines here instead of throwing at emission (an identical pair converts
// nothing and admits).
template <typename Lane>
RouteVerdict admitNormOperandConversions(const KernelLane<Lane>& tables, const NormContract& contract) {
  const auto operand = [&](DataType storage, bool viaOutput) {
    if (!viaOutput) return tables.tensors.conversionRejection(TensorOp::WIDEN, storage, contract.accumulatorType);
    RouteVerdict illegal = tables.tensors.conversionRejection(TensorOp::NARROW, storage, contract.outputType);
    if (illegal.empty())
      illegal = tables.tensors.conversionRejection(TensorOp::WIDEN, contract.outputType, contract.accumulatorType);
    return illegal;
  };
  const auto store = [&](DataType type) {
    return tables.tensors.conversionRejection(TensorOp::NARROW, contract.accumulatorType, type);
  };
  RouteVerdict illegal = operand(contract.inputType, contract.inputViaOutput);
  for (size_t k = 0; illegal.empty() && k < contract.params.size(); ++k)
    illegal = operand(contract.params[k].type, contract.params[k].viaOutput);
  if (illegal.empty()) illegal = store(contract.outputType);
  if (illegal.empty() && contract.hiddenSlot >= 0) illegal = store(contract.dataType());
  for (size_t k = 0; illegal.empty() && k < contract.paramOutputTypes.size(); ++k)
    illegal = store(contract.paramOutputTypes[k]);
  return illegal;
}

// Empty when `lane` emits every graph of a normalization program with
// `numParams` parameter operands. `accumulation`: the region a pass accumulating
// apart from the row's type runs in (admitPasses).
template <typename Lane>
RouteVerdict admitNormProgram(Lane& lane, const KernelLane<Lane>& tables, const NormProgram& program,
                             int numParams, const ReduceOrder* order = nullptr,
                             const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  if (!program.ok()) return program.error;
  for (const ReducePass& pass : program.passes)
    if (reduceMonoidIsIndex(pass.monoid)) return "a normalization pass reduces to a position";
  if (program.streams < 1 || program.streams > 1 + numParams)
    return "the passes fold " + std::to_string(program.streams) + " streams, the op binds " +
           std::to_string(numParams) + " parameter operand(s)";
  RouteVerdict illegal;
  if (program.hasPrologue()) {
    illegal = kernel_templates::admitGraph(lane, tables.exprs, program.prologue, 1 + numParams);
    if (!illegal.empty()) return "prologue: " + illegal;
  }
  illegal = kernel_templates::admitPasses(lane, tables, program.passes, program.streams, false, order, nullptr,
                                          accumulation);
  if (!illegal.empty()) return illegal;
  // A windowed program's passes fold one stream (the element, or the staged term
  // the staged pass reads); its staged term is one more graph over the element,
  // the passes before the staged pass and the parameters.
  if (program.windowed && (program.streams != 1 || program.hasPrologue() || !program.paramOutputs.empty()))
    return "a windowed normalization folds one stream and has no prologue or parameter gradient";
  if (program.hasStagedTerm() != !program.stagedTerm.empty() ||
      (program.hasStagedTerm() && (!program.windowed || program.stagedPass >= static_cast<int>(program.passes.size()))))
    return "a staged term needs a windowed program and a staged pass that names one of its passes";
  if (program.hasStagedTerm()) {
    illegal = kernel_templates::admitGraph(lane, tables.exprs, program.stagedTerm,
                                           1 + program.stagedPass + numParams);
    if (!illegal.empty()) return "staged term: " + illegal;
  }
  // A ROW-STATISTICS program (rowFolds) stores no element, so it has no epilogue: its graphs are the
  // gathered row term (when the program gathers) and the rows epilogue over the folded statistics.
  if (program.hasRowFolds()) {
    if (!program.epilogue.empty() || program.hasPrologue() || program.windowed || !program.paramOutputs.empty())
      return "a row-statistics program has no element epilogue, prologue, window or parameter gradient";
    const int statistics = static_cast<int>(program.rowStats());
    for (const int fold : program.rowFolds)
      if (fold < 0 || fold >= statistics) return "a rows fold sums a statistic the row does not keep";
    if (program.hasGather() != !program.gatherIndex.empty() || program.hasGather() != !program.gatherTerm.empty() ||
        program.gatherParam >= numParams)
      return "a gathered row term needs a parameter operand, an index and a term";
    if (program.hasGather()) {
      illegal = kernel_templates::admitGraph(lane, tables.exprs, program.gatherIndex, 1);
      if (!illegal.empty()) return "gather index: " + illegal;
      illegal = kernel_templates::admitGraph(lane, tables.exprs, program.gatherTerm,
                                             2 + static_cast<int>(program.passes.size()));
      if (!illegal.empty()) return "gather term: " + illegal;
    }
    illegal = kernel_templates::admitGraph(lane, tables.exprs, program.rowsEpilogue,
                                           static_cast<int>(program.rowFolds.size()));
    if (!illegal.empty()) return "rows epilogue: " + illegal;
    return "";
  }
  // The element, every pass, every parameter and -- a program with a position input (NormProgram::positionInput) --
  // the element's class along the normalized axis.
  const int inputs = 1 + static_cast<int>(program.passes.size()) + numParams + (program.positionInput ? 1 : 0);
  illegal = kernel_templates::admitGraph(lane, tables.exprs, program.epilogue, inputs);
  if (!illegal.empty()) return "epilogue: " + illegal;
  for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
    const NormParamOutput& output = program.paramOutputs[k];
    if (output.like < 0 || output.like >= numParams)
      return "parameter gradient " + std::to_string(k) + " takes the shape of no parameter operand";
    illegal = kernel_templates::admitGraph(lane, tables.exprs, output.term, inputs);
    if (!illegal.empty()) return "parameter gradient " + std::to_string(k) + ": " + illegal;
  }
  return "";
}

// Empty when the whole-space normalization lowering's EXPANDed tokens compose exactly what emitNorm's
// flag-admitted branches ask of them (kernel_templates::treeFoldOf / gatherRowOf / classPositionOf), otherwise
// why not. Nothing is asked of a token the lane EMITs. WINDOWED: each pass's serial fold of a window's taps.
// ROW-STATISTICS: each pass's fold through the row's declared class tree (nativeNormOrder) -- a plain monoid
// fold from its identity, the only fold that lowering states -- and, for the loss, each kept statistic's fold
// through the loss block's declared rows tree (nativeNormRowsOrder); the gathered term's slot pick and the
// gradient's class position over the presented class axis. Every fold accumulates in the type its walk runs in:
// the region's ambient, else the lane's own (passAmbientType's rule).
template <typename Lane>
RouteVerdict admitNormTokenExpansions(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                      const NormProgram& program, const std::vector<LongType>& shape,
                                      const kernel_templates::AccumulatorRegion* accumulation) {
  const DataType ambient =
      accumulation != nullptr && accumulation->bound() ? accumulation->ambient : LaneAccumulator<Lane>::of(lane);
  const DataType accType = contract.accumulatorType;
  const bool foldExpands = tables.tensors.mode(TensorOp::TREE_FOLD) == TensorTokenMode::EXPAND;
  const auto admitFold = [&](ReduceMonoid monoid, int lanes, int group, const std::string& where) -> RouteVerdict {
    const std::string why = kernel_templates::treeFoldExpansionRejection(monoid, lanes, group, accType, ambient);
    if (!why.empty()) return where + ": " + why;
    const RouteVerdict walk = kernel_templates::treeFoldWalkRejection(lane, tables, monoid);
    if (!walk.empty()) return where + ": " + walk.text();
    return "";
  };
  if (program.windowed) {
    if (!foldExpands) return "";
    const LongType taps = contract.windowBefore() + contract.windowAfter() + 1;
    return admitFold(ReduceMonoid::SUM, 1, static_cast<int>(taps), "the window fold");
  }
  if (!program.hasRowFolds() && !program.positionInput) return "";
  if (foldExpands) {
    ReduceOrder classOrder;
    const std::string classWhy = nativeNormOrder(contract, classOrder);
    if (!classWhy.empty()) return classWhy;
    for (size_t q = 0; q < program.passes.size(); ++q) {
      const ReducePass& pass = program.passes[q];
      const std::string where = "pass " + std::to_string(q) + " class fold";
      if (!pass.extras.empty() || pass.nanFirst || pass.start != reduceMonoidIdentity(pass.monoid))
        return where + ": an expanded TREE_FOLD folds a plain monoid from its identity, and this pass is not one";
      const RouteVerdict illegal = admitFold(pass.monoid, classOrder.lanes, classOrder.group, where);
      if (!illegal.empty()) return illegal;
    }
    if (program.hasRowFolds()) {
      ReduceOrder rowsOrder;
      const std::string rowsWhy = nativeNormRowsOrder(contract, rowsOrder);
      if (!rowsWhy.empty()) return rowsWhy;
      const RouteVerdict illegal = admitFold(ReduceMonoid::SUM, rowsOrder.lanes, rowsOrder.group, "the rows fold");
      if (!illegal.empty()) return illegal;
    }
  }
  const LongType classes = shape.empty() ? 1 : shape.back();
  if (program.hasGather() && tables.tensors.mode(TensorOp::GATHER_ROW) == TensorTokenMode::EXPAND) {
    const RouteVerdict illegal =
        kernel_templates::classPositionsExpansionRejection(lane, tables, TensorOp::GATHER_ROW, classes, ambient);
    if (!illegal.empty()) return "the hard-label gather: " + illegal.text();
  }
  if (program.positionInput && tables.tensors.mode(TensorOp::CLASS_POSITION) == TensorTokenMode::EXPAND) {
    const RouteVerdict illegal =
        kernel_templates::classPositionsExpansionRejection(lane, tables, TensorOp::CLASS_POSITION, classes, ambient);
    if (!illegal.empty()) return "the class position: " + illegal.text();
  }
  return "";
}

// Empty when the normalization runs on `lane` with every operand presented in
// `shape` (a parameter broadcastable to it), the normalized axes at `axes`.
template <typename Lane>
RouteVerdict admitNorm(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                      const std::vector<LongType>& shape, const std::vector<int>& axes,
                      const ReduceOrder* order = nullptr, const std::vector<ReduceOrder>* paramOrders = nullptr,
                      const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!contract.supported()) return contract.reason;
  const KernelSpec& row = *contract.row;
  const int numParams = static_cast<int>(contract.params.size());
  // The program is computed before the declines: its own predicates, never the row's op
  // identity, gate them (ADR-0184 decision 3).
  const NormProgram program = normProgramOf(row, numParams);
  // A WINDOWED normalization (NormProgram::windowed: lrn, lrn_bp) folds each
  // position's own window of the normalized axis in ascending order, and a lane
  // that presents the operand whole reaches that window only through a clipped,
  // zero-filled shift of the presented value along the axis. No whole-space token
  // states one: ExprOp::INPUT_SHIFTED reads (position + offset) modulo the
  // extent, wrapping instead of clipping, and TensorOp has no window or shift
  // token. The streamed lanes (CHUNK / LOOP / BELOW) lower it
  // (admitNormWindowStage); a presented fold would be a different association
  // than native's serial window sum.
  // U26 unit 2: TensorOp::WINDOW now states the window, and a lane whose
  // whole-space NORM lowerings are implemented (wholeSpaceNormReady) is
  // admitted through the WINDOW + declared-serial-fold tokens instead. Until
  // the lowerings exist (the flag defaults false on every lane) the decline
  // stands exactly as before, whatever the token table says.
  if (program.windowed) {
    if (!tables.tensors.isWholeSpaceNormReady())
      return row.name + ": " + std::string(tables.tensors.laneName()) +
             " presents a normalization whole, and a windowed normalization folds each position's own window: "
             "it needs a clipped, zero-filled shift of a presented value along the normalized axis, which no "
             "whole-space token states (ExprOp::INPUT_SHIFTED wraps modulo the extent; TensorOp has no window token)";
    RouteVerdict tokenIllegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WINDOW, TensorOp::TREE_FOLD});
    if (!tokenIllegal.empty()) return row.name + ": " + tokenIllegal.text();
    // An EXPANDed TREE_FOLD is the central walk (kernel_templates::treeFoldOf): admitted as emitNorm folds it.
    const RouteVerdict expansionIllegal = admitNormTokenExpansions(lane, tables, contract, program, shape, accumulation);
    if (!expansionIllegal.empty()) return row.name + ": " + expansionIllegal.text();
  }
  // A ROW-STATISTICS normalization (distillation_kl_loss and its gradient) folds each row's statistics
  // through the declared class tree and reads them back per element. The loss reads the data operand at one
  // data-chosen class per row (the hard-label gather) and folds the rows' kept statistics through a second
  // declared tree (NormProgram::rowFolds); the gradient names its hard-label target by the element's class
  // (NormProgram::positionInput). A lane that presents the operands whole emits one native reduction per pass in
  // its own association and has no fold of a kept axis' statistics through a declared tree, no token that gathers
  // a presented value at a per-row data-dependent position, and no token that presents an element's class along
  // the normalized axis as a value; the streamed lanes lower it (admitNormRowStatistics).
  if (program.hasRowFolds() || program.positionInput) {
    if (!tables.tensors.isWholeSpaceNormReady())
      return row.name + ": " + std::string(tables.tensors.laneName()) +
             " presents a normalization whole, and a row-statistics normalization folds each row's statistics through "
             "a declared block tree (and, for the loss, its rows through a second one) and reads a data-chosen class "
             "or the element's own class per row: it needs a fold of a presented value through a declared "
             "{lanes, group} tree, a gather of a presented value at a per-row data-dependent position and the class "
             "position of a presented element as a value, which no whole-space token states";
    RouteVerdict tokenIllegal = kernel_templates::requireTokens(
        tables.tensors, {TensorOp::TREE_FOLD, TensorOp::GATHER_ROW, TensorOp::CLASS_POSITION});
    if (!tokenIllegal.empty()) return row.name + ": " + tokenIllegal.text();
    // An EXPANDed token is its central composition (kernel_templates::treeFoldOf / gatherRowOf /
    // classPositionOf): admitted as emitNorm composes it.
    const RouteVerdict expansionIllegal = admitNormTokenExpansions(lane, tables, contract, program, shape, accumulation);
    if (!expansionIllegal.empty()) return row.name + ": " + expansionIllegal.text();
  }
  RouteVerdict illegal = admitNormProgram(lane, tables, program, numParams, order, accumulation);
  if (!illegal.empty()) return row.name + ": " + illegal;
  if (contract.hiddenSlot >= 0 && !program.hasPrologue())
    return row.name + " stores a hidden output but has no prologue";
  kernel_templates::PassGeometry geometry;
  illegal = kernel_templates::admitGeometry(lane, tables, program.passes, shape, axes, contract.count, order,
                                            geometry);
  if (!illegal.empty()) return row.name + ": " + illegal;
  illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
  if (!illegal.empty()) return row.name + ": " + illegal;
  illegal = admitNormOperandConversions(tables, contract);
  if (!illegal.empty()) return illegal;
  // A parameter whose stored shape numpy-broadcasts onto the wrong axis (a
  // rank-1 parameter on a non-trailing axis) is RESHAPEd to its aligned shape
  // first; that alignment is against the whole input, never one slice of it.
  for (int k = 0; k < numParams; ++k) {
    if (normParamRealignment(contract, k).empty()) continue;
    if (shape != contract.inputShape)
      return row.name + ": parameter " + std::to_string(k) + " broadcasts along axis " +
             std::to_string(contract.params[static_cast<size_t>(k)].axis) + ", and " + tables.tensors.laneName() +
             " presents one slice of the input";
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE});
    if (!illegal.empty()) return row.name + " parameter alignment: " + illegal;
    break;
  }
  if (contract.paramOutputTypes.size() != program.paramOutputs.size())
    return row.name + " stores " + std::to_string(program.paramOutputs.size()) + " parameter gradients, the contract " +
           std::to_string(contract.paramOutputTypes.size());
  // A parameter gradient sums over every slice, so the lane presents the
  // whole input (MapTemplates.h's wholeSpace), then REDUCEs over the
  // parameter's broadcast axes and RESHAPEs as a MAP's summed output does.
  if (!program.paramOutputs.empty()) {
    if (shape != contract.inputShape || axes != contract.axes)
      return row.name + ": " + tables.tensors.laneName() +
             " presents one slice of the input, and its parameter gradients sum over every slice";
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE});
    for (size_t k = 0; illegal.empty() && k < program.paramOutputs.size(); ++k) {
      const std::vector<int> sumAxes = normParamSumAxes(contract, program.paramOutputs[k].like);
      // A per-slice term (NormParamOutput::perSlice) is read once per parameter element; this
      // presentation maps every term at the element shape and SUMs it over sumAxes, which would
      // count it normParamSumCount times. The streamed parameter stage reads it once.
      if (program.paramOutputs[k].perSlice && !sumAxes.empty()) {
        illegal = std::to_string(k) + ": " + tables.tensors.laneName() +
                  " presents it as a sum over every slice, and its term is read once per slice (NormParamOutput::perSlice)";
        break;
      }
      // Nothing to sum: the gradient is the sum's one-term value (emitNorm, below).
      if (sumAxes.empty()) {
        illegal = kernel_templates::admitGraph(lane, tables.exprs, kernel_templates::oneTermSumGraph(), 1);
        continue;
      }
      // The parameter gradient's own dispatched order (nativeNormParamOrder, RowDispatchStages.cpp)
      // is a separate stage from `order` above (this function's MAIN-pass order); `paramOrders`
      // carries it from the row dispatch (RowDispatchTemplates.h), indexed the same way as
      // program.paramOutputs. admitPresentedFold decides this fold on both branches: it asks
      // legality(REDUCE, SUM, accumulator) first, so a lane that supplies, or does not cover, a SUM
      // over its bound accumulator is supplied or declined here and never reaches the library
      // REDUCE Emitter::reduce would emit. It then splits on the same reduceExpands decision
      // emission makes (emitNorm, below), so admission and emission read one predicate.
      const ReduceOrder* paramOrder = paramOrders != nullptr && k < paramOrders->size() ? &(*paramOrders)[k] : nullptr;
      kernel_templates::PresentedFold fold;
      illegal = kernel_templates::admitPresentedFold(lane, tables, shape, sumAxes, ReduceMonoid::SUM, fold, paramOrder);
    }
    if (!illegal.empty()) return row.name + " parameter gradient: " + illegal;
  }
  return "";
}

// The normalization's outputs from `data` and `params` (their storage forms,
// presented as admitNorm admitted): the normalized value in the output type,
// then each parameter gradient in its type, or the prologue's value in the
// input type when the contract stores it.
//   x = WIDEN(data), each parameter WIDENed and broadcast;
//   x = prologue(x, params) when the program has one;
//   r_q = pass q over x;
//   y = epilogue(x, r..., params);
//   g_k = RESHAPE(REDUCE(term_k(x, r..., params), the parameter's broadcast axes)).
// An empty input normalizes no element: its outputs are zeros.
template <typename Lane>
std::vector<typename Lane::Value> emitNorm(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                           const typename Lane::Value& data,
                                           const std::vector<typename Lane::Value>& params,
                                           const std::vector<LongType>& shape, const std::vector<int>& axes,
                                           const ReduceOrder* order = nullptr,
                                           const std::vector<ReduceOrder>* paramOrders = nullptr,
                                           const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  using Value = typename Lane::Value;
  const RouteVerdict illegal = admitNorm(lane, tables, contract, shape, axes, order, paramOrders, accumulation);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted normalization reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  if (params.size() != contract.params.size()) {
    const std::string message = "a normalization reached its template with " + std::to_string(params.size()) +
                                " parameter operands, the contract reads " + std::to_string(contract.params.size());
    THROW_EXCEPTION(message.c_str());
  }
  const int numParams = static_cast<int>(params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  kernel_templates::PassGeometry geometry;
  kernel_templates::admitGeometry(tables.tensors, program.passes, shape, axes, contract.count, order, geometry);
  const kernel_templates::Emitter<Lane> e =
      kernel_templates::accumulationEmitter(lane, tables, program.passes, accumulation);
  const bool storesHidden = contract.hiddenSlot >= 0;

  if (kernel_templates::elementsOf(contract.inputShape) == 0) {
    const Value zero = e.fill(shape, 0.0);
    std::vector<Value> outputs{e.narrow(zero, contract.outputType)};
    for (size_t k = 0; k < program.paramOutputs.size(); ++k)
      outputs.push_back(e.narrow(e.fill(contract.paramOutputShapes[k], 0.0), contract.paramOutputTypes[k]));
    if (storesHidden) outputs.push_back(e.narrow(zero, contract.dataType()));
    return outputs;
  }

  std::vector<Value> paramValues;
  for (int k = 0; k < numParams; ++k) {
    const NormParam& stored = contract.params[static_cast<size_t>(k)];
    Value param = normOperandValue(e, contract, params[static_cast<size_t>(k)], stored.type, stored.viaOutput);
    const std::vector<LongType> aligned = normParamRealignment(contract, k);
    if (!aligned.empty()) param = e.reshape(param, aligned);
    paramValues.push_back(e.broadcast(param, shape));
  }
  Value x = normOperandValue(e, contract, data, contract.inputType, contract.inputViaOutput);
  if (program.hasPrologue()) {
    std::vector<Value> inputs{x};
    inputs.insert(inputs.end(), paramValues.begin(), paramValues.end());
    x = e.map(program.prologue, std::move(inputs), shape);
  }
  // The whole-space windowed lowering (U26 unit 2; the flag-admitted branch):
  // each own pass's map at every element, then the element's own clipped
  // window folded serially ascending -- TensorOp::WINDOW's view (taps
  // ascending in position, taps outside the axis zero = the SUM identity,
  // exactly as the streamed fold's taps take it) through TensorOp::TREE_FOLD's
  // lanes==1 serial fold, the native serial window sum
  // (helpers/cpu/lrn.cpp). A staged pass (lrn_bp) computes its term at every
  // element from the element, the own passes' values and the parameters, then
  // folds the MIRRORED window [i - after, i + before]. The epilogue reads the
  // pass values at the element's own position, as everywhere.
  if (program.windowed) {
    const int axis = contract.axes.at(0);
    const LongType before = contract.windowBefore();
    const LongType after = contract.windowAfter();
    const LongType taps = before + after + 1;
    const DataType accType = contract.accumulatorType;
    std::vector<LongType> windowedShape = shape;
    windowedShape.push_back(taps);
    std::vector<Value> passValues;
    for (size_t q = 0; q < program.passes.size(); ++q) {
      const bool mirrored = program.hasStagedTerm() && q == static_cast<size_t>(program.stagedPass);
      if (mirrored) {
        // The staged pass's map reads INPUT(0) = the staged term.
        std::vector<Value> stagedInputs{x};
        for (const Value& value : passValues) stagedInputs.push_back(e.broadcast(value, shape));
        stagedInputs.insert(stagedInputs.end(), paramValues.begin(), paramValues.end());
        const Value staged = e.map(program.stagedTerm, std::move(stagedInputs), shape);
        const Value windows = e.window(staged, windowedShape, axis, after, before);  // the mirrored window
        passValues.push_back(
            kernel_templates::treeFoldOf(e, windows, windowedShape, ReduceMonoid::SUM, 1, static_cast<int>(taps), accType));
      } else {
        // The own pass's map reads INPUT(s) = stream s, then INPUT(S + r) = r_r
        // for the passes before this one.
        std::vector<Value> mapInputs;
        mapInputs.push_back(x);
        for (int s = 1; s < program.streams; ++s) mapInputs.push_back(paramValues.at(static_cast<size_t>(s - 1)));
        for (const Value& value : passValues) mapInputs.push_back(e.broadcast(value, shape));
        const Value mapped = e.map(program.passes.at(q).map, std::move(mapInputs), shape);
        const Value windows = e.window(mapped, windowedShape, axis, before, after);
        passValues.push_back(
            kernel_templates::treeFoldOf(e, windows, windowedShape, ReduceMonoid::SUM, 1, static_cast<int>(taps), accType));
      }
    }
    std::vector<Value> epilogueInputs{x};
    for (const Value& value : passValues) epilogueInputs.push_back(e.broadcast(value, shape));
    epilogueInputs.insert(epilogueInputs.end(), paramValues.begin(), paramValues.end());
    const Value y = e.map(program.epilogue, std::move(epilogueInputs), shape);
    std::vector<Value> outputs{e.narrow(y, contract.outputType, contract.accumulatorType)};
    if (storesHidden) outputs.push_back(e.narrow(x, contract.dataType()));
    return outputs;
  }
  // The whole-space ROW-STATISTICS lowering (U26 unit 2; the flag-admitted
  // branch). Each pass's map at every element, then the ONE normalized axis
  // (the class axis, the presented shape's last for this family) folded
  // through the row's DECLARED ReduceBlock tree -- TensorOp::TREE_FOLD's
  // strided-threads + binary merges at the tree nativeNormOrder resolves for
  // the row. A gathered term (the loss's hard labels) reads the parameter's
  // class-0 value per row, names the class through gatherIndex, gathers the
  // data element there (TensorOp::GATHER_ROW) and maps gatherTerm. The LOSS
  // flattens the rows, folds each kept statistic's rows through the loss
  // block's declared tree (nativeNormRowsOrder) and maps rowsEpilogue to the
  // one scalar. The GRADIENT (positionInput) broadcasts the statistics to
  // every element, names the element's own class (TensorOp::CLASS_POSITION)
  // and runs the ordinary epilogue + parameter-gradient loop.
  if (program.hasRowFolds() || program.positionInput) {
    // The class fold folds the LAST axis (tokenTreeFold's own): this family's
    // presented shape holds the one normalized axis last. admitNorm's whole-space
    // arm has already gated this branch on the row's own declarations; a call whose
    // normalized axis is elsewhere never reaches it (the streamed lanes serve it).
    if (contract.axes.size() != 1 || contract.axes.back() != static_cast<int>(shape.size()) - 1)
      THROW_EXCEPTION((contract.row->name +
                       ": the whole-space row-statistics lowering folds the one normalized axis as the presented "
                       "shape's last axis, and the call's normalized axes are otherwise")
                          .c_str());
    ReduceOrder classOrder;
    const std::string classWhy = nativeNormOrder(contract, classOrder);
    if (!classWhy.empty()) THROW_EXCEPTION(classWhy.c_str());
    const DataType accType = contract.accumulatorType;
    // A folded statistic holds one value per row with the class axis dropped; it is read at a row's elements
    // through the row shape (the class axis kept at extent 1). Broadcast straight from the folded shape, the
    // trailing-axis alignment would set the rows against the classes.
    std::vector<LongType> rowShape = shape;
    rowShape.back() = 1;
    const auto atElements = [&](const Value& statistic) { return e.broadcast(e.reshape(statistic, rowShape), shape); };
    std::vector<LongType> statShape = shape;
    statShape.pop_back();
    std::vector<Value> passStats;
    for (size_t q = 0; q < program.passes.size(); ++q) {
      const ReducePass& pass = program.passes.at(q);
      // TREE_FOLD states a plain monoid fold from its identity: a pass with extras, the ADR-0182 NaN-first update
      // or a start other than the identity is a different fold, which this lowering does not state.
      if (!pass.extras.empty() || pass.nanFirst || pass.start != reduceMonoidIdentity(pass.monoid))
        THROW_EXCEPTION((contract.row->name + ": pass " + std::to_string(q) +
                         " is not a plain monoid fold from its identity, which the whole-space row-statistics "
                         "lowering's TREE_FOLD states")
                            .c_str());
      std::vector<Value> mapInputs;
      mapInputs.push_back(x);
      for (int s = 1; s < program.streams; ++s) mapInputs.push_back(paramValues.at(static_cast<size_t>(s - 1)));
      for (const Value& value : passStats) mapInputs.push_back(atElements(value));
      const Value mapped = e.map(pass.map, std::move(mapInputs), shape);
      const Value folded =
          kernel_templates::treeFoldOf(e, mapped, shape, pass.monoid, classOrder.lanes, classOrder.group, accType);
      // r_q = finalize(accumulator, element count, r_0 .. r_{q-1}) -- ReducePass's INPUT convention, as every
      // other pass runner applies it (the log-partition pass finalizes its sum to a log).
      std::vector<Value> finalizeInputs{folded, e.fill(statShape, static_cast<double>(contract.count))};
      finalizeInputs.insert(finalizeInputs.end(), passStats.begin(), passStats.end());
      passStats.push_back(e.map(pass.finalize, std::move(finalizeInputs), statShape));
    }
    if (program.hasGather()) {
      // The parameter's class-0 value per row, the class it names, the data
      // element there, and the row's gathered term (the statistic after the
      // last pass). The gathered pieces live at the row shape with the axis
      // extent 1; the term is squeezed to the folded shape.
      const int axis = contract.axes.back();
      const size_t gather = static_cast<size_t>(program.gatherParam);
      const Value paramAtAxis = e.broadcast(paramValues.at(gather), shape);
      const Value zeroPosition = e.fill(rowShape, 0.0);
      const Value paramRow = kernel_templates::gatherRowOf(e, paramAtAxis, zeroPosition, shape, axis);
      const Value paramRowAtShape = e.broadcast(paramRow, rowShape);
      const Value position = e.map(program.gatherIndex, {paramRowAtShape}, rowShape);
      // GATHER_ROW takes the per-row position at the row shape, as the class-0 read above does.
      const Value gathered = kernel_templates::gatherRowOf(e, e.broadcast(x, shape), position, shape, axis);
      // The term is mapped at the row shape: each statistic is read there, one value per row.
      std::vector<Value> termInputs{paramRowAtShape, gathered};
      for (const Value& value : passStats) termInputs.push_back(e.reshape(value, rowShape));
      termInputs.insert(termInputs.end(), paramValues.begin(), paramValues.end());
      const Value term = e.map(program.gatherTerm, std::move(termInputs), rowShape);
      std::vector<LongType> foldedShape = shape;
      foldedShape.erase(foldedShape.begin() + axis);
      passStats.push_back(e.reshape(term, foldedShape));
    }
    if (program.hasRowFolds()) {
      // The LOSS: the rows flatten, each kept statistic's rows fold through
      // the loss block's declared tree, and rowsEpilogue maps the sums to the
      // one scalar.
      const LongType totalRows = normRowCount(contract);
      ReduceOrder rowsOrder;
      const std::string rowsWhy = nativeNormRowsOrder(contract, rowsOrder);
      if (!rowsWhy.empty()) THROW_EXCEPTION(rowsWhy.c_str());
      std::vector<Value> sums;
      for (const int statistic : program.rowFolds) {
        const Value flat = e.reshape(passStats.at(static_cast<size_t>(statistic)), {totalRows});
        sums.push_back(
            kernel_templates::treeFoldOf(e, flat, {totalRows}, ReduceMonoid::SUM, rowsOrder.lanes, rowsOrder.group,
                                         accType));
      }
      const Value loss = e.map(program.rowsEpilogue, sums, contract.outputShape);
      return {e.narrow(loss, contract.outputType, contract.accumulatorType)};
    }
    // The GRADIENT: the statistics broadcast to every element, the element's
    // own class position as the epilogue's last input, the ordinary epilogue
    // and parameter-gradient loop.
    std::vector<Value> epilogueInputs{x};
    for (const Value& value : passStats) epilogueInputs.push_back(atElements(value));
    epilogueInputs.insert(epilogueInputs.end(), paramValues.begin(), paramValues.end());
    if (program.positionInput)
      epilogueInputs.push_back(
          e.broadcast(kernel_templates::classPositionOf(e, x, shape, contract.axes.back()), shape));
    // Not moved: every parameter-gradient term below maps over these same inputs.
    const Value y = e.map(program.epilogue, epilogueInputs, shape);
    std::vector<Value> outputs{e.narrow(y, contract.outputType, contract.accumulatorType)};
    for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
      const NormParamOutput& output = program.paramOutputs[k];
      Value gradient = e.map(output.term, epilogueInputs, shape);
      const std::vector<int> sumAxes = normParamSumAxes(contract, output.like);
      if (output.perSlice && !sumAxes.empty())
        THROW_EXCEPTION("emitNorm: a per-slice parameter gradient reached the presented sum (admitNorm declines it)");
      if (!sumAxes.empty()) {
        const ReduceOrder* paramOrder = paramOrders != nullptr && k < paramOrders->size() ? &(*paramOrders)[k] : nullptr;
        gradient = e.reduce(gradient, shape, sumAxes, ReduceMonoid::SUM, paramOrder);
      } else if (!output.direct) {
        gradient = e.map(kernel_templates::oneTermSumGraph(), {gradient}, shape);
      }
      gradient = e.reshape(gradient, contract.paramOutputShapes[k]);
      outputs.push_back(e.narrow(gradient, contract.paramOutputTypes[k]));
    }
    if (storesHidden) outputs.push_back(e.narrow(x, contract.dataType()));
    return outputs;
  }
  std::vector<Value> streams{x};
  streams.insert(streams.end(), paramValues.begin(), paramValues.begin() + (program.streams - 1));
  const std::vector<Value> values = kernel_templates::runPasses(e, program.passes, geometry, order, streams);
  std::vector<Value> inputs{x};
  for (const Value& value : values) inputs.push_back(e.broadcast(value, shape));
  inputs.insert(inputs.end(), paramValues.begin(), paramValues.end());
  const Value y = e.map(program.epilogue, inputs, shape);
  std::vector<Value> outputs{e.narrow(y, contract.outputType)};
  for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
    const NormParamOutput& output = program.paramOutputs[k];
    Value gradient = e.map(output.term, inputs, shape);
    const std::vector<int> sumAxes = normParamSumAxes(contract, output.like);
    if (output.perSlice && !sumAxes.empty())
      THROW_EXCEPTION("emitNorm: a per-slice parameter gradient reached the presented sum (admitNorm declines it)");
    if (!sumAxes.empty()) {
      const ReduceOrder* paramOrder = paramOrders != nullptr && k < paramOrders->size() ? &(*paramOrders)[k] : nullptr;
      gradient = e.reduce(gradient, shape, sumAxes, ReduceMonoid::SUM, paramOrder);
    } else if (!output.direct) {
      gradient = e.map(kernel_templates::oneTermSumGraph(), {gradient}, shape);
    }
    gradient = e.reshape(gradient, contract.paramOutputShapes[k]);
    outputs.push_back(e.narrow(gradient, contract.paramOutputTypes[k]));
  }
  if (storesHidden) outputs.push_back(e.narrow(x, contract.dataType()));
  return outputs;
}

// ── normalization (streamed) ────────────────────────────────────────────────
// A lane that cannot present a normalized slice whole (CPU's scalar lane,
// ADR-0141 §6 CPU-MLIR status) streams the pass fold through the same
// CHUNK/LOOP primitives and order a streamed REDUCE uses (admitStreamedReduce):
// the lane's CHUNK token must already read the row's element in the value the
// passes fold (the prologue's output, or the data operand's element when the
// row has none), which the caller arranges by binding CHUNK before folding --
// exactly how a streamed REDUCE's CHUNK already reads its one data operand.
// Unlike emitNorm, this template folds the passes only: the epilogue is read
// over every element of the row rather than once per slice, which the caller
// evaluates itself as an ordinary KernelExpr walk (kernelspec::emitExpr, or
// Emitter<Lane>::map) over program.epilogue at each position -- admitted here
// already (admitNormProgram), so the caller need not check it again. A hidden
// output (skip_rms_norm's pre-norm row) is the caller's own concern: this
// template neither reads nor writes one.
template <typename Lane>
RouteVerdict admitStreamedNormPasses(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                    const ReduceOrder& order,
                                    const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!contract.supported()) return contract.reason;
  // A windowed normalization has no whole-slice fold to stream: its stages fold
  // each position's own window (admitNormWindowStage, NormStageTemplates.h).
  // The program's own windowed predicate (ADR-0184 decision 3), computed
  // before the streamed admission's decline.
  if (normProgramOf(*contract.row, static_cast<int>(contract.params.size())).windowed)
    return contract.row->name + " windows its passes; admitNormWindowStage admits its stages, not a whole-slice fold";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " streams a normalization only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group))
    return std::string(tables.tensors.laneName()) +
           " streams a normalization, and the invocation gives no power-of-two order";
  if (order.blocks < 1)
    return std::string(tables.tensors.laneName()) +
           " streams a normalization, and the invocation's order spreads it across " + std::to_string(order.blocks) +
           " blocks";
  // The same chunked-association guard admitStreamedNormParamOutput already
  // carries (below): nativeNormOrder does not set order.chunks today (only
  // nativeNormParamOrder does), so this is currently a no-op for every
  // existing caller. It stays here so the main-pass admission answer never
  // silently diverges from runStreamedPasses' own dispatch (KernelTemplates.h,
  // contiguousChunkedPass) the moment anything changes nativeNormOrder to use
  // a chunked order -- the exact asymmetry a dry-run-of-emission mechanism
  // exists to make structurally impossible.
  if (order.chunks > 1 && !kernel_templates::LaneChunkedFold<Lane>::value)
    return std::string(tables.tensors.laneName()) + " streams a normalization whose native order folds " +
           std::to_string(order.chunks) +
           " threadRange chunks merged linearly (nativeNormOrder), and this lane has neither a "
           "parallelChunks hook nor declares kFoldsChunksInProgram to fold them in-program";
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  RouteVerdict illegal = admitNormProgram(lane, tables, program, numParams, nullptr, accumulation);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  // Every stream reaches the fold already widened from its own storage type
  // (normStageInputs), so a parameter stored apart from the data operand's
  // type folds like any other.
  illegal = admitNormOperandConversions(tables, contract);
  if (!illegal.empty()) return illegal;
  // A gradient summing one term is the row stage's to write (normParamWrittenByRowStage,
  // emitNormRowStage): its one-term sum over the term the program admitted -- unless it is stored as it is
  // (NormParamOutput::direct), which needs no sum.
  if (program.paramOutputs.size() == contract.paramOutputTypes.size())
    for (size_t k = 0; k < program.paramOutputs.size(); ++k)
      if (normParamWrittenByRowStage(contract, program, k) && !program.paramOutputs[k].direct) {
        illegal = kernel_templates::admitGraph(lane, tables.exprs, kernel_templates::oneTermSumGraph(), 1);
        if (!illegal.empty()) return contract.row->name + " parameter gradient: " + illegal;
        break;
      }
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// The normalization program's pass values of each slice of `lead`, in
// compute form (not narrowed), from a CHUNK token the caller has already
// bound to read the value the passes fold at each position: stream 0 the
// element, stream s parameter s - 1 for every further stream the program
// folds (NormProgram::streams).
template <typename Lane>
std::vector<typename Lane::Value> emitStreamedNormPasses(Lane& lane, const KernelLane<Lane>& tables,
                                                         const NormContract& contract,
                                                         const std::vector<LongType>& lead,
                                                         const ReduceOrder& order,
                                                         const kernel_templates::AccumulatorRegion* accumulation =
                                                             nullptr) {
  const RouteVerdict illegal = admitStreamedNormPasses(lane, tables, contract, order, accumulation);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted streamed normalization reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(lead, contract.count, order);
  const kernel_templates::Emitter<Lane> e =
      kernel_templates::accumulationEmitter(lane, tables, program.passes, accumulation);
  // The caller's CHUNK streams are normStageInputs: each already widened from
  // its own storage type (and the prologue applied), so the fold's WIDEN keeps
  // the compute type -- emitStreamedNormParamOutput's term sum, below, alike.
  return kernel_templates::runStreamedPasses(e, program.passes, geometry, order, contract.accumulatorType,
                                             program.streams);
}

// ── normalization parameter gradients (streamed) ────────────────────────────
// A streaming lane sums parameter gradient k as a fold of its own, one slice
// per gradient element: the input positions that element's parameter value
// broadcasts over (normParamSumCount of them), in nativeNormParamOrder. The
// caller binds CHUNK stream 0 to the gradient's term at each position in the
// compute type -- NormProgram::paramOutputs[k].term over the epilogue's
// inputs, with the pass values of that position's row -- the same split as
// emitStreamedNormPasses, whose epilogue walk is also the caller's (the terms
// were admitted with the program, admitNormProgram). The fold is one SUM pass
// of that stream; the caller NARROWs the sum to paramOutputTypes[k].
template <typename Lane>
RouteVerdict admitStreamedNormParamOutput(Lane& lane, const KernelLane<Lane>& tables, const NormContract& contract,
                                         int k, const ReduceOrder& order,
                                         const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  if (!contract.supported()) return contract.reason;
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " streams a parameter gradient only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group) || order.blocks < 1)
    return std::string(tables.tensors.laneName()) +
           " streams a parameter gradient, and the invocation gives no power-of-two one-block order";
  // nativeNormParamOrder's chunked association (layerNormParamChunks' count,
  // threadRange's contiguous ranges, a LINEAR merge -- ReduceBlock.h) reaches
  // this lane's emission only through contiguousChunkedPass
  // (KernelTemplates.h), which THROWs if the lane has neither a
  // parallelChunks hook (LaneHasParallelChunks) nor declares
  // kFoldsChunksInProgram (LaneFoldsChunksInProgram -- a lane whose streamed
  // norm-param program is already one-per-lead-position, so the chunk fold
  // realizes as a plain in-program sequence; see contiguousChunkedPass's own
  // comment). Declining here, at ADMISSION, instead of letting emission
  // reach that throw keeps admission and emission reading the same order and
  // the same verdict: a lane this check declines runs the member as a native
  // region (RowDispatchTemplates.h's admitSlot SUPPLY path) instead of
  // compiling a call that would fail the moment it executed.
  if (order.chunks > 1 && !kernel_templates::LaneChunkedFold<Lane>::value)
    return std::string(tables.tensors.laneName()) + " streams a parameter gradient whose native order folds " +
           std::to_string(order.chunks) +
           " threadRange chunks merged linearly (nativeNormParamOrder), and this lane has neither a "
           "parallelChunks hook nor declares kFoldsChunksInProgram to fold them in-program";
  const int numParams = static_cast<int>(contract.params.size());
  const NormProgram program = normProgramOf(*contract.row, numParams);
  RouteVerdict illegal = admitNormProgram(lane, tables, program, numParams, nullptr, accumulation);
  if (!illegal.empty()) return contract.row->name + ": " + illegal;
  if (k < 0 || k >= static_cast<int>(program.paramOutputs.size()) ||
      k >= static_cast<int>(contract.paramOutputTypes.size()))
    return contract.row->name + " has no parameter gradient " + std::to_string(k);
  illegal = kernel_templates::admitPasses(lane, tables, {kernel_templates::termSumPass()}, /*numStreams=*/1);
  if (!illegal.empty()) return contract.row->name + " parameter gradient: " + illegal;
  // The gradient's term reads the same operands the row's passes do (normStageInputs).
  illegal = admitNormOperandConversions(tables, contract);
  if (!illegal.empty()) return illegal;
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// Parameter gradient k's sum over each slice of `lead`, in compute form (not
// narrowed), from the CHUNK the caller has bound to its term.
template <typename Lane>
typename Lane::Value emitStreamedNormParamOutput(Lane& lane, const KernelLane<Lane>& tables,
                                                 const NormContract& contract, int k,
                                                 const std::vector<LongType>& lead, const ReduceOrder& order,
                                                 const kernel_templates::AccumulatorRegion* accumulation = nullptr) {
  const RouteVerdict illegal = admitStreamedNormParamOutput(lane, tables, contract, k, order, accumulation);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted streamed parameter gradient reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  const NormProgram program = normProgramOf(*contract.row, static_cast<int>(contract.params.size()));
  const LongType count = normParamOutputSumCount(contract, program.paramOutputs[static_cast<size_t>(k)]);
  const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(lead, count, order);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  // The term is already in the compute type, which its WIDEN keeps.
  return kernel_templates::runStreamedPasses(e, {kernel_templates::termSumPass()}, geometry, order,
                                             contract.accumulatorType, /*numStreams=*/1)
      .front();
}

// ── LOSS BROADCAST dLdw (segmented) ─────────────────────────────────────────
// dLdw under LossWeightsShape::BROADCAST needs the SAME per-position
// epilogue value emitLossReductionEpilogueAt already evaluates per position
// for SAME_SHAPE, summed over the weights operand's own broadcast axes down
// to its shape -- exactly native's own fold (meanSqErr.cpp's
// `E.reduceAlongDimension(reduce::Sum, dLdw, axesToReduceAlong, true)` /
// `gradTemp.reduceAlongDimension(...)`, cases 1-3 of every mode this
// contract covers). A position-at-a-time lane cannot present the whole
// data-shaped epilogue value at once the way finalizeLossReductionOutput's
// Emitter<Lane>::reduce requires (the EXPAND REDUCE contract's own
// last-axis/power-of-two requirement, which a broadcast's axis set rarely
// satisfies) -- but it CAN run ONE MORE streamed fold per weights segment,
// at the row's own reduceBlock order (nativeLossOrder -- bit-exact with the
// whole-tensor pass0/pass1 below, since this is the IDENTICAL
// runStreamedPasses machinery at a smaller count, never a second merge
// order). Any BROADCAST axis set contract.weightsShape declares admits --
// a leading axis, a middle axis, or several non-adjacent axes, not only a
// trailing run -- because lossBroadcastFlatOffset below (not a per-lane
// linear segment*extent + position shortcut) derives the full data-flat
// offset from a segment's own kept-axis coordinates and a position's own
// broadcast-axis coordinates, each decoded in native's own C-order TAD
// element order.
//
// The caller (CpuKernelExprLane.cpp, TritonKernelExprLane.cpp,
// VulkanOpLowerings.cpp) runs this ONCE per weights segment index `segment`
// (0 <= segment < weightsCount = product(contract.weightsShape)), after
// emitStreamedLossReductionPasses has already finished the whole-tensor pass
// values (sum, ewSum, ...) -- read-only constants here, threaded through
// `source`'s own composed term exactly as `earlier` threads them through the
// whole-tensor passes. `source` matches runStreamedPasses' own
// StreamElements contract: given a chunk's start Affine (relative to this
// segment's own `extent`-wide position range -- position 0 is this
// segment's first data element) and shape, it returns this segment's own
// per-position term (out.epilogue's formula, composed by the caller from a
// fresh predElem/labelElem read at that position plus the finished
// whole-tensor pass values and this segment's own weightsElem) as the ONE
// stream kernel_templates::termSumPass() sums -- never a raw CHUNK of
// predictions/labels (those need lossElementGraphFor/out.epilogue applied
// first, exactly as emitLossReductionEpilogueAt already does per position).
inline std::vector<int> lossBroadcastAxesOf(const LossReductionContract& contract) {
  return kernelExprBroadcastAxes(contract.weightsShape, contract.dataShape);
}

inline LongType lossBroadcastSegmentExtent(const std::vector<LongType>& dataShape, const std::vector<int>& axes) {
  LongType extent = 1;
  for (int axis : axes) extent *= dataShape.at(static_cast<size_t>(axis));
  return extent;
}

// The order a lane folds ONE dLdw BROADCAST-weights segment's axis-sum in --
// NOT the row's whole-tensor order nativeLossOrder (above) declares.
// Native's own call for this fold is NDArray::reduceAlongDimension
// (meanSqErr.cpp's `E.reduceAlongDimension(reduce::Sum, dLdw,
// &axesToReduceAlong, true)`), which resolves execution/cuda/LaunchDims.cu's
// getReduceAlongDimDims(numTads, tadLength) ==
// kernelspec::resolveReduceBlock(reduceKernelBlock(), tadLength) with NO
// launch argument (ReduceLaunch::BLOCK, the enum's own default) -- keyed on
// the SEGMENT's own length (one weights element's worth of broadcast-axis
// elements), never the row's whole-tensor count. A TAD/along-dimension
// reduce is ALWAYS a one-block-per-TAD launch in native: getReduceAlongDimDims'
// own `numBlocks` only distributes WHICH TAD (weights segment) a block
// covers, never splits one TAD's own fold across multiple cooperating
// blocks -- so resolveReduceBlock's BLOCK branch (unlike its GRID branch)
// never sets block.blocks above its default of 1, for any segment length;
// a long segment only ever widens the tier's thread count (up to
// reduceKernelBlock()'s 256-thread tier), never spreads across a grid.
// Reusing the row's own whole-tensor GRID order (nativeLossOrder) for this
// fold instead of this function was the latent bug nativeLossOrder's own
// GRID change surfaced as a coverage regression: a long row (count > 256)
// now declares order.blocks > 1, and admitLossBroadcastSegmentFold's
// order.blocks != 1 decline rejected every such BROADCAST-weights segment
// fold outright, even though the segment's own real native order is always
// one block -- not a genuine capability gap, a wrong order reaching the
// check. This function is the single source of truth for that segment
// order, reusing kernel_templates::nativeOrderOf the same way
// nativeReduceOrder/nativeLossOrder do, never a hand-derived copy.
inline std::string nativeLossBroadcastSegmentOrder(const LossReductionContract& contract, ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  const std::vector<int> axes = lossBroadcastAxesOf(contract);
  const LongType extent = lossBroadcastSegmentExtent(contract.dataShape, axes);
  return kernel_templates::nativeOrderOf(*contract.row, extent, ReduceLaunch::BLOCK, "segment", order);
}

// Generic unsigned-integer index arithmetic a lane supplies inline for
// lossBroadcastFlatOffset below. Every lane already builds these primitives
// in some form -- CPU-MLIR/Triton emit raw mlir::arith ops directly. Vulkan
// has no loss-broadcast stage IO wired to this adapter (no "VulkanLossStageIO"
// type exists in the tree); that remains open work. This is a thin caller-supplied adapter, not a new
// per-lane arithmetic subsystem.
template <typename Index>
struct FlatOffsetArith {
  std::function<Index(int64_t)> constant;
  std::function<Index(Index, Index)> add;
  std::function<Index(Index, Index)> multiply;
  std::function<Index(Index, Index)> divide;     // truncating unsigned divide
  std::function<Index(Index, Index)> remainder;  // unsigned modulo
};

// The flat C-order offset into `dataShape` for weights-segment `segment`
// (0 <= segment < product(dataShape[axis] for axis NOT IN axes) -- one
// weights element) and in-segment `position` (0 <= position <
// product(dataShape[axis] for axis IN axes) -- one data element inside
// that weights cell). `axes` (ascending, kernelExprBroadcastAxes' own
// contract) are the axes BROADCAST -- summed away -- going from dataShape
// down to the weights shape; every other axis is "kept", its own data
// coordinate coming from `segment`, never `position`.
//
// Both `segment` and `position` are decoded by the one standard C-order
// (row-major) mixed-radix rule a flat index always uses: within a group
// (kept axes in their own ascending order, or broadcast axes in theirs),
// the LAST axis is the fastest-varying, recovered first via % extent, then
// divided out before recovering the next-to-last axis, and so on. This is
// exactly shape::TAD's / ShapeUtils' own element order for
// reduceAlongDimension(axesToReduceAlong), so a kept-axis coordinate from
// `segment` and a broadcast-axis coordinate from `position`, combined via
// dataShape's own C-order strides, folds dLdw's BROADCAST axis-sum in
// native's own TAD element order bit-for-bit -- not merely a plausible one.
// A trailing-axes-only broadcast (every kept axis leading, every stride a
// multiple of extent) is the one input where this reduces to the simpler
// segment * extent + position arithmetic a position-at-a-time lane might
// otherwise be tempted to special-case; it is never a separate formula
// here, only a degenerate shape of this one.
template <typename Index>
Index lossBroadcastFlatOffset(const FlatOffsetArith<Index>& arith, const std::vector<LongType>& dataShape,
                               const std::vector<int>& axes, Index segment, Index position) {
  const int rank = static_cast<int>(dataShape.size());
  std::vector<char> isReduced(static_cast<size_t>(rank), 0);
  for (int axis : axes) isReduced[static_cast<size_t>(axis)] = 1;
  std::vector<Index> coord(static_cast<size_t>(rank), arith.constant(0));
  Index segRemaining = segment;
  for (int axis = rank - 1; axis >= 0; --axis) {
    if (isReduced[static_cast<size_t>(axis)]) continue;
    const LongType extent = dataShape.at(static_cast<size_t>(axis));
    if (extent <= 1) continue;
    coord[static_cast<size_t>(axis)] = arith.remainder(segRemaining, arith.constant(extent));
    segRemaining = arith.divide(segRemaining, arith.constant(extent));
  }
  Index posRemaining = position;
  for (int idx = static_cast<int>(axes.size()) - 1; idx >= 0; --idx) {
    const int axis = axes[static_cast<size_t>(idx)];
    const LongType extent = dataShape.at(static_cast<size_t>(axis));
    if (extent <= 1) continue;
    coord[static_cast<size_t>(axis)] = arith.remainder(posRemaining, arith.constant(extent));
    posRemaining = arith.divide(posRemaining, arith.constant(extent));
  }
  Index offset = arith.constant(0);
  LongType stride = 1;
  for (int axis = rank - 1; axis >= 0; --axis) {
    const LongType extent = dataShape.at(static_cast<size_t>(axis));
    if (extent > 1)
      offset = arith.add(offset, arith.multiply(coord[static_cast<size_t>(axis)], arith.constant(stride)));
    stride *= extent;
  }
  return offset;
}

// Empty when `lane` can fold dLdw's BROADCAST axis-sum one segment at a
// time: the row's own block order (the SAME admission pass0/pass1 require
// below). Any axis set contract.weightsShape declares admits --
// lossBroadcastFlatOffset derives the correct data-flat offset for a
// leading, middle, trailing, or non-adjacent-multi-axis broadcast alike, so
// there is no axis-position restriction left to check here.
//
// `order` here MUST be nativeLossBroadcastSegmentOrder's own segment order
// (loss_stage::segmentOrderOf, LossStageHooks.h), never nativeLossOrder's
// whole-row order (loss_stage::orderOf) -- the two are different
// associations (nativeLossBroadcastSegmentOrder's own doc). order.blocks != 1
// below is a genuine capability-gap check, not a reachable regression: a
// correctly-computed segment order's blocks is always 1 (native's own
// along-dimension/TAD reduce is one-block-per-TAD for any segment length),
// so this only ever trips if a caller passes the wrong order.
template <typename Lane>
RouteVerdict admitLossBroadcastSegmentFold(Lane& lane, const KernelLane<Lane>& tables,
                                          const LossReductionContract& contract, const ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) +
           " streams dLdw's BROADCAST axis-sum only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group) || order.blocks != 1)
    return std::string(tables.tensors.laneName()) +
           " streams dLdw's BROADCAST axis-sum, and the invocation gives no power-of-two one-block order";
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// One weights segment's folded dLdw scalar, in compute form (not narrowed).
// `lead` must be the same trivial one-element lead every position-at-a-time
// lane already uses for the whole-tensor passes below (CpuKernelExprLane.cpp
// / TritonKernelExprLane.cpp / VulkanOpLowerings.cpp each pass `{1}`); this
// template never assumes a richer shape, exactly as emitStreamedLossReduction
// Passes below does not either.
template <typename Lane>
typename Lane::Value emitLossBroadcastSegmentFold(Lane& lane, const KernelLane<Lane>& tables,
                                                  const LossReductionContract& contract,
                                                  const std::vector<LongType>& lead, const ReduceOrder& order,
                                                  const kernel_templates::StreamElements<Lane>& source) {
  const RouteVerdict illegal = admitLossBroadcastSegmentFold(lane, tables, contract, order);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted dLdw BROADCAST segment fold reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  const std::vector<int> axes = lossBroadcastAxesOf(contract);
  const LongType extent = lossBroadcastSegmentExtent(contract.dataShape, axes);
  const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(lead, extent, order);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  return kernel_templates::runStreamedPasses(e, {kernel_templates::termSumPass()}, geometry, order,
                                             contract.accumulatorType, /*numStreams=*/1, &source)
      .front();
}

// ── LOSS REDUCTION ───────────────────────────────────────────────────────────
// A REDUCTION row's authored loss program (LossReductionContract.h's
// lossReductionAuthored), shared by every lane (CPU-MLIR, Triton/NVRTC-PTX,
// Vulkan) exactly as NORM's admitStreamedNormPasses/emitStreamedNormPasses are
// shared above -- same TensorOp::REDUCE==EXPAND / power-of-two ReduceOrder /
// token-vocabulary admission, same "fold the passes here, let the caller walk
// each output's own epilogue" split. The difference from NORM is cardinality:
// a NormProgram has exactly one epilogue, read once per row position; a
// LossReductionProgram has 1 output (forward) or 3 (grad: dLdp, dLdw, dLdl),
// and those outputs are NOT uniformly per-position -- mode NONE's forward
// output and every grad dLdp/dLdl are per-position (their epilogue reads
// INPUT(0), the per-position prologue value E), while a scalar-weighted
// forward row's single output (modes WEIGHTED_SUM/MEAN_BY_WEIGHTS/
// MEAN_BY_NONZERO) and a SCALAR-weights grad's dLdw never read INPUT(0) --
// they are the pass fold's finished scalar, read exactly once. That decision
// is the row's own contract.mode/contract.isGrad/contract.weightsKind, so the
// caller (not this template) evaluates LossReductionOutput::epilogue the
// right number of times per output; this template only folds program.passes
// (kernel_templates::runStreamedPasses, numStreams=2: stream0 is predictions/
// labels' shared per-position prologue E, stream1 is the weights operand's
// own element -- CpuExprLane::chunkSources' documented "stream 0 is the left
// operand, each right/weight operand is stream 1+j" convention, reused
// verbatim rather than inventing a loss-specific stream numbering).
template <typename Lane>
RouteVerdict admitStreamedLossReduction(Lane& lane, const KernelLane<Lane>& tables,
                                        const LossReductionContract& contract, const ReduceOrder& order) {
  if (!contract.supported()) return contract.reason;
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return std::string(tables.tensors.laneName()) + " streams a loss reduction only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group))
    return std::string(tables.tensors.laneName()) +
           " streams a loss reduction, and the invocation gives no power-of-two order";
  if (order.blocks < 1)
    return std::string(tables.tensors.laneName()) +
           " streams a loss reduction, and the invocation's order spreads it across " + std::to_string(order.blocks) +
           " blocks";
  // nativeLossOrder (above) DECLARES the same GRID order a large-enough
  // row's reduceKernelBlock() grid threshold gives a plain REDUCE row
  // (order.blocks > 1): that is the correct, native-matching association.
  // LOSS_REDUCTION's own stage planner (LossStageHooks.h's familyStages) now
  // dispatches this fold's pass-fold part through appendFoldStages' same
  // GRID publish/merge KernelStage split reduceStagesOf gives a plain
  // REDUCE row, so order.blocks > 1 is no longer declined here: a lane
  // without a gridPrograms hook still folds correctly (gridPass's sequential
  // e.loop runs entirely inside whichever KernelStage dispatched it, a
  // legitimate, already-shipping, bit-exact path -- KernelTemplates.h's own
  // doc on gridPass), and a lane WITH the hook (JitSimtLane's Ptx/Nvrtc
  // realizations, VulkanOpLowerings) reaches the identical gridPrograms call
  // REDUCE's own GRID fold already makes, on every one of those KernelStages
  // -- emitFamilyStage's stage.part == 0 branch runs that full, correct
  // fold on every dispatched stage and keeps only the merge stage's result,
  // never reading a partial block's share as the whole answer.
  const LossReductionProgram program = lossReductionProgramOf(contract);
  if (!program.ok()) return contract.row->name + ": " + program.error;
  // nativeCpuLossOrder's chunked association (threadRange's contiguous ranges,
  // a LINEAR merge) reaches this lane's emission through
  // emitStreamedLossReductionPasses' runStreamedPasses -> contiguousChunkedPass
  // -> chunkedFold, which THROWs if the lane has neither a parallelChunks hook
  // (LaneHasParallelChunks) nor declares kFoldsChunksInProgram
  // (LaneFoldsChunksInProgram). Every loss pass is a SUM, so each pass of a
  // chunked order takes that path.
  if (!program.passes.empty() && order.chunks > 1 && !kernel_templates::LaneChunkedFold<Lane>::value)
    return std::string(tables.tensors.laneName()) + " streams a loss reduction whose native order folds " +
           std::to_string(order.chunks) +
           " threadRange chunks merged linearly (nativeCpuLossOrder), and this lane has neither a "
           "parallelChunks hook nor declares kFoldsChunksInProgram to fold them in-program";
  // dLdw under BROADCAST weights needs one more fold per weights segment, a
  // stage of its own (LossStageHooks.h's familyStages output stage) in the
  // SEGMENT's own order (nativeLossBroadcastSegmentOrder), never `order`
  // here, the whole-row pass-fold order: a row past one block declares
  // order.blocks > 1, which no segment's one-block TAD fold ever has. That
  // stage's own admission (loss_stage::admitStage) checks it in its order.
  return kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW});
}

// The loss reduction program's pass fold values (r0..r_{P-1}) only -- same
// split as emitStreamedNormPasses: the caller walks program.outputs[i].epilogue
// itself (once per position for a per-position output, once total for a
// scalar output; see the cardinality note above) using these fold results as
// its map inputs at slot 1+q. `lead` and `order` describe the SAME whole-
// tensor geometry contract.count already fixes (no axis selection: every
// lossReductionAuthored row reduces its entire predictions/labels/weights
// operand, never a chosen axis subset).
template <typename Lane>
std::vector<typename Lane::Value> emitStreamedLossReductionPasses(Lane& lane, const KernelLane<Lane>& tables,
                                                                   const LossReductionContract& contract,
                                                                   const std::vector<LongType>& lead,
                                                                   const ReduceOrder& order) {
  const RouteVerdict illegal = admitStreamedLossReduction(lane, tables, contract, order);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted streamed loss reduction reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  const LossReductionProgram program = lossReductionProgramOf(contract);
  const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(lead, contract.count, order);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  return kernel_templates::runStreamedPasses(e, program.passes, geometry, order, contract.inputType, /*numStreams=*/2);
}

// One output's finished value, after the caller has evaluated
// LossReductionOutput::epilogue over the full predictions/labels index
// space (contract.dataShape) using emitStreamedLossReductionPasses' fold
// results: unchanged when sumsToWeightsShape is false (dLdp, dLdl, dLdw
// under SCALAR/SAME_SHAPE weights), or summed over the weights operand's
// own broadcast axes down to its own shape (dLdw under BROADCAST weights)
// through kernel_templates::Emitter<Lane>::reduce -- the SAME already-
// proven axis-sum primitive a MAP row's sumsBroadcastAxes output uses
// (MapTemplates.h), never a second reduction mechanism. This requires
// `perPositionValue` to already be presented whole over contract.dataShape,
// which no position-at-a-time lane's own per-position walk produces -- no
// lane calls this today. admitLossBroadcastSegmentFold/
// emitLossBroadcastSegmentFold above instead fold ANY axis set (leading,
// middle, trailing, or several non-adjacent axes -- lossBroadcastFlatOffset's
// own general addressing, not a trailing-only special case) through a
// per-segment streamed fold, never through this whole-tensor-presented path;
// kept here only as a documented, currently-unreachable alternative (it
// would need its own, separate admission check, since
// admitStreamedLossReduction above no longer runs admitPresentedFold for a
// sumsToWeightsShape output).
template <typename Lane>
typename Lane::Value finalizeLossReductionOutput(Lane& lane, const KernelLane<Lane>& tables,
                                                  const LossReductionContract& contract,
                                                  const LossReductionOutput& out,
                                                  typename Lane::Value perPositionValue) {
  if (!out.sumsToWeightsShape) return perPositionValue;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const std::vector<int> axes = kernelExprBroadcastAxes(contract.weightsShape, contract.dataShape);
  return e.reduce(perPositionValue, contract.dataShape, axes, ReduceMonoid::SUM);
}

// The ONE epilogue walk every position-at-a-time lane (CPU-MLIR, Triton,
// Vulkan) shares for a loss-reduction row's forward/_grad outputs, replacing
// each lane's own hand-rolled copy of the identical loop (ADR-0141: "One Meta
// Emitter" -- the walk is KernelSpec's, a lane supplies only the primitives
// below). Evaluates every output `k` in `program.outputs` whose
// lossOutputIsWholeTensorOnly(contract, out) equals `wholeTensorOnly`: binds
// this output's own element graph (lossElementGraphFor(element,
// out.elementKind, contract.isGrad)) at (predElem, labelElem), maps it at `lead`, then maps
// out.epilogue over {that element value, each adapted pass value, in
// emitStreamedLossReductionPasses' own order, weightsElem} and hands the
// result to storeAt. A caller invokes this twice per position/chunk --
// wholeTensorOnly=true once (position/chunk 0, since every such epilogue
// reads only finalized pass values, never INPUT(0) -- lossReductionProgramOf's
// own branches confirm this for every mode), wholeTensorOnly=false inside its
// own per-position/chunk loop -- exactly as emitCpuKernelExprLoss/
// emitKernelExprLoss (Triton) already split the walk before this hoist.
//
// Every sumsToWeightsShape output (dLdw under LossWeightsShape::BROADCAST) is
// skipped outright, never reaching `storeAt`: it is NOT a per-position value
// at all -- any axis set (admitLossBroadcastSegmentFold above, via
// lossBroadcastFlatOffset's general addressing) folds it through a SEPARATE
// per-segment streamed fold (emitLossBroadcastSegmentFold) the caller runs
// once per weights-segment index, never through this per-data-position
// walk. finalizeLossReductionOutput below (the original whole-tensor-
// presented fold attempt) is accordingly never called by any lane today --
// superseded by the segmented fold, kept only as a documented,
// currently-unreachable alternative.
//
// `predElem`/`labelElem`/`weightsElem`: this position/chunk's three operand
// elements, already loaded and cast to the lane's own compute type -- loading
// and casting stay the caller's concern, exactly as every other Emitter<Lane>
// template in this file leaves addressing and conversion to its caller.
// `adaptPass`: reshapes/broadcasts one of emitStreamedLossReductionPasses'
// raw fold values (returned at kernel_templates::streamedGeometry's own
// g.kept rank) to `lead` -- identity for a lane whose fold already returns
// `lead`-ranked values (CPU-MLIR), Triton's own reshape-then-broadcast
// (TritonKernelExprLane.cpp's passValueAt) otherwise. `storeAt` takes this
// output's index (program.outputs' own order, matching contract.outSlot for
// a forward row or dLdp/dLdw/dLdl for a _grad row) and the finished value in
// the lane's own compute type; narrowing to the output's storage type and
// addressing the store are the caller's own concern.
template <typename Lane>
void emitLossReductionEpilogueAt(
    Lane& lane, const KernelLane<Lane>& tables, const LossReductionContract& contract,
    const LossReductionProgram& program, const LossElementProgram& element,
    const std::vector<typename Lane::Value>& passValues, typename Lane::Value predElem,
    typename Lane::Value labelElem, typename Lane::Value weightsElem, const std::vector<LongType>& lead,
    bool wholeTensorOnly,
    const std::function<typename Lane::Value(const typename Lane::Value&, const std::vector<LongType>&)>& adaptPass,
    const std::function<void(int, typename Lane::Value)>& storeAt) {
  const kernel_templates::Emitter<Lane> e{lane, tables};
  for (size_t k = 0; k < program.outputs.size(); ++k) {
    const LossReductionOutput& out = program.outputs[k];
    if (out.sumsToWeightsShape) continue;
    if (lossOutputIsWholeTensorOnly(contract, out) != wholeTensorOnly) continue;
    const ExprGraph elementGraph = lossElementGraphFor(element, out.elementKind, contract.isGrad);
    const typename Lane::Value elemVal = e.map(elementGraph, {predElem, labelElem}, lead);
    std::vector<typename Lane::Value> inputs{elemVal};
    for (const auto& pv : passValues) inputs.push_back(adaptPass(pv, lead));
    inputs.push_back(weightsElem);
    const typename Lane::Value y = e.map(out.epilogue, inputs, lead);
    storeAt(static_cast<int>(k), y);
  }
}

// ── CONTRACT ─────────────────────────────────────────────────────────────────
// A MATMUL row's composite expansion (ContractTemplates.h's MatmulProgram),
// against the same neutral tokens REDUCE and normalization use. The row's
// `passes` fold over the contraction's own K axis from the UNMODIFIED left
// operand -- a MatmulProgram pass IS a ReducePass (ContractTemplates.h), so
// this reuses admitPasses/admitGeometry/runPasses exactly as a normalization
// row's passes do; no new pass-folding code exists for CONTRACT. The only
// new primitive is the K-contraction itself (TensorOp::CONTRACT), which an
// EMIT lane (Triton: tl.dot) takes as its own statement, and a SIMT lane
// EXPANDs from LOOP/CHUNK/MAP in the SERIAL_FMA order a ContractOrder gives
// -- symmetric with REDUCE's own EMIT/EXPAND split, but with no tree merge
// (ContractOrder's doc comment).
//
// The shared MatmulContract (MatmulContract.h) decodes a slot's operand
// roles, transposes, scalars and accumulator type; a MATMUL row's tiling and
// strides stay a backend's own eligibility concern (TritonMatmulContract).
// admitContractProgram/admitContract/emitContract take the program and the
// few values every backend already has (left operand shape, its K axis,
// parameter count) rather than the contract struct.

// The program's graphs alone (leftPrologue, passes, epilogue), without the
// CONTRACT token: what an EXPANDed contraction needs of a lane whose own
// CONTRACT statement the dispatcher does not use (ContractOrder::expand).
// `numParams` is the program's parameter operand count: the leftPrologue's
// (rms_norm_linear: 1, gamma) or, without one, the epilogue's (xw_plus_b: 1,
// the bias; MatmulProgram::epilogueParams).
template <typename Lane>
RouteVerdict admitContractProgramGraphs(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program,
                                       int numParams) {
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  if (!program.ok()) return program.error;
  RouteVerdict illegal;
  if (program.hasLeftPrologue()) {
    // leftPrologueReadsPasses (ContractTemplates.h's doc on the flag): every pass's own finalize
    // result joins leftPrologue's inputs right after the numParams parameters -- rms_norm_linear's
    // (x * inv) * gamma, inv a pass result, never a post-contraction rescale.
    const int arity = 1 + numParams + (program.leftPrologueReadsPasses ? static_cast<int>(program.passes.size()) : 0);
    illegal = kernel_templates::admitGraph(lane, tables.exprs, program.leftPrologue, arity);
    if (!illegal.empty()) return "leftPrologue: " + illegal;
  }
  if (!program.passes.empty()) {
    illegal = kernel_templates::admitPasses(lane, tables, program.passes);
    if (!illegal.empty()) return illegal;
  }
  const int inputs = 1 + program.epiloguePassInputs() + program.extraAccumulators +
                     (program.epilogueParams() ? numParams : 0);
  illegal = kernel_templates::admitGraph(lane, tables.exprs, program.epilogue, inputs);
  if (!illegal.empty()) return "epilogue: " + illegal;
  return "";
}

// Empty when `lane` emits every graph of a MATMUL row's composite expansion
// and the CONTRACT token itself.
template <typename Lane>
RouteVerdict admitContractProgram(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program,
                                 int numParams) {
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  if (!program.ok()) return program.error;
  const RouteVerdict illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::CONTRACT});
  if (!illegal.empty()) return illegal;
  return admitContractProgramGraphs(lane, tables, program, numParams);
}

// Empty when the program's passes additionally run on `lane` with the
// UNMODIFIED left operand presented in `leftShape`, the contraction's own K
// axis at `axis` there. A program with no passes (fused_gemm_swiglu) needs
// nothing of this.
template <typename Lane>
RouteVerdict admitContract(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program, int numParams,
                          const std::vector<LongType>& leftShape, int axis, const ReduceOrder* order = nullptr,
                          bool mappedPrimitive = false, const std::vector<ContractSignature>& signatures = {},
                          const std::vector<uint8_t>& mapped = {}) {
  if (!mappedPrimitive && tables.tensors.mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT) {
    if (signatures.size() != static_cast<size_t>(1 + program.extraAccumulators)) return "CONTRACT admission has no complete operand tuple list";
    for (size_t i = 0; i < signatures.size(); ++i) {
      if (i < mapped.size() && mapped[i]) continue;
      const auto why = tables.tensors.contractRejection(signatures[i]);
      if (!why.empty()) return why;
    }
  }
  RouteVerdict illegal = mappedPrimitive ? admitContractProgramGraphs(lane, tables, program, numParams)
                                       : admitContractProgram(lane, tables, program, numParams);
  if (!illegal.empty()) return illegal;
  illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
  if (!illegal.empty()) return illegal;
  if (program.passes.empty()) return "";
  const int rank = static_cast<int>(leftShape.size());
  if (axis < 0 || axis >= rank)
    return "the contraction's K axis " + std::to_string(axis) + " is not a dimension of the presented rank-" +
           std::to_string(rank) + " left operand";
  kernel_templates::PassGeometry geometry;
  return kernel_templates::admitGeometry(lane, tables, program.passes, leftShape, {axis},
                                         leftShape[static_cast<size_t>(axis)], order, geometry);
}

// The MATMUL row's output element, from `leftData` and `params` (the
// leftPrologue's extra operands, already WIDENed and placed along
// `leftShape` by the caller) and `rightOperands` (size
// 1 + program.extraAccumulators: the primary GEMM's weight operand, then
// each extra accumulator's), already presented as the lane's CONTRACT token
// takes them:
//   x = WIDEN(leftData);
//   xc = leftPrologue(x, params) when the program has one, else x;
//   a_j = CONTRACT(xc, rightOperands[j]) for each j;
//   r_q = pass q over x (the unmodified operand), q < passes.size();
//   y = epilogue(a_0, r..., a_1, ..., a_extraAccumulators).
//
// The tile product two streamed operands fold per LOOP round on the
// "CONTRACT (streamed)" SERIAL_FMA path below (INPUT(0) the left tile,
// already through leftPrologue when the program has one; INPUT(1) one
// right/weight tile, both broadcast to the round's shared shape).
inline ExprGraph contractMulGraph() {
  ExprGraph g;
  const Expr a = g.input(0);
  const Expr b = g.input(1);
  g.setRoot(a * b);
  return g;
}

// ADR-0159 §3w on a compiled lane: a mapped call resolved through the exact-widening adapter
// (ResolvedProgramCall::widening) reads and writes the adapter's types, so the lane converts around the vendor
// exactly as the eager path stages (DerivedDelegationHelper.cpp's stageWidening / commitWidening). Each widened
// operand WIDENs from its own storage into the type the vendor reads (exact, or native's own static_cast read of an
// integer operand). Each widened result NARROWs once into the real result's storage. A select region's NaN result
// takes its passthrough operand's own stored bits (native's z = isnan(z) ? x : z, the eager commit's
// pairwise::ReplaceNans), because a widening conversion canonicalizes a 16-bit NaN payload. WIDEN converts into, and
// NARROW out of, the compute the lane is bound at. The caller binds the adapter's compute
// (row_dispatch::mappedCallLaneTypes), and supplies the binding as an AccumulatorRegion (ambient = that compute).
// The vendor type of every widened conversion IS that compute (requireDirectWideningOperand,
// requireDirectWideningResult): one WIDEN storage -> compute per operand, one NARROW compute -> storage per result.
// Admission and emission call the same two invariants, so a table that breaks them fails at admission.
// Census (C), 2026-11-25: under today's tables every compiled-lane widened call is DIRECT.
// - A vendor type NARROWER than the compute (an INT8 operand read by a (HALF, HALF, FLOAT32) tuple) is unreachable
//   only BY REGISTRATION ORDER. oneDNN Graph's FLOAT32 contract tuple precedes its HALF/BFLOAT16 tuples
//   (oneDnnIsaHalfTypes appends them after the base type). It carries the same builder and constraints, and the
//   resolver takes the first view that resolves. OpenVINO, ACL and NNAPI offer a FLOAT32 contract only.
// - A vendor type WIDER than the compute has no producer. No compiled-lane mapping offers a storage wider than its
//   compute. Non-contraction widening is limited by regionExactUnderWidening to relu/clamp and relu_bp/relu6_bp,
//   whose mappings set computeTypes == storageTypes and are registered only by eager delegation backends.
// A reorder or a future table that reaches either form throws here. Whoever reaches it brings the proven form and its
// bit-exact test (ADR-0159 §3w). No untested conversion form is emitted. A
// storage-epilogue split never reaches a compiled lane's call: row_dispatch::mappedCall runs it as the
// contraction-region composition (emitContract's primitive region, the program epilogue, the narrow), which is
// native's store on the lane's own tokens.

// The lane, call, mapping and types a widened conversion's invariant names.
inline std::string wideningConversionSubject(const std::string& laneName, const ResolvedProgramCall& call,
                                             const char* side, size_t position, DataType storage, DataType vendor,
                                             DataType compute) {
  return "ADR-0159 §3w: " + laneName + " mapped call " + call.entry + " (mapping " + call.api + " r" +
         std::to_string(call.revision) + ") " + side + " " + std::to_string(position) + ": storage " +
         elementTypeInfo(storage).name + ", vendor " + elementTypeInfo(vendor).name + ", bound compute " +
         elementTypeInfo(compute).name;
}

// An operand stored as `storage` that the vendor reads as `vendor`, under a binding at `compute`. Only the direct
// WIDEN storage -> compute (vendor == compute) is proven on a compiled lane; anything else is the census invariant.
inline void requireDirectWideningOperand(const std::string& laneName, const ResolvedProgramCall& call,
                                         size_t position, DataType storage, DataType vendor, DataType compute) {
  if (vendor == compute) return;
  const std::string message =
      wideningConversionSubject(laneName, call, "operand", position, storage, vendor, compute) +
      ". The vendor reads a type other than the bound compute, and only the direct WIDEN storage -> compute is "
      "proven on a compiled lane. A narrower vendor type is unreachable today only by registration order, and a "
      "wider one has no producer. A table that reaches this brings the proven form and its bit-exact test.";
  THROW_EXCEPTION(message.c_str());
}

// A result the vendor writes as `vendor`, stored as `storage`, under a binding at `compute`. Only the one NARROW
// compute -> storage (vendor == compute) is proven on a compiled lane; anything else is the census invariant.
inline void requireDirectWideningResult(const std::string& laneName, const ResolvedProgramCall& call,
                                        size_t position, DataType vendor, DataType storage, DataType compute) {
  if (vendor == compute) return;
  const std::string message =
      wideningConversionSubject(laneName, call, "result", position, storage, vendor, compute) +
      ". The vendor writes a type other than the bound compute, and only the one NARROW compute -> storage is "
      "proven on a compiled lane. A narrower vendor type is unreachable today only by registration order, and a "
      "wider one has no producer. A table that reaches this brings the proven form and its bit-exact test.";
  THROW_EXCEPTION(message.c_str());
}

// INPUT(0) a widened result: true where it is NaN (the narrowing keeps NaN-ness, so this is native's isnan(z)).
inline ExprGraph wideningNanMaskGraph() {
  return exprGraphOf([](ExprGraph& g) { return ne(g.input(0), g.input(0)); });
}

// The adapter record's invariants on a compiled lane: no split, one type per API operand / result, a passthrough
// position that names an API input.
inline void requireWideningRecord(const ResolvedProgramCall& call, size_t operands, size_t results) {
  const auto& w = call.widening;
  if (!w.storageEpilogue.empty())
    THROW_EXCEPTION("ADR-0159 §3w: a storage-epilogue split reached a compiled lane's mapped call "
                    "(row_dispatch::mappedCall runs it as the contraction-region composition)");
  if (w.inputTypes.size() != call.inputs.size() || w.outputTypes.size() != call.outputs.size() ||
      operands != call.inputs.size() || results != call.outputs.size())
    THROW_EXCEPTION("ADR-0159 §3w: the widening record does not match the mapped call's ABI");
  if (w.nanPassthroughInput >= static_cast<int>(call.inputs.size()))
    THROW_EXCEPTION("ADR-0159 §3w: the NaN-passthrough position names no API input");
}

// The conversions emitWidenedMappedCall adds around `call`, as the lane's own conversion pairs
// (TensorLaneTable::conversionRejection) and the passthrough's SELECT and NaN test. `operandTypes` / `resultTypes`:
// per API input / output, the storage the operand is held in and the real result's storage. `region`: the binding
// the call runs under (ambient = its compute, the vendor type of every conversion).
template <typename Lane>
RouteVerdict admitWidenedMappedCall(Lane& lane, const KernelLane<Lane>& tables, const ResolvedProgramCall& call,
                                    const std::vector<DataType>& operandTypes,
                                    const std::vector<DataType>& resultTypes,
                                    const kernel_templates::AccumulatorRegion* region) {
  const auto& w = call.widening;
  if (!w.active) return RouteVerdict::admit();
  requireWideningRecord(call, operandTypes.size(), resultTypes.size());
  if (region == nullptr || !region->bound())
    THROW_EXCEPTION("ADR-0159 §3w: a widened mapped call reached admission with no binding region");
  const std::string laneName(tables.tensors.laneName());
  for (size_t p = 0; p < w.inputTypes.size(); ++p) {
    const DataType to = w.inputTypes[p];
    if (to == DataType::UNKNOWN || to == operandTypes[p]) continue;
    if (operandTypes[p] == DataType::UNKNOWN)
      THROW_EXCEPTION("ADR-0159 §3w: a widened operand reaches the lane with no stated storage");
    requireDirectWideningOperand(laneName, call, p, operandTypes[p], to, region->ambient);
    const RouteVerdict widen = tables.tensors.conversionRejection(TensorOp::WIDEN, operandTypes[p], to);
    if (!widen.empty()) return widen;
  }
  for (size_t k = 0; k < w.outputTypes.size(); ++k) {
    const DataType from = w.outputTypes[k];
    if (from == DataType::UNKNOWN || from == resultTypes[k]) continue;
    if (resultTypes[k] == DataType::UNKNOWN)
      THROW_EXCEPTION("ADR-0159 §3w: a widened result has no stated result storage to narrow into");
    requireDirectWideningResult(laneName, call, k, from, resultTypes[k], region->ambient);
    const RouteVerdict narrow = tables.tensors.conversionRejection(TensorOp::NARROW, from, resultTypes[k]);
    if (!narrow.empty()) return narrow;
    if (w.nanPassthroughInput < 0) continue;
    if (operandTypes[static_cast<size_t>(w.nanPassthroughInput)] != resultTypes[k])
      THROW_EXCEPTION("ADR-0159 §3w: the NaN-passthrough operand is not stored in its result's type");
    RouteVerdict passthrough = kernel_templates::requireTokens(tables.tensors, {TensorOp::SELECT});
    const ExprInputTypes held{from};
    if (passthrough.empty())
      passthrough = kernel_templates::admitGraph(lane, tables.exprs, wideningNanMaskGraph(), 1, true, nullptr, nullptr,
                                                 nullptr, &held);
    if (!passthrough.empty()) return passthrough;
  }
  return RouteVerdict::admit();
}

// `call` emitted on the lane with the adapter's conversions around it (admitted by admitWidenedMappedCall over the
// same types); a call resolved as stated goes to the lane's emitMappedCall unchanged. `resultShapes`: per API
// output, the shape the passthrough's NaN test is presented in.
template <typename Lane>
std::vector<typename Lane::Value> emitWidenedMappedCall(Lane& lane, const kernel_templates::Emitter<Lane>& e,
                                                        const ResolvedProgramCall& call,
                                                        const std::vector<typename Lane::Value>& operands,
                                                        const std::vector<DataType>& operandTypes,
                                                        const std::vector<DataType>& resultTypes,
                                                        const std::vector<std::vector<LongType>>& resultShapes,
                                                        const kernel_templates::AccumulatorRegion* region) {
  using Value = typename Lane::Value;
  const auto& w = call.widening;
  if (!w.active) return lane.emitMappedCall(call, operands);
  requireWideningRecord(call, operandTypes.size(), resultTypes.size());
  if (operands.size() != call.inputs.size() || resultShapes.size() != call.outputs.size())
    THROW_EXCEPTION("ADR-0159 §3w: the widened call's operands do not match its ABI");
  if (region == nullptr || !region->bound())
    THROW_EXCEPTION("ADR-0159 §3w: a widened mapped call reached emission with no binding region");
  const std::string laneName(e.tables.tensors.laneName());
  std::vector<Value> vendorOperands = operands;
  for (size_t p = 0; p < w.inputTypes.size(); ++p) {
    const DataType to = w.inputTypes[p];
    if (to == DataType::UNKNOWN || to == operandTypes[p]) continue;
    if (operandTypes[p] == DataType::UNKNOWN)
      THROW_EXCEPTION("ADR-0159 §3w: a widened operand reaches the lane with no stated storage");
    const DataType from = operandTypes[p];
    requireDirectWideningOperand(laneName, call, p, from, to, region->ambient);
    vendorOperands[p] = e.widen(operands[p], from);
  }
  std::vector<Value> results = lane.emitMappedCall(call, vendorOperands);
  if (results.size() != call.outputs.size())
    THROW_EXCEPTION("mapped API returned a different number of results than its declared ABI");
  for (size_t k = 0; k < results.size(); ++k) {
    const DataType from = w.outputTypes[k];
    if (from == DataType::UNKNOWN || from == resultTypes[k]) continue;
    if (resultTypes[k] == DataType::UNKNOWN)
      THROW_EXCEPTION("ADR-0159 §3w: a widened result has no stated result storage to narrow into");
    const Value wide = results[k];
    const DataType to = resultTypes[k];
    requireDirectWideningResult(laneName, call, k, from, to, region->ambient);
    results[k] = e.narrow(wide, to, from);
    if (w.nanPassthroughInput < 0) continue;
    const ExprInputTypes held{from};
    const Value nan = e.map(wideningNanMaskGraph(), {wide}, resultShapes[k], nullptr, &held);
    results[k] = e.select(nan, operands[static_cast<size_t>(w.nanPassthroughInput)], results[k], resultTypes[k]);
  }
  return results;
}

// The type a whole contraction's left operand reaches a primitive CONTRACT region in (emitContract's xc): the compute
// type where a left prologue or the admitted tuple's wide presentation produced it, else its own storage. Admission
// (row_dispatch admitStage's whole MATMUL branch) and emission read this one answer.
inline DataType contractRegionLeftHeld(const MatmulProgram& program, DataType leftStorage,
                                       const std::vector<ContractSignature>& signatures) {
  const bool wide = program.hasLeftPrologue() || (!signatures.empty() && signatures.front().left != leftStorage);
  if (!wide) return leftStorage;
  return signatures.empty() ? DataType::UNKNOWN : signatures.front().compute;
}

template <typename Lane>
typename Lane::Value emitContract(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program,
                                  const typename Lane::Value& leftData,
                                  const std::vector<typename Lane::Value>& params,
                                  const std::vector<typename Lane::Value>& rightOperands,
                                  const std::vector<LongType>& leftShape, int axis, DataType inputType,
                                  DataType outputType, const std::vector<LongType>& outputShape,
                                  const ReduceOrder* order = nullptr,
                                  const std::vector<ResolvedProgramCall>* primitiveRegions = nullptr,
                                  const std::vector<DataType>& rightTypes = {},
                                  const std::vector<ContractSignature>& signatures = {},
                                  const kernel_templates::AccumulatorRegion* wideningRegion = nullptr) {
  using Value = typename Lane::Value;
  const int numParams = static_cast<int>(params.size());
  const bool allMapped = primitiveRegions != nullptr && !primitiveRegions->empty() &&
      std::all_of(primitiveRegions->begin(), primitiveRegions->end(),
                  [](const ResolvedProgramCall& call) { return !call.api.empty(); });
  std::vector<uint8_t> mapped;
  if (primitiveRegions != nullptr)
    for (const auto& call : *primitiveRegions) mapped.push_back(!call.api.empty());
  const RouteVerdict illegal = admitContract(lane, tables, program, numParams, leftShape, axis, order, allMapped, signatures, mapped);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted matmul program reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  // Concrete typed-Value clients already carry their storage in the Value
  // itself. The shared erased-storage dispatcher additionally supplies the
  // exact per-operand type vector; never replace it by the left/output dtype.
  if (!rightTypes.empty() && rightOperands.size() != rightTypes.size())
    THROW_EXCEPTION("whole contraction operands lack exact right storage types");
  if (rightOperands.size() != 1 + static_cast<size_t>(program.extraAccumulators)) {
    const std::string message = "a matmul program reached its template with " +
                                std::to_string(rightOperands.size()) + " right operands, the program reads " +
                                std::to_string(1 + program.extraAccumulators);
    THROW_EXCEPTION(message.c_str());
  }
  const kernel_templates::Emitter<Lane> e{lane, tables};
  // A bare CONTRACT reads the original storage, just as native GEMM does.
  // Widen only the central expression/fold regions that actually need a
  // compute tensor; otherwise a vendor API would see a different left dtype
  // from its resolved ABI and low-precision matrix-unit paths would be lost.
  // The exception is an operand the admitted tuple presents in the compute
  // type (laneContractSignature: the lane's CONTRACT does not take its storage
  // and the storage widens into compute exactly).
  const bool leftPresentedWide = !program.hasLeftPrologue() && !signatures.empty() &&
                                 signatures.front().left != inputType;
  Value x = leftData;
  if (program.hasLeftPrologue() || !program.passes.empty() || leftPresentedWide) x = e.widen(leftData, inputType);
  // leftPrologueReadsPasses (ContractTemplates.h): every pass needs the UNMODIFIED x this early
  // only when leftPrologue itself is about to consume the result (rms_norm_linear's inv, BEFORE
  // the contraction, never a post-contraction rescale) -- every other program's passes still run
  // in their original place, below, from the SAME unmodified x.
  std::vector<Value> earlyValues;
  if (program.leftPrologueReadsPasses && !program.passes.empty()) {
    kernel_templates::PassGeometry earlyGeometry;
    kernel_templates::admitGeometry(tables.tensors, program.passes, leftShape, {axis},
                                    leftShape[static_cast<size_t>(axis)], order, earlyGeometry);
    // A pass result keeps the reduced K axis at size 1 (runPasses); leftPrologue maps over the whole leftShape, so
    // each result is broadcast to it ONCE, exactly as emitStreamedContract broadcasts its early values to the left
    // tile (rms_norm_linear's (x * inv) * gamma: inv [M, 1] read at every [M, K] position).
    for (const Value& value : kernel_templates::runPasses(e, program.passes, earlyGeometry, order, x))
      earlyValues.push_back(e.broadcast(value, leftShape));
  }
  Value xc = leftPresentedWide ? x : leftData;
  if (program.hasLeftPrologue()) {
    std::vector<Value> inputs{x};
    inputs.insert(inputs.end(), params.begin(), params.end());
    inputs.insert(inputs.end(), earlyValues.begin(), earlyValues.end());
    xc = e.map(program.leftPrologue, std::move(inputs), leftShape);
  }
  // Every K, K==1 included, is the CONTRACT token: a sum seeded at +0, as
  // native's accumulators are (MmulHelper usualGemm/usualGemv/batchedGemm
  // and BLAS; MatmulSignOfZeroTest) and as emitStreamedContract's own
  // carried accumulator is (e.fill(outputShape, 0.0) below). A K==1 sum is
  // therefore 0 + (-0) == +0, never the raw product's -0, and a lane whose
  // CONTRACT records its operands (Vulkan's block contraction) sees them for
  // every K.
  std::vector<Value> accumulators;
  if (primitiveRegions != nullptr && primitiveRegions->size() != rightOperands.size())
    THROW_EXCEPTION("contraction primitive-region metadata does not match its operand DAG");
    for (size_t j = 0; j < rightOperands.size(); ++j) {
    if (primitiveRegions == nullptr || primitiveRegions->at(j).api.empty()) {
      const DataType rightType = rightTypes.empty() ? DataType::UNKNOWN : rightTypes[j];
      const bool rightPresentedWide = rightType != DataType::UNKNOWN && signatures.at(j).right != rightType;
      // The program's own K association rides this call (TensorTokenArgs::contractLanes /
      // AssociationTree): native's CUDA warp/block reduction tree for the row whose kernel folds
      // one (ggml_qmatmul), the plain chain for every row whose fields are the defaults.
      accumulators.push_back(e.contract(xc, rightPresentedWide ? e.widen(rightOperands[j], rightType) : rightOperands[j],
                                        outputShape, -2, rightPresentedWide ? signatures.at(j).right : rightType,
                                        signatures.at(j), program.contractLanes, program.associationTree,
                                        program.associationKey, program.associationBlockDim,
                                        program.associationElementsPerBlock));
    } else {
      if constexpr (HasMappedProgramCall<Lane>::value) {
        const auto& call = primitiveRegions->at(j);
        const std::vector<Value> canonical{xc, rightOperands[j]};
        const std::vector<DataType> canonicalTypes{contractRegionLeftHeld(program, inputType, signatures),
                                                   rightTypes.empty() ? DataType::UNKNOWN : rightTypes[j]};
        std::vector<Value> operands;
        std::vector<DataType> operandTypes;
        for (int input : call.inputs) {
          operands.push_back(canonical.at(static_cast<size_t>(input)));
          operandTypes.push_back(canonicalTypes.at(static_cast<size_t>(input)));
        }
        // A contraction region returns its accumulator (contractServedByExactWidening: the offered result IS the
        // accumulator), so no result of it narrows here; a widened operand converts into the bound compute.
        const auto result = emitWidenedMappedCall(lane, e, call, operands, operandTypes,
                                                  std::vector<DataType>(call.outputs.size(), DataType::UNKNOWN),
                                                  std::vector<std::vector<LongType>>(call.outputs.size(), outputShape),
                                                  wideningRegion);
        if (result.size() != 1 || call.results.size() != 1)
          THROW_EXCEPTION("CONTRACT API region must return its single typed accumulator");
        accumulators.push_back(result.at(0));
      } else THROW_EXCEPTION("mapped primitive region reached a lane without its generic ABI hook");
    }
  }
  // leftPrologueReadsPasses already ran every pass (earlyValues, above) and folded its result into
  // xc/the accumulators -- the epilogue never reads a pass result a second time in that case
  // (ContractTemplates.h's epiloguePassInputs()).
  std::vector<Value> values;
  if (!program.passes.empty() && !program.leftPrologueReadsPasses) {
    kernel_templates::PassGeometry geometry;
    kernel_templates::admitGeometry(tables.tensors, program.passes, leftShape, {axis},
                                    leftShape[static_cast<size_t>(axis)], order, geometry);
    values = kernel_templates::runPasses(e, program.passes, geometry, order, x);
  }
  std::vector<Value> inputs{accumulators[0]};
  inputs.insert(inputs.end(), values.begin(), values.end());
  for (size_t j = 1; j < accumulators.size(); ++j) inputs.push_back(accumulators[j]);
  // Parameters used only by an epilogue (bias, runtime scale) are not K-axis
  // prologue operands (MatmulProgram::epilogueParams). Keep their canonical
  // broadcast shapes and bind them after all contraction/reduction results,
  // matching admission's arity; a leftPrologue's parameters stay K-axis.
  if (program.epilogueParams()) inputs.insert(inputs.end(), params.begin(), params.end());
  const Value y = e.map(program.epilogue, std::move(inputs), outputShape);
  return e.narrow(y, outputType);
}

// ── CONTRACT (streamed) ─────────────────────────────────────────────────────
// A MATMUL row's program over operands a lane reads one K-tile per LOOP round
// (CHUNK) instead of holding them whole. The composition lives here, once,
// centrally -- not in a per-lane driver (each lane would otherwise grow its
// own contraction loop, exactly the per-engine table/switch ADR-0141
// forbids). CHUNK's `stream` selector (TensorTokenArgs::stream,
// Emitter::chunk's third argument) lets the template read every operand
// inside one LOOP; a lane's driver binds one source per stream ahead of the
// call -- CpuKernelExprLane's own `chunkSource` is the single-source instance
// of exactly this binding:
//   stream 0                 the left operand;
//   stream 1 + j             right/weight operand j, j < 1 + extraAccumulators;
//   stream 2 + extra + p     leftPrologue parameter p, placed along the left
//                            operand's tile (gamma broadcast over its rows).
// A source reads a tile's positions past K memory-safely; the template masks
// their values. Every tile presents the K axis last -- the contraction's K
// axis must be the left operand's last presented axis, the convention
// PassGeometry::lastAxisOnly states for a streamed REDUCE pass -- so BELOW's
// last-axis masking covers the tail round without a new primitive. The
// K-loop's rounds, the per-round tile product/accumulate and the
// prologue/passes/epilogue composition are all tokens driven from here, the
// same way emitStreamedReduce (above) drives REDUCE's fold.
//
// Each round folds one K-tile into one carried accumulator per GEMM:
//  - An EMIT CONTRACT (a lane's own tile product, Triton's tt.dot) contracts
//    the round's left tile (through leftPrologue) against right tile j, both
//    K-last (CONTRACT axes {-1, -1}), into accumulator j (contractAddGraph);
//    the tail round's positions past K are zero in both tiles.
//  - An EXPANDed CONTRACT (SERIAL_FMA) has no tree merge (ContractOrder's doc
//    comment): a K-loop keeps exactly one running accumulator per output
//    element, so the step is a plain tile product (contractMulGraph) reduced
//    over the tile into the carried accumulator (contractAddGraph), the tail
//    round's invalid products zero -- never a lanes/group/blocks fold the way
//    REDUCE's ReduceOrder needs.
//
// contractMulGraph() (the tile product) is defined above.

// The running accumulator's update per LOOP round: INPUT(0) the carried
// accumulator, INPUT(1) the round's reduced partial.
inline ExprGraph contractAddGraph() {
  ExprGraph g;
  const Expr a = g.input(0);
  const Expr b = g.input(1);
  g.setRoot(a + b);
  return g;
}

// A K-tile-width-1 round's whole update, as ONE graph: INPUT(0) the left
// tile's single K element, INPUT(1) the right tile's, INPUT(2) the carried
// accumulator -- fma(left, right, carried), one IEEE-754 single-rounding
// ternary node (ExprOp::FMA). Using the explicit FMA primitive instead of
// `carried + left * right` (ADD(MUL), two independent roundings on any lane
// whose NativeFmaPolicy is SEPARATE -- Triton-CPU, CPU-MLIR, Hexagon) is
// required: ADD(MUL) only becomes one rounding when a lane's
// CONTRACT_ONE_PRODUCT fma walk (FmaSumContraction.h's walkFmaSumProduct)
// happens to pattern-match and fuse it, which those lanes' policy never
// does, so SERIAL_FMA's result silently differed from native's
// matmulSerialElement (matmul.h, one std::fma per K step) by up to 1 ULP.
// ExprOp::FMA has no exprComposition (decomposing it back to ADD(MUL) would
// reintroduce exactly that bug), so every lane must explicitly map it to its
// own fused instruction or reject the row (ExprLaneTable::seal() enforces
// this) -- never gated by NativeFmaPolicy/fmaPolicy, which still governs the
// separate ADD(MUL)-pattern contraction mechanism for every other call site.
// Only valid when the round folds exactly one K position (tile == 1): a
// wider tile's product is a real multi-element reduction with no single
// product to fuse, so it keeps the existing contractMulGraph -> REDUCE ->
// contractAddGraph path unchanged.
inline ExprGraph contractFmaSumGraph() {
  ExprGraph g;
  const Expr left = g.input(0);
  const Expr right = g.input(1);
  const Expr carried = g.input(2);
  g.setRoot(fma(left, right, carried));
  return g;
}

// `carried + left * right` as ADD(MUL): a product sum whose fusion is the
// lane's own NativeFmaPolicy (native's plain `acc += a * b`, e.g. the
// attention score dot), and the exact K step of an integral recurrence --
// integer multiply-add has no rounding, so one fused step and ADD(MUL) agree.
inline ExprGraph contractProductSumGraph() {
  ExprGraph g;
  const Expr left = g.input(0);
  const Expr right = g.input(1);
  const Expr carried = g.input(2);
  g.setRoot(carried + left * right);
  return g;
}

// The tile == 1 K step a ContractOrder's own tuples call for: every tuple
// accumulates in an integral compute type -> contractProductSumGraph (exact,
// math.fma is floating-only); otherwise the single-rounding
// contractFmaSumGraph. An order without tuples has no typed K step.
inline std::string contractStepRejection(const ContractOrder& order) {
  if (order.signatures.empty()) return "a streamed contraction's ContractOrder carries no tuple to type its K step";
  for (const ContractSignature& signature : order.signatures)
    if (signature.compute == DataType::UNKNOWN)
      return "a streamed contraction's ContractOrder tuple states no compute type for its K step";
  return "";
}
// SERIAL_FMA's K step is native's explicit fma (matmulSerialElement). Every
// other contraction's is carried + left*right as native's own GEMM loop writes
// it (usualGemm), which the lane's NativeFmaPolicy contracts into one fma or
// keeps as two roundings exactly as the native build compiles that loop.
inline ExprGraph contractStepGraph(const ContractOrder& order) {
  bool integral = !order.signatures.empty();
  bool fused = !order.signatures.empty();
  for (const ContractSignature& signature : order.signatures) {
    integral = integral && DataTypeUtils::isZ(signature.compute);
    fused = fused && signature.association == MatmulProgramKind::SERIAL_FMA;
  }
  return integral || !fused ? contractProductSumGraph() : contractFmaSumGraph();
}

// Optional override for the one K-tile read of an operand (left, stream 0, via
// `leftTileReader`; any right/weight operand j via `rightTileReaders[j]`) that
// emitStreamedContract's K-loop otherwise does with the dense `read(start, tileShape, stream)`
// (a plain CHUNK of a literal tensor). ADR-0159 gap 3: a lane whose operand is gathered
// rather than contiguous (convolution's im2col-as-gather for the left tile, its per-output-channel
// weight address for a right tile) supplies `read`, which replaces that CHUNK outright. `read` owns
// the gather itself: which position each tap reads, out-of-bounds taps read as zero (or, for a
// quantized caller, the per-element UINT8 zero-point shift). The template's own tail-round
// `keepValid` still runs on the returned tile exactly as it does on a dense read's -- a different,
// orthogonal validity concern (the K-tile's own last-round count, independent of gather vs. dense)
// -- so `read` only ever has to get the gather right, never the tail round. Every existing caller
// passes no reader (nullptr/empty, the defaults below) and is unaffected: these are trailing
// optional parameters, no existing call site changes.
template <typename Lane>
struct StreamedLeftTileReader {
  std::function<typename Lane::Value(Lane&, const kernel_templates::Affine<typename Lane::Value>&,
                                      const std::vector<LongType>&, LongType)>
      read;
};

// Empty when `lane` streams the program over a left operand presented in
// `leftShape` (its K axis `axis`, which must be its last), each round folding
// contractOrder.tile K positions; the program's passes stream in `order`. `leftTileReader`/
// `rightTileReaders[j]`, when supplied, replace the matching operand's dense CHUNK read
// (StreamedLeftTileReader's own comment) inside the SAME K-loop body every other round
// uses -- the returned value is consumed identically whether it came from a reader or from
// CHUNK, before either the EMIT (tt.dot) or EXPAND (mul/reduce/fma) branch below ever sees it.
// A reader is therefore legal under EITHER association: it is handed the exact tile `shape` the
// branch below reads (step()'s `leftTileShape`/`rightTileShapes[j]`), and its only contract
// (StreamedLeftTileReader's own doc comment) is to return a value of exactly that shape, which
// the EMIT branch consumes identically to a dense CHUNK's. A caller whose reader cannot produce a
// real tile shaped for tt.dot (ConvolutionGemmTemplates.h's gathered weight tile, whose right
// operand is never independent of the left's own row axis) declines EMIT on that fact itself
// (RowDispatchTemplates.h's convolutionGemmContractOrder), by forcing `contractOrder.expand`, not
// here: there is no reader-vs-mode incompatibility for this template to police.
template <typename Lane>
RouteVerdict admitStreamedContract(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program,
                                  int numParams, const std::vector<LongType>& leftShape, int axis,
                                  const ContractOrder& contractOrder, const ReduceOrder* order = nullptr,
                                  const StreamedLeftTileReader<Lane>* leftTileReader = nullptr,
                                  const std::vector<const StreamedLeftTileReader<Lane>*>& rightTileReaders = {}) {
  const std::string laneName = tables.tensors.laneName();
  const TensorTokenMode mode = tables.tensors.mode(TensorOp::CONTRACT);
  if (mode != TensorTokenMode::EMIT && mode != TensorTokenMode::EXPAND)
    return laneName + " has no CONTRACT to stream a matmul program through";
  const bool expand = mode == TensorTokenMode::EXPAND || contractOrder.expand;
  // A stated association tree (ADR-0184 decision 5) is the fold of the artifact whose native kernel
  // keeps it -- today the ggml_qmatmul family's CUDA warp/block tree, its chain count keyed by the
  // launch geometry the kernel itself reads. An EXPANDed K-loop keeps exactly one ascending
  // accumulator per invocation (ContractOrder's doc comment): it neither interleaves the stated
  // chains nor joins them in the stated tree, and a different association is never substituted, so
  // the dispatch declines naming the tree. On a host build native folds the plain serial chain
  // itself, the stated tree is not that artifact's fold, and the ascending loop is native's own
  // association there -- nothing to decline (statedAssociationTreeFoldsHere).
  if (expand && program.associationTree != 0 && statedAssociationTreeFoldsHere()) {
    std::string stated = laneName + " streams a matmul program that states native's CUDA fold (associationTree ";
    stated += associationTreeName(program.associationTree);
    stated += ", " + std::to_string(program.contractLanes) + " chain(s)";
    if (program.associationElementsPerBlock > 0)
      stated += ", " + std::to_string(program.associationElementsPerBlock) + "-element blocks";
    if (program.associationKey != nullptr && program.associationKey[0] != '\0')
      stated += ", chain count from launch-dims key '" + std::string(program.associationKey) + "'";
    stated += "), which its ascending single-accumulator K-loop does not reproduce -- a stated tree "
              "is implemented or declined, never substituted (ADR-0184 decision 5)";
    return stated;
  }
  if (contractOrder.tile < 1)
    return laneName + " streams a matmul program, and the invocation's ContractOrder gives a non-positive K tile";
  const int rank = static_cast<int>(leftShape.size());
  if (axis != rank - 1)
    return laneName + " streams a matmul program's K axis only when it is the left operand's last presented axis";
  // Same arity formula as the whole-presented admitContractProgram above:
  // a leftPrologue's params are already folded into the K-tile read (CHUNK
  // stream 2 + extra + p), never counted here; an epilogue-only param
  // (xw_plus_b's bias) is bound whole-output, after every accumulator/pass,
  // exactly like the non-streamed emitContract's own params. epiloguePassInputs()
  // is 0 instead of passes.size() when leftPrologueReadsPasses already consumed
  // every pass result (ContractTemplates.h), never reaching the epilogue again.
  const int resultInputs = 1 + program.epiloguePassInputs() + program.extraAccumulators +
                           (program.epilogueParams() ? numParams : 0);
  if (program.epilogue.inputArity() > resultInputs)
    return laneName + " has no whole-output parameter binding for a streamed contraction epilogue";
  if (!expand) {
    if (contractOrder.signatures.size() != static_cast<size_t>(1 + program.extraAccumulators))
      return laneName + " streamed CONTRACT has no complete tuple list";
    for (const auto& signature : contractOrder.signatures) {
      const auto why = tables.tensors.contractRejection(signature);
      if (!why.empty()) return why;
    }
  }
  RouteVerdict illegal = expand && mode == TensorTokenMode::EMIT ? admitContractProgramGraphs(lane, tables, program, numParams)
                                                                : admitContractProgram(lane, tables, program, numParams);
  if (!illegal.empty()) return illegal;
  illegal = kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::SELECT, TensorOp::BELOW});
  if (!illegal.empty()) return illegal;
  if (expand) {
    illegal = kernel_templates::requireTokens(tables.tensors, {TensorOp::REDUCE, TensorOp::HALVES});
    if (!illegal.empty()) return illegal;
    illegal = kernel_templates::admitGraph(lane, tables.exprs, contractMulGraph(), 2);
    if (!illegal.empty()) return "contract tile product: " + illegal;
    // A tile==1 round emits the carried+left*right step graph instead
    // (contractStepGraph: fma for floating, ADD(MUL) for integral compute); admission proves it the same
    // way as every other graph this template emits, never emitted
    // unadmitted.
    if (contractOrder.tile == 1 || contractOrder.laneAccumulated) {
      illegal = contractStepRejection(contractOrder);
      if (!illegal.empty()) return illegal;
      illegal = kernel_templates::admitGraph(lane, tables.exprs, contractStepGraph(contractOrder), 3);
      if (!illegal.empty()) return "contract tile fma-accumulate: " + illegal;
    }
  }
  illegal = kernel_templates::admitGraph(lane, tables.exprs, contractAddGraph(), 2);
  if (!illegal.empty()) return "contract tile accumulate: " + illegal;
  if (program.passes.empty()) return "";
  // The passes stream exactly as a streamed normalization's do.
  if (order == nullptr) return laneName + " streams a matmul program's passes, and the invocation gives no order";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return laneName + " streams a matmul program's passes only through an expanded REDUCE";
  if (!kernel_templates::powerOfTwo(order->lanes) || !kernel_templates::powerOfTwo(order->group))
    return laneName + " streams a matmul program's passes, and the invocation gives no power-of-two order";
  if (order->blocks < 1)
    return laneName + " streams a matmul program's passes, and the invocation's order spreads them across " +
           std::to_string(order->blocks) + " blocks";
  return kernel_templates::requireTokens(tables.tensors, {TensorOp::HALVES});
}

// The MATMUL row's output, streamed, in `outputType`. `leftShape` is the left
// operand as presented (its last axis, `axis`, the K axis of `count`
// elements); `streamTypes` the storage type of every stream, in stream order
// (size 1 + (1 + extraAccumulators) + numParams). `leftTileShape` presents one
// LOOP round's K-tile of the left operand and of every parameter;
// `rightTileShapes[j]` (size 1 + extraAccumulators) the round's tile of
// right/weight operand j, K last. `outputShape` is the accumulators' shape.
// An EXPANDed CONTRACT broadcasts both tiles to `prodShape` (their shared
// elementwise shape, the K-tile its last axis, `outputShape` with that axis
// dropped); an EMIT one ignores it. Every round:
//   xcTile = leftPrologue(WIDEN(CHUNK(round, leftTileShape, 0)),
//                         WIDEN(CHUNK(round, leftTileShape, param stream p))...)
//            or that left CHUNK unmodified when the program has no leftPrologue;
//   w_j    = WIDEN(CHUNK(round, rightTileShapes[j], 1 + j));
//   EMIT:   acc_j += CONTRACT(xcTile, w_j) over K-last tiles, the tail round's
//           positions past K zero in both;
//   EXPAND: acc_j += REDUCE_SUM(xcTile (broadcast) * w_j (broadcast), last
//           axis), the tail round's invalid products zero.
// The row's own passes fold the UNMODIFIED left operand the same way a
// streamed normalization's passes do (runStreamedPasses), each value
// broadcast to `outputShape`; the epilogue combines the primary accumulator,
// every pass value and every extra accumulator exactly as the whole-presented
// emitContract's does.
// `epilogueParams` (size `numParams`, already WIDENed to the lane's compute
// type and broadcast to `outputShape` by the caller -- the streamed
// counterpart of the whole-presented emitContract's own `params` argument)
// is read only when `program.epilogueParams()` (xw_plus_b: the bias row,
// bound after every accumulator/pass, never per K-round); a program with a
// leftPrologue instead folds its params into the K-tile read above and
// ignores this argument.
template <typename Lane>
typename Lane::Value emitStreamedContract(Lane& lane, const KernelLane<Lane>& tables, const MatmulProgram& program,
                                          int numParams, const std::vector<LongType>& leftShape, int axis,
                                          const std::vector<DataType>& streamTypes, DataType outputType,
                                          const std::vector<LongType>& leftTileShape,
                                          const std::vector<std::vector<LongType>>& rightTileShapes,
                                          const std::vector<LongType>& prodShape,
                                          const std::vector<LongType>& outputShape,
                                          const ContractOrder& contractOrder,
                                          const std::vector<typename Lane::Value>& epilogueParams = {},
                                          const ReduceOrder* order = nullptr,
                                          const StreamedLeftTileReader<Lane>* leftTileReader = nullptr,
                                          const std::vector<const StreamedLeftTileReader<Lane>*>& rightTileReaders = {}) {
  using Value = typename Lane::Value;
  const RouteVerdict illegal = admitStreamedContract(lane, tables, program, numParams, leftShape, axis, contractOrder,
                                                     order, leftTileReader, rightTileReaders);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted streamed matmul program reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  if (program.epilogueParams() && epilogueParams.size() != static_cast<size_t>(numParams)) {
    const std::string message = "a streamed matmul program reached its template with " +
                                std::to_string(epilogueParams.size()) + " epilogue param(s), the program reads " +
                                std::to_string(numParams);
    THROW_EXCEPTION(message.c_str());
  }
  const size_t accumulatorCount = 1 + static_cast<size_t>(program.extraAccumulators);
  if (rightTileShapes.size() != accumulatorCount) {
    const std::string message = "a streamed matmul program reached its template with " +
                                std::to_string(rightTileShapes.size()) + " right tile shapes, the program reads " +
                                std::to_string(accumulatorCount);
    THROW_EXCEPTION(message.c_str());
  }
  const size_t streamCount = 1 + accumulatorCount + static_cast<size_t>(numParams);
  if (streamTypes.size() != streamCount) {
    const std::string message = "a streamed matmul program reached its template with " +
                                std::to_string(streamTypes.size()) + " stream types, it reads " +
                                std::to_string(streamCount) + " streams";
    THROW_EXCEPTION(message.c_str());
  }
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const bool emitted = tables.tensors.mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT && !contractOrder.expand;
  const ExprGraph mul = contractMulGraph();
  const ExprGraph add = contractAddGraph();
  const ExprGraph fma = contractStepGraph(contractOrder);
  const LongType tile = contractOrder.tile;
  const LongType k = leftShape[static_cast<size_t>(axis)];
  const LongType full = k / tile;
  const LongType rest = k % tile;
  const int tileAxis = static_cast<int>(prodShape.size()) - 1;
  // leftPrologueReadsPasses (ContractTemplates.h): run every pass BEFORE the main K-loop below,
  // exactly as emitContract's (whole-presented) own earlyValues does, and broadcast each result
  // (kept over the reduced K axis as size 1, runPasses' own convention) to leftTileShape ONCE --
  // the SAME value every round's leftPrologue reads, never a per-round recomputation. A pass is
  // itself an independent streamed K-scan (runStreamedPasses reads stream 0 through its own
  // geometry, not through this function's `step`/`read`), so computing it first changes nothing
  // about ITS OWN correctness, only what leftPrologue downstream can see.
  std::vector<Value> earlyValuesBroadcast;
  if (program.leftPrologueReadsPasses && !program.passes.empty()) {
    const kernel_templates::PassGeometry earlyGeometry = kernel_templates::streamedGeometry(
        std::vector<LongType>(leftShape.begin(), leftShape.end() - 1), k, *order);
    const std::vector<Value> earlyValues =
        kernel_templates::runStreamedPasses(e, program.passes, earlyGeometry, *order, streamTypes[0]);
    for (const Value& value : earlyValues) earlyValuesBroadcast.push_back(e.broadcast(value, leftTileShape));
  }
  auto read = [&](const kernel_templates::Affine<Value>& start, const std::vector<LongType>& shape, size_t stream) {
    return e.widen(e.chunk(start, shape, static_cast<int>(stream)), streamTypes[stream]);
  };
  // `value` with its positions at or past `valid` zero, on the tail round.
  auto keepValid = [&](const Value& value, const std::vector<LongType>& shape, LongType valid) {
    return valid < tile ? e.select(e.below(shape, valid), value, e.fill(shape, 0.0)) : value;
  };
  // Right/weight tile j's one K-tile read: rightTileReaders[j] (when supplied and non-null),
  // exactly like leftTileReader above, replaces the dense CHUNK read with a gather -- consumed
  // identically either way by every branch below.
  auto readRight = [&](const kernel_templates::Affine<Value>& start, const std::vector<LongType>& shape, size_t j,
                       LongType valid) {
    if (j < rightTileReaders.size() && rightTileReaders[j] != nullptr)
      return rightTileReaders[j]->read(lane, start, shape, valid);
    return read(start, shape, 1 + j);
  };

  // One LOOP round at `start`, folding `valid` <= tile K positions (< tile
  // only for the tail round) into `carried`.
  auto step = [&](const std::vector<Value>& carried, const kernel_templates::Affine<Value>& start, LongType valid) {
    const Value leftTile =
        leftTileReader != nullptr ? leftTileReader->read(lane, start, leftTileShape, valid) : read(start, leftTileShape, 0);
    Value xcTile = leftTile;
    if (program.hasLeftPrologue()) {
      std::vector<Value> inputs{leftTile};
      for (int p = 0; p < numParams; ++p)
        inputs.push_back(read(start, leftTileShape, 1 + accumulatorCount + static_cast<size_t>(p)));
      inputs.insert(inputs.end(), earlyValuesBroadcast.begin(), earlyValuesBroadcast.end());
      xcTile = e.map(program.leftPrologue, std::move(inputs), leftTileShape);
    }
    std::vector<Value> next(carried.size());
    if (emitted) {
      xcTile = keepValid(xcTile, leftTileShape, valid);
      for (size_t j = 0; j < carried.size(); ++j) {
        const Value rightTile = keepValid(readRight(start, rightTileShapes[j], j, valid), rightTileShapes[j], valid);
        const Value partial = e.contract(xcTile, rightTile, outputShape, /*rightK=*/-1, streamTypes[1 + j],
                                         contractOrder.signatures.at(j));
        next[j] = e.map(add, {carried[j], partial}, outputShape);
      }
      return next;
    }
    // prodShape's extra axis/axes (GEMM's N, between the left tile's row
    // axis and its trailing K-tile axis) sit in the MIDDLE of prodShape, not
    // at its front. A lane's BROADCAST token (e.g. TritonKernelExprLane.cpp's
    // tokenBroadcast) only ever lifts a rank gap by inserting axes at the
    // FRONT of a shape -- correct for every right/weight tile below (their
    // own missing axis, M, really is prodShape's leading axis) but wrong
    // here: it would broadcast the left tile's row axis into N's place
    // instead of making room for N. A strict tensor BROADCAST (Triton's
    // tt.broadcast, MLIR-verified one axis at a time) rejects that
    // mismatch outright ("Different dimensions... Broadcast requires the
    // source dimension to be 1"); reshape the left tile to its own shape
    // with every such axis made explicit (size 1) immediately before the
    // trailing K-tile axis first, so the only axes BROADCAST ever has to
    // grow are legal 1-vs-N ones.
    if (leftTileShape.empty() || prodShape.size() < leftTileShape.size()) {
      THROW_EXCEPTION(
          "emitStreamedContract: the left tile's shape has no K axis, or more axes than prodShape -- a "
          "contract violation admitStreamedContract should already have ruled out");
    }
    std::vector<LongType> xcLiftedShape(leftTileShape);
    xcLiftedShape.insert(xcLiftedShape.end() - 1, prodShape.size() - leftTileShape.size(), 1);
    const Value xcBroadcast = e.broadcast(e.reshape(xcTile, xcLiftedShape), prodShape);
    if (tile == 1) {
      // Exactly one K position per round: `valid` == `tile` on every round
      // (k % 1 == 0, so the tail branch below never runs with a partial
      // tile), so every position here is already valid and the whole
      // round's update is one carried + left*right step (contractStepGraph)
      // instead of a separate product, a trivial one-element REDUCE, and a
      // separate add -- the exact recurrence SERIAL_FMA's native bit-exact
      // ordering needs (ADR 0122), and the only shape this template can
      // give a CONTRACT_ONE_PRODUCT lane's fma fusion a product to find.
      const Value xcFlat = e.reshape(xcBroadcast, outputShape);
      for (size_t j = 0; j < carried.size(); ++j) {
        const Value rightBroadcast = e.broadcast(readRight(start, rightTileShapes[j], j, valid), prodShape);
        const Value rightFlat = e.reshape(rightBroadcast, outputShape);
        next[j] = e.map(fma, {xcFlat, rightFlat, carried[j]}, outputShape);
      }
      return next;
    }
    const bool laneAccumulated = !emitted && contractOrder.laneAccumulated && tile > 1;
    if (laneAccumulated) {
      if (valid == tile) {
        for (size_t j = 0; j < carried.size(); ++j) {
          const Value rightBroadcast = e.broadcast(readRight(start, rightTileShapes[j], j, valid), prodShape);
          next[j] = e.map(fma, {xcBroadcast, rightBroadcast, carried[j]}, prodShape);
        }
      } else {
        for (size_t j = 0; j < carried.size(); ++j) {
          const Value rightBroadcast = e.broadcast(readRight(start, rightTileShapes[j], j, valid), prodShape);
          const Value prod = keepValid(e.map(mul, {xcBroadcast, rightBroadcast}, prodShape), prodShape, valid);
          next[j] = e.map(add, {carried[j], prod}, prodShape);
        }
      }
      return next;
    }
    for (size_t j = 0; j < carried.size(); ++j) {
      const Value rightBroadcast = e.broadcast(readRight(start, rightTileShapes[j], j, valid), prodShape);
      const Value prod = keepValid(e.map(mul, {xcBroadcast, rightBroadcast}, prodShape), prodShape, valid);
      const Value reduced = e.reduce(prod, prodShape, {tileAxis}, ReduceMonoid::SUM);
      const Value partial = e.reshape(reduced, outputShape);
      next[j] = e.map(add, {carried[j], partial}, outputShape);
    }
    return next;
  };

  const bool laneAccumulated = !emitted && contractOrder.laneAccumulated && tile > 1;
  const std::vector<LongType>& carryShape = laneAccumulated ? prodShape : outputShape;
  std::vector<Value> carried;
  for (size_t j = 0; j < accumulatorCount; ++j) carried.push_back(e.fill(carryShape, 0.0));
  if (full == 1) {
    carried = step(carried, kernel_templates::Affine<Value>::at(0), tile);
  } else if (full > 1) {
    // ADR 0122 (Pipelined K loop for narrow projections): an EXPANDed
    // (non-tt.dot) K-loop issues its own loads inside the loop body already
    // -- `step`'s `read` calls above -- exactly the shape the ADR's
    // multi-stage `cp.async` ring needs; it only has to ask the loop for
    // `pipelineStages` rounds of software pipelining (TritonKernelExprLane.
    // cpp's tokenLoop sets the identical `tt.num_stages` attribute
    // TritonIRBuilder_kernels.cpp's emitNativeOrderedPv already does for its
    // own native-ordered P*V loop) for the per-lane wide loads to become
    // asynchronous copies instead of blocking ones; the arithmetic order
    // (one running accumulator per output element, `step`'s own fold) is
    // unchanged either way. An EMIT (tt.dot) K-loop keeps requesting none:
    // its pipelining is the tt.dot matmul-loop-pipeliner's own concern, not
    // this per-lane load path.
    carried = e.loop(
        full, std::move(carried),
        [&](const std::vector<Value>& c, const Value& round) {
          return step(c, kernel_templates::Affine<Value>::at(0).plus(round, tile), tile);
        },
        emitted ? 0 : 4);
  }
  if (rest > 0) carried = step(carried, kernel_templates::Affine<Value>::at(full * tile), rest);
  if (laneAccumulated) {
    for (size_t j = 0; j < carried.size(); ++j) {
      const Value reduced = e.reduce(carried[j], prodShape, {tileAxis}, ReduceMonoid::SUM);
      carried[j] = e.reshape(reduced, outputShape);
    }
  }

  // leftPrologueReadsPasses already ran every pass (earlyValuesBroadcast, above) and folded its
  // result into xcTile/carried every round -- the epilogue never reads a pass result a second
  // time in that case (ContractTemplates.h's epiloguePassInputs()).
  std::vector<Value> values;
  if (!program.passes.empty() && !program.leftPrologueReadsPasses) {
    const kernel_templates::PassGeometry geometry = kernel_templates::streamedGeometry(
        std::vector<LongType>(leftShape.begin(), leftShape.end() - 1), k, *order);
    values = kernel_templates::runStreamedPasses(e, program.passes, geometry, *order, streamTypes[0]);
  }
  std::vector<Value> inputs{carried[0]};
  for (const Value& value : values) inputs.push_back(e.broadcast(value, outputShape));
  for (size_t j = 1; j < carried.size(); ++j) inputs.push_back(carried[j]);
  // Epilogue-only parameters (xw_plus_b's bias) bind after every
  // accumulator/pass result, matching admitStreamedContract's arity and the
  // non-streamed emitContract's own `program.epilogueParams()` tail.
  if (program.epilogueParams()) inputs.insert(inputs.end(), epilogueParams.begin(), epilogueParams.end());
  const Value y = e.map(program.epilogue, std::move(inputs), outputShape);
  return e.narrow(y, outputType);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELTEMPLATES_H
