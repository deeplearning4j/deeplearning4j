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

// The lane templates of the row dispatcher: admission, emission and registration over a lane
// type (admitDispatch / emitDispatch / registerLaneTables<Lane> ...), their declarations and their
// bodies, and through FamilyStageDispatch.h every family's stage hooks.
//
// RowDispatch.h is the dispatch vocabulary planners, registries and reports read; it neither
// declares nor includes these templates. A TU (or a lane header) that instantiates a lane's
// admission, emission or registration, or reads a family hook's declarations, includes THIS
// header. Declaring the templates only here makes that rule fail closed: a TU that calls one
// without the bodies does not compile, instead of compiling an instantiation with no definition
// in sight (ill-formed, no diagnostic required) that only the linker -- or nothing -- would
// catch. An edit to the template bodies or a family hook therefore recompiles the lane TUs alone.
//
// Every body is defined here, in the header: a lane type local to its TU (an
// anonymous-namespace lane) has no linkage, so admitDispatch<Lane> and the
// emitters can only be instantiated where they are defined.
//
// Admission decides from the lane's declarative tables and traits FIRST
// (ExprLaneTable / TensorLaneTable statements, REJECT entries, covers(),
// LaneTableTraits) through the KernelTemplates.h / MapTemplates.h admission
// templates and the lane's one bindTypes answer; every one of those
// predicate checks never calls an emission hook (row / constant / positions
// / leader / loadTensor / ...), and a "no" from them always comes back as a
// reason, never as an exception.
//
// ADR-0141 Phase 2 (EmissionProbe.h): once every predicate above already
// answers "legal", admitSlot additionally runs probeRowEmission, which asks
// the lane (if it declares the optional probeEmission capability) to run
// its REAL emission for this row into a disposable, throwaway context it
// never executes and never lets reach a device, catching any throw and any
// failed verify and turning it into a decline. This is the one place
// admission is allowed to touch a lane's real emission at all -- every
// predicate above it still answers from tables alone, and a lane with no
// probeEmission is unaffected (admitted on predicates exactly as before this
// phase existed).

#ifndef LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H
#define LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H

// First: ConvolutionGemmTemplates.h and every body below need RowDispatch.h's complete vocabulary
// (RowDispatch, KernelLane, LaneIndexBridge, DispatchIO, HasProbeEmission, ...).
#include <graph/kernelspec/RowDispatch.h>

#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnosticsCore.h>
#include <graph/kernelspec/ConvolutionGemmTemplates.h>
#include <graph/kernelspec/ConvolutionTemplates.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LayoutIndexTemplates.h>
// admitPosition (below) asks the program-primitive table before FamilyStageDispatch.h (included further down, after
// the row_dispatch helpers) brings ProgramAdmission.h in. RowDispatch.h, included first above, holds every type
// ProgramAdmission.h reads; its include guard makes the later inclusion a no-op.
#include <graph/kernelspec/ProgramAdmission.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/NormStageTemplates.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/kernelspec/ScanTemplates.h>

#include <algorithm>
#include <deque>
#include <exception>
#include <mutex>
#include <vector>

namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// The lane templates, declared here and defined below (never in RowDispatch.h:
// see this header's opening comment).
// ---------------------------------------------------------------------------

// Stages (RowDispatch.h section 3). The tables-aware form of
// dispatchStages(dispatch, traits): production consumers use it, because API
// regions are selected before the primitive translator's family/stage gate.
template <typename Lane>
KernelStages dispatchStages(const RowDispatch& dispatch, const KernelLane<Lane>& tables);

// Whether a MATMUL dispatch's K-loop EXPANDs CONTRACT (SERIAL_FMA,
// contractFmaSumGraph) on a lane whose table EMITs it: when native's strict
// ascending-K order is required (MatmulContract::kind == SERIAL_FMA), or
// when the lane's CONTRACT EMIT does not cover the operand or accumulator
// types (TensorLaneTable::covers) or, on a device with a matrix unit, those
// types are not DeviceProfile::matrixUnitTypes and the lane's primitive is
// that unit (LaneTableTraits::contractEmitsOutsideMatrixUnit false), or when the lane's CONTRACT
// EMIT does not take the program's operand `geometry` (a program contracting
// per output position -- a per-element MATMUL, a carried einsum part --
// streams one position's K-vectors, POSITION_VECTORS; a whole-tile product
// presents TILES). Decided from data only. A per-batch-varying right operand
// is never a reason: lanes address it through loadTensor with batch
// coordinates.
template <typename Lane>
bool dispatchExpandsContract(const KernelLane<Lane>& tables, const RowDispatch& dispatch, ContractGeometry geometry);

// The same decision dispatchExpandsContract makes, over the facts it really reads instead of a
// RowDispatch's MATMUL-only fields: the lane/table CONTRACT EMIT statement and the operand
// geometry it takes, native's own association (SERIAL_FMA always expands), the target device's
// matrix-unit type list and every operand's presented (type, quant) pair, and the
// compute/accumulate type. MATMUL's dispatchExpandsContract and convolution's groups==1 GEMM
// (convolutionGemmContractOrder) both read this ONE rule over their own facts -- never a
// per-RowProgramKind copy. `requested` is every tuple the emission would ask the lane's CONTRACT
// for: when given, the accumulator is decided by those tuples alone (EMIT only where the lane
// registers each one exactly; anything else EXPANDs, never reaching a tuple the lane would
// decline), else by TensorLaneTable::covers.
template <typename Lane>
bool contractExpandsFor(const KernelLane<Lane>& tables, const DeviceProfile& device, MatmulProgramKind association,
                        const std::vector<const SlotOperand*>& operands, DataType compute, ContractGeometry geometry,
                        const std::vector<ContractSignature>& requested = {});

// The ContractOrder of a MATMUL call a streamed (non-whole) lane runs in
// `stage` (ADR 0162). The contraction's operand geometry is the stage's own
// presentation's (contractGeometryOf(programPresentation)): a TILE program
// contracts its [B0, K] x [B1, K] matrix tiles, any other streamed program
// one position's K-vectors. EMIT vs EXPAND is then the one contractExpandsFor
// rule over that geometry. Admission, emission and the conformance providers
// ask this one function, so the geometry is never stated twice.
template <typename Lane>
ContractOrder matmulStreamedContractOrder(const KernelLane<Lane>& tables, const RowDispatch& d,
                                          const KernelStage& stage);

// Admission (RowDispatch.h section 4). Empty iff `tables` translate every
// ExprOp / TensorOp the dispatched program reaches for every stage it runs as;
// otherwise why not (the first untranslated primitive, in the lane tables' own
// words). Never builds IR, never compiles, never touches a device: it runs the
// KernelTemplates.h / MapTemplates.h admission templates (admitKernelExprMap /
// Positions / Fold, admitReduce / admitStreamedReduce, admitNorm /
// admitStreamedNormPasses / admitStreamedNormParamOutput,
// admitStreamedLossReduction / admitLossBroadcastSegmentFold, admitContract /
// admitStreamedContract) on a lane bound through its one bindTypes call. A
// program kind no TensorOp expresses yet (ORDER, SCAN, ...) answers which
// primitive it lacks.
template <typename Lane>
RouteVerdict admitDispatch(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch);

template <typename Lane>
RouteVerdict admitDispatchCached(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch);

// Empty when the lane's tensor table holds every input storage of the
// dispatch (holdsInput) and every output storage (holdsOutput, or
// holdsRoundedOutput: a contraction's output held wide on a whole-space
// lane under roundedOutputRejection's proof, any other program kind's output
// narrowed to its storage inside the island by the lane's NARROW token);
// otherwise why not (ADR-0141, operand storage). admitDispatch runs it first, so
// central admission, emission and a backend's pre-emission routing give one
// answer.
template <typename Lane>
RouteVerdict operandStorageRejection(const KernelLane<Lane>& tables, const RowDispatch& dispatch);

// The kernel one stage opens (RowDispatch.h section 5's DispatchKernel), with
// the program fingerprint the lane's mapped regions key their artifacts on.
template <typename Lane>
DispatchKernel dispatchKernelOf(const RowDispatch& dispatch, const KernelLane<Lane>& tables);

// Emits exactly one stage, dispatchStages(dispatch, tables.traits)[stage]:
// admits every stage first, then one beginKernel / bindSlot / template /
// endKernel. A lane that compiles one module per stage (Vulkan's one
// pipeline per stage) calls this once per stage index.
template <typename Lane>
void emitDispatchStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, size_t stage);

// Every stage in launch order: the loop over emitDispatchStage (one path).
template <typename Lane>
void emitDispatch(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch);

// Ranges (RowDispatch.h section 5b). Empty iff the range chains AND `tables`
// translate every primitive every member reaches.
template <typename Lane>
RouteVerdict admitDispatchRange(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                                const std::vector<LongType>& segmentOutputs);

// One stage of the chained range: ONE beginKernel for the range.
template <typename Lane>
void emitDispatchRangeStage(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                            const std::vector<LongType>& segmentOutputs, size_t stage);

// Every stage of the chained range: the loop over emitDispatchRangeStage.
template <typename Lane>
void emitDispatchRange(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                       const std::vector<LongType>& segmentOutputs);

// Lane addressing (RowDispatch.h section 5a, whose optional argumentStride /
// argumentBase hooks it reads). The one coordinate -> element-offset
// computation every streamed lane's loadTensor / storeTensor addresses through
// (contract (g)): the lane's own Index arithmetic ((i): multiply, add,
// constant), never a hand-rolled sum.
//   1. coords.size() must equal operand.shape.size() and operand.strides.size(),
//      else THROW_EXCEPTION (no dense fallback).
//   2. An axis with shape[d] <= 1 is skipped (contract (g)'s invariant:
//      coords[d] is always in [0, shape[d))).
//   3. An axis with strides[d] == 0 is skipped too, UNLESS the lane declares
//      argumentStride (HasArgumentStride): then the lane's own run-time
//      stride is used instead of operand.strides[d], even when that is 0.
//   4. Ascending d: lane.multiply(coords[d], stride) then lane.add into the
//      running sum; argumentBase(argument) (HasArgumentBase) is added last.
//   5. An empty sum -- no axis contributed and no argumentBase -- is
//      lane.constant(0).
template <typename Lane>
typename Lane::Index stridedElementOffset(Lane& lane, const SlotOperand& operand, int argument,
                                          const std::vector<typename Lane::Index>& coords);

// The per-axis 0/1 bound check every streamed lane's storeTensor guards with
// (built from less/select/multiply only, so it composes with the lane's own
// Index arithmetic instead of opening a second addressing path): a flat-index
// bound alone is unsound -- a [2, 4] output accepts the out-of-range
// coordinate (0, 5) because its flat index 5 is still < 8. `shape` and
// `coords` must be the same rank, else THROW_EXCEPTION.
template <typename Lane>
typename Lane::Index coordinatesInside(Lane& lane, const std::vector<LongType>& shape,
                                       const std::vector<typename Lane::Index>& coords);

// The same check for kernel argument `argument` (contract (e) / (f)'s flat
// ordinal): against the lane's run-time extents when the open kernel's
// SHAPE_TABLE holds the argument's record (HasArgumentExtent, ADR-0194),
// against operand.shape otherwise.
template <typename Lane>
typename Lane::Index coordinatesInside(Lane& lane, const SlotOperand& operand, int argument,
                                       const std::vector<typename Lane::Index>& coords);

// ADR-0194: every operand record of the kernel's SHAPE_TABLE (RowDispatch.h's
// KernelShapeTable), read once at the kernel's entry through the lane's own
// loadTensor and index bridge.
template <typename Lane>
KernelShapeTable<typename Lane::Index> readKernelShapeTable(Lane& lane, const DispatchKernel& kernel);

// Registration (RowDispatch.h section 6). THE registration call:
// `registerLaneTables(kEngineVulkan, vulkanKernelLane)` from the backend's own
// TU, into the registry registerErasedLaneTables owns.
template <typename Lane>
bool registerLaneTables(const char* engineName, const KernelLane<Lane>& (*tables)());

// THE checkable-only registration call (RowDispatch.h section 6b), mirroring
// registerLaneTables exactly except for which registry it inserts into.
template <typename Lane>
bool registerCheckableLaneTables(const char* engineName, const KernelLane<Lane>& (*tables)());

// ---------------------------------------------------------------------------
// The lane-instantiated bodies the dispatcher's sections share: a stage's
// presentation, the central type binding, and the IO adapter over a lane.
// RowDispatch.h keeps the vocabulary they read (ProgramPresentation, LaneTypes,
// the lane-capability detectors, RangeSource / DispatchRangePlan).
// ---------------------------------------------------------------------------

// The ProgramPresentation of one stage (ADR 0162), the same at admission and
// emission: a whole-space lane's program holds whole tensors, a stage of
// cooperating lanes folds rows across them, a stage declaring a tiled space
// presents a tile of it on a lane whose limits tile (stageGeometry), and
// every other stage presents its `rows` positions.
template <typename Lane>
ProgramPresentation programPresentation(const KernelLane<Lane>& tables, const KernelStage& stage) {
  ProgramPresentation presentation;
  if (tables.traits.wholeSpace) {
    presentation.holds = ProgramHolds::WHOLE;
  } else if (stage.lanes > 0) {
    presentation.holds = ProgramHolds::ROW;
    presentation.lanes = stage.lanes;
  } else {
    presentation.holds = ProgramHolds::POSITIONS;
    presentation.positions = stage.rows;
    if constexpr (LaneTileOffsets<Lane>::value) {
      const StageGeometry geometry = stageGeometry(stage.rows, stage.lanes, Lane::scheduleLimits(), stage.tiledSpace);
      if (geometry.tiled()) {
        presentation.holds = ProgramHolds::TILE;
        presentation.tile = geometry.presentedShape;
        presentation.tiledSpace = geometry.tiledSpace;
      }
    }
  }
  return presentation;
}

template <typename Lane>
RouteVerdict bindLaneTypes(Lane& lane, const LaneTypes& types);

// The integer position region (kernel_templates::PositionRegion) of a lane bound to `ambient`: `enter(type)`
// binds indexRegionTypes(ambient, type), `leave` rebinds `ambient`, each through bindLaneTypes (the
// central device admission and the lane's own bindTypes). bindLaneTypes records it for the lane after
// every successful binding (kernel_templates::recordLaneIndexBinding), which is how an Emitter or an
// admission path with no dispatcher in hand reaches the region of the binding it runs under.
template <typename Lane>
kernel_templates::PositionRegion indexRegionOf(Lane& lane, const LaneTypes& ambient) {
  Lane* bound = &lane;
  return {[bound, ambient](DataType type) { return bindLaneTypes(*bound, indexRegionTypes(ambient, type)); },
          [bound, ambient]() { return bindLaneTypes(*bound, ambient); }};
}

// Binds `types` on `lane` through the central device type admission: every
// binding the central templates make -- a stage's own types, an index /
// position / domain rebind, a restore -- asks laneTypesRejection on the
// admission device (activeAdmissionDevice, else types.device) before the
// lane's own bindTypes, so admission and emission give one answer on every
// lane and no lane carries the check itself.
// A binding that breaks the central compute-type rule (RowDispatchSelect.cpp's
// bindTypes) -- arithmetic never computes in HALF or BFLOAT16 -- is declined
// under kCentralComputeTypePrefix (KernelExprEmitter.h).

template <typename Lane>
RouteVerdict bindLaneTypes(Lane& lane, const LaneTypes& types) {
  // A binding that does arithmetic in a narrow float is a central defect, never
  // the lane's own type limitation.
  if (!types.storageOnly &&
      (types.compute == DataType::FLOAT8 || types.compute == DataType::FLOAT8_E5M2 ||
       floatAccumulatorOf(types.compute, FloatAccumulatorPolicy::WIDEN_HALF_BF16) != types.compute))
    return RouteVerdict::decline(
        RouteCause::CENTRAL_COMPUTE_TYPE,
        std::string(kCentralComputeTypePrefix) + "the central program binds " + elementTypeInfo(types.compute).name +
            " compute over " + elementTypeInfo(types.storage).name +
            " storage; KernelSpec computes in FLOAT32 over HALF/BFLOAT16/FP8 storage");
  const DeviceProfile* active = activeAdmissionDevice();
  const DeviceProfile& device = active != nullptr ? *active : types.device;
  const RouteVerdict why =
      laneTypesRejection(types, device, device.engine.empty() ? "lane" : device.engine.c_str());
  if (!why.empty()) return why;
  // The lane's own compute-width gate: prose until a lane types it.
  const RouteVerdict bound = RouteVerdict(lane.bindTypes(types)).classifiedAs(RouteCause::LANE_COMPUTE_TYPE);
  if (bound.empty()) kernel_templates::recordLaneIndexBinding(&lane, indexRegionOf(lane, types));
  return bound;
}

// The dispatcher's IO adapter over section 5's lane interface: the IO
// concept NormStageTemplates.h / LayoutStageTemplates.h address (read /
// write / readScratch / writeScratch / positions / bindStream), plus the
// range's internal-edge forwarding. Only the dispatcher constructs it.
//   - read(input, coords) of an internal edge returns the value the
//     producing member wrote; of an argument, lane.loadTensor.
//   - write(output, coords, v) to an internal edge caches v; to an argument,
//     lane.storeTensor.
//   - positions(body) runs over the stage's extent (the dispatcher sets it).

// A staged MATMUL program's whole-tensor scratch backing (ADR-0156 Decision
// 1, the central value table). A streamed lane's scratch lives on the lane
// object itself (KernelScratch, rebuilt every beginKernel from the current
// stage's own bound ordinals); a whole-space lane has no per-position
// addressing to key a lane-resident table by, and a lane-resident table that
// re-mints only when the scratch COUNT changes (the design this replaces)
// silently reuses a PRIOR dispatch's stale Values the moment two different
// dispatches on one lane instance happen to declare the same nonzero
// scratch-ordinal count back to back -- a real risk, never exercised before
// because staged MATMUL was unconditionally declined for every whole-space
// lane until this fix. The table lives HERE instead: constructed fresh, by
// value, by emitDispatch/emitDispatchRange (RowDispatchTemplates.h) for
// EVERY dispatch/range, never reused across two different dispatches, so
// there is no COUNT-keyed re-mint guard to get wrong. Sized
// `d.matmulScratchTypes.size()`; ordinal `i` holds nullopt until some part or
// combine writes it, exactly once -- RowDispatchStages.cpp's own scratch-
// ordinal bookkeeping already proves, by construction, that every scratch
// ordinal has exactly one writer before any reader (the same invariant a
// streamed lane's KernelScratch already relies on).
template <typename Value>
using WholeSpaceScratchTable = std::vector<std::optional<Value>>;

// The current thread's active whole-space scratch table, one thread_local
// slot PER Value type (so DispatchIO<LaneA> and DispatchIO<LaneB> never share
// a slot even on the same thread) -- the identical ambient-state shape
// ProgramPresentationScope (KernelTemplates.h) already uses for state that
// must reach deeply nested emission code without widening every function's
// signature down the call chain.
template <typename Value>
inline WholeSpaceScratchTable<Value>*& activeWholeSpaceScratchSlot() {
  static thread_local WholeSpaceScratchTable<Value>* slot = nullptr;
  return slot;
}
template <typename Value>
inline WholeSpaceScratchTable<Value>& activeWholeSpaceScratch() {
  WholeSpaceScratchTable<Value>* active = activeWholeSpaceScratchSlot<Value>();
  if (active == nullptr)
    THROW_EXCEPTION("DispatchIO: a whole-space scratch read/write ran with no active WholeSpaceScratchScope bound "
                    "(emitDispatch/emitDispatchRange must wrap their stage loop in one)");
  return *active;
}
// Binds `table` for the scope's lifetime, restoring the previous binding
// after (the ProgramPresentationScope pattern) -- constructed ONCE per
// emitDispatch/emitDispatchRange call, never per stage, so the SAME table
// instance backs every stage of one dispatch/range.
template <typename Value>
class WholeSpaceScratchScope {
 public:
  explicit WholeSpaceScratchScope(WholeSpaceScratchTable<Value>& table)
      : previous_(activeWholeSpaceScratchSlot<Value>()) {
    activeWholeSpaceScratchSlot<Value>() = &table;
  }
  ~WholeSpaceScratchScope() { activeWholeSpaceScratchSlot<Value>() = previous_; }
  WholeSpaceScratchScope(const WholeSpaceScratchScope&) = delete;
  WholeSpaceScratchScope& operator=(const WholeSpaceScratchScope&) = delete;

 private:
  WholeSpaceScratchTable<Value>* previous_;
};

template <typename Lane, typename = void>
struct HasStoreTensorSlice : std::false_type {};
template <typename Lane>
struct HasStoreTensorSlice<
    Lane, std::void_t<decltype(std::declval<Lane&>().storeTensorSlice(
              int{}, std::declval<const std::vector<typename Lane::Index>&>(), int{},
              std::declval<const typename Lane::Value&>(), std::declval<const typename Lane::Value&>()))>>
    : std::true_type {};

template <typename Lane>
struct DispatchIO {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;

  Lane& lane;
  // Member-local operand -> kernel argument / internal edge.
  std::vector<RangeSource> inputSources;
  std::vector<int> outputTargets;
  // Values forwarded along internal edges, keyed by (member, output).
  std::vector<std::vector<Value>>* edges = nullptr;
  // Per member-local output: a scratch sink (a staged part's
  // partOutputScratch, ADR-0156 4a) write() stores into instead of its target.
  std::vector<RangeSource> outputScratch;
  int member = 0;
  LongType extent = 0;
  int scratchBase = 0;
  // The plan scratch ordinals the emitting kernel stage binds
  // (KernelStage::scratch). A lane numbers its scratch by place in that list,
  // while a staged matmul's operands name plan ordinals; scratchSlot maps one
  // to the other.
  std::vector<int> stageScratch;
  std::vector<DataType> outputRetypes;
  int outputSliceAxis = -1;
  RangeSource outputSliceOrdinalSource;
  // Set by emitMemberStage right after memberIO() constructs this (the only
  // call sites, RowDispatchTemplates.h), exactly like stageScratch/extent are
  // set post-construction there. Needed only by readScratchOperand's
  // whole-space branch, to build a kernel_templates::Emitter<Lane> for its
  // one reshape call; null for every other use (streamed lanes never read
  // it, and readScratchOperandRaw/writeScratchOperand's whole-space branches
  // need no reshape at all).
  const KernelLane<Lane>* tables = nullptr;

  int scratchSlot(int ordinal) const {
    const auto found = std::find(stageScratch.begin(), stageScratch.end(), ordinal);
    if (found == stageScratch.end())
      THROW_EXCEPTION("DispatchIO: a staged matmul operand names a scratch its kernel stage does not bind");
    return scratchBase + static_cast<int>(found - stageScratch.begin());
  }

  Index row() { return lane.row(); }
  Index constant(LongType v) { return lane.constant(v); }
  Index add(Index a, Index b) { return lane.add(a, b); }
  Index subtract(Index a, Index b) { return lane.subtract(a, b); }
  Index multiply(Index a, Index b) { return lane.multiply(a, b); }
  Index divide(Index a, Index b) { return lane.divide(a, b); }
  Index remainder(Index a, Index b) { return lane.remainder(a, b); }
  Index less(Index a, Index b) { return lane.less(a, b); }
  Index select(Index c, Index a, Index b) { return lane.select(c, a, b); }

  // ADR-0194: the member's operand extents, read from its SHAPE_TABLE at the
  // stage's entry (row_dispatch::readShapeTableExtents), one Index per axis
  // per member-local input and output. Unset when the member reads the plan's
  // extents.
  bool runtimeExtents = false;
  std::vector<std::vector<Index>> inputExtents, outputExtents;

  // The coordinates of `linear` over member-local input `input` / output
  // `output`, in `order` ('c' last axis fastest, 'f' first): divided by its
  // run-time extents when the member reads them, by `shape` (the plan's)
  // otherwise. `shape` names the rank either way.
  std::vector<Index> inputCoordinates(int input, const std::vector<LongType>& shape, Index linear, char order) {
    if (!runtimeExtents) return layoutDecomposeLinear(shape, linear, order == 'f', *this);
    return decomposeRuntime(inputExtents.at(static_cast<size_t>(input)), shape.size(), linear, order);
  }
  std::vector<Index> outputCoordinates(int output, const std::vector<LongType>& shape, Index linear, char order) {
    if (!runtimeExtents) return layoutDecomposeLinear(shape, linear, order == 'f', *this);
    return decomposeRuntime(outputExtents.at(static_cast<size_t>(output)), shape.size(), linear, order);
  }
  std::vector<Index> decomposeRuntime(const std::vector<Index>& extents, size_t rank, Index linear, char order) {
    if (extents.size() != rank)
      THROW_EXCEPTION("DispatchIO: an operand's run-time extents are not of the rank its plan describes");
    std::vector<Index> coordinates(extents.size(), linear);
    for (size_t i = 0; i < extents.size(); ++i) {
      const size_t d = order == 'f' ? i : extents.size() - 1 - i;
      coordinates[d] = remainder(linear, extents[d]);
      linear = divide(linear, extents[d]);
    }
    return coordinates;
  }

  Value read(int input, const std::vector<Index>& coords) {
    const RangeSource source =
        static_cast<size_t>(input) < inputSources.size() ? inputSources[static_cast<size_t>(input)] : RangeSource{input};
    if (source.scratchBound()) return readScratchOperand(source, coords);
    if (source.outputBound()) return retypeScratchEdge(source, readRealOutputOperand(source, coords));
    if (source.internal())
      return retypeScratchEdge(source, edges->at(static_cast<size_t>(source.member)).at(static_cast<size_t>(source.output)));
    return retypeScratchEdge(source, lane.loadTensor(source.argument, coords));
  }
  // The flat offset `coords` (always the same rank as source.scratchShape,
  // the dense shape the producing part's own CONTRACT output dims declared)
  // addresses into a staged matmul part's scratch-bound operand: the same
  // C-contiguous fold a real operand's own strides would compute, but for a
  // buffer this program itself owns rather than a bound input/output.
  //
  // `read()` calls this unconditionally whenever `source.scratchBound()` is
  // true -- but `read()` itself is called from every RowProgramKind's generic
  // emission code (MAP/REDUCE/CAST/FILL/...), on every Lane this header is
  // ever instantiated for, including whole-tensor lanes (ACL, NNAPI, OpenVINO,
  // oneDNN Graph, MLX, StableHLO) that implement no per-element loadScratch at
  // all. RowDispatchStages.cpp's `staged && traits.wholeSpace` decline
  // guarantees `scratchBound()` can never actually be true for a RangeSource
  // a whole-tensor lane's own dispatch ever builds, but a plain runtime `if`
  // inside `read()` still forces the compiler to type-check this body for
  // every Lane. `if constexpr` on the same LaneWholeSpace<Lane> compile-time
  // fact admission already checks removes the body (hence the lane.loadScratch
  // call) entirely for them, matching every other `if constexpr
  // (LaneWholeSpace<Lane>::value)` gate in RowDispatchTemplates.h.
  Value readScratchOperand(const RangeSource& source, const std::vector<Index>& coords) {
    if constexpr (!LaneWholeSpace<Lane>::value) {
      return retypeScratchEdge(source,
                               lane.loadScratch(scratchSlot(source.scratch), scratchFlatOffset(source.scratchShape, coords)));
    } else {
      // A whole-space lane's scratch read is always the whole buffer
      // (element 0 is the only valid address, mirroring loadTensor/
      // storeTensor's own "coords always empty" contract on these lanes) --
      // never per-position.
      if (!coords.empty())
        THROW_EXCEPTION("DispatchIO::readScratchOperand received per-position coords on a whole-space lane");
      if (tables == nullptr)
        THROW_EXCEPTION("DispatchIO::readScratchOperand: a whole-space scratch read needs its KernelLane tables bound");
      std::optional<Value>& slot = activeWholeSpaceScratch<Value>().at(static_cast<size_t>(source.scratch));
      if (!slot.has_value())
        THROW_EXCEPTION("DispatchIO::readScratchOperand: no part/combine has written this scratch ordinal yet");
      const kernel_templates::Emitter<Lane> mapper{lane, *tables};
      return retypeScratchEdge(source, mapper.reshape(*slot, source.scratchShape));
    }
  }
  // ADR-0141 storage view across scratch (RangeSource::scratchRetype): `value` reinterpreted, bit for bit, at the type
  // the edge names -- the consumer's view on a read, the ordinal's own type on a write. dispatchStages admits such an
  // edge only on a lane with retypeScratch (stagedScratchRetypeRejection), so the throw is unreachable after admission.
  Value retypeEdgeValue(const Value& value, DataType to) {
    if (to == DataType::UNKNOWN) return value;
    if constexpr (HasScratchRetype<Lane>::value) {
      return lane.retypeScratch(value, to);
    } else {
      THROW_EXCEPTION("DispatchIO: a storage-view boundary reached a lane without retypeScratch "
                      "(dispatchStages declines it: stagedScratchRetypeRejection)");
    }
  }
  Value retypeScratchEdge(const RangeSource& edge, const Value& value) {
    return retypeEdgeValue(value, edge.scratchRetype);
  }
  // emitMatmulScratchCombineWhole's own raw read: a SCALE combine's math
  // needs no scratch shape at all (unlike the generic read above, whose
  // callers need the producer's own declared shape so a downstream GEMM/
  // MAP/REDUCE/ALIAS_RESHAPE part sees an ordinary multi-dim operand).
  // Reading the flat Value unchanged, instead of reshaping it only for the
  // combine to immediately treat it as flat again, avoids emitting a
  // throwaway reshape node this combine's own math never needed.
  Value readScratchOperandRaw(int ordinal) {
    if constexpr (!LaneWholeSpace<Lane>::value) {
      THROW_EXCEPTION("DispatchIO::readScratchOperandRaw is unreachable on a streamed lane");
    } else {
      std::optional<Value>& slot = activeWholeSpaceScratch<Value>().at(static_cast<size_t>(ordinal));
      if (!slot.has_value())
        THROW_EXCEPTION("DispatchIO::readScratchOperandRaw: no part/combine has written this scratch ordinal yet");
      return *slot;
    }
  }
  // ADR-0156 v3: a later staged part's operand that names an earlier node's
  // real output directly (RangeSource::outputBound, matmulOperandIsRealOutput's
  // own encoding) -- `source.realOutput` is already the resolved PHYSICAL
  // target (RowDispatchTemplates.h's emitMemberStage builds it from the
  // parent's own `wiring.outputs`, the identical table `own.outputs`/
  // `outputTargets` elsewhere read), so this reads it through the SAME
  // primitive CarriedStageHooks.h's `loadOutput` already uses for a carried
  // region's own output read-back: `lane.loadOutputTensor`. Gated on
  // HasOutputRead for the identical reason readScratchOperand gates on
  // LaneWholeSpace: RowDispatchStages.cpp's `staged && traits.wholeSpace`
  // decline keeps a staged RowGraph part from ever reaching a whole-tensor
  // lane here, but `read()` is still generic over every Lane this header is
  // instantiated for, so a plain runtime `if` would force every one of them
  // to type-check `lane.loadOutputTensor`.
  Value readRealOutputOperand(const RangeSource& source, const std::vector<Index>& coords) {
    if constexpr (HasOutputRead<Lane>::value) {
      return lane.loadOutputTensor(source.realOutput, coords);
    } else {
      THROW_EXCEPTION("DispatchIO::readRealOutputOperand is unreachable on a lane without output read-back");
    }
  }
  // A staged matmul part's scratch-bound output (MatmulAddressing::
  // outputScratch): the symmetric write readScratchOperand's own fold
  // mirrors, used directly by RowDispatchTemplates.h's streamed MATMUL case
  // instead of through DispatchIO::write (whose `target < 0` already means
  // a same-stage internal edge, a distinct, single-Value-per-call concept
  // this per-element flat buffer is not). Gated for the same reason as
  // readScratchOperand above.
  void writeScratchOperand(int ordinal, const std::vector<LongType>& shape, const std::vector<Index>& coords,
                           const Value& value) {
    if constexpr (!LaneWholeSpace<Lane>::value) {
      lane.storeScratch(scratchSlot(ordinal), scratchFlatOffset(shape, coords), value);
    } else {
      if (!coords.empty())
        THROW_EXCEPTION("DispatchIO::writeScratchOperand received per-position coords on a whole-space lane");
      std::optional<Value>& slot = activeWholeSpaceScratch<Value>().at(static_cast<size_t>(ordinal));
      // RowDispatchStages.cpp's own scratch-ordinal bookkeeping proves every
      // ordinal has exactly one writer before any reader (fact in the design
      // note above); a second write here would mean two producers were
      // wired to the same ordinal, a plan-construction bug this THROW
      // surfaces immediately instead of silently serving stale data to
      // whichever reader runs first.
      if (slot.has_value())
        THROW_EXCEPTION("DispatchIO::writeScratchOperand: this scratch ordinal already has a value "
                        "(two producers wired to the same ordinal)");
      // Whole-space scratch is held flat, whatever shape the producer emitted:
      // readScratchOperand reshapes it to each reader's declared shape and
      // readScratchOperandRaw returns it flat. `shape` is the ordinal's own
      // declared shape ({} is a 0-d, one-element ordinal).
      if (tables == nullptr)
        THROW_EXCEPTION("DispatchIO::writeScratchOperand: a whole-space scratch write needs its KernelLane tables bound");
      LongType elements = 1;
      for (LongType extent : shape) elements *= extent;
      const kernel_templates::Emitter<Lane> mapper{lane, *tables};
      slot = mapper.reshape(value, {elements});
    }
  }
  Index scratchFlatOffset(const std::vector<LongType>& shape, const std::vector<Index>& coords) {
    if (coords.size() != shape.size())
      THROW_EXCEPTION("DispatchIO: a scratch-bound operand's coords do not match its own declared shape");
    Index flat = constant(0);
    for (size_t axis = 0; axis < coords.size(); ++axis) {
      LongType stride = 1;
      for (size_t later = axis + 1; later < shape.size(); ++later) {
        const LongType extent = shape[later] > 1 ? shape[later] : 1;
        stride *= extent;
      }
      // Standard broadcast convention (every real NDArray stride computation
      // in this codebase agrees): a declared size-1 axis contributes offset 0
      // regardless of the caller's own coordinate there, so a scratch operand
      // declared narrower than the coordinates it is read with broadcasts
      // over that axis instead of reading past its one real element. A no-op
      // for every pre-existing, non-broadcast caller: a size-1 axis there
      // only ever receives coordinate 0 already.
      const Index term = shape[axis] == 1 ? constant(0) : coords[axis];
      flat = add(flat, multiply(term, constant(stride)));
    }
    return flat;
  }
  void write(int output, const std::vector<Index>& coords, const Value& value) {
    if (output < 0)
      THROW_EXCEPTION(("DispatchIO::write: output ordinal " + std::to_string(output) + " of member " +
                       std::to_string(member) + " names no output").c_str());
    if (static_cast<size_t>(output) < outputScratch.size() && outputScratch[static_cast<size_t>(output)].scratchBound()) {
      const RangeSource& sink = outputScratch[static_cast<size_t>(output)];
      writeScratchOperand(sink.scratch, sink.scratchShape, coords, retypeScratchEdge(sink, value));
      return;
    }
    const int target =
        static_cast<size_t>(output) < outputTargets.size() ? outputTargets[static_cast<size_t>(output)] : output;
    if (target < 0) {
      auto& produced = edges->at(static_cast<size_t>(member));
      if (produced.size() <= static_cast<size_t>(output)) produced.resize(static_cast<size_t>(output) + 1);
      produced[static_cast<size_t>(output)] = value;
      return;
    }
    const Value stored =
        static_cast<size_t>(output) < outputRetypes.size()
            ? retypeEdgeValue(value, outputRetypes[static_cast<size_t>(output)])
            : value;
    if (output == 0 && outputSliceAxis >= 0) {
      if constexpr (HasStoreTensorSlice<Lane>::value) {
        const Value sliceOrdinal = readScratchOperand(
            outputSliceOrdinalSource,
            LaneWholeSpace<Lane>::value ? std::vector<Index>{} : std::vector<Index>{constant(0)});
        lane.storeTensorSlice(target, coords, outputSliceAxis, sliceOrdinal, stored);
        return;
      } else {
        THROW_EXCEPTION("DispatchIO::write: slice STORE_AT reached a lane without storeTensorSlice");
      }
    }
    lane.storeTensor(target, coords, stored);
  }
  // A write to an in-place-written INPUT ordinal (KV_SCATTER_DYNAMIC's
  // setInPlaceWrittenInputs-marked statics/position): never an internal
  // edge, always a real sink the plan already aliases for this purpose.
  // Only a lane declaring LaneInputWrite<Lane>::available (section 5a) may
  // be dispatched through a program that calls this; every other lane
  // declines at admission before any write() call is reached.
  void writeInput(int input, const std::vector<Index>& coords, const Value& value) {
    const RangeSource source = inputSources.at(static_cast<size_t>(input));
    if (source.internal()) THROW_EXCEPTION("Mutable input must be a kernel argument");
    lane.storeInputTensor(source.argument, coords, value);
  }
  Value readOutput(int output, const std::vector<Index>& coords) {
    return lane.loadOutputTensor(outputTargets.at(static_cast<size_t>(output)), coords);
  }
  void positions(const std::function<void(Index)>& body) {
    ProgramPresentationScope presented(sweepPresentation(activeProgramPresentation(), extent));
    lane.positions(extent, body);
  }
  void leader(const std::function<void()>& body) {
    ProgramPresentationScope presented(leaderPresentation(activeProgramPresentation()));
    lane.leader(body);
  }
  void bindStream(int stream, std::function<Value(Index)> load) {
    lane.bindStream(stream, [load](Index position, char) { return load(position); });
  }
  Value readScratch(const std::vector<Index>& at) { return lane.loadScratch(scratchBase, at.at(0)); }
  void writeScratch(const std::vector<Index>& at, const Value& value) {
    lane.storeScratch(scratchBase, at.at(0), value);
  }
};


namespace row_dispatch {

template <typename Lane>
using LaneAccessor = const KernelLane<Lane>& (*)();

template <typename Lane>
const KernelLane<Lane>& laneTablesOf(ErasedLaneAccessor accessor) {
  return reinterpret_cast<LaneAccessor<Lane>>(accessor)();
}

template <typename Lane>
LaneTableTraits erasedTraits(ErasedLaneAccessor accessor);

// The KernelLane erased admission decides `entry` with (ADR-0141 "Registered
// traits reach admission"): the lane's own tables when the entry registers
// the lane's own traits, otherwise a view of the SAME expr/tensor tables
// (held by reference) and mappings carrying the entry's registered traits, so
// every trait admitDispatch / admitDispatchRange read -- fold order, kind,
// native regions, data-dependent extents, FMA policy, ... -- is the
// registration's. One view per (accessor, traits function), built on first
// use and kept for the process like the registry entry it serves (a deque:
// stable addresses, KernelLane is not assignable). Null with `rejection` set
// when the registered traits contradict the lane (KernelLane's own
// registration checks, e.g. a wholeSpace override).
template <typename Lane>
const KernelLane<Lane>* admissionTablesOf(const RegisteredLaneTables& entry, std::string& rejection) {
  const KernelLane<Lane>& own = laneTablesOf<Lane>(entry.accessor);
  if (entry.traits == nullptr || entry.traits == &erasedTraits<Lane>) return &own;
  using TraitsFn = LaneTableTraits (*)(ErasedLaneAccessor);
  struct ViewKey {
    ErasedLaneAccessor accessor;
    TraitsFn traits;
  };
  static std::mutex mutex;
  static std::vector<ViewKey> keys;
  static std::deque<KernelLane<Lane>> views;
  std::lock_guard<std::mutex> lock(mutex);
  for (size_t i = 0; i < keys.size(); ++i)
    if (keys[i].accessor == entry.accessor && keys[i].traits == entry.traits) return &views[i];
  try {
    // Registered traits the lane's own tables reject are a registration defect: thrown in production, the
    // census's cell inside a KernelSpecCensusProbeScope (CensusProbeScope.h). The guard keeps the caller's
    // error context for the census case (ErrorContextProbeGuard.h).
    const ErrorContextProbeGuard callerError;
    views.emplace_back(own.exprs, own.tensors, entry.traits(entry.accessor), own.mappings);
  } catch (const std::exception& e) {
    if (!kernelSpecCensusAbsorbsDefect()) throw;
    rejection = "lane " + entry.engine + " registers traits its borrowed tables reject: " + e.what();
    return nullptr;
  }
  keys.push_back(ViewKey{entry.accessor, entry.traits});
  return &views.back();
}

template <typename Lane>
RouteVerdict erasedAdmit(const RegisteredLaneTables& entry, const RowDispatch& dispatch) {
  std::string rejection;
  const KernelLane<Lane>* tables = admissionTablesOf<Lane>(entry, rejection);
  if (tables == nullptr) return rejection;
  const AdmissionLaneTraitsScope traitsScope(tables->traits);
  Lane lane{};
  return admitDispatchCached(lane, *tables, dispatch);
}

template <typename Lane>
RouteVerdict erasedAdmitRange(const RegisteredLaneTables& entry, const std::vector<RowDispatch>& members,
                              const std::vector<LongType>& segmentOutputs) {
  std::string rejection;
  const KernelLane<Lane>* tables = admissionTablesOf<Lane>(entry, rejection);
  if (tables == nullptr) return rejection;
  const AdmissionLaneTraitsScope traitsScope(tables->traits);
  Lane lane{};
  return admitDispatchRange(lane, *tables, members, segmentOutputs);
}

// The storages erasedIndexRegionMismatch tries an ambient binding over: every element storage a row binds.
inline constexpr DataType kIndexRegionAmbientStorages[] = {
    DataType::BOOL,    DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::HALF,  DataType::BFLOAT16,
    DataType::FLOAT32, DataType::DOUBLE, DataType::INT8,        DataType::INT16, DataType::INT32,
    DataType::INT64,   DataType::UINT8,  DataType::UINT16,      DataType::UINT32, DataType::UINT64};

// LaneTableTraits::indexRegionTypes of `entry` (its registered traits) against the lane's own bindTypes. For each
// region type T of kernel_templates::kPositionIndexTypes, T holds when the lane binds indexRegionTypes(ambient, T)
// -- the binding choosePositionType's region enters -- from every ambient binding it accepts, and it accepts at
// least one. The declaration must list exactly the T that hold. Ambients: each storage of
// kIndexRegionAmbientStorages, computing in itself, or for a float storage in the central compute (DOUBLE, else
// FLOAT32), on `device`. The lane's own bindTypes alone decides; device admission (laneTypesRejection) is the
// device's fact, not the lane's. A lane that expands neither OFFSET nor BELOW never enters the region and must
// declare none. Empty when the declaration is the truth; otherwise why not.
template <typename Lane>
std::string erasedIndexRegionMismatch(const RegisteredLaneTables& entry, const DeviceProfile& device) {
  const KernelLane<Lane>& own = laneTablesOf<Lane>(entry.accessor);
  const LaneTableTraits traits = entry.traits != nullptr ? entry.traits(entry.accessor) : own.traits;
  std::string why;
  const auto note = [&why](const std::string& text) { why += (why.empty() ? "" : "; ") + text; };
  for (DataType declared : traits.indexRegionTypes)
    if (declared != DataType::INT32 && declared != DataType::INT64)
      note(std::string("declares ") + elementTypeInfo(declared).name + ", which is not an index region type");
  const bool expands = own.tensors.mode(TensorOp::OFFSET) == TensorTokenMode::EXPAND ||
                       own.tensors.mode(TensorOp::BELOW) == TensorTokenMode::EXPAND;
  if (!expands) {
    if (!traits.indexRegionTypes.empty()) note("declares index region types but expands neither OFFSET nor BELOW");
    return why;
  }
  for (DataType type : kernel_templates::kPositionIndexTypes) {
    bool accepted = false;
    std::string failure;
    for (DataType storage : kIndexRegionAmbientStorages) {
      LaneTypes ambient;
      ambient.storage = storage;
      ambient.compute =
          !elementTypeInfo(storage).isFloat() || storage == DataType::DOUBLE ? storage : DataType::FLOAT32;
      ambient.device = device;
      Lane lane{};
      if (!RouteVerdict(lane.bindTypes(ambient)).empty()) continue;
      accepted = true;
      const RouteVerdict bound = RouteVerdict(lane.bindTypes(indexRegionTypes(ambient, type)));
      if (!bound.empty()) {
        failure = std::string("from ") + elementTypeInfo(storage).name + " storage: " + bound.text();
        break;
      }
    }
    const bool holds = accepted && failure.empty();
    const char* name = elementTypeInfo(type).name;
    if (traits.holdsIndexRegion(type) && !holds)
      note(std::string("declares ") + name + " but " +
           (accepted ? "does not bind it " + failure : std::string("binds no ambient type")));
    else if (!traits.holdsIndexRegion(type) && holds)
      note(std::string("binds the ") + name + " region from every ambient it accepts but does not declare it");
  }
  return why;
}

template <typename Lane>
PrimitiveTranslation erasedExprPrimitive(ErasedLaneAccessor accessor, ExprOp op) {
  const ExprLaneTable<Lane>& exprs = laneTablesOf<Lane>(accessor).exprs;
  if (exprs.composed(op) || ExprLaneTable<Lane>::resolvedCentrally(op)) return PrimitiveTranslation::COMPOSED;
  if (exprs.supplied(op)) return PrimitiveTranslation::SUPPLIED;
  if (exprs.rejectionReason(op) != nullptr || exprs.statement(op) == nullptr)
    return PrimitiveTranslation::NOT_TRANSLATED;
  return PrimitiveTranslation::TRANSLATED;
}

template <typename Lane>
PrimitiveTranslation erasedTensorPrimitive(ErasedLaneAccessor accessor, TensorOp op) {
  const TensorLaneTable<Lane>& tensors = laneTablesOf<Lane>(accessor).tensors;
  // Realized through the lane's own presentation route (REDUCE, or READ /
  // OFFSET / BELOW emitted directly).
  if (tensors.presentationBound(op)) return PrimitiveTranslation::COMPOSED;
  switch (tensors.mode(op)) {
    case TensorTokenMode::EMIT: return PrimitiveTranslation::TRANSLATED;
    case TensorTokenMode::EXPAND: return PrimitiveTranslation::COMPOSED;
    case TensorTokenMode::SUPPLY: return PrimitiveTranslation::SUPPLIED;
    case TensorTokenMode::REJECT:
    case TensorTokenMode::UNASSIGNED: return PrimitiveTranslation::NOT_TRANSLATED;
  }
  return PrimitiveTranslation::NOT_TRANSLATED;
}

template <typename Lane>
bool erasedSuppliesType(ErasedLaneAccessor accessor, DataType type) {
  return laneTablesOf<Lane>(accessor).exprs.suppliesType(type);
}

// Whether a plain matmul on the lane reaches its CONTRACT statement (RegisteredLaneTables::
// matmulContractEmitted): its EMIT statement takes the operand geometry such a matmul presents -- whole tensors
// on a whole-space lane, a [B0, K] x [B1, K] tile pair on a lane whose programs present tiles (ADR 0162,
// RowDispatchStages.cpp's matmulTiledSpace), one position's K-vectors otherwise (contractGeometryOf).
template <typename Lane>
bool erasedMatmulContractEmitted(ErasedLaneAccessor accessor) {
  const ContractGeometry geometry = LaneWholeSpace<Lane>::value || LaneTileOffsets<Lane>::value
                                        ? ContractGeometry::TILES
                                        : ContractGeometry::POSITION_VECTORS;
  return laneTablesOf<Lane>(accessor).tensors.emitsContract(geometry);
}

// Whether the lane's emitted REDUCE folds in its library's own order (RegisteredLaneTables::
// reduceFoldsInLibraryOrder; TensorLaneTable::foldsInLibraryOrder).
template <typename Lane>
bool erasedReduceFoldsInLibraryOrder(ErasedLaneAccessor accessor) {
  return laneTablesOf<Lane>(accessor).tensors.foldsInLibraryOrder();
}

// Type-erased TensorLaneTable::coveredTypes(op) read (RegisteredLaneTables::
// tensorCoveredTypes), wired by buildErasedLaneTableEntry below.
template <typename Lane>
std::vector<DataType> erasedTensorCoveredTypes(ErasedLaneAccessor accessor, TensorOp op) {
  return laneTablesOf<Lane>(accessor).tensors.coveredTypes(op);
}

// Type-erased ExprLaneTable::dtypeDomainOf / TensorLaneTable::dtypeDomainOf
// reads (RegisteredLaneTables::exprDtypeDomain/tensorDtypeDomain), wired by
// buildErasedLaneTableEntry below.
template <typename Lane>
DtypeDomainEntry erasedExprDtypeDomain(ErasedLaneAccessor accessor, ExprOp op, DataType type) {
  return laneTablesOf<Lane>(accessor).exprs.dtypeDomainOf(op, type);
}

template <typename Lane>
DtypeDomainEntry erasedTensorDtypeDomain(ErasedLaneAccessor accessor, TensorOp op, DataType type) {
  return laneTablesOf<Lane>(accessor).tensors.dtypeDomainOf(op, type);
}

// Type-erased vendor op list of the lane's sealed tables (RegisteredLaneTables::vendorOpList), wired by
// buildErasedLaneTableEntry below. DelegationVendorOpList.h says what each outcome means. Reads table data only: it
// admits, probes and emits nothing.
template <typename Lane>
LaneVendorOpList erasedVendorOpList(ErasedLaneAccessor accessor) {
  const KernelLane<Lane>& lane = laneTablesOf<Lane>(accessor);
  const ExprLaneTable<Lane>& exprs = lane.exprs;
  const TensorLaneTable<Lane>& tensors = lane.tensors;
  LaneVendorOpList list;
  list.mappings = lane.mappings;
  // The returned reference is valid until the next add.
  const auto add = [&list](VendorOpOutcome outcome, const std::string& token) -> LaneVendorOpEntry& {
    list.entries.emplace_back();
    LaneVendorOpEntry& entry = list.entries.back();
    entry.outcome = outcome;
    entry.token = token;
    return entry;
  };
  for (int ordinal = 0; ordinal < kExprOpCount; ++ordinal) {
    const ExprOp op = static_cast<ExprOp>(ordinal);
    if (ExprLaneTable<Lane>::resolvedCentrally(op)) continue;
    const std::string token = std::string("ExprOp:") + exprOpName(op);
    if (exprs.statement(op) != nullptr) {
      LaneVendorOpEntry& entry = add(VendorOpOutcome::MAP, token);
      entry.vendorOp = exprs.vendorOp(op);
      for (DataType type : vendorOpListTypes()) noteVendorOpDomainTypes(entry, type, exprs.dtypeDomainOf(op, type));
    }
    if (exprs.composed(op)) add(VendorOpOutcome::COMPOSE, token);
    if (exprs.supplied(op) || exprs.suppliesOnDecline(op)) add(VendorOpOutcome::SUPPLY, token);
    if (exprs.rejectionReason(op) != nullptr) add(VendorOpOutcome::REJECT, token).reason = exprs.rejectionReason(op);
    // A lane-bound leaf this lane has not bound yet (ExprLaneTable::awaitsLaneBinding) is declined by legality() with
    // a typed reason; the list states that outcome rather than leaving the op without one.
    if (ExprLaneTable<Lane>::awaitsLaneBinding(op) && exprs.statement(op) == nullptr && !exprs.composed(op) &&
        !exprs.supplied(op) && exprs.rejectionReason(op) == nullptr)
      add(VendorOpOutcome::REJECT, token).reason = ExprLaneTable<Lane>::awaitingLaneBindingReason();
  }
  for (int ordinal = 0; ordinal < kTensorOpCount; ++ordinal) {
    const TensorOp op = static_cast<TensorOp>(ordinal);
    const std::string token = std::string("TensorOp:") + tensorOpName(op);
    if (tensors.presentationBound(op)) {
      add(VendorOpOutcome::PRESENTATION, token);
      continue;
    }
    switch (tensors.mode(op)) {
      case TensorTokenMode::EMIT: {
        LaneVendorOpEntry& entry = add(VendorOpOutcome::EMIT, token);
        entry.vendorOp = tensors.vendorOp(op);
        // covers() names the operand / accumulator types the statement takes: it computes and holds each.
        DtypeDomainEntry covered;
        covered.mode = DtypeDomainMode::NATIVE;
        for (DataType type : tensors.coveredTypes(op)) noteVendorOpDomainTypes(entry, type, covered);
        for (DataType type : vendorOpListTypes())
          noteVendorOpDomainTypes(entry, type, tensors.dtypeDomainOf(op, type));
        break;
      }
      case TensorTokenMode::EXPAND: add(VendorOpOutcome::EXPAND, token); break;
      case TensorTokenMode::SUPPLY: add(VendorOpOutcome::SUPPLY, token); break;
      case TensorTokenMode::REJECT: {
        LaneVendorOpEntry& entry = add(VendorOpOutcome::REJECT, token);
        if (tensors.modeReason(op) != nullptr) entry.reason = tensors.modeReason(op);
        break;
      }
      case TensorTokenMode::UNASSIGNED: break;
    }
  }
  // The supplies a lane declares for a whole class of work rather than for one token.
  for (int ordinal = 0; ordinal < kReduceMonoidCount; ++ordinal) {
    const ReduceMonoid monoid = static_cast<ReduceMonoid>(ordinal);
    if (tensors.suppliesMonoid(monoid))
      add(VendorOpOutcome::SUPPLY, std::string("Reduce:") + reduceMonoidName(monoid));
  }
  for (DataType type : vendorOpListTypes())
    if (exprs.suppliesType(type)) add(VendorOpOutcome::SUPPLY, std::string("DataType:") + vendorOpListTypeName(type));
  if (exprs.suppliesUncomputablePrecision()) add(VendorOpOutcome::SUPPLY, "Precision:UNCOMPUTABLE");
  if (tensors.suppliesUncomputableConversion()) add(VendorOpOutcome::SUPPLY, "Conversion:UNCOMPUTABLE");
  return list;
}

// The text wholeContractExpansionReason puts after the lane's name: a
// whole-space lane declining a contraction the dispatcher EXPANDs.
inline const char* wholeContractExpansionMarker() {
  return " holds whole operands and has no per-element K recurrence for the expanded contraction the "
         "dispatcher requires";
}

// The name of the primitive a SUPPLY verdict carries: an ExprOp, a tensor
// token, "REDUCE <monoid>", or the cause's own name for a supply that names
// no primitive (PRECISION, ORDERED_PICK). Empty when `admission` is not a
// supply. Read from the verdict's typed fields only (ADR-0168).
inline std::string suppliedPrimitiveName(const RouteVerdict& admission) {
  if (!admission.supplied()) return "";
  switch (admission.cause()) {
    case RouteCause::SUPPLY_PRECISION: return "PRECISION";
    case RouteCause::SUPPLY_ORDERED_PICK: return "ORDERED_PICK";
    case RouteCause::SUPPLY_WHOLE_CONTRACT: return tensorOpName(TensorOp::CONTRACT);
    default: break;
  }
  const RoutePrimitive& primitive = admission.primitive();
  switch (primitive.kind) {
    case RoutePrimitiveKind::EXPR: return exprOpName(static_cast<ExprOp>(primitive.ordinal));
    case RoutePrimitiveKind::TENSOR: return tensorOpName(static_cast<TensorOp>(primitive.ordinal));
    case RoutePrimitiveKind::REDUCE_MONOID:
      return std::string(tensorOpName(TensorOp::REDUCE)) + " " +
             reduceMonoidName(static_cast<ReduceMonoid>(primitive.ordinal));
    case RoutePrimitiveKind::NONE: break;
  }
  return routeCauseName(admission.cause());
}

// The text form of suppliedTokenOf below, kept only as the migration check:
// the supplied primitive recovered by searching an admission's rendered text
// for the sentinels the lane tables declare. suppliedTokenOf consults it only
// for a verdict that arrived as an untyped decline, and records every hit
// (recordRouteVerdictTextFallback) as a producer that still drops its typed
// supply; the catalog check reports those. It decides nothing once that list
// is empty.
template <typename Lane>
std::string suppliedTokenFromText(const KernelLane<Lane>& tables, const std::string& admission) {
  if (admission.empty()) return "";
  for (int op = 0; op < kExprOpCount; ++op) {
    const ExprOp expr = static_cast<ExprOp>(op);
    // A plain supply()'d op, or a map()'d op whose own admission predicate
    // declined and whose table declared supplyOnAdmissionDecline(expr)
    // (KernelExprEmitter.h's typed ADMIT/SUPPLY/DECLINE outcome for that
    // one op) -- both report the identical sentinel text below.
    if (!tables.exprs.supplied(expr) && !tables.exprs.suppliesOnDecline(expr)) continue;
    // ExprLaneTable::legality's supply answer.
    const std::string sentinel =
        std::string(tables.exprs.laneName()) + " supplies " + exprOpName(expr) + " from the native kernel";
    if (admission.find(sentinel) != std::string::npos) return exprOpName(expr);
  }
  // ExprLaneTable::supplyUncomputablePrecision(): a node outside the lane's
  // computable precision/DataType (admissionSuppliesComputeType() text),
  // bit width or type-independent --
  // the parenthesized detail in the sentinel is diagnostic only, never
  // matched on here.
  if (tables.exprs.suppliesUncomputablePrecision()) {
    const std::string marker = std::string(tables.exprs.laneName()) + uncomputablePrecisionMarker();
    if (admission.find(marker) != std::string::npos) return "PRECISION";
  }
  // ExprLaneTable::orderedPickSupplyReason: a pick the lane's vendor
  // primitive does not bind exactly.
  if (tables.exprs.pickContract() != nullptr &&
      admission.find(tables.exprs.orderedPickSupplyReason("").text()) != std::string::npos)
    return "ORDERED_PICK";
  const auto& tensors = tables.tensors;
  // TensorLaneTable::supplyUncomputableConversion(): a WIDEN/NARROW the
  // lane's own covers() declaration does not admit for this from/to pair is
  // an exactness decline, not a structural one -- the
  // suppliesUncomputablePrecision() block above's exact analog for
  // tensor-token conversions instead of KernelExpr compute precision.
  // kLaneTableWidenPrefix/kLaneTableNarrowPrefix (KernelTemplates.h) are the
  // one structural marker conversionRejection() always tags such a decline
  // with, regardless of which op or call site reached it, so this one check
  // here is every conversionRejection() call site's admission answer at
  // once. A lane that has not declared the capability falls through
  // unchanged to the plain per-op loop below (which conversionRejection()'s
  // text never matches, since WIDEN/NARROW stay TensorTokenMode::EMIT on
  // every lane that only restricts them through covers()).
  if (tensors.suppliesUncomputableConversion() &&
      (admission.find(kLaneTableWidenPrefix) != std::string::npos ||
       admission.find(kLaneTableNarrowPrefix) != std::string::npos))
    return admission.find(kLaneTableWidenPrefix) != std::string::npos ? tensorOpName(TensorOp::WIDEN)
                                                                       : tensorOpName(TensorOp::NARROW);
  for (int op = 0; op < kTensorOpCount; ++op) {
    const TensorOp token = static_cast<TensorOp>(op);
    if (tensors.supplied(token) && admission.find(tensors.supplyReason(token).text()) != std::string::npos)
      return tensorOpName(token);
  }
  // wholeContractExpansionReason: the dispatcher EXPANDs this contraction
  // (native SERIAL_FMA's ascending, per-step-rounded K recurrence, or types
  // the lane's CONTRACT does not take) and a whole-space lane has no
  // per-element K recurrence to expand it into, so the native GEMM runs it as
  // one region of the backend graph while its neighbours stay on the lane.
  if (tables.traits.wholeSpace &&
      admission.find(std::string(tensors.laneName()) + wholeContractExpansionMarker()) != std::string::npos)
    return tensorOpName(TensorOp::CONTRACT);
  for (int m = 0; m < kReduceMonoidCount; ++m) {
    const ReduceMonoid monoid = static_cast<ReduceMonoid>(m);
    if (tensors.suppliesMonoid(monoid) && admission.find(tensors.supplyReason(monoid).text()) != std::string::npos)
      return std::string(tensorOpName(TensorOp::REDUCE)) + " " + reduceMonoidName(monoid);
  }
  return "";
}

// The primitive whose native supply decided `admission`, an admitDispatch /
// admitDispatchRange answer over `tables`: a tensor token or "REDUCE <monoid>"
// (TensorLaneTable::supply / supplyMonoid), an ExprOp (ExprLaneTable::supply),
// PRECISION or ORDERED_PICK. Empty when the answer is not a supply. A supplied
// slot runs its own native op as one region of the backend graph, so the
// segment does not split (ADR-0141 §7.3).
//
// A SUPPLY verdict answers from its typed fields. A decline is searched as
// text only to catch a producer or a forwarding layer that has not been typed
// yet; each such answer is recorded (routeVerdictTextFallbacks) so the catalog
// report lists what is left.
template <typename Lane>
std::string suppliedTokenOf(const KernelLane<Lane>& tables, const RouteVerdict& admission) {
  if (admission.admitted()) return "";
  if (admission.supplied()) return suppliedPrimitiveName(admission);
  const std::string fromText = suppliedTokenFromText(tables, admission.text());
  if (!fromText.empty()) recordRouteVerdictTextFallback(tables.exprs.laneName(), fromText, admission);
  return fromText;
}

template <typename Lane>
std::string erasedSuppliedToken(ErasedLaneAccessor accessor, const RouteVerdict& admission) {
  return suppliedTokenOf(laneTablesOf<Lane>(accessor), admission);
}

// What a dispatch's native supply on this lane is, decided from the tables
// alone: the supplied primitive ("<dtype>" for a lane-wide supplyType), or
// empty when the dispatch's admission answer is not a supply.
template <typename Lane>
std::string nativeSupplyOf(const KernelLane<Lane>& tables, const RowDispatch& d, const RouteVerdict& admission) {
  if (d.hasProgram() && !d.storageOnly() && d.compute != DataType::UNKNOWN && tables.exprs.suppliesType(d.compute))
    return DataTypeUtils::asString(d.compute);
  return suppliedTokenOf(tables, admission);
}

// nativeSupplyOf over the registered tables (RegisteredLaneTables::nativeSupply): the one supply source the erased
// member admission hands nativeRegionAdmission, as admitDispatchRange hands it nativeSupplyOf over typed tables.
template <typename Lane>
std::string erasedNativeSupply(ErasedLaneAccessor accessor, const RowDispatch& d, const RouteVerdict& admission) {
  return nativeSupplyOf(laneTablesOf<Lane>(accessor), d, admission);
}

template <typename Lane>
LaneTableTraits erasedTraits(ErasedLaneAccessor accessor) {
  return laneTablesOf<Lane>(accessor).traits;
}

// ── addressing, over the IO's index primitives ─────────────────────────────

// The coordinates of `linear` over `shape` in `order` ('c' last axis fastest,
// 'f' first axis fastest).
template <typename IO, typename Index>
std::vector<Index> coordinatesOf(const std::vector<LongType>& shape, Index linear, char order, IO& io) {
  return layoutDecomposeLinear(shape, linear, order == 'f', io);
}

// ADR-0194: every operand extent of `d`'s SHAPE_TABLE, read into `io` as
// Index values once, at the stage's entry, so each later
// DispatchIO::inputCoordinates / outputCoordinates divides by the extents of
// the call being run rather than the plan's. An extent of 0 reads as 1: an
// empty operand has no live position, and a masked one keeps its divisor
// defined (layoutDecomposeLinear does the same with the plan's). Nothing for
// a dispatch without a table, or on a whole-space lane, which reads whole
// operands. A per-position lane without the exact scalar index bridge is
// declined at admission (ProgramCondition::READS_SHAPE_TABLE).
template <typename Lane>
void readShapeTableExtents(Lane& lane, const RowDispatch& d, DispatchIO<Lane>& io) {
  if constexpr (!LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available) {
    for (size_t state = 0; state < d.runtimeState.size(); ++state) {
      if (runtimeStateContent(d, state) != RuntimeStateContent::SHAPE_TABLE) continue;
      const int table = static_cast<int>(d.slot.inputs.size() + state);
      const RuntimeShapeTableLayout layout = RuntimeShapeTableLayout::of(d.slot, shapeTableArgumentCount(d));
      auto extentsOf = [&](ShapeTableOperandKind kind, size_t ordinal) {
        const ShapeTableOperandRef ref{kind, static_cast<int32_t>(ordinal)};
        std::vector<typename Lane::Index> extents;
        for (int32_t axis = 0; axis < layout.rank(ref); ++axis) {
          const auto word = io.read(table, {io.constant(layout.extentWord(ref, axis))});
          const auto extent = LaneIndexBridge<Lane>::index(lane, word);
          extents.push_back(io.select(io.less(extent, io.constant(1)), io.constant(1), extent));
        }
        return extents;
      };
      io.inputExtents.clear();
      io.outputExtents.clear();
      for (size_t input = 0; input < layout.inputs(); ++input)
        io.inputExtents.push_back(extentsOf(ShapeTableOperandKind::INPUT, input));
      for (size_t output = 0; output < layout.outputs(); ++output)
        io.outputExtents.push_back(extentsOf(ShapeTableOperandKind::OUTPUT, output));
      io.runtimeExtents = true;
      return;
    }
  } else {
    (void)lane;
    (void)d;
    (void)io;
  }
}

// The address space of a row fold: kept dims C-order from `row`, then the
// folded `axes` C-order from `position` (normFoldCoordinates' rule).
template <typename IO, typename Index>
std::vector<Index> foldCoordinates(const std::vector<LongType>& shape, const std::vector<int>& axes, Index row,
                                   Index position, IO& io) {
  std::vector<Index> coords(shape.size(), row);
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    const auto extent = io.constant(std::max<LongType>(1, shape[static_cast<size_t>(d)]));
    Index& linear = std::find(axes.begin(), axes.end(), d) != axes.end() ? position : row;
    coords[static_cast<size_t>(d)] = io.remainder(linear, extent);
    linear = io.divide(linear, extent);
  }
  return coords;
}

// A CHUNK past the fold's end still reads an in-range element (the fold
// geometry masks its value).
template <typename IO, typename Index>
Index clampBelow(Index at, LongType count, IO& io) {
  return io.select(io.less(at, io.constant(count)), at, io.constant(std::max<LongType>(0, count - 1)));
}

// A MATMUL operand's / output's coordinates from the product's components
// (BATCH, M, K, N), MatmulDim's rule.
template <typename IO, typename Index>
std::vector<Index> matmulCoordinates(const std::vector<MatmulDim>& dims, const std::vector<Index>& components, IO& io) {
  std::vector<Index> coords;
  coords.reserve(dims.size());
  for (const MatmulDim& dim : dims) {
    if (dim.component == MatmulDim::ZERO) {
      coords.push_back(io.constant(dim.at));
      continue;
    }
    Index value = components.at(static_cast<size_t>(dim.component));
    if (dim.divisor != 1) value = io.divide(value, io.constant(dim.divisor));
    coords.push_back(io.remainder(value, io.constant(std::max<LongType>(1, dim.extent))));
  }
  return coords;
}

inline const DeviceProfile& admissionDevice(const RowDispatch& dispatch) {
  const DeviceProfile* active = activeAdmissionDevice();
  return active != nullptr ? *active : dispatch.slot.device;
}

inline std::string memberName(const RowDispatch& dispatch) {
  if (!dispatch.slot.opName.empty()) return dispatch.slot.opName;
  return dispatch.row != nullptr ? dispatch.row->name : std::string("the op");
}

// A member's wiring inside one kernel: member input t reads inputs[t] (a
// kernel argument or an internal edge), member output k stores to
// outputs[k] (a kernel output, or -1 for an internal edge).
struct MemberWiring {
  std::vector<RangeSource> inputs;
  std::vector<int> outputs;
  int member = 0;
  // The emitting kernel stage's KernelStage::scratch, carried into a staged
  // matmul part's own emission (whose part-local stage binds none of it).
  std::vector<int> scratch;
  // Per output: the scratch sink a staged part writes (DispatchIO::outputScratch).
  std::vector<RangeSource> outputScratch;
  // ADR-0156 v3: the composite row's OWN real-output target table (this
  // level's own `outputs` before a staged part's recursive emission
  // narrows it to that part's single write target, matmulPartOf below) and
  // its own scratch-ordinal count (RowDispatch::matmulScratchTypes.size()),
  // carried through the recursion so a REDUCE-kind member part's own
  // dataSrcs (RowDispatchTemplates.h's REDUCE case, which never goes
  // through `own.inputs`/`io.read`) can still decode a real-output-encoded
  // role: once recursed into, that case's own `d` is the member part
  // itself, which has no other reference back to the row that staged it.
  std::vector<int> parentOutputTargets;
  size_t parentScratchCount = 0;
  std::vector<DataType> outputRetypes;
  int outputSliceAxis = -1;
  RangeSource outputSliceOrdinalSource;
};

inline MemberWiring slotWiring(const RowDispatch& dispatch) {
  MemberWiring wiring;
  const size_t inputs = dispatch.slot.inputs.size() + dispatch.runtimeState.size();
  for (size_t t = 0; t < inputs; ++t) wiring.inputs.push_back(RangeSource{static_cast<int>(t)});
  for (size_t k = 0; k < dispatch.slot.outputs.size(); ++k) wiring.outputs.push_back(static_cast<int>(k));
  return wiring;
}

template <typename Lane>
DispatchIO<Lane> memberIO(Lane& lane, const MemberWiring& wiring,
                          std::vector<std::vector<typename Lane::Value>>& edges) {
  DispatchIO<Lane> io{lane};
  io.inputSources = wiring.inputs;
  io.outputTargets = wiring.outputs;
  io.outputScratch = wiring.outputScratch;
  io.edges = &edges;
  io.member = wiring.member;
  io.stageScratch = wiring.scratch;
  io.outputRetypes = wiring.outputRetypes;
  io.outputSliceAxis = wiring.outputSliceAxis;
  io.outputSliceOrdinalSource = wiring.outputSliceOrdinalSource;
  return io;
}

template <typename Lane>
using HasMappedCall = HasMappedProgramCall<Lane>;

template <typename Lane>
bool mappedCall(const KernelLane<Lane>& tables, const RowDispatch& d, ResolvedProgramCall& call,
                std::string& reason) {
  // Complete region values are whole tensors, not a SIMT invocation's element.
  if (tables.mappings.empty()) return false;
  if (!tables.traits.wholeSpace) { reason = "API regions require whole-tensor lane values"; return false; }
  if (!resolveProgramMapping(d, tables.mappings, call, reason)) return false;
  // ADR-0159 §3w: a contraction epilogue no mapping serves as stated resolves as its bare contraction plus a
  // storage epilogue. On a compiled lane that pair IS the contraction-region composition the whole MATMUL route
  // already emits: the vendor's CONTRACT region (contractRegions, through the same resolver) returns the
  // accumulator, and emitContract evaluates the program epilogue on the lane's tokens and narrows once, which is
  // native's store (alpha, beta / +0, bias, activation, each at the precision native rounds it). That route
  // serves the row; the whole-row mapped call would only repeat it.
  if (!call.widening.storageEpilogue.empty()) {
    reason = "the contraction epilogue runs as the contraction-region composition (contractRegions + the program "
             "epilogue)";
    call = {};
    return false;
  }
  return true;
}

// ADR-0159 §3w: the types a mapped call's stage binds. That is the stage's own, with compute rebound to the widened
// view's (the accumulatorRegion rebinding: storage, row and scalars kept) when the call was resolved through the
// exact-widening adapter, so the lane's WIDEN tokens convert into exactly the type the vendor reads.
inline LaneTypes mappedCallLaneTypes(const RowDispatch& d, const KernelStage& stage, const ResolvedProgramCall& call) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  if (!call.widening.active || call.widening.compute == DataType::UNKNOWN) return types;
  types.compute = call.widening.compute;
  types.storageOnly = false;
  return types;
}

// Per API input / output of a whole-row mapped call: the slot operand's storage and shape (UNKNOWN for a runtime
// state input, which the adapter never widens).
inline std::vector<DataType> mappedCallOperandTypes(const RowDispatch& d, const ResolvedProgramCall& call) {
  std::vector<DataType> types;
  for (int input : call.inputs)
    types.push_back(input >= 0 && static_cast<size_t>(input) < d.slot.inputs.size()
                        ? d.slot.inputs[static_cast<size_t>(input)].type
                        : DataType::UNKNOWN);
  return types;
}
inline std::vector<DataType> mappedCallResultTypes(const RowDispatch& d, const ResolvedProgramCall& call) {
  std::vector<DataType> types;
  for (int output : call.outputs)
    types.push_back(output >= 0 && static_cast<size_t>(output) < d.slot.outputs.size()
                        ? d.slot.outputs[static_cast<size_t>(output)].type
                        : DataType::UNKNOWN);
  return types;
}
inline std::vector<std::vector<LongType>> mappedCallResultShapes(const RowDispatch& d, const ResolvedProgramCall& call) {
  std::vector<std::vector<LongType>> shapes;
  for (int output : call.outputs)
    shapes.push_back(output >= 0 && static_cast<size_t>(output) < d.slot.outputs.size()
                         ? d.slot.outputs[static_cast<size_t>(output)].shape
                         : std::vector<LongType>{});
  return shapes;
}

// The binding a mapped call runs under, as the region its conversions rebind (kernel_templates::AccumulatorRegion):
// ambient = mappedCallLaneTypes, `enter` rebinds those types at another compute (a conversion whose vendor type is
// not the call's compute), `leave` restores them.
template <typename Lane>
kernel_templates::AccumulatorRegion mappedCallRegion(Lane& lane, const RowDispatch& d, const KernelStage& stage,
                                                     const ResolvedProgramCall& call) {
  Lane* bound = &lane;
  const LaneTypes ambient = mappedCallLaneTypes(d, stage, call);
  return {[bound, ambient](DataType compute) {
            LaneTypes types = ambient;
            types.compute = compute;
            types.storageOnly = false;
            return bindLaneTypes(*bound, types);
          },
          [bound, ambient]() { return bindLaneTypes(*bound, ambient); }, ambient.compute};
}

// A whole-row (or staged part's) mapped call's admission. It binds mappedCallLaneTypes, admits the adapter's
// conversions (admitWidenedMappedCall), and leaves the lane bound to the stage's own types, as the unwidened
// admission does.
// A resolving mapping exists only on a lane with the emitMappedCall hook: KernelLane's constructor rejects mappings
// on any other Lane type at registration (ADR-0201), so mappedCall never resolves there. The discarded branch keeps
// the mapped-call admission from being instantiated for such a lane; reaching it is a broken registration invariant.
template <typename Lane>
RouteVerdict admitMappedCallStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                  const KernelStage& stage, const ResolvedProgramCall& call) {
  if constexpr (!HasMappedCall<Lane>::value) {
    THROW_EXCEPTION((std::string("admitMappedCallStage: ") + tables.tensors.laneName() +
                     " resolved an API mapping without an emitMappedCall hook; KernelLane registration must have "
                     "rejected it")
                        .c_str());
  } else {
    const LaneTypes types = mappedCallLaneTypes(d, stage, call);
    RouteVerdict why = bindLaneTypes(lane, types);
    const kernel_templates::AccumulatorRegion region = mappedCallRegion(lane, d, stage, call);
    if (why.empty())
      why = admitWidenedMappedCall(lane, tables, call, mappedCallOperandTypes(d, call), mappedCallResultTypes(d, call),
                                   &region);
    if (!call.widening.active) return why;
    const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    return !why.empty() ? why : restore;
  }
}

template <typename Lane>
bool contractRegions(const KernelLane<Lane>& tables, const RowDispatch& d,
                     std::vector<ResolvedProgramCall>& calls, std::string& reason) {
  if constexpr (!LaneWholeSpace<Lane>::value || !HasMappedCall<Lane>::value) return false;
  else return resolveContractRegions(d, tables.mappings, calls, reason);
}

// A whole MATMUL dispatch's contraction regions on the lane registered with `tables` (contractRegions): each
// region, its `mapped` flag (an API mapping resolved it), whether any resolved (contractRegions' answer) and whether
// every one did. An all-mapped call runs admitContract's admitContractProgramGraphs branch and never asks the lane's
// CONTRACT statement, so on a whole-space lane CONTRACT_STATEMENT_USED_FOR_CALL is `!allMapped`. admitStage's whole
// MATMUL branch and the conformance probe's per-call provider ask this one function.
struct WholeContractRegions {
  std::vector<ResolvedProgramCall> regions;
  std::vector<uint8_t> mapped;
  bool anyMapped = false;
  bool allMapped = false;
};

template <typename Lane>
WholeContractRegions wholeContractRegions(const KernelLane<Lane>& tables, const RowDispatch& d) {
  WholeContractRegions result;
  std::string regionReason;
  result.anyMapped = contractRegions(tables, d, result.regions, regionReason);
  for (const auto& call : result.regions) result.mapped.push_back(!call.api.empty());
  result.allMapped = result.anyMapped && std::all_of(result.regions.begin(), result.regions.end(),
                                                     [](const ResolvedProgramCall& call) { return !call.api.empty(); });
  return result;
}

// The forward-GEMM part a backward pair's, an operand list's or a staged
// program's stage runs (RowDispatch::matmulParts), or nullptr for every
// other dispatch -- including a staged program's own combine stage
// (matmulCombineOf below), whose stage.part names an index past
// matmulParts.size() instead of throwing here. A part -1 stage is the whole
// dispatch's mapped region (mappedProgramStages: an operand list's
// CONTRACT_LIST/1 call), which no single part runs.
inline const RowDispatch* matmulPartOf(const RowDispatch& d, const KernelStage& stage) {
  if (!stagesAsMatmul(d.kind) || d.matmulParts.empty() || stage.part < 0) return nullptr;
  if (static_cast<size_t>(stage.part) >= d.matmulParts.size()) return nullptr;
  return &d.matmulParts[static_cast<size_t>(stage.part)];
}

// Rebases a flattened composed part's own inner stage `innerIndex`
// (RowDispatchStages.cpp's appendPartStages) before the part's own emission
// reads its scratch through DispatchIO::scratchSlot.
// - Before: the inner stage's scratch entries are the part's local ordinals,
//   numbered from 0 as if the part were a top-level row.
// - After: each becomes the composing pool ordinal that appendPartStages bound
//   in the same place at the tail of the flattened stage's own `.scratch`
//   ([touched..., reindexed-local...]).
// The position is the entry's place in the inner stage's own list, never its
// ordinal value, which is exactly how appendPartStages built the tail. Only
// the inner stage this call emits is rebased; its sibling (the other half of a
// staged GEMM) is never read through the same call.
inline void rebaseFlattenedPartScratch(KernelStages& partStages, size_t innerIndex,
                                       const std::vector<int>& flattenedScratch) {
  std::vector<int>& inner = partStages.stages.at(innerIndex).scratch;
  if (inner.size() > flattenedScratch.size())
    THROW_EXCEPTION("a flattened part's own staged scratch is not bound by its stage");
  const size_t base = flattenedScratch.size() - inner.size();
  for (size_t k = 0; k < inner.size(); ++k) {
    if (inner[k] < 0 || static_cast<size_t>(inner[k]) >= partStages.scratch.size())
      THROW_EXCEPTION("a flattened part's own stage names no scratch of its own");
    inner[k] = flattenedScratch.at(base + k);
  }
}

// Whether a staged program's part writes plan-owned scratch instead of a real
// output: a GEMM part through MatmulAddressing::outputScratch, a REDUCE part
// through its ReduceContract::outputScratch (rebaseStagedReducePart), a part of
// any other row kind through RowDispatch::partOutputScratch (ADR-0156 4a) --
// the encodings dispatchStages' scratch accounting reads. Result 0 only: a
// multi-result part's later results name their own sinks
// (RowDispatch::partMoreResultSinks, ADR-0184 D2).
inline bool matmulPartWritesScratch(const RowDispatch& part) {
  if (part.partOutputScratch >= 0) return true;
  if (part.matmulAddressing.outputScratch >= 0) return true;
  for (const ReduceContract& r : part.reduceOutputs)
    if (r.outputScratch >= 0) return true;
  return false;
}

// How real output `output` of `d` is stored, for the held-wide question (TensorLaneTable::roundedOutputCarrier).
// CONTRACTION: a contraction's emission stores it (its accumulator is stored as laneOutputStorage, so a lane may hold
// the wide value and round it once at the island boundary; roundedOutputRejection is the proof). NARROWED: any other
// program stores it, and every other kind narrows its result to the declared storage inside the island through the
// lane's NARROW token -- the eager store's one rounding, nothing held wide. UNKNOWN: no writer is found, and the
// caller asks the proof, which fails closed. A staged program's writer is the LAST step of matmulExecutionOrder that
// stores the output, by the very rule emitMemberStage wires a step with (its matmulPartOf branch): a part that writes
// scratch (matmulPartWritesScratch) stores no real output; any other part p stores matmulAddressing.outputIndex, or
// p when that is unset; a combine stores combine.output unless it names scratch (matmulCombineWritesScratch).
enum class OutputStore : uint8_t { CONTRACTION, NARROWED, UNKNOWN };

inline OutputStore outputStoreOf(const RowDispatch& d, size_t output) {
  if (!stagesAsMatmul(d.kind)) return OutputStore::NARROWED;
  if (d.matmulParts.empty()) return d.kind == RowProgramKind::MATMUL ? OutputStore::CONTRACTION : OutputStore::UNKNOWN;
  OutputStore store = OutputStore::UNKNOWN;
  for (const int entry : matmulExecutionOrder(d)) {
    const size_t index = static_cast<size_t>(entry);
    if (index < d.matmulParts.size()) {
      const RowDispatch& part = d.matmulParts[index];
      const OutputStore partStore = !part.matmulParts.empty()              ? OutputStore::UNKNOWN
                                    : part.kind == RowProgramKind::MATMUL ? OutputStore::CONTRACTION
                                                                           : OutputStore::NARROWED;
      // Result 0 stores the part's addressed output unless it writes scratch; a multi-result part's later
      // results store the real outputs their sinks name (RowDispatch::partMoreResultSinks, ADR-0184 D2).
      if (!matmulPartWritesScratch(part)) {
        const int real =
            part.matmulAddressing.outputIndex >= 0 ? part.matmulAddressing.outputIndex : static_cast<int>(index);
        if (real == static_cast<int>(output)) store = partStore;
      }
      for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks)
        if (sink.realOutput == static_cast<int>(output)) store = partStore;
    } else if (index - d.matmulParts.size() < d.matmulCombines.size()) {
      const MatmulScratchCombine& combine = d.matmulCombines[index - d.matmulParts.size()];
      if (!matmulCombineWritesScratch(combine.output) && combine.output == static_cast<int>(output))
        store = OutputStore::NARROWED;
    }
  }
  return store;
}

// Whether staged part `part` reads its parent's real input `input`, in the numbering the part addresses it by: a part
// with partInputRoles (a row-call part of any kind) through those roles, a GEMM part rebased onto the parent's numbering
// through its operands (leftInput, rightInputs, paramInputs: the ones wholeMatmulInputs and dispatchKernelOf read), a
// REDUCE part through its data sources (rebaseStagedReducePart).
inline bool stagedPartReadsInput(const RowDispatch& part, size_t input) {
  const int role = static_cast<int>(input);
  const auto holds = [role](const std::vector<int>& roles) {
    return std::find(roles.begin(), roles.end(), role) != roles.end();
  };
  if (!part.partInputRoles.empty()) return holds(part.partInputRoles);
  if (part.kind == RowProgramKind::MATMUL) {
    const MatmulAddressing& a = part.matmulAddressing;
    return a.leftInput == role || holds(a.rightInputs) || holds(a.paramInputs);
  }
  for (const ReduceContract& r : part.reduceOutputs)
    if (holds(r.dataSrcs)) return true;
  return false;
}

// Whether `d` may read its block- or affine-quantized input `input` on this lane, decided by what actually reads it. A
// contraction reads it through its own CONTRACT, so the lane must EMIT CONTRACT over that storage (coversType). A staged
// program (MATMUL or ROW_GRAPH, stagesAsMatmul) reads it exactly where its consuming parts do: a plain GEMM part through
// its CONTRACT (the same rule), any other part through its own program over the container storage, which that part's
// own admission decides as it would for the part's own slot. A part that can read the storage is never refused because
// another part is a GEMM. An unstaged program reads it only as a plain MATMUL's CONTRACT; every other kind does not
// read quantized storage.
template <typename Lane>
bool quantizedInputAdmitted(const KernelLane<Lane>& tables, const RowDispatch& d, size_t input) {
  const SlotOperand& operand = d.slot.inputs.at(input);
  const bool contractReads = tables.tensors.mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT &&
                             tables.tensors.coversType(TensorOp::CONTRACT, operand.type, operand.quantFormat);
  if (stagesAsMatmul(d.kind) && !d.matmulParts.empty()) {
    for (const RowDispatch& part : d.matmulParts)
      if (stagedPartReadsInput(part, input) && part.kind == RowProgramKind::MATMUL && part.matmulParts.empty() &&
          !contractReads)
        return false;
    return true;
  }
  return d.kind == RowProgramKind::MATMUL && contractReads;
}

// A staged matmul program's own combine stage (RowDispatch::matmulCombines):
// the stage whose part names matmulParts.size() + its own ordinal. nullptr
// for every stage matmulPartOf already answers, and for every dispatch with
// no declared combines.
inline const MatmulScratchCombine* matmulCombineOf(const RowDispatch& d, const KernelStage& stage) {
  if (!stagesAsMatmul(d.kind) || d.matmulCombines.empty() || stage.part < 0) return nullptr;
  const size_t parts = d.matmulParts.size();
  if (static_cast<size_t>(stage.part) < parts) return nullptr;
  const size_t index = static_cast<size_t>(stage.part) - parts;
  if (index >= d.matmulCombines.size()) THROW_EXCEPTION("RowDispatch: a staged matmul stage names no combine");
  return &d.matmulCombines[index];
}

inline std::vector<MatmulWholePresentation> wholeMatmulInputs(const RowDispatch& d) {
  const auto& a = d.matmulAddressing;
  const MatmulCanonical c = matmulCanonical(a);
  std::vector<MatmulWholePresentation> result;
  result.push_back(matmulWholePresentation(a.left, c.left, c.leftComponents));
  for (const auto& dims : a.params)
    result.push_back(a.epilogueParams ? matmulWholePresentation(dims, c.output, c.outputComponents)
                                      : matmulWholePresentation(dims, c.left, c.leftComponents));
  for (const auto& dims : a.rights) result.push_back(matmulWholePresentation(dims, c.right, c.rightComponents));
  return result;
}

inline DataType wholeMatmulIndexType(const RowDispatch& d) {
  // Exact index width is a property of the shape alone: integral addressing,
  // as narrow as the extents allow, on 32-bit APIs too.
  const auto fits = [](const std::vector<LongType>& shape) {
    LongType count = 1;
    for (LongType extent : shape) {
      if (extent < 0 || (count != 0 && extent > std::numeric_limits<int32_t>::max() / count)) return false;
      count *= extent;
    }
    return true;
  };
  for (const auto& input : d.slot.inputs) if (!fits(input.shape)) return DataType::INT64;
  for (const auto& output : d.slot.outputs) if (!fits(output.shape)) return DataType::INT64;
  for (const auto& view : wholeMatmulInputs(d)) if (!fits(view.shape)) return DataType::INT64;
  return DataType::INT32;
}

inline LaneTypes indexTypes(const RowDispatch& d, const KernelStage& stage) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;  // index arithmetic, not the floating row's body
  types.compute = wholeMatmulIndexType(d);
  types.storage = types.compute;
  types.scalars.clear();
  return types;
}

template <typename Lane>
bool erasedResolveMapping(ErasedLaneAccessor accessor, const RowDispatch& dispatch,
                          ResolvedProgramCall& call, std::string& rejection) {
  return mappedCall(laneTablesOf<Lane>(accessor), dispatch, call, rejection);
}

// The scales of the one affine OFFSET that inverts the output's component
// digits (BATCH / M / N) into the canonical product's flat position: shared by
// admission (admitWholeMatmulPresentation) and the whole-space emission. Calls
// componentOutputScales (ConvolutionGemmTemplates.h) with THIS product's own BATCH-major/M/N
// strides -- byte-identical to the arithmetic this function computed directly before that helper
// was factored out (componentOutputScales is used ONLY here; conv's own M(fold)/N(channel)
// product does not share it -- ConvolutionGemmTemplates.h's own header doc). Reads
// componentOutputScales from ConvolutionGemmTemplates.h, hosted there rather than here only
// because that header is included first: RowDispatchTemplates.h:48 #includes it, textually,
// before this function is ever parsed, so the shared primitive has to live there, not here.
inline std::vector<LongType> wholeMatmulOutputScales(const MatmulAddressing& a) {
  return componentOutputScales(a.output, a.m * a.n, a.n, 1);
}

// The input bound of a whole-matmul view's index graph (exprIntegerBounds),
// one fact for admission and emission: its one input is the dense position
// over the view, [0, elements - 1], as positionIndexBounds states for a
// position program. Unbounded, an integer DIV in the index arithmetic is never
// proven within a lane's quotient carrier (ExprLaneTable::quotientsThrough),
// so OpenVINO composed every such DIV as the 32-step exact long quotient over
// whole-view constants: measured as the OpenVINO loha_matmul_bp F32 catalog
// probe's +5.3 GB cell (composeIntegerLongQuotient under wholeMatmulInput).
inline std::vector<ExprBound> wholeMatmulIndexBounds(const MatmulWholePresentation& view) {
  return {{0.0, static_cast<double>(std::max<LongType>(0, kernel_templates::elementsOf(view.shape) - 1))}};
}

// The whole presentation's view addressing of a MATMUL dispatch on the lane registered with `tables`: whether some
// whole-presented operand view is neither a direct reshape nor resolved by one of the lane's static presentation
// mappings, and whether the output view is direct (a direct reshape, or its inverse presentation resolved by a
// mapping). admitWholeMatmulPresentation asks OFFSET, TAKE, BROADCAST, NARROW and the view index graphs exactly when
// addressed(); the program-primitive table's MATMUL WHOLE entry reads the same answer as
// MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL (the conformance probe's per-call provider asks this one function too).
struct WholeMatmulViewAddressing {
  bool inputsIndirect = false;
  bool outputDirect = true;
  bool addressed() const { return inputsIndirect || !outputDirect; }
};

template <typename Lane>
WholeMatmulViewAddressing wholeMatmulViewAddressing(const KernelLane<Lane>& tables, const RowDispatch& d) {
  WholeMatmulViewAddressing result;
  const auto views = wholeMatmulInputs(d);
  std::vector<int> inputs{d.matmulAddressing.leftInput};
  inputs.insert(inputs.end(), d.matmulAddressing.paramInputs.begin(), d.matmulAddressing.paramInputs.end());
  inputs.insert(inputs.end(), d.matmulAddressing.rightInputs.begin(), d.matmulAddressing.rightInputs.end());
  for (size_t i = 0; i < views.size(); ++i) {
    std::vector<ResolvedProgramCall> calls;
    std::string reason;
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(inputs[i]));
    bool mapped = false;
    if constexpr (HasMappedCall<Lane>::value)
      mapped = resolveStaticPresentation(views[i].presentation, operand.type, operand.quantFormat,
          admissionDevice(d), tables.mappings, calls, reason);
    result.inputsIndirect = result.inputsIndirect || (!views[i].direct && !mapped);
  }
  const auto& a = d.matmulAddressing;
  const MatmulCanonical canonical = matmulCanonical(a);
  const auto outputView = matmulWholePresentation(a.output, canonical.output, canonical.outputComponents);
  result.outputDirect = outputView.direct;
  if constexpr (HasMappedCall<Lane>::value) {
    std::vector<ResolvedProgramCall> calls; std::string reason;
    const DataType outputType = d.matmul.outputType != DataType::UNKNOWN ? d.matmul.outputType : d.storage;
    const DataType outputStoredType = tables.tensors.laneOutputStorage(outputType);
    result.outputDirect = result.outputDirect || resolveStaticPresentation(inverseStaticPresentation(outputView.presentation),
        outputStoredType, QuantFormat::NONE, admissionDevice(d), tables.mappings, calls, reason);
  }
  return result;
}

template <typename Lane>
RouteVerdict admitWholeMatmulPresentation(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                         const KernelStage& stage) {
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {TensorOp::RESHAPE});
  if (!why.empty()) return why;
  const WholeMatmulViewAddressing addressing = wholeMatmulViewAddressing(tables, d);
  if (!addressing.addressed()) return "";
  const auto views = wholeMatmulInputs(d);
  const auto& a = d.matmulAddressing;
  const bool outputDirect = addressing.outputDirect;
  why = kernel_templates::requireTokens(tables.tensors, {TensorOp::OFFSET, TensorOp::TAKE, TensorOp::BROADCAST, TensorOp::NARROW});
  if (!why.empty()) return why;
  const DataType indexType = wholeMatmulIndexType(d);
  if ((indexType == DataType::INT64 && !admissionDevice(d).hasOrLegalizes(DeviceCapability::INT64)) ||
      !admissionDevice(d).computesIn(indexType))
    return "whole contraction addressing needs exact " + DataTypeUtils::asString(indexType) + " indices";
  why = bindLaneTypes(lane, indexTypes(d, stage));
  if (why.empty()) {
    for (const auto& view : views) {
      if (view.direct) continue;
      // wholeMatmulInput's flat OFFSET over the view, in the index type.
      why = kernel_templates::admitOffset(lane, tables, view.shape, kernelspec::denseOffsetScales(view.shape),
                                          0, indexType);
      const std::vector<ExprBound> indexBounds = wholeMatmulIndexBounds(view);
      if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, view.index, 1, false, &indexBounds);
      if (!why.empty()) break;
    }
  }
  // The output's inverting OFFSET (the whole-space emitMatmul branch).
  if (why.empty() && !outputDirect)
    why = kernel_templates::admitOffset(lane, tables, d.slot.outputs.at(0).shape, wholeMatmulOutputScales(a), 0,
                                        indexType);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

template <typename Lane>
typename Lane::Value wholeMatmulInput(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
    const KernelStage& stage, DispatchIO<Lane>& io, int stream, int input, const MatmulWholePresentation& view) {
  const kernel_templates::Emitter<Lane> e{lane, tables};
  if (view.direct) return e.reshape(io.read(input, {}), view.shape);
  if constexpr (HasMappedCall<Lane>::value) {
    std::vector<ResolvedProgramCall> calls; std::string reason;
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(input));
    if (resolveStaticPresentation(view.presentation, operand.type, operand.quantFormat, admissionDevice(d), tables.mappings, calls, reason)) {
      auto value = io.read(input, {});
      if (!view.presentation.steps.empty()) value = e.reshape(value, view.presentation.steps.front().inputShape);
      for (const auto& call : calls) {
        const auto values = lane.emitMappedCall(call, std::vector<typename Lane::Value>{value});
        if (values.size() != 1) THROW_EXCEPTION("static presentation mapping did not produce its one declared result");
        value = values[0];
      }
      return e.reshape(value, view.shape);
    }
  }
  DispatchIO<Lane>* pio = &io;
  lane.bindStream(stream, [pio, input](typename Lane::Index, char) { return pio->read(input, {}); });
  RouteVerdict why = bindLaneTypes(lane, indexTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  const auto position = e.narrow(e.offset(view.shape, kernelspec::denseOffsetScales(view.shape), 0),
                                 wholeMatmulIndexType(d));
  const std::vector<ExprBound> indexBounds = wholeMatmulIndexBounds(view);
  std::vector<uint8_t> boolean;
  const auto indices = e.mapAll(view.index, {position}, view.shape, boolean, &indexBounds);
  if (indices.size() != 1) THROW_EXCEPTION("whole contraction index graph did not produce its one index");
  const auto index = indices.front();
  why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  return e.take(stream, index, view.shape, d.slot.inputs.at(static_cast<size_t>(input)).type);
}

// Whether a lane declaring LaneTableTraits::guardNormalizedInt32Controls is
// handed position control `control` guard-normalized: the control's contract
// guards it (PositionProgram::controlGuardLimits: negative -- a whole side kept,
// carried as -1 -- or below the limit) and its storage is integral. INT32 then
// holds every admitted value exactly when limit - 1 <= INT32_MAX; a guard over a
// wider extent leaves the control in its storage type, since the host's clamp
// would no longer be the identity. `traits` null normalizes no control.
inline bool positionControlNormalized(const PositionProgram& p, const RowDispatch& d, size_t control,
                                      const LaneTableTraits* traits) {
  if (traits == nullptr || !traits->guardNormalizedInt32Controls) return false;
  const LongType limit = p.controlGuardLimits.at(control);
  const DataType stored = d.slot.inputs.at(static_cast<size_t>(p.controls.at(control).first)).type;
  return limit >= 0 && limit - 1 <= std::numeric_limits<int32_t>::max() && DataTypeUtils::isZ(stored);
}

// The type a lane reads position control `control` from: INT32 for a
// guard-normalized control (positionControlNormalized), else its operand's
// storage type.
inline DataType positionControlType(const PositionProgram& p, const RowDispatch& d, size_t control,
                                    const LaneTableTraits* traits) {
  return positionControlNormalized(p, d, control, traits)
             ? DataType::INT32
             : d.slot.inputs.at(static_cast<size_t>(p.controls.at(control).first)).type;
}

// Shared family routing uses the same tabled index movement for positional
// and whole-tensor lanes. OFFSET is the lane's position, never a backend's
// family-specific coordinate equation.
inline DataType positionIndexTypeOf(const PositionProgram& p, const RowDispatch& d, const LaneTableTraits* traits) {
  for (const auto& operand : d.slot.inputs)
    if (operand.elements() > std::numeric_limits<int32_t>::max()) return DataType::INT64;
  for (const auto& operand : d.slot.outputs)
    if (operand.elements() > std::numeric_limits<int32_t>::max()) return DataType::INT64;
  for (size_t control = 0; control < p.controls.size(); ++control) {
    const auto type = positionControlType(p, d, control, traits);
    if (DataTypeUtils::sizeOf(type) > 4 || type == DataType::UINT32) return DataType::INT64;
  }
  for (const auto& node : p.indices.nodes())
    if (node.op == ExprOp::CONST_F &&
        (node.f > std::numeric_limits<int32_t>::max() || node.f < std::numeric_limits<int32_t>::min()))
      return DataType::INT64;
  return DataType::INT32;
}

inline DataType positionIndexType(const PositionProgram& p, const RowDispatch& d) {
  return positionIndexTypeOf(p, d, nullptr);
}

// Lane-aware overload: a position program's indices/controls arithmetic is
// symbolic (Expr/ExprGraph nodes), so the same graph evaluates exactly under
// FLOAT32 as long as every flat position it decomposes stays below 2^24 (the
// float32 exact-integer bound). Most lanes compute index arithmetic natively
// in INT32/INT64 and must keep it there -- only a lane that declares
// `LaneTableTraits::floatOnlyIndexArithmetic` (onednn_graph: its bindTypes
// rejects any types.compute other than FLOAT32 outright) ever needs the
// FLOAT32 upgrade, and only within the exact-integer bound. This holds for
// every position-program kind that reaches here (EYE's row==col compare
// included, with nothing EYE-specific in the check itself) -- the base
// overload above already returns INT64 whenever any operand/control/constant
// is out of INT32 range, which this overload never downgrades. A control
// the lane reads guard-normalized (positionControlType) counts as INT32 here.
inline DataType positionIndexType(const PositionProgram& p, const RowDispatch& d, const LaneTableTraits& traits) {
  const DataType base = positionIndexTypeOf(p, d, &traits);
  if (base == DataType::INT32 && traits.floatOnlyIndexArithmetic &&
      kernel_templates::elementsOf(p.shape) <= (1LL << 24))
    return DataType::FLOAT32;
  return base;
}

// The index graph's input bounds (exprIntegerBounds), one fact for admission
// and emission: the flat output position, then each control's fixed element
// where its values are known. A control the lane reads guard-normalized
// (positionControlNormalized) is bounded as that lane reads it: every negative
// value is -1, and its guard keeps the rest below the limit.
inline std::vector<ExprBound> positionIndexBounds(const PositionProgram& p, const RowDispatch& d,
                                                  const LaneTableTraits* traits = nullptr) {
  std::vector<ExprBound> bounds{
      {0.0, static_cast<double>(std::max<LongType>(0, kernel_templates::elementsOf(p.shape) - 1))}};
  for (size_t index = 0; index < p.controls.size(); ++index) {
    const auto& control = p.controls[index];
    const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(control.first));
    const size_t at = static_cast<size_t>(control.second);
    const bool normalized = positionControlNormalized(p, d, index, traits);
    const auto read = [normalized](double value) { return normalized && value < 0 ? -1.0 : value; };
    if (operand.valuesKnown && at < operand.values.size())
      bounds.push_back({read(operand.values[at]), read(operand.values[at])});
    else if (operand.keyedRangeKnown)
      bounds.push_back({read(operand.keyedMin), read(operand.keyedMax)});
    else if (normalized)
      bounds.push_back({-1.0, static_cast<double>(std::max<LongType>(p.controlGuardLimits[index] - 1, -1))});
    else
      bounds.push_back({-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()});
  }
  return bounds;
}

// The real output a stage's position region stores into. A staged forward CONVOLUTION row's
// parts are its CONTRACT and epilogue program parts over its one output (dispatchStages), never
// output indices; a MAC-loop-only convolution's part, like every other kind's, names its output.
inline size_t positionOutputOf(const RowDispatch& d, const KernelStage& stage) {
  if (stage.part < 0) return 0;
  return d.kind == RowProgramKind::CONVOLUTION && !isMacOnlyConvolution(d) ? 0 : static_cast<size_t>(stage.part);
}

// The schedule a CONVOLUTION stage emits: the forward schedule, or the MAC-loop-only part
// (gradient or transposed convolution) writing the stage's output.
inline ConvolutionSchedule stageConvolutionSchedule(const RowDispatch& d, const KernelStage& stage) {
  return isMacOnlyConvolution(d) ? dispatchConvolutionSchedule(d, static_cast<int>(positionOutputOf(d, stage)))
                                 : dispatchConvolutionSchedule(d);
}

inline LaneTypes positionTypes(const RowDispatch& d, const KernelStage& stage, DataType compute,
                               bool carried = false) {
  LaneTypes types = dispatchLaneTypes(d, stage);
  types.row = nullptr;
  types.compute = compute;
  // An explicit compute is arithmetic, even over a storage-only rest state, unless the
  // caller binds a literal it only carries (positionFillCarried).
  types.storageOnly = carried;
  types.storage = d.slot.outputs.at(positionOutputOf(d, stage)).type;
  types.scalars.clear();
  return types;
}

// The compute type a non-integer FILL constant is materialized in: the central
// compute-type rule (RowDispatchSelect.cpp's bindTypes, ADR-0154 addendum) over
// the output's storage. emitPosition then NARROWs it into that storage.
inline DataType positionFillCompute(DataType output) {
  return floatAccumulatorOf(output, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

// A literal FILL at the output's own storage type moves a typed constant: no arithmetic runs, and
// its NARROW over an equal pair is the identity. The lane binds it as a storage carry
// (LaneTypes::storageOnly) when its FILL token covers that type (TensorLaneTable::coversType; no
// declaration = every type), so a lane that holds the type without computing in it (OpenVINO at
// DOUBLE: OpenVinoExprLane::bindTypes' storage-only f64 carry) emits the fill instead of supplying
// it as a native region. A lane whose FILL covers fewer types (oneDNN Graph: FLOAT32 only) keeps
// the arithmetic binding and so its own supply verdict for the others.
template <typename Lane>
bool positionFillCarried(const KernelLane<Lane>& tables, DataType output) {
  const DataType fill = positionFillCompute(output);
  return fill == output && tables.tensors.coversType(TensorOp::FILL, fill);
}

// The typed integer region of `d`'s stage (kernel_templates::PositionRegion): positionTypes at INT64,
// rebound to the requested integer compute (indexRegionTypes), to enter -- a needsReducePosition pass
// folds its carrier in INT64 -- and the stage's own dispatchLaneTypes to leave.
template <typename Lane>
kernel_templates::PositionRegion positionRegion(Lane& lane, const RowDispatch& d, const KernelStage& stage) {
  Lane* bound = &lane;
  const LaneTypes carrier = positionTypes(d, stage, DataType::INT64);
  const LaneTypes ambient = dispatchLaneTypes(d, stage);
  return {[bound, carrier](DataType type) { return bindLaneTypes(*bound, indexRegionTypes(carrier, type)); },
          [bound, ambient]() { return bindLaneTypes(*bound, ambient); }};
}

// The region a pass of `d`'s stage accumulating apart from the row's compute type runs in
// (kernel_templates::AccumulatorRegion): the stage's own types with compute rebound -- storage, row
// and scalars kept, so the pass's finalize reads the row's parameters and rounds to its storage --
// and the stage's own dispatchLaneTypes to leave.
template <typename Lane>
kernel_templates::AccumulatorRegion accumulatorRegion(Lane& lane, const RowDispatch& d, const KernelStage& stage) {
  Lane* bound = &lane;
  const LaneTypes ambient = dispatchLaneTypes(d, stage);
  return {[bound, ambient](DataType compute) {
            LaneTypes types = ambient;
            types.compute = compute;
            types.storageOnly = false;
            return bindLaneTypes(*bound, types);
          },
          [bound, ambient]() { return bindLaneTypes(*bound, ambient); }, ambient.compute};
}

template <typename Lane>
RouteVerdict admitPosition(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                          const KernelStage& stage) {
  const auto p = positionProgramOf(d, static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
  if (!p.supported()) return p.reason;
  // The program-primitive table states the tokens of every position kind (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp
  // PP_POSITION_KIND): OFFSET, BROADCAST and NARROW, plus TAKE / SELECT / FILL / WIDEN by the program's reads,
  // controls, movement, fill and body. The answer is the dispatch's (the union over its output stages), so a token
  // another output's program needs is asked at every stage; admission needs every stage (admitSlot), so the outcome
  // is the same as asking each at its own stage. A failing token leaves `why` set and falls through exactly as these
  // checks always have: every later step is gated on why.empty(), and the lane's types are restored at the end.
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("position program admission: the program-primitive table states no answer for this dispatch");
  RouteVerdict why;
  for (TensorOp op : answer.tokens) {
    why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) break;
  }
  // emitPosition FILLs a non-integer constant in positionFillCompute of the
  // output's type, so the lane must hold that binding.
  if (why.empty() && p.movement && p.fill.kind == LayoutFill::Kind::CONSTANT && !p.fill.integer) {
    const DataType fillOutput = d.slot.outputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part)).type;
    why = bindLaneTypes(lane, positionTypes(d, stage, positionFillCompute(fillOutput),
                                            positionFillCarried(tables, fillOutput)));
  }
  for (const auto& read : p.reads) {
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(read.input));
    if (why.empty() && !tables.tensors.coversType(TensorOp::TAKE, operand.type, operand.quantFormat))
      why = "position TAKE does not translate the source storage/quantization";
  }
  // A control the lane reads guard-normalized is TAKEn from the INT32 operand the
  // backend fills with it (positionControlType), never from its storage.
  for (size_t at = 0; at < p.controls.size(); ++at) {
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(p.controls[at].first));
    const DataType read = positionControlType(p, d, at, &tables.traits);
    const QuantFormat format = read == operand.type ? operand.quantFormat : QuantFormat::NONE;
    if (why.empty() && !tables.tensors.coversType(TensorOp::TAKE, read, format))
      why = "position control TAKE does not translate its exact storage";
  }
  // emitPosition TAKEs each body control in its own storage, NARROWs it to the
  // type the op reads it as, then WIDENs it from there into the body's compute.
  for (const auto& control : p.bodyControls) {
    const auto& operand = d.slot.inputs.at(static_cast<size_t>(control.input));
    if (why.empty() && !tables.tensors.coversType(TensorOp::TAKE, operand.type, operand.quantFormat))
      why = "position body control TAKE does not translate its exact storage";
    if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::NARROW, operand.type, control.readAs);
    if (why.empty() && !tables.tensors.coversType(TensorOp::WIDEN, control.readAs))
      why = tables.tensors.uncoveredConversion(TensorOp::WIDEN, control.readAs);
  }
  const auto indexType = positionIndexType(p, d, tables.traits);
  // emitPosition's NARROWs, as the lane's conversion pairs: each control into
  // the index type, each movement read and operand fill into the output's.
  const DataType positionOutput = d.slot.outputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part)).type;
  for (size_t at = 0; at < p.controls.size(); ++at)
    if (why.empty())
      why = tables.tensors.conversionRejection(TensorOp::NARROW, positionControlType(p, d, at, &tables.traits),
                                               indexType);
  for (const auto& read : p.reads)
    if (why.empty() && p.movement)
      why = tables.tensors.conversionRejection(TensorOp::NARROW,
                                               d.slot.inputs.at(static_cast<size_t>(read.input)).type, positionOutput);
  if (why.empty() && p.movement && p.fill.kind == LayoutFill::Kind::OPERAND)
    why = tables.tensors.conversionRejection(TensorOp::NARROW,
                                             d.slot.inputs.at(static_cast<size_t>(p.fill.input)).type, positionOutput);
  if (why.empty() && p.movement && p.fill.kind == LayoutFill::Kind::CONSTANT && p.fill.integer)
    why = tables.tensors.conversionRejection(TensorOp::NARROW, indexType, positionOutput);
  // A non-integer constant FILLs in positionFillCompute, then NARROWs into the
  // output's storage, so it shares the reads' storage type at SELECT.
  if (why.empty() && p.movement && p.fill.kind == LayoutFill::Kind::CONSTANT && !p.fill.integer)
    why = tables.tensors.conversionRejection(TensorOp::NARROW, positionFillCompute(positionOutput), positionOutput);
  if (why.empty() && !p.movement && !p.body.empty())
    why = tables.tensors.conversionRejection(TensorOp::NARROW, indexType, p.compute);
  // emitPosition WIDENs that storage p.compute value into the body's compute; conversionRejection
  // admits an equal pair unread, so the lane's WIDEN source coverage is asked here.
  if (why.empty() && !p.movement && !p.body.empty()) {
    why = tables.tensors.legality(TensorOp::WIDEN);
    if (why.empty() && !tables.tensors.coversType(TensorOp::WIDEN, p.compute))
      why = tables.tensors.uncoveredConversion(TensorOp::WIDEN, p.compute);
  }
  if (why.empty() && !p.movement)
    why = tables.tensors.conversionRejection(TensorOp::NARROW, p.body.empty() ? indexType : p.compute, positionOutput);
  if (why.empty()) why = bindLaneTypes(lane, positionTypes(d, stage, indexType));
  // emitPosition's OFFSETs, in the index type it binds for them: the flat
  // position over p.shape, each control's fixed position, the fill operand's.
  if (why.empty())
    why = kernel_templates::admitOffset(lane, tables, p.shape, kernelspec::denseOffsetScales(p.shape), 0,
                                        indexType);
  for (const auto& control : p.controls)
    if (why.empty()) why = kernel_templates::admitOffset(lane, tables, {}, {}, control.second, indexType);
  for (const auto& control : p.bodyControls)
    if (why.empty()) why = kernel_templates::admitOffset(lane, tables, {}, {}, control.element, indexType);
  if (why.empty() && p.movement && p.fill.kind == LayoutFill::Kind::OPERAND)
    why = kernel_templates::admitOffset(lane, tables, {}, {}, 0, indexType);
  const std::vector<ExprBound> indexBounds = positionIndexBounds(p, d, &tables.traits);
  if (why.empty())
    why = kernel_templates::admitGraph(lane, tables.exprs, p.indices, 1 + p.controls.size(), false, &indexBounds);
  if (why.empty() && !p.body.empty()) {
    why = bindLaneTypes(lane, positionTypes(d, stage, p.compute));
    if (why.empty()) why = kernel_templates::admitGraph(lane, tables.exprs, p.body, 1 + p.bodyControls.size());
  }
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return !why.empty() ? why : restore;
}

// One guarded control's kernel status record claim (PositionProgram::refusals). Only a dispatch that claims the record
// carries refusals, only a DEVICE-memory lane's dispatch claims it (dispatchRecordsKernelStatus), and every DEVICE lane
// implements the statement (the catalog gate's KERNEL_STATUS_GAP), so reaching the throw is a registration defect the
// gate already reports.
template <typename Lane>
void recordPositionRefusal(const kernel_templates::Emitter<Lane>& e, const PositionRefusal& refusal,
                           const std::vector<typename Lane::Value>& indices) {
  if constexpr (LaneKernelStatus<Lane>::available) {
    if (e.enter) e.enter();
    e.lane.recordKernelStatus(indices.at(static_cast<size_t>(refusal.refuse)), refusal.code,
                              indices.at(static_cast<size_t>(refusal.position)),
                              indices.at(static_cast<size_t>(refusal.limit)));
  } else {
    THROW_EXCEPTION("position program: a lane without recordKernelStatus reached a guarded control on device memory "
                    "(KERNEL_STATUS_GAP)");
  }
}

template <typename Lane>
typename Lane::Value emitPosition(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                   const KernelStage& stage, DispatchIO<Lane>& io) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  // This position program realizes PERMUTE/RESHAPE through the lower-level
  // OFFSET/TAKE/BROADCAST gather below, never through Emitter::permute/
  // reshape's own apply() dispatch -- so nothing else here ever tags the
  // semantic op this whole function exists to fulfill.
  if (d.row != nullptr) {
    if (d.row->layoutExpansion == LayoutExpansion::PERMUTE) noteEmittedTensorOp(tensorOpName(TensorOp::PERMUTE), true);
    else if (d.row->layoutExpansion == LayoutExpansion::RESHAPE) noteEmittedTensorOp(tensorOpName(TensorOp::RESHAPE), true);
  }
  const auto p = positionProgramOf(d, static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
  const auto indexType = positionIndexType(p, d, tables.traits);
  const auto outputType = d.slot.outputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part)).type;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  auto bind = [&](DataType compute, bool carried = false) {
    const RouteVerdict why = bindLaneTypes(lane, positionTypes(d, stage, compute, carried));
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  };
  DispatchIO<Lane>* pio = &io;
  for (size_t input = 0; input < d.slot.inputs.size(); ++input) {
    const auto shape = d.slot.inputs[input].shape;
    lane.bindStream(static_cast<int>(input), [pio, input, shape](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(static_cast<int>(input), {});
      else return pio->read(static_cast<int>(input), coordinatesOf(shape, at, order, *pio));
    });
  }
  bind(indexType);
  std::vector<Value> inputs{e.offset(p.shape, kernelspec::denseOffsetScales(p.shape), 0)};
  for (size_t index = 0; index < p.controls.size(); ++index) {
    const auto& control = p.controls[index];
    const auto type = positionControlType(p, d, index, &tables.traits);
    const Value at = e.offset({}, {}, control.second);
    const Value raw = e.take(control.first, at, {}, type);
    inputs.push_back(e.narrow(raw, indexType, type));
  }
  // Each body control, TAKEn at its fixed element in its own storage and
  // NARROWed to the type the op reads it as; WIDENed into the body's compute
  // once the body's types are bound.
  std::vector<Value> bodyControls;
  for (const auto& control : p.bodyControls) {
    const auto type = d.slot.inputs.at(static_cast<size_t>(control.input)).type;
    const Value raw = e.take(control.input, e.offset({}, {}, control.element), {}, type);
    bodyControls.push_back(e.narrow(raw, control.readAs, type));
  }
  std::vector<uint8_t> boolean;
  const std::vector<ExprBound> indexBounds = positionIndexBounds(p, d, &tables.traits);
  const auto indices = e.mapAll(p.indices, inputs, p.shape, boolean, &indexBounds);
  // The guarded controls' kernel status record, in the contract's check order (PositionRefusal): the band is still
  // written as given, as the native kernel writes it; the record turns a refused bound into a refusal.
  for (const auto& refusal : p.refusals) recordPositionRefusal(e, refusal, indices);
  Value result;
  if (p.movement) {
    bool hasResult = false;
    if (p.fill.kind == LayoutFill::Kind::OPERAND) {
      const auto type = d.slot.inputs.at(static_cast<size_t>(p.fill.input)).type;
      result = e.take(p.fill.input, e.offset({}, {}, 0), p.shape, type);
      if (type != outputType) result = e.narrow(result, outputType, type);
      hasResult = true;
    } else if (p.fill.kind == LayoutFill::Kind::CONSTANT) {
      if (p.fill.integer) result = e.narrow(indices.at(static_cast<size_t>(p.fillValue)), outputType, indexType);
      else {
        // FILL is in the compute type; every source read below is a TAKE in
        // its storage NARROWed to the output's, and SELECT takes one type.
        const DataType fillCompute = positionFillCompute(outputType);
        // Bound as admitPosition bound it (positionFillCarried).
        bind(fillCompute, positionFillCarried(tables, outputType));
        result = e.narrow(e.fill(p.shape, p.fill.constant), outputType, fillCompute);
        bind(indexType);
      }
      hasResult = true;
    }
    // Source ranges partition the output. The last source is the default
    // when there is no fill; no manufactured zero/undefined value is used.
    for (auto read = p.reads.rbegin(); read != p.reads.rend(); ++read) {
      const auto type = d.slot.inputs.at(static_cast<size_t>(read->input)).type;
      Value value = e.take(read->input, indices.at(static_cast<size_t>(read->address)), p.shape, type);
      if (type != outputType) value = e.narrow(value, outputType, type);
      if (!hasResult || read->owns < 0) result = value;
      else result = e.select(indices.at(static_cast<size_t>(read->owns)), value, result);
      hasResult = true;
    }
    if (!hasResult) { // A genuinely empty output has no source reads or stores.
      THROW_EXCEPTION("empty movement program must not be emitted as nonempty work");
    }
  } else {
    result = indices.at(0);
    DataType from = indexType;
    if (!p.body.empty()) {
      // NARROW ends in storage p.compute; the body reads a compute value, and a storage value
      // enters compute only through WIDEN (the integral carrier on a lane that computes on one).
      result = e.narrow(result, p.compute, indexType);
      bind(p.compute);
      result = e.widen(result, p.compute);
      std::vector<Value> bodyInputs{result};
      for (size_t k = 0; k < bodyControls.size(); ++k)
        bodyInputs.push_back(e.widen(bodyControls[k], p.bodyControls[k].readAs));
      result = e.map(p.body, bodyInputs, p.shape);
      from = p.compute;
    }
    result = e.narrow(result, outputType, from);
  }
  result = e.broadcast(result, p.shape);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
  return result;
}

// ── the graph uses of one CONVOLUTION stage (convolutionGraphUses) ─────────
//
// Every expression-graph (and OFFSET) ask the admission of a convolution stage makes, in ask
// order, with the typed region it is made in -- the three per-stage regions of
// admitScheduledConvolution (positionTypes(d, stage, INT64 / s.accumulator / s.epilogue)), or
// admitColumns' two (INT64 / p.accumulator). admitColumns and admitScheduledConvolution walk
// this list (admitConvolutionUses) and emitColumns / emitScheduledConvolution build their
// region emitters over it (TypedRegionEmitter::asked): a graph an emitter maps that the list does
// not state in that region's type, over that INPUT count, is a defect (THROW). The list is a function
// of the dispatch and the stage alone.
//   GRAPH  `graph` over `inputs` INPUTs, asked in `type` (region INDEX = INT64, ACCUMULATOR, EPILOGUE).
//   OFFSET `shape` / `scales` (denseOffsetScales(shape)) with a zero base, in `type` (INT64).
//   GEMM   the groups==1 GEMM trial, asked after the typed regions are restored
//          (admitScheduledConvolution): admitConvolutionGemm's admitStreamedContract over
//          convolutionGemmProgram() (numParams 0, left shape {rounds}, axis 0) with the order
//          contractOrderFor(rounds, expand, traits, requested) whose `signatures` are `requested`
//          (the one tuple of convolutionGemmContractSignature). Its graph asks are admitStreamedContract's;
//          its one lane-dependent input is `expand` (convolutionGemmExpands). Present only when a GEMM
//          presentation exists (`requested` non-empty); the dispatch-only declines (groups != 1, a
//          mac-only gradient) leave it out. `verdict` is the stage the order is resolved on.
enum class ConvolutionUseKind : uint8_t { GRAPH, OFFSET, GEMM };
enum class ConvolutionUseRegion : uint8_t { INDEX, ACCUMULATOR, EPILOGUE };

struct ConvolutionGraphUse {
  ConvolutionUseKind kind = ConvolutionUseKind::GRAPH;
  ConvolutionUseRegion region = ConvolutionUseRegion::INDEX;
  DataType type = DataType::UNKNOWN;
  ExprGraph graph;
  int inputs = 0;
  std::vector<LongType> shape;
  std::vector<LongType> scales;
  KernelStage verdict;
  std::vector<ContractSignature> requested;
  LongType rounds = 0;
  const char* what = "";
};

// A convolution stage's uses, or the reason its admission declines before any ask.
struct ConvolutionStageUses {
  std::string rejection;
  std::vector<ConvolutionGraphUse> uses;
};

// Structural equality of two expression graphs: the same root and every output, and, node by node, the same op,
// children, literal, input ordinal and node policy. A node's aux-table entry is compared by content, not by its
// ordinal: a BOUNDED_LOOP's body (cap, initial values, and the body graph itself, recursively), an INPUT_GATHER's
// gather (input ordinal and axis values), and a LOOP_CARRIED leaf's declared booleanness.
inline bool sameGraphStructure(const ExprGraph& a, const ExprGraph& b) {
  if (a.rootIndex() != b.rootIndex() || a.outputCount() != b.outputCount() || a.nodes().size() != b.nodes().size())
    return false;
  for (int32_t k = 1; k < a.outputCount(); ++k)
    if (a.outputIndex(k) != b.outputIndex(k)) return false;
  for (size_t i = 0; i < a.nodes().size(); ++i) {
    const ExprNode& x = a.nodes()[i];
    const ExprNode& y = b.nodes()[i];
    const bool sameLiteral = x.f == y.f || (x.f != x.f && y.f != y.f);
    if (x.op != y.op || x.a != y.a || x.b != y.b || x.c != y.c || !sameLiteral || x.index != y.index ||
        x.computeType != y.computeType || x.noContraction != y.noContraction ||
        x.positionCarrierConst != y.positionCarrierConst || x.computeCastConst != y.computeCastConst)
      return false;
    const int32_t node = static_cast<int32_t>(i);
    if (x.op == ExprOp::BOUNDED_LOOP) {
      const ExprLoopBody& left = a.loopBody(node);
      const ExprLoopBody& right = b.loopBody(node);
      if (left.cap != right.cap || left.initialValues != right.initialValues ||
          !sameGraphStructure(left.body, right.body))
        return false;
    } else if (x.op == ExprOp::INPUT_GATHER) {
      const ExprGather& left = a.gatherInfo(node);
      const ExprGather& right = b.gatherInfo(node);
      if (left.inputOrdinal != right.inputOrdinal || left.axisValues != right.axisValues) return false;
    } else if (x.op == ExprOp::LOOP_CARRIED) {
      if (a.loopCarriedIsBoolean(x.index) != b.loopCarriedIsBoolean(x.index)) return false;
    }
  }
  return true;
}

// The groups==1 GEMM's one CONTRACT tuple when the output shape has a GEMM presentation at all, else
// none: a presentation exists when the row's shape lets one orientation reshape its 2-D CONTRACT result
// back without a cross-axis permute, or when `verdict` is the staged two-part program dispatchStages
// already built for it (`verdict.scratch` non-empty -- the CONTRACT's own dense tile is then never
// reshaped into `shape`). Only an invalid channel axis still means none. Dispatch-only.
inline std::vector<ContractSignature> convolutionGemmRequestedOf(const ConvolutionSchedule& s,
                                                                 const KernelStage& verdict,
                                                                 const std::vector<LongType>& shape) {
  std::vector<ContractSignature> requested;
  if (convolutionGemmOrientationRejection(s, shape).empty() || !verdict.scratch.empty())
    requested.push_back(convolutionGemmContractSignature(s, convolutionGemmTilingOf(s, shape)));
  return requested;
}

// The im2col / col2im column program's uses, in admitColumns' ask order: the flat OFFSET over the
// output in INT64, the address graph, and (col2im's fold) the accumulate graph in p.accumulator.
inline ConvolutionStageUses convolutionColumnUses(const RowDispatch& d, const ConvolutionColumnProgram& p) {
  ConvolutionStageUses plan;
  if (!p.ok()) {
    plan.rejection = p.rejection;
    return plan;
  }
  const std::vector<LongType>& shape = d.slot.outputs.at(0).shape;
  ConvolutionGraphUse offset;
  offset.kind = ConvolutionUseKind::OFFSET;
  offset.region = ConvolutionUseRegion::INDEX;
  offset.type = DataType::INT64;
  offset.shape = shape;
  offset.scales = kernelspec::denseOffsetScales(shape);
  offset.what = "column output offset";
  plan.uses.push_back(std::move(offset));
  const auto graph = [&plan](ConvolutionUseRegion region, DataType type, const ExprGraph& g, int inputs,
                             const char* what) {
    ConvolutionGraphUse use;
    use.region = region;
    use.type = type;
    use.graph = g;
    use.inputs = inputs;
    use.what = what;
    plan.uses.push_back(std::move(use));
  };
  graph(ConvolutionUseRegion::INDEX, DataType::INT64, p.address, 2, "column address");
  if (p.reverse) graph(ConvolutionUseRegion::ACCUMULATOR, p.accumulator, p.add, 2, "column accumulate");
  return plan;
}

// A carried-input (temporal) convolution stage's uses over its schedule `s` (ConvolutionCarry != NONE), in
// emitCarriedConvolution's walk: the flat OFFSET over the written output in INT64; the INDEX graphs -- the data
// gather, the history gather (a wired history), and an OUTPUT fold's weight and bias addresses; the ACCUMULATOR
// fold (OUTPUT only: STATE and PREFIX fold nothing); the EPILOGUE bias add and activation. No GEMM trial: a
// carried schedule is its MAC loop alone (macOnly).
inline ConvolutionStageUses convolutionCarriedUses(const RowDispatch& d, const ConvolutionSchedule& s) {
  ConvolutionStageUses plan;
  if (!s.ok()) {
    plan.rejection = s.rejection;
    return plan;
  }
  const std::vector<LongType>& shape = d.slot.outputs.at(static_cast<size_t>(s.output)).shape;
  ConvolutionGraphUse offset;
  offset.kind = ConvolutionUseKind::OFFSET;
  offset.region = ConvolutionUseRegion::INDEX;
  offset.type = DataType::INT64;
  offset.shape = shape;
  offset.scales = kernelspec::denseOffsetScales(shape);
  offset.what = "carried convolution output offset";
  plan.uses.push_back(std::move(offset));
  const auto graph = [&plan](ConvolutionUseRegion region, DataType type, const ExprGraph& g, int inputs,
                             const char* what) {
    ConvolutionGraphUse use;
    use.region = region;
    use.type = type;
    use.graph = g;
    use.inputs = inputs;
    use.what = what;
    plan.uses.push_back(std::move(use));
  };
  graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.inputAddress, 2, "inputAddress");
  if (s.historyOperand >= 0) graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.historyAddress, 2, "historyAddress");
  if (s.weighted) graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.weightAddress, 2, "weightAddress");
  if (s.hasBias) graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.biasAddress, 1, "biasAddress");
  if (s.carry == ConvolutionCarry::OUTPUT) graph(ConvolutionUseRegion::ACCUMULATOR, s.accumulator, s.fold, 3, "fold");
  if (s.hasBias) graph(ConvolutionUseRegion::EPILOGUE, s.epilogue, s.add, 2, "bias add");
  if (s.activated()) graph(ConvolutionUseRegion::EPILOGUE, s.epilogue, s.activation, 1, "activation");
  return plan;
}

// A scheduled convolution stage's uses over its schedule `s` (stageConvolutionSchedule), in
// admitScheduledConvolution's ask order. INDEX region: the flat OFFSET over the schedule's output, the
// input address, the weight address (weighted), the bias address (bias), and a staged CONTRACT part's
// tile-to-output and scratch addressing. ACCUMULATOR region: the fold, the zero-point shift, the add
// (a zero-point weight sum or a segmented fold's column gather), the zero-point correction. EPILOGUE
// region: the bias add. Then the groups==1 GEMM trial.
inline ConvolutionStageUses convolutionScheduleUses(const RowDispatch& d, const KernelStage& stage,
                                                    const ConvolutionSchedule& s) {
  if (s.carry != ConvolutionCarry::NONE) return convolutionCarriedUses(d, s);
  ConvolutionStageUses plan;
  if (!s.ok()) {
    plan.rejection = s.rejection;
    return plan;
  }
  const std::vector<LongType>& shape = d.slot.outputs.at(static_cast<size_t>(s.output)).shape;
  ConvolutionGraphUse offset;
  offset.kind = ConvolutionUseKind::OFFSET;
  offset.region = ConvolutionUseRegion::INDEX;
  offset.type = DataType::INT64;
  offset.shape = shape;
  offset.scales = kernelspec::denseOffsetScales(shape);
  offset.what = "convolution output offset";
  plan.uses.push_back(std::move(offset));
  const auto graph = [&plan](ConvolutionUseRegion region, DataType type, const ExprGraph& g, int inputs,
                             const char* what) {
    ConvolutionGraphUse use;
    use.region = region;
    use.type = type;
    use.graph = g;
    use.inputs = inputs;
    use.what = what;
    plan.uses.push_back(std::move(use));
  };
  graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.inputAddress, 2, "inputAddress");
  if (s.weighted) graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.weightAddress, 2, "weightAddress");
  if (s.hasBias) graph(ConvolutionUseRegion::INDEX, DataType::INT64, s.biasAddress, 1, "biasAddress");
  // A staged (case (c)) CONTRACT part's own tile-to-output and scratch addressing.
  if (!stage.scratch.empty() && stage.part == 0) {
    const ConvolutionGemmStagedAddressing staged =
        convolutionGemmStagedAddressingOf(s, d.slot.outputs.at(0).shape);
    graph(ConvolutionUseRegion::INDEX, DataType::INT64, staged.tileM, 1, "staged tileM");
    graph(ConvolutionUseRegion::INDEX, DataType::INT64, staged.tileN, 1, "staged tileN");
    graph(ConvolutionUseRegion::INDEX, DataType::INT64, staged.scratch, 2, "staged scratch");
  }
  graph(ConvolutionUseRegion::ACCUMULATOR, s.accumulator, s.fold, 3, "fold");
  if (s.zeroPointShift) graph(ConvolutionUseRegion::ACCUMULATOR, s.accumulator, s.shift, 1, "zero-point shift");
  // The weight sum of a zero-point shift, or the gather of a segmented fold's columns.
  if (s.zeroPointShift || s.segment > 0) graph(ConvolutionUseRegion::ACCUMULATOR, s.accumulator, s.add, 2, "add");
  if (s.zeroPointShift) graph(ConvolutionUseRegion::ACCUMULATOR, s.accumulator, s.correction, 2, "correction");
  if (s.hasBias) graph(ConvolutionUseRegion::EPILOGUE, s.epilogue, s.add, 2, "bias add");
  // The groups==1 GEMM trial (a gradient's MAC loop is its only schedule; a depthwise geometry is no
  // one tile).
  if (!s.macOnly && s.groups == 1) {
    const std::vector<LongType>& outputShape = d.slot.outputs.at(0).shape;
    ConvolutionGraphUse gemm;
    gemm.kind = ConvolutionUseKind::GEMM;
    gemm.region = ConvolutionUseRegion::ACCUMULATOR;
    gemm.type = s.accumulator;
    gemm.verdict = convolutionGemmVerdictStageOf(s, outputShape, stage);
    gemm.requested = convolutionGemmRequestedOf(s, gemm.verdict, outputShape);
    gemm.rounds = s.rounds;
    gemm.what = "groups==1 GEMM trial";
    if (!gemm.requested.empty()) plan.uses.push_back(std::move(gemm));
  }
  return plan;
}

// The uses of a CONVOLUTION stage's admission (admitStage's two convolution branches).
inline ConvolutionStageUses convolutionGraphUses(const RowDispatch& d, const KernelStage& stage) {
  if (isColumnConvolution(d)) return convolutionColumnUses(d, dispatchColumnProgram(d));
  return convolutionScheduleUses(d, stage, stageConvolutionSchedule(d, stage));
}

// The ContractOrder a GEMM use's trial asks admitStreamedContract with, given the one lane fact `expand`
// (convolutionGemmExpands; CONTRACT_EXPANDED_FOR_CALL) and the lane's traits (the tile only): the order
// convolutionGemmContractOrder resolves, with the tuple admitConvolutionGemm then appends.
inline ContractOrder convolutionGemmUseOrder(const ConvolutionGraphUse& gemm, bool expand,
                                             const LaneTableTraits& traits) {
  ContractOrder order = kernelspec::contractOrderFor(gemm.rounds, expand, traits, gemm.requested);
  order.signatures = gemm.requested;
  return order;
}

// Rebind a typed region at its primitive boundary. Index and accumulation
// regions share the lane but never accidentally share a compute dtype.
// This adapter is reusable by any multi-type family template.
// `asked`, when `checkAsked` is set, is the stage's convolutionGraphUses: every graph this region
// maps must be one it states in this region's compute type over that INPUT count, so emission maps
// nothing its admission did not ask (ADR-0141 "admission == build"). Other families leave it unset.
template <typename Lane>
struct TypedRegionEmitter {
  using Value = typename Lane::Value;
  Lane& lane;
  const KernelLane<Lane>& tables;
  LaneTypes types;
  std::vector<ConvolutionGraphUse> asked = {};
  bool checkAsked = false;
  void requireAsked(const ExprGraph& graph, size_t inputs) const {
    if (!checkAsked) return;
    for (const ConvolutionGraphUse& use : asked)
      if (use.kind == ConvolutionUseKind::GRAPH && use.type == types.compute &&
          use.inputs == static_cast<int>(inputs) && sameGraphStructure(use.graph, graph))
        return;
    const std::string message = "RowDispatch: a convolution graph over " + std::to_string(inputs) + " inputs in " +
                                DataTypeUtils::asString(types.compute) +
                                " reached emission that convolutionGraphUses does not state";
    THROW_EXCEPTION(message.c_str());
  }
  kernel_templates::Emitter<Lane> emitter() const {
    const auto why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    return {lane, tables};
  }
  Value fill(const std::vector<LongType>& shape, double v) { return emitter().fill(shape, v); }
  Value narrow(const Value& v, DataType type) { return emitter().narrow(v, type); }
  Value widen(const Value& v, DataType type) { return emitter().widen(v, type); }
  Value broadcast(const Value& v, const std::vector<LongType>& shape) { return emitter().broadcast(v, shape); }
  Value reshape(const Value& v, const std::vector<LongType>& shape) { return emitter().reshape(v, shape); }
  Value select(const Value& mask, const Value& a, const Value& b) { return emitter().select(mask, a, b); }
  Value below(const std::vector<LongType>& shape, LongType bound) { return emitter().below(shape, bound); }
  Value positions(const kernel_templates::Affine<Value>& start, const std::vector<LongType>& shape) {
    return emitter().positions(start, shape);
  }
  Value take(int stream, const Value& at, const std::vector<LongType>& shape, DataType type) {
    return emitter().take(stream, at, shape, type);
  }
  Value map(const ExprGraph& graph, std::vector<Value> inputs, const std::vector<LongType>& shape) {
    requireAsked(graph, inputs.size());
    return emitter().map(graph, std::move(inputs), shape);
  }
  std::vector<Value> mapAll(const ExprGraph& graph, std::vector<Value> inputs,
      const std::vector<LongType>& shape, std::vector<uint8_t>& boolean) {
    requireAsked(graph, inputs.size());
    return emitter().mapAll(graph, std::move(inputs), shape, boolean);
  }
  std::vector<Value> loop(LongType count, std::vector<Value> initial,
                          const typename TensorTokenArgs<Value>::Body& body) {
    return emitter().loop(count, std::move(initial),
        [&](const std::vector<Value>& carried, const Value& round) {
          auto values = body(carried, round);
          emitter();  // restore this region's type after nested typed regions
          return values;
        });
  }
  // ADR-0194: the same LOOP over a run-time [1] trip count (Emitter::loopRuntime).
  std::vector<Value> loopRuntime(const Value& rounds, std::vector<Value> initial,
                                 const typename TensorTokenArgs<Value>::Body& body) {
    return emitter().loopRuntime(rounds, std::move(initial),
        [&](const std::vector<Value>& carried, const Value& round) {
          auto values = body(carried, round);
          emitter();  // restore this region's type after nested typed regions
          return values;
        });
  }
};

// Admits a convolution stage's asks (convolutionGraphUses) in their order, each in its typed region:
// the lane is bound to a region's types when the walk first reaches it, an OFFSET is admitted over its
// space in INT64, a graph over its INPUT count, and the first refusal (`why`, which may already hold the
// token verdict) stops the walk. The GEMM trial is not one of these asks: admitScheduledConvolution
// makes it after the typed regions are restored.
template <typename Lane>
RouteVerdict admitConvolutionUses(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                  const KernelStage& stage, const std::vector<ConvolutionGraphUse>& uses,
                                  RouteVerdict why) {
  bool bound = false;
  ConvolutionUseRegion region = ConvolutionUseRegion::INDEX;
  for (const ConvolutionGraphUse& use : uses) {
    if (!why.empty()) break;
    if (use.kind == ConvolutionUseKind::GEMM) continue;
    if (!bound || use.region != region) {
      bound = true;
      region = use.region;
      why = bindLaneTypes(lane, positionTypes(d, stage, use.type));
      if (!why.empty()) break;
    }
    if (use.kind == ConvolutionUseKind::OFFSET)
      why = kernel_templates::admitOffset(lane, tables, use.shape, use.scales, 0, use.type);
    else
      why = kernel_templates::admitGraph(lane, tables.exprs, use.graph, use.inputs);
  }
  return why;
}

template <typename Lane>
RouteVerdict admitColumns(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                         const KernelStage& stage) {
  const auto p = dispatchColumnProgram(d);
  if (!p.ok()) return p.rejection;
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors,
      {TensorOp::OFFSET, TensorOp::TAKE, TensorOp::BROADCAST, TensorOp::FILL, TensorOp::NARROW, TensorOp::SELECT});
  if (why.empty() && p.reverse)
    why = kernel_templates::requireTokens(tables.tensors, {TensorOp::LOOP, TensorOp::WIDEN});
  // emitColumns' flat OFFSET over the output in the INT64 it binds for it, the address graph, and
  // (col2im's fold) the accumulate graph in its accumulator: convolutionColumnUses states them.
  why = admitConvolutionUses(lane, tables, d, stage, convolutionColumnUses(d, p).uses, why);
  const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  return why.empty() ? restore : why;
}

template <typename Lane>
typename Lane::Value emitColumns(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                 const KernelStage& stage, DispatchIO<Lane>& io) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  const auto p = dispatchColumnProgram(d);
  const ConvolutionStageUses plan = convolutionColumnUses(d, p);
  const int source = d.convolution.dataInput;
  const auto sourceShape = d.slot.inputs.at(static_cast<size_t>(source)).shape;
  auto* pio = &io;
  lane.bindStream(0, [pio, source, sourceShape](Index at, char order) -> Value {
    if constexpr (LaneWholeSpace<Lane>::value) return pio->read(source, {});
    else return pio->read(source, coordinatesOf(sourceShape, at, order, *pio));
  });
  // The region emitters map only what the stage's admission asked (convolutionColumnUses).
  TypedRegionEmitter<Lane> index{lane, tables, positionTypes(d, stage, DataType::INT64), plan.uses, true};
  TypedRegionEmitter<Lane> value{lane, tables, positionTypes(d, stage, p.accumulator), plan.uses, true};
  const auto& shape = d.slot.outputs.at(0).shape;
  if (plan.uses.empty()) THROW_EXCEPTION(plan.rejection.c_str());
  // The stage's first use is its flat OFFSET over the output (convolutionColumnUses).
  const ConvolutionGraphUse& offset = plan.uses.front();
  const Value position = index.emitter().offset(offset.shape, offset.scales, 0);
  const auto result = emitConvolutionColumnProgram(index, value, p, position, shape);
  const auto why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  return result;
}

// The groups==1 GEMM's ContractOrder, resolved through the SAME central rule MATMUL's
// dispatchExpandsContract/dispatchContractOrder reads (contractExpandsFor/contractOrderFor,
// RowDispatch.h) over convolution's own facts: the data/weight operands' presented types
// (d.convolution.bindings, the RowDispatch this function owns), the schedule's accumulate type
// and K (schedule.rounds), and the association this schedule's GEMM always is (TILED_DOT -- the
// native groups==1 conv GEMM is MmulHelper::matmul's ordinary BLAS/oneDNN-backed contraction,
// never SERIAL_FMA's bit-exact ascending-K recurrence). admitScheduledConvolution and
// emitScheduledConvolution both call this ONCE and pass the SAME resolved order into
// admitConvolutionGemm/emitConvolutionGemmSchedule, so the two can never diverge.
//
// What the order reads of the lane, exactly (the graph asks of the trial depend on it only through
// `expand`; the tile reads traits and never changes which graphs are asked):
//   expand = contractExpandsFor(tables, device, TILED_DOT, {data, weights}, s.accumulator, geometry, requested):
//     - tables.tensors.emitsContract(geometry) (the lane's CONTRACT mode and the geometry it takes), where
//       geometry = contractGeometryOf(programPresentation(tables, verdict)): WHOLE / TILE hold tiles, every
//       other presentation positions -- from tables.traits.wholeSpace, the verdict stage's lanes, and, on a
//       lane with LaneTileOffsets, Lane::scheduleLimits() over the stage's rows and tiled space;
//     - per operand, row_dispatch::contractPresentedType(tables, operand, accumulator) and, on a lane whose
//       CONTRACT is its matrix unit (tables.traits.contractEmitsOutsideMatrixUnit false), membership of that
//       presented type in the admission device's matrixUnitTypes;
//     - tables.tensors.contractRejection(requested tuple) for the one tuple, or coversType(CONTRACT,
//       accumulator) when there is none.
//     Everything else it reads (TILED_DOT, the operands, the accumulator, `requested`) is the dispatch's.
//   tile = contractOrderFor(s.rounds, expand, tables.traits, requested): tables.traits.contractTile /
//     minContractTile / minContractTileBytes; an expanded order is tile 1.
// So the order is a function of the dispatch and ONE lane fact, `expand` (named CONTRACT_EXPANDED_FOR_CALL),
// plus traits for the tile: convolutionGemmContractOrder below only computes that bool from the lane
// (convolutionGemmExpands) and hands the dispatch's own facts (convolutionGemmRequestedOf) to
// contractOrderFor.
template <typename Lane>
bool convolutionGemmExpands(const KernelLane<Lane>& tables, const RowDispatch& d, const ConvolutionSchedule& s,
                            const ProgramPresentation& presentation, const KernelStage& stage) {
  const ConvolutionBindings& b = d.convolution.bindings;
  const DeviceProfile& device = row_dispatch::admissionDevice(d);
  // The data operand as the CONTRACT reads it: a zero-point-shifted u8 input is an exact INT8
  // (convolutionGemmInputType), so the rule judges that presented type, never the raw u8 storage.
  SlotOperand data = d.slot.inputs.at(static_cast<size_t>(b.data));
  data.type = convolutionGemmInputType(s);
  const std::vector<const SlotOperand*> operands{&data, &d.slot.inputs.at(static_cast<size_t>(b.weights))};
  // The GEMM's own CONTRACT tuple (convolutionGemmRequestedOf: the one tuple admission and emission
  // append, when the output shape has a GEMM presentation at all; without one the GEMM declines in
  // admitConvolutionGemm and the order is never read).
  const std::vector<LongType>& shape = d.slot.outputs.at(0).shape;
  const std::vector<ContractSignature> requested = convolutionGemmRequestedOf(s, stage, shape);
  // ConvolutionGemmTemplates.h's emitConvolutionGemmSchedule presents its gathered input and
  // weight tiles over the samples its program holds (presentedSamples): a WHOLE program's
  // [M,tile]/[N,tile] tiles, or one output position's own K-vectors. EMIT vs EXPAND therefore
  // comes ONLY from the SAME central rule plain MATMUL rows use (contractExpandsFor), over that
  // presentation's operand geometry (contractGeometryOf).
  return kernelspec::contractExpandsFor(tables, device, MatmulProgramKind::TILED_DOT, operands, s.accumulator,
                                        contractGeometryOf(presentation), requested);
}

template <typename Lane>
ContractOrder convolutionGemmContractOrder(const KernelLane<Lane>& tables, const RowDispatch& d,
                                           const ConvolutionSchedule& s, const ProgramPresentation& presentation,
                                           const KernelStage& stage) {
  const bool expand = convolutionGemmExpands(tables, d, s, presentation, stage);
  return kernelspec::contractOrderFor(s.rounds, expand, tables.traits,
                                      convolutionGemmRequestedOf(s, stage, d.slot.outputs.at(0).shape));
}

// A carried-input (temporal) convolution stage (ConvolutionSchedule.h's ConvolutionCarry): its data output's
// newest-lag-first fold, its retained state, or its per-prefix snapshots -- each one position stage composed over
// the primitives every convolution form uses (OFFSET, TAKE, BROADCAST, FILL, SELECT, WIDEN, NARROW, and LOOP for the
// fold). The snapshots are written only where actualLen covers them. A lane that stores per position leaves the other
// slots as the caller supplied them, so that stage also needs the masked per-lane store (WHEN, PER_LANE); a lane that
// stores each output whole (a whole-space lane) writes SELECT(covered, element, 0) -- the zero of the pre-zeroed
// output native's not-FULLY_WRITING snapshot leaves in those slots -- which is the SELECT and FILL every causal
// stage already asks, so it asks nothing more. Three typed regions as the forward schedule's.
template <typename Lane>
RouteVerdict admitCarriedConvolution(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                     const KernelStage& stage, const ConvolutionSchedule& s) {
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors,
      {TensorOp::OFFSET, TensorOp::TAKE, TensorOp::BROADCAST, TensorOp::FILL, TensorOp::NARROW, TensorOp::WIDEN,
       TensorOp::SELECT});
  if (why.empty() && s.carry == ConvolutionCarry::OUTPUT)
    why = kernel_templates::requireTokens(tables.tensors, {TensorOp::LOOP});
  if constexpr (!LaneWholeSpace<Lane>::value) {
    if (why.empty() && s.carry == ConvolutionCarry::PREFIX) {
      why = kernel_templates::requireTokens(tables.tensors, {TensorOp::WHEN});
      if (why.empty()) why = tables.tensors.predicateRejection(PredicateScope::PER_LANE);
    }
  }
  // The asks, in order, each in its typed region (convolutionCarriedUses).
  why = admitConvolutionUses(lane, tables, d, stage, convolutionCarriedUses(d, s).uses, why);
  const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) return why;
  if (!restore.empty()) return restore;
  DSP_DIAG(COMPILE, "%s: temporal convolution output %d carried-input schedule admitted", tables.tensors.laneName(),
           s.output);
  return "";
}

// A forward convolution (every CONVOLUTION row but im2col/col2im): the shared
// ConvolutionSchedule (ConvolutionSchedule.h), an implicit GEMM whose left
// operand is the tap gather. Three typed regions: INT64 addressing, the
// schedule's accumulator (the fold, and a u8 input's zero-point shift and
// weight-sum correction), and its epilogue domain (the bias add).
template <typename Lane>
RouteVerdict admitScheduledConvolution(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                      const KernelStage& stage) {
  const ConvolutionSchedule s = stageConvolutionSchedule(d, stage);
  if (!s.ok()) return s.rejection;
  if (s.carry != ConvolutionCarry::NONE) return admitCarriedConvolution(lane, tables, d, stage, s);
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors,
      {TensorOp::OFFSET, TensorOp::TAKE, TensorOp::BROADCAST, TensorOp::FILL, TensorOp::NARROW, TensorOp::WIDEN,
       TensorOp::SELECT, TensorOp::LOOP});
  // The asks, in order, each in its typed region (convolutionScheduleUses): emitScheduledConvolution's
  // flat OFFSET over the schedule's output in INT64, the input / weight / bias addressing, a staged
  // (case (c)) CONTRACT part's tile-to-output and scratch addressing, then the accumulator region's
  // fold, zero-point shift, add and correction, then the epilogue region's bias add.
  why = admitConvolutionUses(lane, tables, d, stage, convolutionScheduleUses(d, stage, s).uses, why);
  const auto restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) return why;
  if (!restore.empty()) return restore;
  // ADR-0141 "admission == build": the groups==1-vs-MAC-loop choice is made HERE, once, not as
  // a try-then-fall-back inside emitScheduledConvolution. The MAC loop above is admitted either
  // way (its own primitives are also what the GEMM path's Sigma-w pre-stage and bias epilogue
  // use), so a GEMM decline never fails this row -- it is recorded purely as a diagnostic, and
  // emitScheduledConvolution re-evaluates the identical deterministic predicate (same lane,
  // tables, schedule) to pick the one schedule it actually emits. A gradient's MAC loop is its
  // only schedule.
  if (s.macOnly) {
    DSP_DIAG(COMPILE, "%s: convolution gradient output %d MAC loop admitted", tables.tensors.laneName(), s.output);
  } else if (s.groups == 1) {
    // A staged row's epilogue part takes its CONTRACT part's verdict (convolutionGemmVerdictStageOf).
    const KernelStage verdict = convolutionGemmVerdictStageOf(s, d.slot.outputs.at(0).shape, stage);
    const ContractOrder contractOrder =
        convolutionGemmContractOrder(tables, d, s, programPresentation(tables, verdict), verdict);
    const RouteVerdict gemmWhy =
        kernelspec::admitConvolutionGemm(lane, tables, s, d.slot.outputs.at(0).shape, contractOrder, verdict);
    if (!gemmWhy.empty())
      DSP_DIAG(COMPILE, "%s: convolution groups=1 GEMM declined, MAC loop admitted instead: %s",
               tables.tensors.laneName(), gemmWhy.c_str());
    else
      // Task conv-gemm-rank2 D5: records the per-row CONTRACT mode the admitted GEMM resolved to
      // (contractOrder.expand, the SAME flag emitStreamedContract itself branches on) through the
      // existing DSP diagnostics framework -- no ad-hoc print, no new category/level.
      DSP_DIAG(COMPILE, "%s: convolution groups=1 GEMM admitted (%s)", tables.tensors.laneName(),
               contractOrder.expand ? "EXPAND" : "EMIT");
  } else {
    DSP_DIAG(COMPILE, "%s: convolution groups=%lld MAC loop admitted (depthwise geometry)",
             tables.tensors.laneName(), static_cast<long long>(s.groups));
  }
  return "";
}

// A carried-input convolution stage's emission (admitCarriedConvolution's mirror): binds every stream the schedule
// reads -- the data, the weights and bias of an OUTPUT fold, the retained history, the actualLen scalar -- opens the
// three typed regions over the stage's own asks (convolutionCarriedUses) and emits
// kernelspec::emitCarriedConvolution. For a PREFIX stage on a lane that stores per position `covered` receives the
// boolean the caller's masked store reads; a whole-space lane stores each output whole, so it takes no predicate and
// the returned element already holds the pre-zeroed zero in the slots actualLen leaves untouched.
template <typename Lane>
typename Lane::Value emitCarriedStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                      const KernelStage& stage, DispatchIO<Lane>& io, const ConvolutionSchedule& s,
                                      typename Lane::Value* covered) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  auto* pio = &io;
  const auto bindOperand = [&](int stream, int input) {
    const auto operandShape = d.slot.inputs.at(static_cast<size_t>(input)).shape;
    lane.bindStream(stream, [pio, input, operandShape](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(input, {});
      else return pio->read(input, coordinatesOf(operandShape, at, order, *pio));
    });
  };
  bindOperand(ConvolutionSchedule::kInputStream, s.leftOperand);
  if (s.weighted) bindOperand(ConvolutionSchedule::kWeightStream, s.rightOperand);
  if (s.hasBias) bindOperand(ConvolutionSchedule::kBiasStream, s.biasOperand);
  if (s.historyOperand >= 0) bindOperand(ConvolutionSchedule::kHistoryStream, s.historyOperand);
  if (s.lengthOperand >= 0) bindOperand(ConvolutionSchedule::kLengthStream, s.lengthOperand);
  // The region emitters map only what the stage's admission asked (convolutionCarriedUses).
  const ConvolutionStageUses plan = convolutionCarriedUses(d, s);
  if (plan.uses.empty()) THROW_EXCEPTION(plan.rejection.c_str());
  TypedRegionEmitter<Lane> index{lane, tables, positionTypes(d, stage, DataType::INT64), plan.uses, true};
  TypedRegionEmitter<Lane> value{lane, tables, positionTypes(d, stage, s.accumulator), plan.uses, true};
  TypedRegionEmitter<Lane> result{lane, tables, positionTypes(d, stage, s.epilogue), plan.uses, true};
  const auto& shape = d.slot.outputs.at(static_cast<size_t>(s.output)).shape;
  // The stage's first use is its flat OFFSET over the written output (convolutionCarriedUses).
  const ConvolutionGraphUse& offset = plan.uses.front();
  const Value position = index.emitter().offset(offset.shape, offset.scales, 0);
  Value* const maskedStore = LaneWholeSpace<Lane>::value ? nullptr : covered;
  const Value element = kernelspec::emitCarriedConvolution(index, value, result, s, position, shape, maskedStore);
  const auto why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  return element;
}

// `covered`, when non-null, receives a PREFIX stage's masked-store predicate (emitCarriedStage); every other
// schedule leaves it untouched.
template <typename Lane>
typename Lane::Value emitScheduledConvolution(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                              const KernelStage& stage, DispatchIO<Lane>& io,
                                              typename Lane::Value* covered = nullptr) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  const ConvolutionSchedule s = stageConvolutionSchedule(d, stage);
  if (!s.ok()) THROW_EXCEPTION(s.rejection.c_str());
  if (s.carry != ConvolutionCarry::NONE) return emitCarriedStage(lane, tables, d, stage, io, s, covered);
  auto* pio = &io;
  const auto bindOperand = [&](int stream, int input) {
    const auto operandShape = d.slot.inputs.at(static_cast<size_t>(input)).shape;
    lane.bindStream(stream, [pio, input, operandShape](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(input, {});
      else return pio->read(input, coordinatesOf(operandShape, at, order, *pio));
    });
  };
  // The schedule names which operand each stream reads: the forward data/weights/bias, or a
  // gradient's own pair (an unweighted gradient reads no right operand).
  bindOperand(ConvolutionSchedule::kInputStream, s.leftOperand);
  if (s.weighted) bindOperand(ConvolutionSchedule::kWeightStream, s.rightOperand);
  if (s.hasBias) bindOperand(ConvolutionSchedule::kBiasStream, s.biasOperand);
  // The region emitters map only what the stage's admission asked (convolutionScheduleUses): the
  // MAC loop's and the GEMM's graphs alike are the schedule's own, in these three regions' types.
  const ConvolutionStageUses plan = convolutionScheduleUses(d, stage, s);
  TypedRegionEmitter<Lane> index{lane, tables, positionTypes(d, stage, DataType::INT64), plan.uses, true};
  TypedRegionEmitter<Lane> value{lane, tables, positionTypes(d, stage, s.accumulator), plan.uses, true};
  TypedRegionEmitter<Lane> result{lane, tables, positionTypes(d, stage, s.epilogue), plan.uses, true};
  const auto& shape = d.slot.outputs.at(static_cast<size_t>(s.output)).shape;
  // The stage's first use is its flat OFFSET over the schedule's output (convolutionScheduleUses).
  const ConvolutionGraphUse& offset = plan.uses.front();
  const Value position = index.emitter().offset(offset.shape, offset.scales, 0);
  // ADR-0141 "admission == build": replays the IDENTICAL deterministic predicate
  // admitScheduledConvolution already evaluated (same lane, tables, schedule -- same inputs,
  // same answer, exactly how dispatchConvolutionSchedule(d) itself is independently recomputed
  // above in both admission and emission). Exactly one of the branches below runs; none falls
  // back to another inside this call.
  // What the stage's program holds (programPresentation), read identically by admission.
  // A staged row's epilogue part takes its CONTRACT part's verdict (convolutionGemmVerdictStageOf),
  // so the two parts agree on GEMM vs MAC loop; every other stage is its own verdict stage.
  const KernelStage verdict = convolutionGemmVerdictStageOf(s, shape, stage);
  const ProgramPresentation presentation = programPresentation(tables, verdict);
  const bool gemmGeometry = !s.macOnly && s.groups == 1;
  const ContractOrder gemmContractOrder =
      gemmGeometry ? convolutionGemmContractOrder(tables, d, s, presentation, verdict) : ContractOrder{};
  const bool gemm =
      gemmGeometry && kernelspec::admitConvolutionGemm(lane, tables, s, shape, gemmContractOrder, verdict).empty();
  // The staged (case (c)) program's own two parts (ConvolutionGemmTemplates.h's own header doc,
  // ADR-0159 gap 3): part 0 runs the CONTRACT only and stores into `stage.scratch`;
  // part 1 (any other part on a staged row -- dispatchStages never builds more than two) reads
  // that scratch back and runs the epilogue. `stage.scratch` is empty on every direct (case
  // (a)/(b)) or MAC-only row, so this never changes behavior there.
  const bool stagedContractPart = !stage.scratch.empty() && stage.part == 0;
  const bool stagedEpiloguePart = !stage.scratch.empty() && stage.part != 0;
  // kWeightFlatStream: a second binding of the SAME weight operand, left on the ordinary
  // flat-address (TAKE) callback bindOperand just set up on kWeightStream, for
  // emitConvolutionGemmEpilogue's own Sigma-w pre-stage (ConvolutionSchedule.h's
  // kWeightFlatStream doc comment). The staged epilogue part needs it even though it runs no
  // CONTRACT itself, since its own Sigma-w pre-stage still reads through it.
  if (gemm || (stagedEpiloguePart && s.zeroPointShift))
    bindOperand(ConvolutionSchedule::kWeightFlatStream, s.rightOperand);
  if (gemm && !stagedEpiloguePart) {
    // kWeightStream itself is now rebound: its address still depends on `position` (the output
    // channel), so emitStreamedContract's own round-relative Index (from its K-loop, via
    // CHUNK) has to convert back to a Value, re-evaluate weightAddress with it, and read
    // through the SAME raw pio->read/coordinatesOf primitive bindOperand uses -- never through
    // another TAKE/CHUNK on kWeightStream, which would re-enter this very callback.
    // LaneIndexBridge (RowDispatch.h:1624) is the only correct Index<->Value conversion for
    // both the unified and split-lane case; admission already proved this lane has one.
    const auto weightShape = d.slot.inputs.at(static_cast<size_t>(s.rightOperand)).shape;
    // Every captured value here is a COPY (index included -- its own .broadcast()/.mapAll() are
    // non-const, hence `mutable`, but they only mutate the shared lane/tables the copy still
    // references, same as the original), matching bindOperand's own by-value captures above:
    // this callback may run after emitScheduledConvolution's own locals would otherwise have
    // gone out of scope, exactly why bindOperand never captures by reference either.
    lane.bindStream(ConvolutionSchedule::kWeightStream,
        [pio, &lane, input = s.rightOperand, weightShape, index, s, position, shape](Index at, char order) mutable
            -> Value {
          if constexpr (LaneWholeSpace<Lane>::value) {
            return pio->read(input, {});
          } else {
            const Value k = index.broadcast(LaneIndexBridge<Lane>::value(lane, at), shape);
            std::vector<uint8_t> boolean;
            const auto weightAt = index.mapAll(s.weightAddress, {position, k}, shape, boolean);
            const Index flat = LaneIndexBridge<Lane>::index(lane, weightAt[0]);
            return pio->read(input, coordinatesOf(weightShape, flat, order, *pio));
          }
        });
  }
  Value element;
  if (stagedContractPart) {
    // A lane that declines the GEMM (a capability gap, e.g. no LaneIndexBridge) declines it on
    // BOTH parts (convolutionGemmVerdictStageOf): this part then stores nothing and part 1 runs
    // the MAC loop whole, over the real position, never reading this part's scratch.
    if (gemm) {
      // Admission declines the GEMM on a lane without an index bridge, so only a bridged lane
      // instantiates the staged store; a whole-tensor lane reaching it is a contract violation.
      if constexpr (LaneIndexBridge<Lane>::available) {
        const auto contract = kernelspec::emitConvolutionGemmContract(index, value, result, s, shape,
                                                                       gemmContractOrder, presentation, stage);
        // The real output flat offset of every [n, m] product element: the real N and M digit
        // offsets (already mapped from tile coordinates by emitConvolutionGemmContract) summed over
        // the product's own declared shape, so the store pairs each element with its address.
        const ConvolutionGemmStagedAddressing staged = convolutionGemmStagedAddressingOf(s, shape);
        const std::vector<LongType> productShape{contract.n, contract.m};
        const Value rowN = index.broadcast(index.reshape(contract.positionN, {contract.n, 1}), productShape);
        const Value columnM = index.broadcast(index.reshape(contract.positionM, {1, contract.m}), productShape);
        const Value scratchAt = index.map(staged.scratch, {rowN, columnM}, productShape);
        io.writeScratchOperand(stage.scratch.at(0), {kernel_templates::elementsOf(shape)},
                               {LaneIndexBridge<Lane>::index(lane, scratchAt)}, contract.gemm);
        element = contract.gemm;
      } else {
        THROW_EXCEPTION("RowDispatch: a staged convolution GEMM part reached a lane with no index bridge");
      }
    } else {
      element = value.fill(shape, 0.0);
    }
  } else if (stagedEpiloguePart) {
    if (gemm) {
      if constexpr (LaneIndexBridge<Lane>::available) {
        const Index scratchAt = LaneIndexBridge<Lane>::index(lane, position);
        const Value gemmInShape = io.lane.loadScratch(io.scratchSlot(stage.scratch.at(0)),
                                                      io.scratchFlatOffset({kernel_templates::elementsOf(shape)},
                                                                           {scratchAt}));
        element = kernelspec::emitConvolutionGemmEpilogue(index, value, result, s, position, shape, gemmInShape);
      } else {
        THROW_EXCEPTION("RowDispatch: a staged convolution GEMM part reached a lane with no index bridge");
      }
    } else {
      element = kernelspec::emitConvolutionSchedule(index, value, result, s, position, shape);
    }
  } else {
    element = gemm ? kernelspec::emitConvolutionGemmSchedule(index, value, result, s, position, shape,
                                                             gemmContractOrder, presentation, stage)
                   : kernelspec::emitConvolutionSchedule(index, value, result, s, position, shape);
  }
  const auto why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!why.empty()) THROW_EXCEPTION(why.c_str());
  return element;
}

// Native host association is serial within each line, parallel between
// lines. It is never selected for a device-block lane (which still requires
// the shared Kogge-Stone collective/barrier vocabulary, not a serial bypass).
// ── admission, per program kind ────────────────────────────────────────────

// Used only when the actual family scheduling/admission has no handler.
// No separate N-kind whitelist decides whether a concrete program can emit.
inline std::string missingCentralProgramReason(RowProgramKind kind) {
  const char* missing = "shared primitive-region scheduling";
  switch (kind) {
    case RowProgramKind::ORDER: missing = "compare/exchange collective and indexed WRITE"; break;
    case RowProgramKind::SCATTER_UPDATE:
    case RowProgramKind::SCATTER_INDEX: missing = "collision-policy indexed WRITE"; break;
    case RowProgramKind::COMPACTION: missing = "prefix/vote and data-dependent result extent"; break;
    case RowProgramKind::RANDOM_GENERATION: missing = "shared RNG state/position sequence routing"; break;
    case RowProgramKind::ATTENTION:
    case RowProgramKind::ATTENTION_BP: missing = "online-softmax/window/contract region scheduling"; break;
    case RowProgramKind::CONVOLUTION: missing = "its ConvolutionSchedule (dispatchConvolutionSchedule)"; break;
    case RowProgramKind::WINDOW: missing = "window/contract/fold primitive-region scheduling"; break;
    case RowProgramKind::TRIANGULAR_SOLVE:
    case RowProgramKind::LINALG:
    case RowProgramKind::DENSE_RECURRENCE:
    case RowProgramKind::RECURRENT_SCAN:
    case RowProgramKind::CTC: missing = "carried region and indexed scratch scheduling"; break;
    case RowProgramKind::SPATIAL_TRANSFORM:
      missing = "a data-dependent sampling-grid gather region (delegated: SPATIAL_TRANSFORM/1)";
      break;
    default: break;
  }
  return std::string(rowProgramKindName(kind)) + " requires " + missing;
}

// ADR-0151 §7 STAGE 1, the folding kinds: MAP, REDUCE, NORM, MATMUL (admitStage) and LOSS_REDUCTION (its family
// hook, LossStageHooks.h, which is why this precedes FamilyStageDispatch.h) on either presentation. The
// program-primitive table states the tokens (ProgramPrimitives.cpp's entries) under the lane's facts and `callFacts`,
// this call's own (FOLD_ORDER_CHUNKED_FOR_CALL; CONTRACT_EXPANDED_FOR_CALL and CONTRACT_STATEMENT_USED_FOR_CALL;
// MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL; REDUCE_EXPANDED on a whole-space lane that expands ordered reductions). On a
// whole-space lane the SUPPLY tokens are asked first, so a call the lane supplies runs as one native region before any
// decline-only check of the arm. Admission asks every token the table states, the lane's SUPPLYs first
// (programAdmissionOn), before `admit` runs the stage's own checks: the orders, the domain halves (tuples, conversions)
// and the expression graphs, which the table does not state. The answer is the dispatch's, not the stage's: a token a
// sibling stage asks is asked here too, and the slot runs only when every stage admits. A declined answer runs `admit`
// for the stage's own reason and declines in any case: the table's decline holds for the dispatch on this lane, so
// some stage of it declines. No statement throws.
template <typename Lane, typename Admit>
RouteVerdict admitTabledFoldingStage(const KernelLane<Lane>& tables, const RowDispatch& d, ProgramLaneFacts callFacts,
                                     Admit&& admit) {
  const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables, callFacts);
  if (programAnswerDeclined(answer.state)) {
    const RouteVerdict why = admit();
    if (!why.empty()) return why;
    return std::string(tables.tensors.laneName()) + " runs no " + memberName(d) +
           ": the program-primitive table declines the dispatch on this lane";
  }
  if (answer.state != ProgramAnswerState::DECLARED)
    THROW_EXCEPTION("folding-kind admission: the program-primitive table states no answer for this dispatch");
  for (TensorOp op : answer.tokens) {
    const RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {op});
    if (!why.empty()) return why;
  }
  return admit();
}

// FOLD_ORDER_CHUNKED_FOR_CALL of `d` on the lane registered with `traits`, as a fact bit.
inline ProgramLaneFacts foldOrderCallFacts(const RowDispatch& d, const LaneTableTraits& traits) {
  return dispatchFoldOrderChunked(d, traits) ? programLaneFactBit(ProgramLaneFact::FOLD_ORDER_CHUNKED_FOR_CALL) : 0;
}

// REDUCE_EXPANDED for THIS call on a whole-space lane, `expands` being kernel_templates::reduceExpands over the call's
// fold orders (any of them): the lane's REDUCE is EXPAND (programAdmissionOn sets that bit from the mode anyway), or
// it EMITs REDUCE, declares kExpandsOrderedReduce (MLX) and an order the call folds in is not trivial. The whole
// templates branch on that one predicate, so the table's REDUCE_EXPANDED blocks are asked exactly when they are.
inline ProgramLaneFacts reduceExpandedCallFacts(bool expands) {
  return expands ? programLaneFactBit(ProgramLaneFact::REDUCE_EXPANDED) : 0;
}

}  // namespace row_dispatch
}  // namespace kernelspec
}  // namespace sd

// The family stage hooks (and, through FamilyStageHooks.h, every family's
// overloads), after the helpers above and before the per-kind dispatch below.
#include <graph/kernelspec/FamilyStageDispatch.h>

namespace sd {
namespace kernelspec {
namespace row_dispatch {

// The type a lane's CONTRACT reads MATMUL operand `operand` in (ADR-0141
// "CONTRACT operand presentation"): its storage when the lane's CONTRACT
// covers it; else, on a whole-space lane, the dispatch's compute type when the
// storage is a float that widens into it exactly and CONTRACT covers that
// type. Every storage value is then a compute value, and the products a mixed
// storage/compute primitive forms are the widened operands' products, so the
// tuple is the compute-typed one that storage in the compute type already
// contracts. UNKNOWN otherwise. A streamed lane keeps its own expansion (it
// can still run native's K recurrence); a whole-space lane's alternative is a
// native supply.
template <typename Lane>
DataType contractPresentedType(const KernelLane<Lane>& tables, const SlotOperand& operand, DataType compute) {
  if (tables.tensors.coversType(TensorOp::CONTRACT, operand.type, operand.quantFormat)) return operand.type;
  if (!tables.traits.wholeSpace || operand.quantFormat != QuantFormat::NONE) return DataType::UNKNOWN;
  if (!DataTypeUtils::isR(operand.type) || !DataTypeUtils::isR(compute) ||
      DataTypeUtils::sizeOf(operand.type) >= DataTypeUtils::sizeOf(compute) ||
      !tables.tensors.coversType(TensorOp::CONTRACT, compute) ||
      !tables.tensors.conversionRejection(TensorOp::WIDEN, operand.type, compute).empty())
    return DataType::UNKNOWN;
  return compute;
}

// dispatchContractSignature with each operand in the type the lane's CONTRACT
// reads it in (contractPresentedType). A left operand through a leftPrologue
// is already the compute value.
template <typename Lane>
ContractSignature laneContractSignature(const KernelLane<Lane>& tables, const RowDispatch& d, size_t right) {
  ContractSignature signature = dispatchContractSignature(d, right);
  const MatmulAddressing& a = d.matmulAddressing;
  if (!d.matmulProgram.hasLeftPrologue()) {
    const DataType left = contractPresentedType(tables, d.slot.inputs.at(static_cast<size_t>(a.leftInput)), d.compute);
    if (left != DataType::UNKNOWN && left != signature.left) {
      signature.left = left;
      signature.leftQuant = QuantFormat::NONE;
    }
  }
  const DataType weight =
      contractPresentedType(tables, d.slot.inputs.at(static_cast<size_t>(a.rightInputs.at(right))), d.compute);
  if (weight != DataType::UNKNOWN && weight != signature.right) {
    signature.right = weight;
    signature.rightQuant = QuantFormat::NONE;
  }
  return signature;
}

// Why a whole-tensor lane cannot take right operand `right` of a MATMUL
// dispatch through its own CONTRACT statement, or empty. The dispatcher's
// association/type decision (dispatchExpandsContract) is binding on every
// lane: when it EXPANDs the K-loop (native SERIAL_FMA's strictly ascending,
// per-step-rounded K recurrence; an operand/accumulator type the CONTRACT
// statement does not cover; a type the device's matrix unit does not take),
// a lane whose values are whole tensors has no per-element K recurrence to
// expand into, so it declines rather than emitting its tile product
// (dot_general, a vendor GEMM) in a different association. A region the
// lane's API mapping resolved carries its own exact tuple (association
// included) and is never re-decided here. A SUPPLY/REJECT CONTRACT keeps its
// own legality answer (admitContractProgram), so native SUPPLY detection is
// unchanged.
template <typename Lane>
RouteVerdict wholeContractExpansionReason(const KernelLane<Lane>& tables, const RowDispatch& d,
                                          const std::vector<uint8_t>& mapped, size_t right) {
  if (right < mapped.size() && mapped[right]) return RouteVerdict::admit();
  const TensorTokenMode mode = tables.tensors.mode(TensorOp::CONTRACT);
  if (mode != TensorTokenMode::EMIT && mode != TensorTokenMode::EXPAND) return RouteVerdict::admit();
  if (!dispatchExpandsContract(tables, d, ContractGeometry::TILES)) return RouteVerdict::admit();
  const std::string lane = tables.tensors.laneName();
  std::string why;
  if (mode == TensorTokenMode::EXPAND)
    why = "its CONTRACT is an expansion";
  else if (d.matmul.kind == MatmulProgramKind::SERIAL_FMA)
    why = "native SERIAL_FMA fixes a strictly ascending K recurrence rounded at each step";
  else
    why = "its CONTRACT statement does not take these operand/accumulator types on this device";
  // Only a whole-space lane asks (admitStage / emitMemberStage's whole MATMUL
  // branch), so the answer is always the native GEMM run as one region.
  return RouteVerdict::supply(RouteCause::SUPPLY_WHOLE_CONTRACT, routeTensorPrimitive(TensorOp::CONTRACT),
                              lane + wholeContractExpansionMarker() + ": " + why);
}

// A shifted stream reads the source's last-axis ring at the output's
// coordinates. Both scalar stencils and split-axis maps use this geometry.
inline ExprGraph shiftedMapReadGraph(const RowDispatch& d, int source, LongType shift) {
  ExprGraph graph;
  const auto& shape = d.slot.inputs.at(static_cast<size_t>(source)).shape;
  std::vector<Expr> coordinates;
  for (size_t axis = 0; axis < shape.size(); ++axis)
    coordinates.push_back(graph.outputCoord(static_cast<int>(axis)));
  if (!coordinates.empty()) {
    const LongType extent = std::max<LongType>(1, shape.back());
    const LongType offset = ((shift % extent) + extent) % extent;
    if (offset != 0) {
      const auto shifted = coordinates.back() + graph.c(static_cast<double>(offset));
      coordinates.back() = select(shifted < graph.c(static_cast<double>(extent)), shifted,
                                   shifted - graph.c(static_cast<double>(extent)));
    }
  }
  graph.setRoot(graph.inputGather(source, coordinates));
  return graph;
}

// The type a shifted read holds each operand's gathered element in: its
// stored type. The read is a movement (its graph's root is the gather) and
// the MAP's step 1 converts the stream it presents, so neither its emission
// (bindMapStreams' identity gather conversion) nor its admission widens the
// element. Declared to the typed walk (ExprInputTypes; typeExprWalk's
// gatheredType takes a declared ordinal's type), so the plan does not hold
// the element in the compute type the dispatch's gather sources would widen
// it into -- the value every whole-space lane's gather statement returns is
// the stored one.
inline ExprInputTypes shiftedMapReadTypes(const RowDispatch& d) {
  ExprInputTypes types(d.slot.inputs.size(), DataType::UNKNOWN);
  for (size_t ordinal = 0; ordinal < d.slot.inputs.size(); ++ordinal) types[ordinal] = d.slot.inputs[ordinal].type;
  return types;
}

template <typename Lane>
RouteVerdict admitStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages,
                        size_t s) {
  const KernelStage& stage = stages.stages.at(s);
  constexpr bool whole = LaneWholeSpace<Lane>::value;
  const std::string laneName = tables.tensors.laneName();
  // A separable convolution's own staged part (dispatchSeparableConvolutionParts,
  // RowDispatchStages.cpp's own dispatchStages branch): a plain forward or
  // gradient-view CONVOLUTION-kind row admitStage's own generic CONVOLUTION
  // branch (below, via admitScheduledConvolution) already admits unchanged.
  // Kept separate from matmulPartOf/the branch just below rather than folding
  // CONVOLUTION-kind parts into RowDispatch::matmulParts: a separable row's
  // own scratch is sized and typed by its own SeparableConvolutionParts
  // (dispatchSeparableConvolutionParts' own scratchElements/scratchTypes), a
  // different, parallel scratch pool from RowDispatch::matmulScratchElements/
  // matmulScratchTypes the matmulPartOf branch below reads instead.
  if (d.kind == RowProgramKind::CONVOLUTION && isSeparableConvolutionWithPointwise(d)) {
    const SeparableConvolutionParts separable = dispatchSeparableConvolutionParts(d);
    if (!separable.ok()) return separable.rejection;
    if (stage.part < 0 || static_cast<size_t>(stage.part) >= separable.parts.size())
      return "a separable convolution stage names no part";
    const RowDispatch& part = separable.parts[static_cast<size_t>(stage.part)];
    // The part's API mapping, asked exactly where emitMemberStage's recursion asks it (its generic mappedCall
    // route probe) and exactly as the matmulPartOf branch below asks it: admission == emission (ADR-0141), so a
    // part a lane serves through a mapped region is admitted as that region, never as stages emission skips.
    ResolvedProgramCall partCall;
    std::string partMappingReason;
    if (mappedCall(tables, part, partCall, partMappingReason))
      return admitMappedCallStage(lane, tables, part, mappedProgramStages(part).stages.front(), partCall);
    const KernelStages own = dispatchStages(part, tables.traits);
    if (!own.ok()) return own.rejection;
    // A part whose own layout needs ConvolutionGemmTemplates.h's two-part
    // staged GEMM (own.stages.size() == 2, RowDispatchStages.cpp's own
    // dispatchStages flattening) has its flattened outer stage's own
    // stage.composedStage naming which of the part's own stages this is -- the
    // SAME numbering dispatchStages assigned, re-derived here, never cached
    // (ADR-0141) -- instead of always the part's first.
    const size_t innerIndex = static_cast<size_t>(stage.composedStage < 0 ? 0 : stage.composedStage);
    if (innerIndex >= own.stages.size()) return "a separable convolution part names no stage of its own";
    RouteVerdict why = dispatchStageWidthRejection(own, tables.traits);
    if (why.empty()) why = bindLaneTypes(lane, dispatchLaneTypes(part, own.stages.at(innerIndex)));
    if (why.empty()) why = admitStage(lane, tables, part, own, innerIndex);
    return why;
  }
  // A backward pair's stage is exactly its part's forward-GEMM admission,
  // mapped API call included -- the emission emitMemberStage routes to.
  if (const RowDispatch* part = matmulPartOf(d, stage)) {
    // A MAP part's operand numbering maps onto the parent's roles through
    // RowDispatch::partInputRoles, which every positional read resolves
    // (io.read). An INPUT_GATHER statement, on every lane kind, loads a KERNEL
    // input: emitMemberStage maps the part's gather ordinal k onto the kernel
    // input partInputRoles[k] (ExprGatherSources::kernelInputs). A gathered
    // operand bound to a scratch or real-output role names no kernel input to
    // load, so the part is no lane's there.
    if (part->kind == RowProgramKind::MAP)
      for (size_t i = 0; i < part->map.inputs.size(); ++i) {
        if (!part->map.inputs[i].gathered) continue;
        const int role = i < part->partInputRoles.size() ? part->partInputRoles[i] : static_cast<int>(i);
        if (role < 0 || static_cast<size_t>(role) >= d.slot.inputs.size())
          return laneName + " gathers a staged part's operand " + std::to_string(i) + " bound to role " +
                 std::to_string(role) + ", which is no kernel input: a gather loads only a kernel input";
      }
    if (part->matmulAddressing.outputSliceAxis >= 0 && !HasStoreTensorSlice<Lane>::value)
      return laneName + " does not support slice STORE_AT (" + std::string(row_dispatch::memberName(*part)) + ")";
    ResolvedProgramCall call;
    std::string mappingReason;
    if (part->matmulAddressing.outputSliceAxis < 0 && mappedCall(tables, *part, call, mappingReason))
      return admitMappedCallStage(lane, tables, *part, mappedProgramStages(*part).stages.front(), call);
    const KernelStages own = dispatchStages(*part, tables.traits);
    if (!own.ok()) return own.rejection;
    // Admit the part's own inner stage that this flattened stage is
    // (stage.composedStage, numbered by RowDispatchStages.cpp's
    // appendPartStages). For a staged CONVOLUTION part that is the CONTRACT or
    // the epilogue, not always the first stage. Re-derived here, never cached
    // (ADR-0141).
    const size_t innerIndex = static_cast<size_t>(stage.composedStage < 0 ? 0 : stage.composedStage);
    if (innerIndex >= own.stages.size()) return "a staged part names no stage of its own";
    RouteVerdict why = dispatchStageWidthRejection(own, tables.traits);
    if (why.empty()) why = bindLaneTypes(lane, dispatchLaneTypes(*part, own.stages.at(innerIndex)));
    if (why.empty()) why = admitStage(lane, tables, *part, own, innerIndex);
    return why;
  }
  if (const MatmulScratchCombine* combine = matmulCombineOf(d, stage)) {
    RouteVerdict why =
        kernel_templates::admitGraph(lane, tables.exprs, matmulCombineGraph(combine->op, combine->rightScale), 1);
    // emitMatmulScratchCombine's conversions: the operand it reads --
    // scratch or real -- widens into d.compute at its own declared type, and
    // whatever it writes narrows back out to THAT operand's own declared
    // type, the same rule for scratch and real operands (intermediates are
    // tensors, never a single program-wide scratch type).
    if (why.empty()) {
      const DataType leftStorage = combine->leftIsRealInput
          ? d.slot.inputs.at(static_cast<size_t>(combine->left)).type
          : d.matmulScratchTypes.at(static_cast<size_t>(combine->left));
      if (leftStorage != d.compute) {
        why = tables.tensors.legality(TensorOp::WIDEN);
        if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::WIDEN, leftStorage, d.compute);
      }
    }
    if (why.empty()) {
      const DataType outputType = matmulCombineWritesScratch(combine->output)
          ? d.matmulScratchTypes.at(static_cast<size_t>(matmulCombineScratchOrdinal(combine->output)))
          : d.slot.outputs.at(static_cast<size_t>(combine->output)).type;
      if (outputType != d.compute) {
        why = tables.tensors.legality(TensorOp::NARROW);
        if (why.empty()) why = tables.tensors.conversionRejection(TensorOp::NARROW, d.compute, outputType);
      }
    }
    return why;
  }
  if (hasPositionProgram(d.kind)) return admitPosition(lane, tables, d, stage);
  if (isColumnConvolution(d)) return admitColumns(lane, tables, d, stage);
  if (d.kind == RowProgramKind::CONVOLUTION) return admitScheduledConvolution(lane, tables, d, stage);
  switch (d.kind) {
    case RowProgramKind::MAP: {
      if constexpr (whole) {
        // Each summed output's own centrally dispatched fold order (dispatchFoldOrder, stage.part =
        // the output index -- the same way the non-whole MAP-fold branch below resolves it), threaded
        // into admission so it makes the same reduceExpands decision emitStage's MAP branch does.
        std::vector<ReduceOrder> foldOrders(d.map.outputs.size());
        bool foldExpands = false;
        for (size_t k = 0; k < d.map.outputs.size(); ++k) {
          if (!kernelExprMapFolds(d.map.outputs[k])) continue;
          KernelStage foldStage;
          foldStage.part = static_cast<int>(k);
          dispatchFoldOrder(d, tables.traits, foldStage, foldOrders[k]);
          foldExpands = foldExpands || kernel_templates::reduceExpands(tables, &foldOrders[k]);
        }
        // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp MAP WHOLE), with
        // REDUCE_EXPANDED for this call (reduceExpandedCallFacts).
        return admitTabledFoldingStage(tables, d, reduceExpandedCallFacts(foldExpands), [&]() -> RouteVerdict {
          const ExprInputTypes storedTypes = shiftedMapReadTypes(d);
          for (const auto& read : d.shiftedReads) {
            const auto graph = shiftedMapReadGraph(d, read.first, read.second);
            const auto why = kernel_templates::admitGraph(lane, tables.exprs, graph,
                                                           static_cast<int>(d.slot.inputs.size()), false, nullptr,
                                                           nullptr, nullptr, &storedTypes);
            if (!why.empty()) return why;
          }
          return admitKernelExprMap(lane, tables, d.map, true, &foldOrders);
        });
      }
      // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp MAP POSITION).
      const ProgramLaneFacts callFacts = foldOrderCallFacts(d, tables.traits);
      if (stage.part < 0)
        return admitTabledFoldingStage(tables, d, callFacts,
                                       [&]() -> RouteVerdict { return admitKernelExprMapPositions(lane, tables, d.map); });
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      if (!why.empty()) return why;
      return admitTabledFoldingStage(tables, d, callFacts, [&]() -> RouteVerdict {
        return admitKernelExprMapFold(lane, tables, d.map, static_cast<size_t>(stage.part), order);
      });
    }
    case RowProgramKind::CAST: {
      // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp CAST
      // entries): RESHAPE on a whole-space lane, and NARROW when some pair's step is NARROW (CAST_NARROWS). The
      // dispatch runs one stage, so the answer is asked here as it stands. The conversions (from, to) and the type
      // binds below are coverage, which the table does not state.
      const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
      if (answer.state != ProgramAnswerState::DECLARED)
        THROW_EXCEPTION("CAST admission: the program-primitive table states no answer for this dispatch");
      RouteVerdict why;
      for (TensorOp op : answer.tokens) {
        why = kernel_templates::requireTokens(tables.tensors, {op});
        if (!why.empty()) return why;
      }
      // Every pair under its own types (castPairTypes): one pair's storage is
      // no other pair's, and the lane must hold each of them.
      for (size_t k = 0; why.empty() && k < d.castPairs.size(); ++k) {
        const CastProgram& cast = d.castPairs[k].program;
        if (d.castPairs.size() > 1) why = bindLaneTypes(lane, castPairTypes(d, k));
        if (why.empty() && cast.step == CastStep::NARROW)
          why = tables.tensors.conversionRejection(TensorOp::NARROW, cast.from, cast.to);
        if (!why.empty() && d.castPairs.size() > 1) why = why.within("pair " + std::to_string(k) + ": ");
      }
      if (why.empty() && d.castPairs.size() > 1) why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
      return why;
    }
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: {
      const bool scalarInput = d.kind == RowProgramKind::SCALAR_FILL && d.scalarFill.tensorValueInput >= 0;
      // The program-primitive table states this kind's tokens (ADR-0151 §7 STAGE 1; ProgramPrimitives.cpp FILL /
      // SCALAR_FILL entries): FILL for a constant value, NARROW when its compute type differs from its storage, and
      // NARROW (with BROADCAST on a whole-space lane) for a value read from a tensor. An integer-valued fill beyond
      // +/-2^53 is the table's DISPATCH_DECLINED (conditionsOfFill): it has no exact FILL constant on any lane.
      const ProgramAdmission answer = programAdmissionOn<Lane>(d, tables);
      switch (answer.state) {
        case ProgramAnswerState::DECLARED:
          break;
        case ProgramAnswerState::DISPATCH_DECLINED:
          return "the fill value " + std::to_string(d.scalarFill.integerValue) + " has no exact FILL constant";
        case ProgramAnswerState::KIND_UNDECLARED:
        case ProgramAnswerState::STAGED_PART_UNDECLARED:
        case ProgramAnswerState::PRESENTATION_DECLINES:
        case ProgramAnswerState::LANE_PREREQUISITE_DECLINES:
          THROW_EXCEPTION("FILL admission: the program-primitive table states no answer for this dispatch");
      }
      RouteVerdict why;
      for (TensorOp op : answer.tokens) {
        why = kernel_templates::requireTokens(tables.tensors, {op});
        if (!why.empty()) return why;
      }
      // emitDispatch's NARROW: a tensor value from its operand's storage, a
      // constant from the bound compute type, into the output's storage.
      if (scalarInput)
        why = tables.tensors.conversionRejection(
            TensorOp::NARROW, d.slot.inputs.at(static_cast<size_t>(d.scalarFill.tensorValueInput)).type,
            d.slot.outputs.at(0).type);
      else
        why = tables.tensors.conversionRejection(TensorOp::NARROW, d.compute, d.slot.outputs.at(0).type);
      return why;
    }
    case RowProgramKind::REDUCE: {
      const ReduceContract& contract = d.reduceOutputs.at(static_cast<size_t>(stage.part < 0 ? 0 : stage.part));
      if (contract.identity) return whole ? "" : "";
      if (contract.inputShapes.size() > 1)
        for (const auto& shape : contract.inputShapes)
          if (shape != contract.inputShapes.front())
            return contract.row->name + " folds coequal streams of different shapes";
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      const kernel_templates::PositionRegion position = positionRegion(lane, d, stage);
      if (whole) {
        // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp REDUCE WHOLE).
        const ReduceOrder* stageOrder = why.empty() ? &order : nullptr;
        return admitTabledFoldingStage(
            tables, d, reduceExpandedCallFacts(kernel_templates::reduceExpands(tables, stageOrder)),
            [&]() -> RouteVerdict {
              return admitReduce(lane, tables, contract, contract.inputShapes.at(0), contract.axes, stageOrder,
                                 &position);
            });
      }
      if (!why.empty()) return why;
      // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp REDUCE POSITION).
      return admitTabledFoldingStage(tables, d, foldOrderCallFacts(d, tables.traits), [&]() -> RouteVerdict {
        return admitStreamedReduce(lane, tables, contract, dispatchLead(), order, &position);
      });
    }
    case RowProgramKind::NORM: {
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      const kernel_templates::AccumulatorRegion accumulation = accumulatorRegion(lane, d, stage);
      if (whole) {
        // Each parameter gradient's own centrally dispatched order (nativeNormParamOrder) -- a
        // separate stage from `order` above (the MAIN-pass order) -- threaded here so admitNorm's
        // parameter-gradient sum (KernelTemplates.h) and emitNorm's (below) make the same
        // reduceExpands decision.
        std::vector<ReduceOrder> paramOrders(d.norm.paramOutputTypes.size());
        const ReduceOrder* mainOrder = why.empty() ? &order : nullptr;
        bool foldExpands = kernel_templates::reduceExpands(tables, mainOrder);
        for (size_t j = 0; j < paramOrders.size(); ++j) {
          nativeNormParamOrder(d.norm, static_cast<int>(j), tables.traits.foldOrder, paramOrders[j]);
          foldExpands = foldExpands || kernel_templates::reduceExpands(tables, &paramOrders[j]);
        }
        // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp NORM WHOLE).
        return admitTabledFoldingStage(tables, d, reduceExpandedCallFacts(foldExpands), [&]() -> RouteVerdict {
          return admitNorm(lane, tables, d.norm, d.norm.inputShape, d.norm.axes, mainOrder, &paramOrders,
                           &accumulation);
        });
      }
      if (!why.empty()) return why;
      const NormStageInvocation invocation = normStageInvocation(d.norm, stages.staged ? static_cast<int>(s) : -1);
      if (!invocation.ok()) return invocation.rejection;
      // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp NORM POSITION).
      return admitTabledFoldingStage(tables, d, foldOrderCallFacts(d, tables.traits), [&]() -> RouteVerdict {
        // A windowed normalization (lrn, lrn_bp) folds each position's own clipped window: its two stages are not a
        // row fold and a parameter gradient (normStagesOf), so neither streamed fold admits them.
        // A row-statistics normalization (distillation_kl_loss) is its row stage and its rows fold, one verdict
        // for both (admitNormRowStatistics): neither is a parameter gradient. The program's own predicates gate
        // it, never the row's op identity (ADR-0184 decision 3): the loss keeps per-row statistics (rowFolds),
        // the gradient reads them back per element (positionInput).
        if (d.normProgram.hasRowFolds() || d.normProgram.positionInput)
          return admitNormRowStatistics(lane, tables, d.norm, &accumulation);
        if (invocation.window >= 0) return admitNormWindowStage(lane, tables, d.norm, &accumulation);
        if (invocation.gradient < 0) return admitStreamedNormPasses(lane, tables, d.norm, order, &accumulation);
        return admitStreamedNormParamOutput(lane, tables, d.norm, invocation.gradient, order, &accumulation);
      });
    }
    case RowProgramKind::MATMUL: {
      const MatmulAddressing& a = d.matmulAddressing;
      if (!a.supported()) return a.reason;
      ReduceOrder order;
      const bool passes = !d.matmulProgram.passes.empty();
      const std::string why = passes ? dispatchFoldOrder(d, tables.traits, stage, order) : "";
      if (!why.empty()) return why;
      if constexpr (whole) {
        const WholeContractRegions contraction = wholeContractRegions(tables, d);
        std::vector<ContractSignature> signatures;
        for (size_t right = 0; right < a.rightInputs.size(); ++right) signatures.push_back(laneContractSignature(tables, d, right));
        // SUPPLY first, as programAdmissionOn orders the lane's SUPPLY tokens: a right operand no API mapping resolves,
        // whose contraction the dispatcher expands, hands the call to the lane's native GEMM as one region
        // (wholeContractExpansionReason, SUPPLY_WHOLE_CONTRACT) before any token or decline-only check of the stage.
        for (size_t right = 0; right < a.rightInputs.size(); ++right) {
          if (contraction.anyMapped && !contraction.regions[right].api.empty()) continue;
          const RouteVerdict expansion = wholeContractExpansionReason(tables, d, contraction.mapped, right);
          if (!expansion.empty()) return expansion;
        }
        // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp MATMUL WHOLE), under
        // the call's own facts: REDUCE_EXPANDED when the passes fold in an order the lane expands (admitGeometry's
        // reduceExpands over the dispatched order), CONTRACT_STATEMENT_USED_FOR_CALL unless every contraction region is
        // API-mapped (admitContract's admitContractProgramGraphs branch), MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL when the
        // presentation addresses a view no static presentation mapping resolves (admitWholeMatmulPresentation).
        ProgramLaneFacts callFacts = reduceExpandedCallFacts(passes && kernel_templates::reduceExpands(tables, &order));
        if (!contraction.allMapped) callFacts |= programLaneFactBit(ProgramLaneFact::CONTRACT_STATEMENT_USED_FOR_CALL);
        if (wholeMatmulViewAddressing(tables, d).addressed())
          callFacts |= programLaneFactBit(ProgramLaneFact::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL);
        return admitTabledFoldingStage(tables, d, callFacts, [&]() -> RouteVerdict {
          const RouteVerdict presentation = admitWholeMatmulPresentation(lane, tables, d, stage);
          if (!presentation.empty()) return presentation;
          if (tables.tensors.mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT) {
            for (size_t right = 0; right < a.rightInputs.size(); ++right) {
              if (contraction.anyMapped && !contraction.regions[right].api.empty()) continue;
              const auto tuple = tables.tensors.contractRejection(signatures[right]);
              if (!tuple.empty()) return tuple;
            }
          }
          // ADR-0159 §3w: a contraction region resolved through the exact-widening adapter converts its operands on
          // the lane (emitContract's primitive-region branch, under this stage's binding). These are the same
          // conversions, admitted here.
          if (contraction.anyMapped) {
            const DataType leftHeld = contractRegionLeftHeld(
                d.matmulProgram, d.slot.inputs.at(static_cast<size_t>(a.leftInput)).type, signatures);
            const kernel_templates::AccumulatorRegion region = accumulatorRegion(lane, d, stage);
            for (size_t right = 0; right < a.rightInputs.size(); ++right) {
              const ResolvedProgramCall& call = contraction.regions[right];
              if (call.api.empty()) continue;
              const std::vector<DataType> canonicalTypes{
                  leftHeld, d.slot.inputs.at(static_cast<size_t>(a.rightInputs[right])).type};
              std::vector<DataType> operandTypes;
              for (int input : call.inputs) operandTypes.push_back(canonicalTypes.at(static_cast<size_t>(input)));
              const RouteVerdict widened = admitWidenedMappedCall(
                  lane, tables, call, operandTypes, std::vector<DataType>(call.outputs.size(), DataType::UNKNOWN),
                  &region);
              if (!widened.empty()) return widened;
            }
          }
          const MatmulCanonical canonical = matmulCanonical(a);
          return admitContract(lane, tables, d.matmulProgram, d.matmul.numParams, canonical.left, canonical.kAxis,
                               passes ? &order : nullptr, contraction.allMapped, signatures, contraction.mapped);
        });
      }
      const ContractOrder contractOrder = matmulStreamedContractOrder(tables, d, stage);
      if (!contractOrder.expand) {
        for (size_t right = 0; right < a.rightInputs.size(); ++right) {
          auto signature = dispatchContractSignature(d, right);
          // Streamed tile operands are restored to their authored storage;
          // the primitive returns the AccT tile sum, never output storage.
          const auto tuple = tables.tensors.contractRejection(signature);
          if (!tuple.empty()) return tuple;
        }
      }
      // A TILE program (a plain matmul whose stage declares its [batch*M, N]
      // tiledSpace, RowDispatchStages.cpp) gathers its [B0, tile] / [B1, tile]
      // operand tiles: the tile offsets cross into the INT64 index region
      // through the lane's index bridge, where they are shaped to the tile.
      if (programPresentation(tables, stage).holds == ProgramHolds::TILE) {
        if constexpr (!LaneIndexBridge<Lane>::available) {
          return tables.tensors.laneName() + std::string(" presents a matmul tile but has no index bridge to gather it");
        } else {
          const RouteVerdict index = bindLaneTypes(lane, positionTypes(d, stage, DataType::INT64));
          const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
          if (!index.empty()) return index;
          if (!restore.empty()) return restore;
        }
      }
      // The tokens: the program-primitive table (admitTabledFoldingStage; ProgramPrimitives.cpp MATMUL POSITION),
      // under the call's own contraction facts, decided as admitStreamedContract branches: `expand` and whether the
      // call asks the lane's CONTRACT statement (every call but one an EMIT lane expands).
      const TensorTokenMode contractMode = tables.tensors.mode(TensorOp::CONTRACT);
      const bool expandsForCall = contractMode == TensorTokenMode::EXPAND || contractOrder.expand;
      ProgramLaneFacts callFacts = 0;
      if (expandsForCall) callFacts |= programLaneFactBit(ProgramLaneFact::CONTRACT_EXPANDED_FOR_CALL);
      if (!(expandsForCall && contractMode == TensorTokenMode::EMIT))
        callFacts |= programLaneFactBit(ProgramLaneFact::CONTRACT_STATEMENT_USED_FOR_CALL);
      return admitTabledFoldingStage(tables, d, callFacts, [&]() -> RouteVerdict {
        return admitStreamedContract(lane, tables, d.matmulProgram, d.matmul.numParams, {a.k}, 0, contractOrder,
                                     passes ? &order : nullptr);
      });
    }
    default: break;
  }
  return visitFamilyKind(
      d.kind, [&](auto tag) -> RouteVerdict { return admitFamilyStage<Lane>(tag, lane, tables, d, stages, s); },
      [&]() -> RouteVerdict { return RouteVerdict::decline(RouteCause::NO_PROGRAM, missingCentralProgramReason(d.kind)); });
}

template <typename Lane>
RouteVerdict admitSlot(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d) {
  if (!d.hasProgram())
    return RouteVerdict::decline(RouteCause::NO_PROGRAM,
                                 d.nativeReason.empty() ? memberName(d) + " has no primitive program" : d.nativeReason);
  if (tables.traits.wholeSpace != LaneWholeSpace<Lane>::value)
    return "lane wholeSpace table metadata differs from its compile-time Value-space contract";
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  const DeviceProfile& device = admissionDevice(d);
  AdmissionDeviceScope scope(device);
  // The per-op/per-stage walk below is the ONE place that knows whether this
  // member's ops/types are EMIT, EXPAND or SUPPLY on this lane (its
  // ExprLaneTable/TensorLaneTable statements): a SUPPLY answer runs as a
  // NativeSlotRegion and never touches the vendor's compute engine at all
  // (ADR-0141 SUPPLY). dispatchDeviceRejection/dispatchWorkingSetRejection
  // below describe the VENDOR's own compute/storage/working-set limits, which
  // only bind a member the walk actually maps onto the vendor (EMIT/EXPAND).
  // Checking them first -- as this function used to -- rejected a SUPPLY
  // member on the vendor's dtype limits before the walk ever produced its
  // supply sentinel, so admitMemberOnRegisteredLane's sentinel scan (the ONE
  // central native-region admission, RowDispatch.cpp) never saw it and the
  // member was refused outright instead of running as a native region.
  RouteVerdict why;
  ResolvedProgramCall call;
  std::string mappingReason;
  const bool mappingResolves = mappedCall(tables, d, call, mappingReason);
  // ADR-0167 per-op routing policy, Level 3 ("in-lane"): a matching
  // nd4j.dsp.opLaneRoute rule restricts this row/dtype/lane to its own listed
  // choice(s) ("mapped" requires a resolving API mapping; "translated" skips
  // mappedCall outright and requires the lane's own EMIT/EXPAND token
  // coverage below) instead of today's unconditional "mapped wins whenever
  // it resolves" precedence. No matching rule leaves `allowMapped`/
  // `allowTranslated` both true, so the branch below is byte-identical to
  // the unmodified code when routing policy is not configured for this row.
  const InLaneRouteDecision routeDecision = resolveInLaneRouteDecision(d, std::string(tables.tensors.laneName()));
  const bool allowMapped = !routeDecision.hasRule ||
      std::find(routeDecision.choices.begin(), routeDecision.choices.end(), "mapped") != routeDecision.choices.end();
  const bool allowTranslated = !routeDecision.hasRule ||
      std::find(routeDecision.choices.begin(), routeDecision.choices.end(), "translated") !=
          routeDecision.choices.end();
  if (mappingResolves && allowMapped) {
    why = admitMappedCallStage(lane, tables, d, mappedProgramStages(d).stages.front(), call);
  } else if (routeDecision.hasRule && !allowTranslated) {
    // The rule requires "mapped" exclusively, and either no mapping resolved
    // or the mapped route is not itself in the rule's choice list (impossible
    // given allowMapped's definition above, but kept explicit): fail closed
    // naming the rule rather than falling through to the lane's own tokens,
    // which the rule never authorized.
    why = RouteVerdict::decline(RouteCause::ROUTING_POLICY,
                                "requires a resolving API mapping ('mapped')" +
                                    (mappingResolves ? std::string() : std::string(": ") + mappingReason))
              .withToken(routeDecision.ruleText);
  } else {
    for (size_t i = 0; why.empty() && i < d.slot.inputs.size(); ++i) {
      const SlotOperand& input = d.slot.inputs[i];
      if (input.quantFormat == QuantFormat::NONE) continue;
      if (!quantizedInputAdmitted(tables, d, i))
        why = std::string(tables.tensors.laneName()) + " does not cover storage " + quantFormatName(input.quantFormat) +
              " (input " + std::to_string(i) + ")";
    }
    if (why.empty()) {
      const KernelStages stages = dispatchStages(d, tables.traits);
      if (!stages.ok()) {
        why = stages.rejection;
      } else if (stages.stages.empty()) {
        why = memberName(d) + " runs as no stage";
      } else {
        why = dispatchStageWidthRejection(stages, tables.traits);
        for (size_t s = 0; why.empty() && s < stages.stages.size(); ++s) {
          why = bindLaneTypes(lane, dispatchLaneTypes(d, stages.stages[s]));
          if (why.empty()) {
            why = admitStage(lane, tables, d, stages, s).within("stage " + std::to_string(s) + ": ");
          }
        }
      }
    }
  }
  if (!why.empty()) {
    if (routeDecision.hasRule) why = why.within("routing policy rule '" + routeDecision.ruleText + "': ");
    return why;
  }
  // An operand whose storage the device's list does not hold (the vendor's tensors have no type
  // for it) is still held by host memory: on a lane that hosts native regions over a device that
  // does, the slot runs its own native op as one region -- the answer a lane's bindTypes gives a
  // type it cannot bind (admissionSuppliesComputeType) -- where the storage half of the device
  // check below declines. identity_bp's integer x, which its body never reads, beside a float
  // gradO the walk bound, declined that way on oneDNN Graph.
  if (tables.traits.nativeRegions != nullptr && device.hostsNativeRegions()) {
    const RouteVerdict unheld = unheldOperandSupply(d, device, tables.tensors.laneName());
    if (!unheld.empty()) return unheld;
  }
  // The device's compute limits bind what the lane itself computes for this
  // member. On the mapped route that is the one resolved call: no stage of the
  // central schedule is walked or emitted, so its computes (a convolution's
  // INT64 position domain, a position program's index type) are not asked of
  // the device -- asked, they declined every mapped convolution on a device
  // that computes FLOAT32 only ("device cpu does not compute in INT64").
  why = RouteVerdict(mappingResolves && allowMapped ? mappedCallDeviceRejection(d, device)
                                                    : dispatchDeviceRejection(d, device))
            .classifiedAs(RouteCause::DEVICE_LIMIT);
  if (!why.empty()) return why;
  why = RouteVerdict(dispatchWorkingSetRejection(d.slot.outputs, device)).classifiedAs(RouteCause::WORKING_SET);
  if (!why.empty()) return why;
  // ADR-0141 Phase 2: every predicate above already answered "legal" from
  // tables alone. probeRowEmission is the one place admission is allowed to
  // ask the lane to run its REAL emission (into a disposable, never-executed
  // context) and convert a throw or a failed verify into an EMISSION_DEFECT
  // decline, or return the lane's own typed verdict for a fact only that
  // emission reaches (a measured library limit) -- a lane with no
  // probeEmission is unaffected (EmissionProbe.h).
  return probeRowEmission(lane, tables, d);
}

// ── emission, per program kind ─────────────────────────────────────────────

// ADR-0194 section 7 amendment (ruling 80608be6): the index space of a MAP that reads its extents from its
// SHAPE_TABLE (RowDispatch::mapReadsShapeTableExtents), as the lane's Index values. It is read from the positions
// stage's rowExtents, which programStages fills over output 0 and a range renames to the kernel argument holding the
// same extent (RowDispatchRange.cpp). The read goes through argumentExtent, the records stageRowCount multiplies.
// An extent of 0 reads as 1, so every divisor is defined; such a call runs no row. Returns false, with `extents`
// empty, for every other dispatch and on a whole-space lane, which reads whole operands.
template <typename Lane>
bool mapRuntimeSpace(Lane& lane, const RowDispatch& d, const KernelStage& stage,
                     std::vector<typename Lane::Index>& extents) {
  extents.clear();
  if (!d.mapReadsShapeTableExtents) return false;
  if constexpr (LaneWholeSpace<Lane>::value) {
    (void)lane;
    (void)stage;
    return false;
  } else if constexpr (!HasArgumentExtent<Lane>::value) {
    (void)lane;
    (void)stage;
    THROW_EXCEPTION("mapRuntimeSpace: a MAP reads its extents from its SHAPE_TABLE on a lane that reads no extent "
                    "from one (ADR-0194)");
    return false;
  } else {
    if (stage.rowExtents.size() != d.map.space.size())
      THROW_EXCEPTION("mapRuntimeSpace: the MAP's positions stage names no row extent per index-space axis");
    for (const KernelStageExtent& extent : stage.rowExtents) {
      if (!lane.runtimeExtents(extent.argument))
        THROW_EXCEPTION("mapRuntimeSpace: a row extent names an argument the kernel's SHAPE_TABLE holds no record of");
      const typename Lane::Index value = lane.argumentExtent(extent.argument, extent.axis);
      extents.push_back(lane.select(lane.less(value, lane.constant(1)), lane.constant(1), value));
    }
    return true;
  }
}

// `runtimeSpace`: the index space's run-time extents (mapRuntimeSpace) when the MAP reads them from its SHAPE_TABLE,
// null otherwise. Null binds every stream exactly as before.
template <typename Lane>
void bindMapStreams(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, DispatchIO<Lane>& io,
                    const std::vector<typename Lane::Index>* runtimeSpace = nullptr) {
  using Index = typename Lane::Index;
  using Value = typename Lane::Value;
  const size_t tensors = d.slot.inputs.size();
  DispatchIO<Lane>* pio = &io;
  for (const KernelExprMapInput& input : d.map.inputs) {
    if (kernelExprMapFills(input)) continue;
    const int stream = input.stream;
    if (input.boundWord >= 0) {
      // ADR-0194 BOUND_WORDS: the word's T[1] runtime operand, kernel input tensors + its state index. Every
      // position reads its element 0; the MAP's step 1 widens it like any stored element.
      const int word = static_cast<int>(tensors) + runtimeBoundWordState(d, input.boundWord);
      if constexpr (LaneWholeSpace<Lane>::value) {
        lane.bindStream(stream, [pio, word](Index, char) -> Value { return pio->read(word, {}); });
      } else {
        lane.bindStream(stream, [pio, word](Index, char) -> Value { return pio->read(word, {pio->constant(0)}); });
      }
      continue;
    }
    int source = stream;
    LongType shift = 0;
    bool shifted = false;
    if (stream >= 0 && static_cast<size_t>(stream) >= tensors) {
      const auto& use = d.shiftedReads.at(static_cast<size_t>(stream) - tensors);
      source = use.first;
      shift = use.second;
      shifted = true;
    }
    if constexpr (LaneWholeSpace<Lane>::value) {
      if (shifted) {
        const auto graph = shiftedMapReadGraph(d, source, shift);
        std::vector<Value> inputs;
        for (size_t ordinal = 0; ordinal < tensors; ++ordinal)
          inputs.push_back(io.read(static_cast<int>(ordinal), {}));
        const kernel_templates::Emitter<Lane> emitter{lane, tables};
        // A stream presents stored elements: the MAP's step 1 converts every read, this one
        // included (MapTemplates.h bodyInputValue). The shifted read is a movement -- its graph's
        // root is the gather itself -- so the gather keeps its element as stored. Under the
        // dispatch's own gather widening (Emitter::map) the stream held a compute-type value that
        // step 1 then widened a second time as if it were storage.
        const ExprGatherConversion<Value> stored = [](int32_t, const Value& element, DataType) { return element; };
        // The typed plan holds the gathered element as stored too (shiftedMapReadTypes), the same
        // declaration admitStage's whole MAP branch admits the read under.
        const ExprInputTypes storedTypes = shiftedMapReadTypes(d);
        lane.bind(graph, std::move(inputs));
        const auto emission =
            emitExpr(lane, tables.exprs, graph, nullptr, nullptr, nullptr, &stored, nullptr, &storedTypes);
        if (!emission.success) {
          const std::string message = std::string(tables.exprs.laneName()) + " failed an admitted shifted read: " +
                                      emission.error;
          THROW_EXCEPTION(message.c_str());
        }
        const Value value = emitter.broadcast(emission.value, d.map.space);
        lane.bindStream(stream, [value](Index, char) -> Value { return value; });
      } else {
        lane.bindStream(stream, [pio, source](Index, char) -> Value { return pio->read(source, {}); });
      }
    } else {
    const std::vector<LongType> shape = d.slot.inputs.at(static_cast<size_t>(source)).shape;
    if (runtimeSpace != nullptr) {
      // ADR-0194 section 7 amendment (ruling 80608be6): a positions MAP's READ position is its row, the same rule the
      // MAP's write uses. Under run-time extents the stream decomposes the row over the index space's live extents.
      // It reads its input at the coordinates the read's per-axis map places (kernelExprReadAxes, the planner's own
      // placement; a unit axis at 0) through the lane's table-driven strides. The position READ folded from the
      // plan's scales is not read.
      std::vector<int> axes;
      if (shifted || !kernelExprReadAxes(shape, input.read, d.map.space, axes))
        THROW_EXCEPTION("bindMapStreams: a MAP reading its extents from its SHAPE_TABLE has a read no per-axis map "
                        "states");
      const std::vector<Index> space = *runtimeSpace;
      const size_t rank = shape.size();
      lane.bindStream(stream, [pio, source, axes, space, rank](Index, char) -> Value {
        const std::vector<Index> at = pio->decomposeRuntime(space, space.size(), pio->row(), 'c');
        std::vector<Index> coords(rank, pio->constant(0));
        for (size_t axis = 0; axis < axes.size(); ++axis)
          if (axes[axis] >= 0) coords[static_cast<size_t>(axes[axis])] = at[axis];
        return pio->read(source, coords);
      });
      continue;
    }
    // A shifted read's own coordinate decomposes over the shared index space (d.map.space), never the
    // source operand's own shape: cross's source shares the index space's shape so the two coincide,
    // but a last-axis-halves source (describeLastAxisHalves) does not -- its last axis is double the
    // index space's, so decomposing the flat position against its own (larger) shape would misread
    // every row past the first. The source's own shape still gives the shift's wraparound extent below.
    const std::vector<LongType> decomposeShape = shifted ? d.map.space : shape;
    lane.bindStream(stream, [pio, source, shape, decomposeShape, shift, shifted](Index position, char order) -> Value {
      std::vector<Index> coords = coordinatesOf(decomposeShape, position, order, *pio);
      if (shifted && !coords.empty()) {
        const LongType extent = std::max<LongType>(1, shape.back());
        const LongType offset = ((shift % extent) + extent) % extent;
        coords.back() = pio->remainder(pio->add(coords.back(), pio->constant(offset)), pio->constant(extent));
      }
      return pio->read(source, coords);
    });
    }
  }
}

// A staged matmul program's own combine stage (RowDispatch::matmulCombines):
// folds its two scratch operands (or scales its one operand, for SCALE)
// through matmulCombineGraph's own small ExprGraph -- the same declarative
// e.map walk MatmulProgram::epilogue already reaches, never a hand-rolled
// per-lane add/multiply. `io` is the dispatch's own (unnarrowed) IO, so
// combine.output's dual encoding resolves exactly like any other stage's
// real output index when it names one.
template <typename Lane>
void emitMatmulScratchCombine(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                              const KernelStage& stage, const MatmulScratchCombine& combine, DispatchIO<Lane>& io,
                              const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  const auto position = io.row();
  // Every operand -- scratch or real -- is read and written at its own
  // declared type (intermediates are tensors), so the combine widens
  // whatever it reads into d.compute and narrows its result back out to
  // whichever operand it writes, the same rule for scratch and real.
  const kernel_templates::Emitter<Lane> mapper{lane, tables};
  const auto readOperand = [&](int ordinal, bool isRealInput) -> Value {
    if (!isRealInput) {
      const DataType storage = d.matmulScratchTypes.at(static_cast<size_t>(ordinal));
      const Value read = lane.loadScratch(io.scratchSlot(ordinal), position);
      return storage == d.compute ? read : mapper.widen(read, storage);
    }
    const std::vector<LongType>& shape = d.slot.inputs.at(static_cast<size_t>(ordinal)).shape;
    const std::vector<Index> coords = coordinatesOf(shape, position, 'c', io);
    const DataType storage = d.slot.inputs.at(static_cast<size_t>(ordinal)).type;
    const Value read = io.read(ordinal, coords);
    return storage == d.compute ? read : mapper.widen(read, storage);
  };
  const Value left = readOperand(combine.left, combine.leftIsRealInput);
  const std::vector<Value> inputs{left};
  Value combined = mapper.map(matmulCombineGraph(combine.op, combine.rightScale), inputs, {});
  const DataType outputType = matmulCombineWritesScratch(combine.output)
      ? d.matmulScratchTypes.at(static_cast<size_t>(matmulCombineScratchOrdinal(combine.output)))
      : d.slot.outputs.at(static_cast<size_t>(combine.output)).type;
  if (outputType != d.compute) combined = mapper.narrow(combined, outputType, d.compute);
  if (matmulCombineWritesScratch(combine.output)) {
    storeMemberRegion(
        stage, io,
        [&]() { lane.storeScratch(io.scratchSlot(matmulCombineScratchOrdinal(combine.output)), position, combined); },
        epilogue);
    return;
  }
  const SlotOperand& output = d.slot.outputs.at(static_cast<size_t>(combine.output));
  const std::vector<LongType>& shape = output.shape;
  storeMemberRegion(
      stage, io, [&]() { io.write(combine.output, coordinatesOf(shape, io.row(), 'c', io), combined); }, epilogue);
}

// A staged matmul combine's whole-space counterpart: the same
// matmulCombineGraph (declarative, lane-agnostic) `emitMatmulScratchCombine`
// evaluates, but addressed as one whole-tensor Value instead of a per-position
// `io.row()` loop. Reads through DispatchIO::read (real input) or the raw,
// no-reshape DispatchIO::readScratchOperandRaw (scratch input, since a SCALE
// combine's math needs no shape); writes through the generic
// DispatchIO::write (real output) or DispatchIO::writeScratchOperand
// (scratch output). Only reachable when LaneWholeSpace<Lane>::value AND
// traits.wholeSpaceReshapeLegal admitted this dispatch (RowDispatchStages.cpp).
template <typename Lane>
void emitMatmulScratchCombineWhole(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                   const MatmulScratchCombine& combine, DispatchIO<Lane>& io) {
  using Value = typename Lane::Value;
  const kernel_templates::Emitter<Lane> mapper{lane, tables};
  Value left;
  DataType leftStorage;
  // The combine is elementwise, so it keeps its operand's whole shape: the
  // real input's own shape, or a scratch ordinal's flat extent (whole-space
  // scratch is held flat, readScratchOperandRaw). Emitter::map broadcasts its
  // result to this shape, and {} would name a 0-d target.
  std::vector<LongType> leftShape;
  if (combine.leftIsRealInput) {
    leftStorage = d.slot.inputs.at(static_cast<size_t>(combine.left)).type;
    leftShape = d.slot.inputs.at(static_cast<size_t>(combine.left)).shape;
    left = io.read(combine.left, {});
  } else {
    leftStorage = d.matmulScratchTypes.at(static_cast<size_t>(combine.left));
    leftShape = {d.matmulScratchElements.at(static_cast<size_t>(combine.left))};
    left = io.readScratchOperandRaw(combine.left);
  }
  if (leftStorage != d.compute) left = mapper.widen(left, leftStorage);
  Value combined = mapper.map(matmulCombineGraph(combine.op, combine.rightScale), {left}, leftShape);
  const DataType outputType = matmulCombineWritesScratch(combine.output)
      ? d.matmulScratchTypes.at(static_cast<size_t>(matmulCombineScratchOrdinal(combine.output)))
      : d.slot.outputs.at(static_cast<size_t>(combine.output)).type;
  if (outputType != d.compute) combined = mapper.narrow(combined, outputType, d.compute);
  if (matmulCombineWritesScratch(combine.output)) {
    const int outputOrdinal = matmulCombineScratchOrdinal(combine.output);
    io.writeScratchOperand(outputOrdinal, {d.matmulScratchElements.at(static_cast<size_t>(outputOrdinal))}, {},
                           combined);
    return;
  }
  io.write(combine.output, {}, mapper.reshape(combined, d.slot.outputs.at(static_cast<size_t>(combine.output)).shape));
}

// A REDUCE member's scratch-bound data source, at `coords`: the shared
// RangeSource build emitMemberStage's REDUCE case uses for its three own
// read shapes (whole-space identity, whole-space fold, streamed fold).
template <typename Lane>
typename Lane::Value readReduceScratchOperand(int ordinal, const std::vector<LongType>& shape,
                                               const std::vector<typename Lane::Index>& coords,
                                               DispatchIO<Lane>& io) {
  RangeSource rs;
  rs.scratch = ordinal;
  rs.scratchShape = shape;
  return io.readScratchOperand(rs, coords);
}

// `epilogue` runs right after the member's stored value, in the same region
// (the leader region of a lanes > 1 stage): a range's MAP members run there.
template <typename Lane>
void emitMemberStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStages& stages,
                     size_t s, const MemberWiring& wiring, std::vector<std::vector<typename Lane::Value>>& edges,
                     const std::function<void()>& epilogue) {
  using Index = typename Lane::Index;
  using Value = typename Lane::Value;
  const KernelStage& stage = stages.stages.at(s);
  // The outermost call names the kernel stage the lane compiles; a part's
  // nested call keeps that stage's scratch binding.
  const std::vector<int>& boundScratch = wiring.scratch.empty() ? stage.scratch : wiring.scratch;
  // Every nested member part emits under its own dispatchLaneTypes and ProgramPresentationScope (matching
  // admitStage's own part recursion) and restores the parent's LaneTypes afterwards so storage-only FILL /
  // CAST parts do not inherit a parent composite's promoted compute binding.
  const auto emitBoundMemberPart = [&](const RowDispatch& part, const KernelStages& partStages, size_t innerIndex,
                                       const MemberWiring& own) {
    const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(part, partStages.stages.at(innerIndex)));
    if (!bound.empty()) THROW_EXCEPTION(bound.text().c_str());
    ProgramPresentationScope partPresentation(programPresentation(tables, partStages.stages.at(innerIndex)));
    emitMemberStage(lane, tables, part, partStages, innerIndex, own, edges, epilogue);
    const RouteVerdict restored = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restored.empty()) THROW_EXCEPTION(restored.text().c_str());
  };
  // A separable convolution's own staged part (dispatchSeparableConvolutionParts):
  // the part's own extended operand indices (RowDispatch::partInputRoles,
  // matmulOperandIsScratch's encoding, realCount = this dispatch's own real
  // `slot.inputs.size()`) are scratch-bound exactly like a composed MATMUL
  // row's own matmulParts part (ADR-0156 4a); a part that fills scratch
  // (RowDispatch::partOutputScratch) writes through DispatchIO::write's own
  // outputScratch redirect, never through `own.outputs`; a part that writes
  // a real output names it through RowDispatch::matmulAddressing.outputIndex
  // when its own sequence index (stage.part) is not that real output's index
  // (every part here but a lucky coincidence: separable's own part order is
  // never its row's own output order). The part is then emitted through the
  // SAME recursive call the matmulPartOf branch below uses, which reaches
  // the generic CONVOLUTION emission further down unchanged.
  if (d.kind == RowProgramKind::CONVOLUTION && isSeparableConvolutionWithPointwise(d)) {
    const SeparableConvolutionParts separable = dispatchSeparableConvolutionParts(d);
    if (!separable.ok()) THROW_EXCEPTION(separable.rejection.c_str());
    if (stage.part < 0 || static_cast<size_t>(stage.part) >= separable.parts.size())
      THROW_EXCEPTION("a separable convolution stage names no part");
    const RowDispatch& part = separable.parts[static_cast<size_t>(stage.part)];
    KernelStages partStages = dispatchStages(part, tables.traits);
    if (!partStages.ok()) THROW_EXCEPTION(partStages.rejection.c_str());
    // The part's own inner stage this flattened outer stage is
    // (stage.composedStage, dispatchStages' own numbering, re-derived here,
    // never cached).
    const size_t innerIndex = static_cast<size_t>(stage.composedStage < 0 ? 0 : stage.composedStage);
    if (innerIndex >= partStages.stages.size())
      THROW_EXCEPTION("a separable convolution part names no stage of its own");
    MemberWiring own = wiring;
    own.scratch = boundScratch;
    const size_t realInputs = d.slot.inputs.size();
    own.outputs = part.partOutputScratch >= 0
        ? std::vector<int>{}
        : std::vector<int>{wiring.outputs.at(static_cast<size_t>(
              part.matmulAddressing.outputIndex >= 0 ? part.matmulAddressing.outputIndex : stage.part))};
    std::vector<RangeSource> local;
    for (int role : part.partInputRoles) {
      if (!matmulOperandIsScratch(role, realInputs)) {
        local.push_back(wiring.inputs.at(static_cast<size_t>(role)));
        continue;
      }
      RangeSource source;
      source.scratch = matmulScratchOrdinal(role, realInputs);
      source.scratchShape = part.slot.inputs.at(local.size()).shape;
      local.push_back(source);
    }
    own.inputs = std::move(local);
    if (part.partOutputScratch >= 0) {
      RangeSource sink;
      sink.scratch = part.partOutputScratch;
      sink.scratchShape = part.slot.outputs.at(0).shape;
      own.outputScratch = {sink};
    }
    // A part whose own inner stage needs staged GEMM scratch: rebase that
    // stage onto the ordinals appendPartStages bound at the tail of this
    // flattened stage's own `.scratch`. The shared rule lives in
    // rebaseFlattenedPartScratch, and the matmulPartOf branch below uses it
    // too. It is re-derived each time, never cached (ADR-0141).
    rebaseFlattenedPartScratch(partStages, innerIndex, stage.scratch);
    emitBoundMemberPart(part, partStages, innerIndex, own);
    return;
  }
  // A backward pair's stage emits its part as the forward GEMM it is: the
  // part reads the slot's inputs under their own numbering (rebased) and
  // writes its one result into slot output `stage.part`.
  if (const RowDispatch* part = matmulPartOf(d, stage)) {
    // A row-call part reads its SCALAR_INTEGRAL words at its base in the composite's SHAPE_TABLE (ruling a6ef380a).
    const PartArgumentScope partArguments(part->partArgumentBase);
    MemberWiring own = wiring;
    own.scratch = boundScratch;
    const MatmulAddressing& pa = part->matmulAddressing;
    own.outputSliceAxis = pa.outputSliceAxis;
    own.outputSliceOrdinalSource = RangeSource{};
    // A scratch-bound part (matmulPartWritesScratch) never reaches `stored`
    // below through `io.write` -- it writes via writeScratchOperand instead
    // -- so own.outputs is unused and left empty rather than indexed, since
    // a staged row's part count can exceed its real output count (stage.part
    // would throw std::out_of_range against wiring.outputs otherwise, e.g.
    // lora_matmul's 3 GEMM parts over 1 real output). A real-output-writing
    // part names which output explicitly via pa.outputIndex when part count
    // and output count diverge (lora_matmul_bp); outputIndex defaults to -1,
    // falling back to stage.part, the only option every pre-existing
    // independent-parts row (matmulBackwardPair / matmulComposedReducePair /
    // operand lists, part count == output count there) ever needed.
    own.outputs = matmulPartWritesScratch(*part)
        ? std::vector<int>{}
        : std::vector<int>{wiring.outputs.at(static_cast<size_t>(pa.outputIndex >= 0 ? pa.outputIndex : stage.part))};
    // ADR-0184 D2: a multi-result part's result k >= 1 targets the real output its sink names, or -1 when the
    // result is scratch-bound (own.outputScratch below; DispatchIO::write redirects a bound output before it
    // reads any target).
    if (!part->partMoreResultSinks.empty()) {
      if (own.outputs.empty()) own.outputs.push_back(-1);
      for (const RowDispatch::PartResultSink& sink : part->partMoreResultSinks)
        own.outputs.push_back(sink.realOutput >= 0 ? wiring.outputs.at(static_cast<size_t>(sink.realOutput)) : -1);
    }
    const auto edgeRetypesForLane = [&](const SlotOperand& operand, DataType held) {
      if (stagedScratchEdgeRetypes(operand, held)) return true;
      if constexpr (HasScratchRetype<Lane>::value) {
        return operand.liveType != DataType::UNKNOWN && held != DataType::UNKNOWN && operand.type != held;
      }
      return false;
    };
    const auto recordRealOutputRetype = [&](size_t partOutIdx, int parentOutputIdx) {
      if (parentOutputIdx < 0 || static_cast<size_t>(parentOutputIdx) >= d.slot.outputs.size() ||
          partOutIdx >= part->slot.outputs.size())
        return;
      const DataType held = d.slot.outputs[static_cast<size_t>(parentOutputIdx)].type;
      if (!edgeRetypesForLane(part->slot.outputs[partOutIdx], held)) return;
      if (own.outputRetypes.size() <= partOutIdx) own.outputRetypes.resize(partOutIdx + 1, DataType::UNKNOWN);
      own.outputRetypes[partOutIdx] = held;
    };
    if (!matmulPartWritesScratch(*part)) {
      recordRealOutputRetype(0, pa.outputIndex >= 0 ? pa.outputIndex : stage.part);
    }
    for (size_t k = 0; k < part->partMoreResultSinks.size(); ++k) {
      if (part->partMoreResultSinks[k].realOutput >= 0) {
        recordRealOutputRetype(k + 1, part->partMoreResultSinks[k].realOutput);
      }
    }
    // A staged part's scratch-bound role (RowDispatch.h's
    // matmulOperandIsScratch, an EXTENDED index past the parent's own real
    // `slot.inputs.size()`) has no entry in `wiring.inputs` yet -- `wiring`
    // is the parent's own (never resized for this), so this is the one place
    // that grows `own.inputs` to cover it, with the part's own synthetic
    // dense operand's shape (matmulScratchOperand) as the fold DispatchIO's
    // readScratchOperand needs.
    const size_t realInputs = d.slot.inputs.size();
    // ADR-0156 v3: `d` here is still the composite row (matmulPartOf hasn't
    // recursed yet), so its own scratch-ordinal count and full real-output
    // target table are both available directly; carried onto `own` so a
    // REDUCE-kind part's own recursive emission (which never reaches
    // `own.inputs` at all -- the REDUCE case below reads `contract.dataSrcs`
    // through `wiring.parentScratchCount`/`parentOutputTargets` instead) can
    // still decode a real-output-encoded role once `d` there is `*part`.
    const size_t scratchCount = d.matmulScratchTypes.size();
    own.parentOutputTargets = wiring.outputs;
    own.parentScratchCount = scratchCount;
    // Every scratch-bound RangeSource's shape must hold exactly its ordinal's
    // declared element count (d.matmulScratchElements, sized in
    // describeRowGraph from the node that owns the ordinal). A streamed lane
    // addresses scratch by flat offset and never notices a mismatch; a
    // whole-space lane's readScratchOperand reshapes the stored value to this
    // shape, so a wrong shape must fail here, not deep inside the lane.
    const auto checkScratchShape = [&](int ordinal, const std::vector<LongType>& shape, const char* what) {
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= d.matmulScratchElements.size()) {
        const std::string message = std::string("RowDispatch: ") + what + " names an undeclared scratch ordinal";
        THROW_EXCEPTION(message.c_str());
      }
      LongType elements = 1;
      for (LongType dim : shape) elements *= dim;
      if (elements != d.matmulScratchElements[static_cast<size_t>(ordinal)]) {
        const std::string message = std::string("RowDispatch: ") + what +
            " declares a shape whose element count differs from its scratch ordinal's declared element count";
        THROW_EXCEPTION(message.c_str());
      }
    };
    // ADR-0141 storage views across scratch: a read through a view of the ordinal at another type is reinterpreted
    // at the view (RangeSource::scratchRetype, stagedScratchEdgeRetypes).
    const auto readRetypeOf = [&](const SlotOperand& operand, int ordinal) {
      return edgeRetypesForLane(operand, d.matmulScratchTypes.at(static_cast<size_t>(ordinal))) ? operand.type
                                                                                               : DataType::UNKNOWN;
    };
    const auto ensureScratchSource = [&](int index) {
      if (matmulOperandIsRealOutput(index, realInputs, scratchCount)) {
        const size_t at = static_cast<size_t>(index);
        if (own.inputs.size() <= at) own.inputs.resize(at + 1);
        RangeSource source;
        const int parentOut = matmulRealOutputIndex(index, realInputs, scratchCount);
        source.realOutput = wiring.outputs.at(static_cast<size_t>(parentOut));
        if (at < part->slot.inputs.size() && static_cast<size_t>(parentOut) < d.slot.outputs.size() &&
            edgeRetypesForLane(part->slot.inputs[at], d.slot.outputs[static_cast<size_t>(parentOut)].type)) {
          source.scratchRetype = part->slot.inputs[at].type;
        }
        own.inputs[at] = source;
        return;
      }
      if (!matmulOperandIsScratch(index, realInputs)) return;
      const size_t at = static_cast<size_t>(index);
      if (own.inputs.size() <= at) own.inputs.resize(at + 1);
      RangeSource source;
      source.scratch = matmulScratchOrdinal(index, realInputs);
      source.scratchShape = part->slot.inputs.at(at).shape;
      checkScratchShape(source.scratch, source.scratchShape, "a staged part's scratch-bound operand");
      source.scratchRetype = readRetypeOf(part->slot.inputs.at(at), source.scratch);
      own.inputs[at] = source;
    };
    // Every extended index of the part's own operands is scratch-bound OR
    // (ADR-0156 v3) names a sibling node's real output directly, whatever
    // the part's row kind (ADR-0156 4a): MatmulAddressing names a GEMM
    // part's roles, but a gather/select part reads its operands through
    // io.read, which resolves the same RangeSource for every program kind.
    // (An index between two placed roles is an unbound placeholder: skipped.)
    if (part->partInputRoles.empty()) {
      for (size_t at = 0; at < realInputs && at < part->slot.inputs.size() && at < own.inputs.size(); ++at) {
        if (part->slot.inputs[at].type != DataType::UNKNOWN &&
            edgeRetypesForLane(part->slot.inputs[at], d.slot.inputs[at].type)) {
          own.inputs[at].scratchRetype = part->slot.inputs[at].type;
        }
      }
      for (size_t at = realInputs; at < part->slot.inputs.size(); ++at)
        if (part->slot.inputs[at].type != DataType::UNKNOWN) ensureScratchSource(static_cast<int>(at));
    } else {
      // A part of any other row kind keeps its own operand order: operand k
      // reads the parent role partInputRoles[k], a real input's own source,
      // a scratch buffer at the part's own dense operand shape, or (ADR-0156
      // v3) a sibling node's real output directly.
      std::vector<RangeSource> local;
      for (size_t k = 0; k < part->partInputRoles.size(); ++k) {
        const int role = part->partInputRoles[k];
        if (matmulOperandIsRealOutput(role, realInputs, scratchCount)) {
          RangeSource source;
          const int parentOut = matmulRealOutputIndex(role, realInputs, scratchCount);
          source.realOutput = wiring.outputs.at(static_cast<size_t>(parentOut));
          if (k < part->slot.inputs.size() && static_cast<size_t>(parentOut) < d.slot.outputs.size() &&
              edgeRetypesForLane(part->slot.inputs[k], d.slot.outputs[static_cast<size_t>(parentOut)].type)) {
            source.scratchRetype = part->slot.inputs[k].type;
          }
          local.push_back(source);
          continue;
        }
        if (!matmulOperandIsScratch(role, realInputs)) {
          RangeSource source = wiring.inputs.at(static_cast<size_t>(role));
          if (role >= 0 && static_cast<size_t>(role) < d.slot.inputs.size() && k < part->slot.inputs.size() &&
              edgeRetypesForLane(part->slot.inputs[k], d.slot.inputs[static_cast<size_t>(role)].type)) {
            source.scratchRetype = part->slot.inputs[k].type;
          }
          local.push_back(source);
          continue;
        }
        RangeSource source;
        source.scratch = matmulScratchOrdinal(role, realInputs);
        source.scratchShape = part->slot.inputs.at(k).shape;
        checkScratchShape(source.scratch, source.scratchShape, "a staged part's scratch-bound operand");
        source.scratchRetype = readRetypeOf(part->slot.inputs.at(k), source.scratch);
        local.push_back(source);
      }
      own.inputs = std::move(local);
    }
    if (!part->runtimeState.empty()) {
      for (size_t state = 0; state < part->runtimeState.size(); ++state) {
        if (runtimeStateContent(*part, state) != RuntimeStateContent::GENERATOR) continue;
        size_t parentGen = d.runtimeState.size();
        for (size_t ps = 0; ps < d.runtimeState.size(); ++ps) {
          if (runtimeStateContent(d, ps) == RuntimeStateContent::GENERATOR) {
            parentGen = ps;
            break;
          }
        }
        if (parentGen >= d.runtimeState.size())
          THROW_EXCEPTION("a staged part carries a GENERATOR operand that its composite dispatch does not bind");
        own.inputs.push_back(wiring.inputs.at(realInputs + parentGen));
      }
    }
    // A staged part's output is scratch-bound through any of the three
    // kind-specific fields matmulPartWritesScratch treats as one fact:
    // partOutputScratch (row-call part), MatmulAddressing::outputScratch
    // (GEMM part) or reduceOutputs.front().outputScratch (REDUCE part). A
    // whole-space GEMM emission writes through io.write(0, ...), which only
    // redirects to scratch when io.outputScratch is bound; recognizing only
    // the first field made every scratch-bound GEMM part on a whole-space
    // lane write real output 0 and leave its own ordinal unwritten. Streamed
    // GEMM/REDUCE emission checks its own field before io.write, so only
    // whole-space lanes exposed it. A REDUCE part binds each of its outputs.
    std::vector<int> outputScratchOrdinals;
    if (part->partOutputScratch >= 0 || !part->partMoreResultSinks.empty()) {
      // A row-call part: result 0's ordinal (-1 when it writes a real output), then (ADR-0184 D2) each later
      // result's (-1 for a real-output result), so sinks[k] is result k's.
      outputScratchOrdinals = {part->partOutputScratch};
      for (const RowDispatch::PartResultSink& sink : part->partMoreResultSinks)
        outputScratchOrdinals.push_back(sink.scratch);
    } else if (pa.outputScratch >= 0) {
      outputScratchOrdinals = {pa.outputScratch};
    } else {
      for (const ReduceContract& r : part->reduceOutputs) outputScratchOrdinals.push_back(r.outputScratch);
    }
    std::vector<RangeSource> sinks(outputScratchOrdinals.size());
    bool anySink = false;
    for (size_t k = 0; k < outputScratchOrdinals.size(); ++k) {
      if (outputScratchOrdinals[k] < 0) continue;
      sinks[k].scratch = outputScratchOrdinals[k];
      sinks[k].scratchShape = part->slot.outputs.at(k).shape;
      checkScratchShape(sinks[k].scratch, sinks[k].scratchShape, "a staged part's scratch-bound output");
      // A write through a view of the ordinal at another type is reinterpreted at the ordinal's own type.
      const DataType held = d.matmulScratchTypes.at(static_cast<size_t>(sinks[k].scratch));
      if (edgeRetypesForLane(part->slot.outputs.at(k), held)) sinks[k].scratchRetype = held;
      anySink = true;
    }
    if (anySink) own.outputScratch = std::move(sinks);
    if (pa.outputSliceAxis >= 0) {
      if (pa.outputSliceOrdinal < 0)
        THROW_EXCEPTION("RowDispatch: a slice-store part names no slice ordinal scratch");
      checkScratchShape(pa.outputSliceOrdinal, {1}, "a slice-store part's ordinal scratch");
      own.outputSliceOrdinalSource.scratch = pa.outputSliceOrdinal;
      own.outputSliceOrdinalSource.scratchShape = {1};
    }
    ResolvedProgramCall partCall;
    std::string partReason;
    const bool partMapped = pa.outputSliceAxis < 0 && mappedCall(tables, *part, partCall, partReason);
    KernelStages partStages = partMapped ? mappedProgramStages(*part) : dispatchStages(*part, tables.traits);
    if (!partStages.ok()) THROW_EXCEPTION(partStages.rejection.c_str());
    // A mapped part is its one API call (mappedProgramStages). Otherwise this
    // flattened stage is the part's own inner stage stage.composedStage (the
    // admission above), with its local scratch rebased onto the ordinals that
    // appendPartStages bound at the tail of this stage's `.scratch`.
    const size_t innerIndex =
        partMapped ? 0 : static_cast<size_t>(stage.composedStage < 0 ? 0 : stage.composedStage);
    if (innerIndex >= partStages.stages.size()) THROW_EXCEPTION("a staged part names no stage of its own");
    if (!partMapped) rebaseFlattenedPartScratch(partStages, innerIndex, stage.scratch);
    if (!part->partInputRoles.empty()) {
      // A row-call part's body gathers its OWN operands (partInputRoles numbering): bind its own operand storages
      // and the kernel input each gather ordinal loads -- a real-input role is that kernel input, any other role
      // none (-1; the admission above declines a gather of one). Without it the part's gather k loaded the kernel's
      // input k (ggml_qmatmul's dequantize part read the activations as its packed bytes).
      ExprGatherSources partSources = dispatchGatherSources(tables, part->slot.inputs);
      partSources.kernelInputs.reserve(part->partInputRoles.size());
      for (const int role : part->partInputRoles) {
        const bool kernelInput = role >= 0 && !matmulOperandIsRealOutput(role, realInputs, scratchCount) &&
                                 !matmulOperandIsScratch(role, realInputs);
        partSources.kernelInputs.push_back(kernelInput ? static_cast<int32_t>(role) : -1);
      }
      ExprGatherSourcesScope partGathers(std::move(partSources));
      emitBoundMemberPart(*part, partStages, innerIndex, own);
      return;
    }
    emitBoundMemberPart(*part, partStages, innerIndex, own);
    return;
  }
  if (const MatmulScratchCombine* combine = matmulCombineOf(d, stage)) {
    // A streamed lane's combine (emitMatmulScratchCombine) is a per-position
    // concept that cannot type-check against a whole-tensor lane's Index
    // arithmetic (ACL, NNAPI, OpenVINO, oneDNN Graph, MLX, StableHLO implement
    // no per-element Index primitives at all); `if constexpr` on
    // LaneWholeSpace<Lane> removes that branch entirely for them, the same
    // split every other streamed/whole-space branch in this file uses. The
    // whole-space branch runs emitMatmulScratchCombineWhole instead, which
    // addresses the SAME MatmulScratchCombine through the central
    // DispatchIO::readScratchOperandRaw/writeScratchOperand whole-space table
    // (RowDispatch.h) -- never a lane-resident scratch primitive.
    if constexpr (!LaneWholeSpace<Lane>::value) {
      DispatchIO<Lane> combineIo = memberIO(lane, wiring, edges);
      combineIo.stageScratch = boundScratch;
      combineIo.extent = stage.rows;
      emitMatmulScratchCombine(lane, tables, d, stage, *combine, combineIo, epilogue);
      return;
    } else {
      DispatchIO<Lane> combineIo = memberIO(lane, wiring, edges);
      combineIo.stageScratch = boundScratch;
      combineIo.tables = &tables;
      emitMatmulScratchCombineWhole(lane, tables, d, *combine, combineIo);
      if (epilogue) epilogue();
      return;
    }
  }
  constexpr bool whole = LaneWholeSpace<Lane>::value;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  DispatchIO<Lane> io = memberIO(lane, wiring, edges);
  io.stageScratch = boundScratch;
  io.extent = stage.rows;
  io.tables = &tables;
  ResolvedProgramCall call;
  std::string mappingReason;
  // ADR-0167 per-op routing policy, Level 3: must agree with admitSlot<Lane>
  // above on which route this row/dtype/lane actually takes -- mappedCall()
  // is a pure function of (tables, d), so without this gate a rule that made
  // admission choose "translated" (skipping mappedCall) would still find the
  // SAME mapping here and silently emit DELEGATE/TRANSLATE instead of the
  // token program admission actually committed to.
  const bool mappingResolves = mappedCall(tables, d, call, mappingReason);
  const InLaneRouteDecision routeDecision = resolveInLaneRouteDecision(d, std::string(tables.tensors.laneName()));
  const bool allowMapped = !routeDecision.hasRule ||
      std::find(routeDecision.choices.begin(), routeDecision.choices.end(), "mapped") != routeDecision.choices.end();
  if (mappingResolves && allowMapped) {
    if constexpr (HasMappedCall<Lane>::value) {
      std::vector<Value> operands;
      for (int input : call.inputs) operands.push_back(io.read(input, {}));
      // ADR-0159 §3w: a widened call runs under admitMappedCallStage's binding (compute rebound to the view's)
      // with its conversions around the vendor, and the stage's own binding is restored before the writes.
      if (call.widening.active) {
        const RouteVerdict bound = bindLaneTypes(lane, mappedCallLaneTypes(d, stage, call));
        if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
      }
      const kernel_templates::AccumulatorRegion region = mappedCallRegion(lane, d, stage, call);
      const std::vector<Value> results =
          emitWidenedMappedCall(lane, e, call, operands, mappedCallOperandTypes(d, call),
                                mappedCallResultTypes(d, call), mappedCallResultShapes(d, call), &region);
      if (call.widening.active) {
        const RouteVerdict restored = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
        if (!restored.empty()) THROW_EXCEPTION(restored.c_str());
      }
      if (results.size() != call.outputs.size())
        THROW_EXCEPTION("mapped API returned a different number of results than its declared ABI");
      for (size_t i = 0; i < results.size(); ++i) io.write(call.outputs[i], {}, results[i]);
      DSP_DIAG(COMPILE, "%s: %s API %s revision %d", tables.tensors.laneName(),
          call.route == ProgramRoute::DELEGATE ? "DELEGATE" : "TRANSLATE", call.api.c_str(), call.revision);
      if (epilogue) epilogue();
      return;
    } else {
      THROW_EXCEPTION("mapped API emission reached a lane without its generic mapped-call hook");
    }
  }
  const auto stored = [&](const std::function<void()>& store) { storeMemberRegion(stage, io, store, epilogue); };
  // CONVOLUTION is handled on its own, never through the shared `output = stage.part` branch
  // below: a staged (case (c)) row's part 0 is the GEMM's own CONTRACT-only part, which writes
  // its raw result into the plan's scratch (inside emitScheduledConvolution, via
  // io.writeScratchOperand) rather than any `d.slot.outputs` entry, and part 1 is always the
  // row's one real output (index 0) -- never `d.slot.outputs.at(stage.part)`, which a staged
  // plan's part 1 would misread as a second declared output a forward convolution never has
  // (ConvolutionGemmTemplates.h's own header doc, ADR-0159 gap 3). A gradient row's
  // part is the output it writes (positionOutputOf).
  if (d.kind == RowProgramKind::CONVOLUTION && !isColumnConvolution(d)) {
    const size_t output = positionOutputOf(d, stage);
    const auto& shape = d.slot.outputs.at(output).shape;
    if (kernel_templates::elementsOf(shape) == 0) return;
    Value covered{};
    const Value value = emitScheduledConvolution(lane, tables, d, stage, io, &covered);
    if (!stage.scratch.empty() && stage.part == 0) {
      if (epilogue) epilogue();
      return;
    }
    const int written = static_cast<int>(output);
    // A causal convolution's prefix snapshot stores only the slots actualLen covers on a lane that stores per
    // position (admitCarriedConvolution declines such a lane that cannot mask the store): every other slot keeps the
    // value the caller supplied. A whole-space lane writes the whole output below -- its untouched slots already the
    // pre-zeroed zero emitCarriedConvolution selected.
    const bool snapshot = d.convolution.temporalHistory && d.convolution.prefixCapture &&
                          written == d.convolution.bindings.prefixOutput;
    static_cast<void>(snapshot);  // read only on a lane that stores per position (the whole-space branch has none)
    if constexpr (whole) {
      io.write(written, {}, value);
      if (epilogue) epilogue();
    } else stored([&]() {
      const auto write = [&]() { io.write(written, coordinatesOf(shape, io.row(), 'c', io), value); };
      if (!snapshot) {
        write();
        return;
      }
      e.when(covered, {}, [&](const std::vector<Value>&, const Value&) {
        write();
        return std::vector<Value>{};
      }, PredicateScope::PER_LANE);
    });
    return;
  }
  if (hasPositionProgram(d.kind) || isColumnConvolution(d)) {
    const int output = stage.part < 0 ? 0 : stage.part;
    const auto& shape = d.slot.outputs.at(static_cast<size_t>(output)).shape;
    if (kernel_templates::elementsOf(shape) == 0) return;
    const Value value =
        isColumnConvolution(d) ? emitColumns(lane, tables, d, stage, io) : emitPosition(lane, tables, d, stage, io);
    if constexpr (whole) {
      io.write(output, {}, value);
      if (epilogue) epilogue();
    } else stored([&]() { io.write(output, coordinatesOf(shape, io.row(), 'c', io), value); });
    return;
  }
  switch (d.kind) {
    case RowProgramKind::MAP: {
      // ADR-0194 section 7 amendment (ruling 80608be6): a positions MAP that reads its extents from its SHAPE_TABLE
      // reads and writes over the index space's run-time extents. Every other MAP, and every fold stage, binds and
      // writes exactly as before.
      std::vector<typename Lane::Index> runtimeSpace;
      const bool runtime = stage.part < 0 && mapRuntimeSpace(lane, d, stage, runtimeSpace);
      bindMapStreams(lane, tables, d, io, runtime ? &runtimeSpace : nullptr);
      if constexpr (whole) {
        // Same per-output order admitStage's MAP branch (above) computes, re-derived here from `d`/
        // `tables.traits` so admission and this emission never fold a different association.
        std::vector<ReduceOrder> foldOrders(d.map.outputs.size());
        for (size_t k = 0; k < d.map.outputs.size(); ++k) {
          if (!kernelExprMapFolds(d.map.outputs[k])) continue;
          KernelStage foldStage;
          foldStage.part = static_cast<int>(k);
          dispatchFoldOrder(d, tables.traits, foldStage, foldOrders[k]);
        }
        const std::vector<Value> values = emitKernelExprMap(lane, tables, d.map, true, &foldOrders);
        for (size_t k = 0; k < values.size(); ++k) io.write(static_cast<int>(k), {}, values[k]);
        if (epilogue) epilogue();
        return;
      } else {
      if (stage.part < 0) {
        const std::vector<Value> values = emitKernelExprMapPositions(lane, tables, d.map);
        stored([&]() {
          for (size_t k = 0; k < values.size(); ++k) {
            if (kernelExprMapFolds(d.map.outputs[k])) continue;
            io.write(static_cast<int>(k),
                     runtime ? io.decomposeRuntime(runtimeSpace, d.map.outputs[k].shape.size(), io.row(), 'c')
                             : coordinatesOf(d.map.outputs[k].shape, io.row(), 'c', io),
                     values[k]);
          }
        });
        return;
      }
      const size_t k = static_cast<size_t>(stage.part);
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
      const Value value = emitKernelExprMapFold(lane, tables, d.map, k, dispatchLead(), order);
      if (stage.publishes()) return;
      stored([&]() {
        io.write(static_cast<int>(k), coordinatesOf(d.map.outputs[k].shape, io.row(), 'c', io), value);
      });
      return;
      }
    }
    case RowProgramKind::CAST: {
      // This member never walks an ExprGraph node (it is a raw forwarded
      // read, optionally reshaped/narrowed, below) -- the one primitive it
      // stands for is INPUT when the row's own body names that forwarded
      // operand (e.g. assign's g.input(1)), or CONVERT when the row has no
      // body at all and exists purely to describe a storage conversion
      // (e.g. cast's bodyless categoryRow). Without this, the proof line
      // never reflects either, even though this IS how the row is realized.
      // A forwarded read (INPUT) for a row whose body names the operand, or
      // a variadic passthrough (identity_n), whose pairs are each that read;
      // CONVERT for a body-less conversion row (cast).
      noteEmittedExprOp(d.row->hasBody || d.row->variadicPassthrough ? ExprOp::INPUT : ExprOp::CONVERT, false);
      const bool several = d.castPairs.size() > 1;
      const auto bindPair = [&](size_t k) {
        if (!several) return;
        const RouteVerdict why = bindLaneTypes(lane, castPairTypes(d, k));
        if (!why.empty()) THROW_EXCEPTION(why.text().c_str());
      };
      const auto restoreStage = [&]() {
        if (!several) return;
        const RouteVerdict why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
        if (!why.empty()) THROW_EXCEPTION(why.text().c_str());
      };
      if constexpr (whole) {
        for (size_t k = 0; k < d.castPairs.size(); ++k) {
          const RowDispatch::CastPair& pair = d.castPairs[k];
          const std::vector<LongType>& in = d.slot.inputs.at(static_cast<size_t>(pair.source)).shape;
          const std::vector<LongType>& out = d.slot.outputs.at(k).shape;
          bindPair(k);
          Value value = io.read(pair.source, {});
          if (in != out) value = e.reshape(value, out);
          if (pair.program.step == CastStep::NARROW) value = e.narrow(value, pair.program.to, pair.program.from);
          io.write(static_cast<int>(k), {}, value);
        }
        restoreStage();
        if (epilogue) epilogue();
        return;
      }
      else {
        // One stage spans the largest pair (dispatchStages). A smaller pair
        // clamps the row into its own elements: positions past its end read
        // and rewrite its last element with the identical value, so no pair
        // ever addresses outside its own operands.
        std::vector<Value> values;
        std::vector<std::vector<Index>> outputCoords;
        values.reserve(d.castPairs.size());
        outputCoords.reserve(d.castPairs.size());
        for (size_t k = 0; k < d.castPairs.size(); ++k) {
          const RowDispatch::CastPair& pair = d.castPairs[k];
          const std::vector<LongType>& in = d.slot.inputs.at(static_cast<size_t>(pair.source)).shape;
          const std::vector<LongType>& out = d.slot.outputs.at(k).shape;
          const LongType elements = d.slot.outputs[k].elements();
          if (elements == 0) continue;
          Index row = io.row();
          if (elements < stage.rows) row = clampBelow(row, elements, io);
          bindPair(k);
          Value value = io.read(pair.source, coordinatesOf(in, row, 'c', io));
          if (pair.program.step == CastStep::NARROW) value = e.narrow(value, pair.program.to, pair.program.from);
          values.push_back(value);
          outputCoords.push_back(coordinatesOf(out, row, 'c', io));
        }
        stored([&]() {
          size_t written = 0;
          for (size_t k = 0; k < d.castPairs.size(); ++k) {
            if (d.slot.outputs[k].elements() == 0) continue;
            bindPair(k);
            io.write(static_cast<int>(k), outputCoords[written], values[written]);
            ++written;
          }
          restoreStage();
        });
        return;
      }
    }
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL: {
      const std::vector<LongType>& out = d.slot.outputs.at(0).shape;
      const DataType outputType = d.slot.outputs.at(0).type;
      const int source = d.kind == RowProgramKind::SCALAR_FILL ? d.scalarFill.tensorValueInput : -1;
      // Same gap as RowProgramKind::CAST above: this member never walks an
      // ExprGraph node either. A tensor-sourced fill (source >= 0, e.g.
      // fill's broadcast value operand) reads a real operand, so it stands
      // for INPUT; a literal-constant fill (source < 0, e.g. ones_as) stands
      // for CONST_F.
      noteEmittedExprOp(source >= 0 ? ExprOp::INPUT : ExprOp::CONST_F, false);
      Value value;
      if (source >= 0) {
        const SlotOperand& operand = d.slot.inputs.at(static_cast<size_t>(source));
        std::vector<Index> origin;
        if constexpr (!whole)
          for (size_t a = 0; a < operand.shape.size(); ++a) origin.push_back(io.constant(0));
        value = io.read(source, origin);
        if (operand.type != outputType) value = e.narrow(value, outputType, operand.type);
        if (whole) value = e.broadcast(e.reshape(value, {}), out);
      } else {
        const std::vector<LongType> fillShape = whole ? out : std::vector<LongType>{};
        if (d.kind == RowProgramKind::SCALAR_FILL && d.scalarFill.integerValued) {
          value = e.fillInt(fillShape, d.scalarFill.integerValue);
        } else {
          const double constant = d.kind == RowProgramKind::FILL ? d.fill.fillValue : d.scalarFill.value;
          value = e.fill(fillShape, constant);
        }
        if (d.compute != outputType) value = e.narrow(value, outputType, d.compute);
      }
      if constexpr (whole) {
        io.write(0, {}, value);
        if (epilogue) epilogue();
        return;
      }
      else stored([&]() { io.write(0, coordinatesOf(out, io.row(), 'c', io), value); });
      return;
    }
    case RowProgramKind::REDUCE: {
      const size_t o = static_cast<size_t>(stage.part < 0 ? 0 : stage.part);
      const ReduceContract& contract = d.reduceOutputs.at(o);
      const int output = dispatchOutputOf(d, contract.outSlot);
      // A real-output write must name one of this dispatch's own outputs; a member part's outSlot is rebased
      // to its own output 0 (rebaseStagedReducePart / rebaseComposedReducePart), never a parent index.
      if (contract.outputScratch < 0 && output < 0)
        THROW_EXCEPTION("RowDispatch: a REDUCE stage writes a real output, but its outSlot names none of its own outputs");
      // A staged MATMUL row's REDUCE-kind member part (dora_matmul_bp's
      // rowsum, lokr_matmul_bp's dLdBa/dLdC) reads a prior part/combine's
      // scratch and/or writes scratch for a later combine, through the SAME
      // matmulOperandIsScratch/matmulScratchOrdinal predicate and scratch
      // pool a staged GEMM part uses -- ReduceContract.h's dataSrcs/
      // outputScratch doc. `realInputs` is this dispatch's own real input
      // count (d's slot.inputs, already rebased onto the parent row's for a
      // member part -- rebaseComposedReducePart's own precedent).
      const size_t realInputs = d.slot.inputs.size();
      // ADR-0156 v3: a REDUCE-kind member part's own dataSrcs may also name
      // a sibling node's real output directly (matmulOperandIsRealOutput,
      // checked FIRST since its own encoded range sits past every genuine
      // scratch ordinal and would otherwise misdecode as one). `wiring`
      // here is `own` from the recursive matmulPartOf call (RowDispatchTemplates.h
      // above): `parentScratchCount`/`parentOutputTargets` are that composite
      // row's own, since this dispatch's `d` (the member part itself) has no
      // other reference back to it. 0 / empty for a plain, non-member REDUCE
      // dispatch, where no dataSrc is ever scratch- or real-output-encoded.
      const size_t scratchCount = wiring.parentScratchCount;
      const auto realOutputSource = [&](int src) {
        RangeSource rs;
        rs.realOutput = wiring.parentOutputTargets.at(
            static_cast<size_t>(matmulRealOutputIndex(src, realInputs, scratchCount)));
        return rs;
      };
      const auto writeReduceOutput = [&](const std::vector<Index>& coords, const Value& value) {
        if (contract.outputScratch >= 0)
          io.writeScratchOperand(contract.outputScratch, contract.outputShape, coords, value);
        else
          io.write(output, coords, value);
      };
      if (contract.identity) {
        const int src0 = contract.dataSrcs.at(0);
        const bool src0IsRealOutput = matmulOperandIsRealOutput(src0, realInputs, scratchCount);
        const bool src0IsScratch = !src0IsRealOutput && matmulOperandIsScratch(src0, realInputs);
        const auto readSrc0 = [&](const std::vector<Index>& coords) -> Value {
          if (src0IsRealOutput) return io.readRealOutputOperand(realOutputSource(src0), coords);
          if (!src0IsScratch) return io.read(dispatchInputOf(d, src0), coords);
          return readReduceScratchOperand(matmulScratchOrdinal(src0, realInputs), contract.inputShapes.at(0), coords,
                                           io);
        };
        if constexpr (whole) {
          writeReduceOutput({}, readSrc0({}));
          if (epilogue) epilogue();
          return;
        }
        else {
          const auto coords = coordinatesOf(contract.outputShape, io.row(), 'c', io);
          const Value value = readSrc0(coordinatesOf(contract.inputShapes.at(0), io.row(), 'c', io));
          stored([&]() { writeReduceOutput(coords, value); });
        }
        return;
      }
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      if constexpr (whole) {
        std::vector<Value> data;
        for (size_t st = 0; st < contract.dataSrcs.size(); ++st) {
          const int src = contract.dataSrcs[st];
          if (matmulOperandIsRealOutput(src, realInputs, scratchCount)) {
            data.push_back(io.readRealOutputOperand(realOutputSource(src), {}));
            continue;
          }
          if (!matmulOperandIsScratch(src, realInputs)) {
            data.push_back(io.read(dispatchInputOf(d, src), {}));
            continue;
          }
          data.push_back(
              readReduceScratchOperand(matmulScratchOrdinal(src, realInputs), contract.inputShapes.at(st), {}, io));
        }
        const kernel_templates::PositionRegion position = positionRegion(lane, d, stage);
        writeReduceOutput({}, emitReduce(lane, tables, contract, data, contract.inputShapes.at(0), contract.axes,
                                          why.empty() ? &order : nullptr, &position));
        if (epilogue) epilogue();
        return;
      }
      else {
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
      DispatchIO<Lane>* pio = &io;
      for (size_t st = 0; st < contract.dataSrcs.size(); ++st) {
        const int src = contract.dataSrcs[st];
        const bool srcIsRealOutput = matmulOperandIsRealOutput(src, realInputs, scratchCount);
        const bool srcIsScratch = !srcIsRealOutput && matmulOperandIsScratch(src, realInputs);
        const int source = srcIsRealOutput ? wiring.parentOutputTargets.at(static_cast<size_t>(
                                                  matmulRealOutputIndex(src, realInputs, scratchCount)))
                            : srcIsScratch  ? matmulScratchOrdinal(src, realInputs)
                                            : dispatchInputOf(d, src);
        const std::vector<LongType> shape = contract.inputShapes.at(st);
        const std::vector<int> axes = contract.axes;
        const LongType count = contract.count;
        lane.bindStream(static_cast<int>(st), [pio, srcIsRealOutput, srcIsScratch, source, shape, axes, count](
                                                   Index at, char) -> Value {
          at = clampBelow(at, count, *pio);
          const auto coords = foldCoordinates(shape, axes, pio->row(), at, *pio);
          if (srcIsRealOutput) {
            RangeSource rs;
            rs.realOutput = source;
            return pio->readRealOutputOperand(rs, coords);
          }
          if (!srcIsScratch) return pio->read(source, coords);
          return readReduceScratchOperand(source, shape, coords, *pio);
        });
      }
      const kernel_templates::PositionRegion position = positionRegion(lane, d, stage);
      const Value value = emitStreamedReduce(lane, tables, contract, dispatchLead(), order, &position);
      if (stage.publishes()) return;
      stored([&]() { writeReduceOutput(coordinatesOf(contract.outputShape, io.row(), 'c', io), value); });
      return;
      }
    }
    case RowProgramKind::NORM: {
      const NormContract& c = d.norm;
      // The norm stage templates address operands as data (0) then each
      // parameter (1 + p), and outputs as the normalized value (0), then the
      // hidden prologue value or each parameter gradient (1 + j).
      std::vector<RangeSource> sources{wiring.inputs.at(static_cast<size_t>(dispatchInputOf(d, c.dataSrc)))};
      for (const NormParam& p : c.params)
        sources.push_back(wiring.inputs.at(static_cast<size_t>(dispatchInputOf(d, p.src))));
      std::vector<int> outputSlots{c.outSlot};
      if (c.hiddenSlot >= 0) outputSlots.push_back(c.hiddenSlot);
      for (int slot : c.paramOutSlots) outputSlots.push_back(slot);
      // A composite row's staged NORM part (ADR-0156: rms_norm feeding a later
      // row call) writes scratch: its wiring binds outputScratch and no real
      // outputs, and DispatchIO::write redirects every scratch-bound output
      // before it reads a target, so such an output has none to look up.
      std::vector<int> targets;
      for (size_t k = 0; k < outputSlots.size(); ++k) {
        const bool toScratch = k < wiring.outputScratch.size() && wiring.outputScratch[k].scratchBound();
        targets.push_back(toScratch ? -1
                                    : wiring.outputs.at(static_cast<size_t>(dispatchOutputOf(d, outputSlots[k]))));
      }
      io.inputSources = sources;
      io.outputTargets = targets;
      ReduceOrder order;
      const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
      const kernel_templates::AccumulatorRegion accumulation = accumulatorRegion(lane, d, stage);
      if constexpr (whole) {
        std::vector<Value> params;
        for (size_t p = 0; p < c.params.size(); ++p) params.push_back(io.read(static_cast<int>(1 + p), {}));
        // Same per-parameter order admitStage's NORM branch computes, re-derived here from `c` (=
        // d.norm) so admission and this emission never fold a different association.
        std::vector<ReduceOrder> paramOrders(c.paramOutputTypes.size());
        for (size_t j = 0; j < paramOrders.size(); ++j)
          nativeNormParamOrder(c, static_cast<int>(j), tables.traits.foldOrder, paramOrders[j]);
        const std::vector<Value> values = emitNorm(lane, tables, c, io.read(0, {}), params, c.inputShape, c.axes,
                                                   why.empty() ? &order : nullptr, &paramOrders, &accumulation);
        for (size_t k = 0; k < values.size() && k < targets.size(); ++k) io.write(static_cast<int>(k), {}, values[k]);
        if (epilogue) epilogue();
        return;
      }
      else {
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
      NormStageInvocation invocation = normStageInvocation(c, stages.staged ? static_cast<int>(s) : -1);
      if (!invocation.ok()) THROW_EXCEPTION(invocation.rejection.c_str());
      invocation.order = order;
      invocation.lanes = stage.lanes;
      io.extent = invocation.count;
      const int windowScratchSlot =
          (invocation.window >= 0 && !stage.scratch.empty()) ? io.scratchSlot(stage.scratch.at(0)) : -1;
      emitNormStage(lane, tables, c, invocation, io, &accumulation, windowScratchSlot);
      if (epilogue) io.leader(epilogue);
      return;
      }
    }
    case RowProgramKind::MATMUL: {
      const MatmulAddressing& a = d.matmulAddressing;
      const MatmulProgram& program = d.matmulProgram;
      const int numParams = d.matmul.numParams;
      ReduceOrder order;
      const bool passes = !program.passes.empty();
      if (passes) {
        const std::string why = dispatchFoldOrder(d, tables.traits, stage, order);
        if (!why.empty()) THROW_EXCEPTION(why.c_str());
      }
      if constexpr (whole) {
        const auto views = wholeMatmulInputs(d);
        size_t view = 0;
        int stream = static_cast<int>(d.slot.inputs.size() + d.runtimeState.size());
        // wholeMatmulInput calls lane.bindStream (RowDispatch.h section 5(h):
        // "the dispatcher binds every stream a template walk reads before the
        // walk") only when its view is NOT direct -- a direct view returns
        // straight from io.read and never reaches a READ/TAKE/CHUNK walk, so
        // it never consumes a stream index. Unconditionally post-incrementing
        // `stream` here regardless of `view.direct` reserved an index no
        // bindStream call ever claimed, which left a gap the next non-direct
        // operand's bindStream call tripped over on a wholeSpace lane that
        // enforces gap-free stream numbering (MlxKernelExprLane.cpp's
        // bindStream: "presented a stream index that skips a gap" --
        // xw_plus_b/FLOAT, whose direct-view x burned an index bias's
        // non-direct, broadcast view then needed). Advance `stream` only for
        // the views that actually bind one.
        const auto& leftView = views.at(view++);
        const Value left = wholeMatmulInput(lane, tables, d, stage, io, stream, a.leftInput, leftView);
        if (!leftView.direct) ++stream;
        std::vector<Value> params, rights;
        for (int input : a.paramInputs) {
          const auto& paramView = views.at(view++);
          const Value parameter = wholeMatmulInput(lane, tables, d, stage, io, stream, input, paramView);
          if (!paramView.direct) ++stream;
          params.push_back(e.widen(parameter, d.slot.inputs.at(static_cast<size_t>(input)).type));
        }
        std::vector<DataType> rightTypes;
        for (int input : a.rightInputs) {
          const auto& rightView = views.at(view++);
          rights.push_back(wholeMatmulInput(lane, tables, d, stage, io, stream, input, rightView));
          if (!rightView.direct) ++stream;
          rightTypes.push_back(d.slot.inputs.at(static_cast<size_t>(input)).type);
        }
        const MatmulCanonical canonicalForm = matmulCanonical(a);
        const std::vector<LongType>& canonical = canonicalForm.output;
        std::vector<ResolvedProgramCall> regions;
        std::string regionReason;
        const bool mapped = contractRegions(tables, d, regions, regionReason);
        std::vector<uint8_t> mappedRegions;
        if (mapped) for (const auto& region : regions) mappedRegions.push_back(!region.api.empty());
        for (size_t right = 0; right < a.rightInputs.size(); ++right) {
          const RouteVerdict expansion = wholeContractExpansionReason(tables, d, mappedRegions, right);
          if (!expansion.empty()) {
            const std::string message =
                "RowDispatch: " + memberName(d) + " reached emission unadmitted: " + expansion.text();
            THROW_EXCEPTION(message.c_str());
          }
        }
        std::vector<ContractSignature> signatures;
        for (size_t right = 0; right < a.rightInputs.size(); ++right) signatures.push_back(laneContractSignature(tables, d, right));
        // A holdsRoundedOutput storage stays the wide value the island
        // boundary rounds (TensorLaneTable::laneOutputStorage), which holds only
        // for a value that leaves the island as a real output. A staged GEMM
        // part whose output is scratch-bound (io.outputScratch, DispatchIO::write's
        // redirect) is held raw in the whole-space scratch and read INSIDE the
        // island by later parts at the ordinal's declared type, the producing
        // call's own result type (matmulScratchOperand, RowDispatch.h). It is
        // therefore stored at d.matmul.outputType: the contraction narrows to it
        // through the lane's NARROW, native's one rounding of the intermediate,
        // and is never the wide carrier.
        const bool storesScratch = !io.outputScratch.empty() && io.outputScratch.front().scratchBound();
        const DataType storedType =
            storesScratch ? d.matmul.outputType : tables.tensors.laneOutputStorage(d.matmul.outputType);
        // ADR-0159 §3w: a widened contraction region's conversions rebind this stage's binding (accumulatorRegion).
        const kernel_templates::AccumulatorRegion wideningRegion = accumulatorRegion(lane, d, stage);
        Value value = emitContract(lane, tables, program, left, params, rights, canonicalForm.left,
            canonicalForm.kAxis, d.slot.inputs.at(static_cast<size_t>(a.leftInput)).type,
            storedType, canonical,
            passes ? &order : nullptr, mapped ? &regions : nullptr, rightTypes, signatures, &wideningRegion);
        if (mapped) for (const auto& region : regions) if (!region.api.empty())
          DSP_DIAG(COMPILE, "%s: %s CONTRACT region API %s revision %d", tables.tensors.laneName(),
              region.route == ProgramRoute::DELEGATE ? "DELEGATE" : "TRANSLATE", region.api.c_str(), region.revision);
        const auto& outputShape = d.slot.outputs.at(0).shape;
        const auto outputView = matmulWholePresentation(a.output, canonical, canonicalForm.outputComponents);
        bool outputMapped = false;
        if constexpr (HasMappedCall<Lane>::value) {
          const auto inverse = inverseStaticPresentation(outputView.presentation);
          std::vector<ResolvedProgramCall> calls; std::string reason;
          if (resolveStaticPresentation(inverse, storedType, QuantFormat::NONE, admissionDevice(d), tables.mappings, calls, reason)) {
            for (const auto& call : calls) {
              const auto values = lane.emitMappedCall(call, std::vector<Value>{value});
              if (values.size() != 1) THROW_EXCEPTION("output presentation mapping did not produce one result");
              value = values[0];
            }
            outputMapped = true;
          }
        }
        if (outputMapped || outputView.direct) {
          value = e.reshape(value, outputShape);
        } else {
          // Invert the output's component digits using one affine OFFSET
          // (admitted by admitWholeMatmulPresentation over the same scales).
          const std::vector<LongType> scales = wholeMatmulOutputScales(a);
          lane.bindStream(stream, [value](Index, char) { return value; });
          RouteVerdict why = bindLaneTypes(lane, indexTypes(d, stage));
          if (!why.empty()) THROW_EXCEPTION(why.c_str());
          const Value positions = e.offset(outputShape, scales, 0);
          why = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
          if (!why.empty()) THROW_EXCEPTION(why.c_str());
          value = e.take(stream, positions, outputShape, storedType);
        }
        io.write(0, {}, value);
        if (epilogue) epilogue();
        return;
      }
      else {
      const Index position = io.row();
      const Index mn = io.constant(std::max<LongType>(1, a.m * a.n));
      const Index n = io.constant(std::max<LongType>(1, a.n));
      std::vector<Index> components{io.divide(position, mn),
                                    io.remainder(io.divide(position, n), io.constant(std::max<LongType>(1, a.m))),
                                    io.constant(0), io.remainder(position, n)};
      DispatchIO<Lane>* pio = &io;
      const LongType k = a.k;
      const ProgramPresentation presentation = programPresentation(tables, stage);
      if (presentation.holds == ProgramHolds::TILE) {
        if constexpr (LaneTileOffsets<Lane>::value && LaneIndexBridge<Lane>::available) {
          // ADR 0162 TILE: the program holds a [B0, B1] block of the stage's [batch * M, N] tiled space -- or, when
          // a right operand is read per batch, of one batch of the blocked [batch, M, N] space -- declared only for
          // a plain contraction (RowDispatchStages.cpp: no prologue, pass, parameter or staged scratch).
          if (passes || program.hasLeftPrologue() || !a.paramInputs.empty() || a.outputScratch >= 0)
            THROW_EXCEPTION("RowDispatch: a matmul tile reached a program its tiled stage does not declare");
          const ContractOrder contractOrder = matmulStreamedContractOrder(tables, d, stage);
          const LongType tileK = contractOrder.tile;
          const LongType rowsTile = presentation.tile.at(0);
          const LongType columnsTile = presentation.tile.at(1);
          const LaneTypes indexRegion = positionTypes(d, stage, DataType::INT64);
          const LaneTypes rowRegion = dispatchLaneTypes(d, stage);
          // Each tiled axis' coordinates times its flat stride (tileOffsets): the outer axis' batch * M + m times
          // N, the inner axis' n. A coordinate past the space reads as 0, and its lane holds no position.
          const Index rowOffsets = lane.tileOffsets(0);
          const Index columnOffsets = lane.tileOffsets(1);
          // A blocked space's tile lies in one batch: axis 2 is that batch's base (batch * M * N) as a [1] vector,
          // the batch a right operand read per batch is gathered at (axis 0 already carries it for the rows).
          const bool blocked = presentation.tiledSpace.size() == 3;
          const Index blockOffsets = blocked ? lane.tileOffsets(2) : Index{};
          const LongType mExtent = std::max<LongType>(1, a.m);
          const LongType nExtent = std::max<LongType>(1, a.n);
          // A round's CHUNK hands its [tileK] K positions; the loader returns the operand's [extent, tileK]
          // tile: the positions and the tile's own row (left) or column (right) offsets are laid over it in
          // the index region, then gathered through the operand's MatmulDim map as a per-position read is.
          const auto bindTile = [&](int stream, int input, const std::vector<MatmulDim>& dims, bool rows) {
            const LongType extent = rows ? rowsTile : columnsTile;
            const Index offsets = rows ? rowOffsets : columnOffsets;
            lane.bindStream(stream, [pio, &lane, &tables, input, dims, k, tileK, extent, offsets, rows, indexRegion,
                                     rowRegion, mExtent, nExtent, blocked, blockOffsets](Index at, char) -> Value {
              const std::vector<LongType> shape{extent, tileK};
              RouteVerdict why = bindLaneTypes(lane, indexRegion);
              if (!why.empty()) THROW_EXCEPTION(why.text().c_str());
              const kernel_templates::Emitter<Lane> index{lane, tables};
              const Value kTile =
                  index.broadcast(index.reshape(LaneIndexBridge<Lane>::value(lane, at), {1, tileK}), shape);
              const Value offsetTile =
                  index.broadcast(index.reshape(LaneIndexBridge<Lane>::value(lane, offsets), {extent, 1}), shape);
              const bool perBatch = !rows && blocked;
              const Value blockTile =
                  perBatch ? index.broadcast(index.reshape(LaneIndexBridge<Lane>::value(lane, blockOffsets), {1, 1}),
                                             shape)
                           : Value{};
              why = bindLaneTypes(lane, rowRegion);
              if (!why.empty()) THROW_EXCEPTION(why.text().c_str());
              const Index kAt = clampBelow(LaneIndexBridge<Lane>::index(lane, kTile), k, *pio);
              const Index offset = LaneIndexBridge<Lane>::index(lane, offsetTile);
              std::vector<Index> tileComponents;
              if (rows) {
                const Index outer = pio->divide(offset, pio->constant(nExtent));
                tileComponents = {pio->divide(outer, pio->constant(mExtent)),
                                  pio->remainder(outer, pio->constant(mExtent)), kAt, pio->constant(0)};
              } else {
                // A right operand reads its tile's batch: the blocked space's own batch (its base over M * N), or
                // batch 0 when every batch shares the right operand (the two-axis space).
                const Index batch = perBatch ? pio->divide(LaneIndexBridge<Lane>::index(lane, blockTile),
                                                           pio->constant(mExtent * nExtent))
                                             : pio->constant(0);
                tileComponents = {batch, pio->constant(0), kAt, offset};
              }
              return pio->read(input, matmulCoordinates(dims, tileComponents, *pio));
            });
          };
          bindTile(0, a.leftInput, a.left, true);
          std::vector<DataType> streamTypes{d.slot.inputs.at(static_cast<size_t>(a.leftInput)).type};
          for (size_t j = 0; j < a.rightInputs.size(); ++j) {
            bindTile(static_cast<int>(1 + j), a.rightInputs[j], a.rights[j], false);
            streamTypes.push_back(d.slot.inputs.at(static_cast<size_t>(a.rightInputs[j])).type);
          }
          const std::vector<LongType> leftTile{rowsTile, tileK};
          const std::vector<std::vector<LongType>> rightTiles(a.rightInputs.size(),
                                                              std::vector<LongType>{columnsTile, tileK});
          const std::vector<LongType> productShape{rowsTile, columnsTile, tileK};
          const std::vector<LongType> tileShape{rowsTile, columnsTile};
          const RouteVerdict bound = bindLaneTypes(lane, rowRegion);
          if (!bound.empty()) THROW_EXCEPTION(bound.text().c_str());
          // Inside the contraction the program holds its operand tiles as the literal tensors they are
          // declared as (tileBodyPresentation); the [B0, B1] product is the presented tile again after.
          const Value value = [&] {
            ProgramPresentationScope body(tileBodyPresentation(presentation));
            return emitStreamedContract(lane, tables, program, numParams, {k}, 0, streamTypes, d.matmul.outputType,
                                        leftTile, rightTiles, productShape, tileShape, contractOrder);
          }();
          stored([&]() { io.write(0, matmulCoordinates(a.output, components, io), value); });
          return;
        } else {
          THROW_EXCEPTION("RowDispatch: a matmul tile reached a lane with no tile offsets or index bridge");
        }
      }
      const auto bindOperand = [&](int stream, int input, const std::vector<MatmulDim>& dims) {
        lane.bindStream(stream, [pio, input, dims, components, k](Index at, char) -> Value {
          std::vector<Index> at_components = components;
          at_components[MatmulDim::K] = clampBelow(at, k, *pio);
          return pio->read(input, matmulCoordinates(dims, at_components, *pio));
        });
      };
      bindOperand(0, a.leftInput, a.left);
      std::vector<DataType> streamTypes{d.slot.inputs.at(static_cast<size_t>(a.leftInput)).type};
      for (size_t j = 0; j < a.rightInputs.size(); ++j) {
        bindOperand(static_cast<int>(1 + j), a.rightInputs[j], a.rights[j]);
        streamTypes.push_back(d.slot.inputs.at(static_cast<size_t>(a.rightInputs[j])).type);
      }
      std::vector<Value> epilogueParams;
      for (size_t p = 0; p < a.paramInputs.size(); ++p) {
        streamTypes.push_back(d.slot.inputs.at(static_cast<size_t>(a.paramInputs[p])).type);
        // WIDEN names the operand's own storage (as the whole branch does):
        // an INT32 bias read into a FLOAT32 compute converts here.
        if (a.epilogueParams)
          epilogueParams.push_back(e.widen(io.read(a.paramInputs[p], matmulCoordinates(a.params[p], components, io)),
                                           d.slot.inputs.at(static_cast<size_t>(a.paramInputs[p])).type));
        else
          bindOperand(static_cast<int>(1 + a.rightInputs.size() + p), a.paramInputs[p], a.params[p]);
      }
      // The stage's own presentation decides EMIT vs EXPAND, exactly as admitStage did: a fold stage
      // (side passes) spreads each K tile over its cooperating invocations (ContractGeometry::ROW_LANES).
      const ContractOrder contractOrder = matmulStreamedContractOrder(tables, d, stage);
      const std::vector<LongType> tile{contractOrder.tile};
      const std::vector<std::vector<LongType>> rightTiles(a.rightInputs.size(), tile);
      const Value value =
          emitStreamedContract(lane, tables, program, numParams, {k}, 0, streamTypes, d.matmul.outputType, tile,
                               rightTiles, tile, {}, contractOrder, epilogueParams, passes ? &order : nullptr);
      if (a.outputScratch >= 0) {
        std::vector<LongType> shape(a.output.size());
        for (size_t i = 0; i < a.output.size(); ++i) shape[i] = a.output[i].extent;
        stored([&]() {
          io.writeScratchOperand(a.outputScratch, shape, matmulCoordinates(a.output, components, io), value);
        });
      } else {
        stored([&]() { io.write(0, matmulCoordinates(a.output, components, io), value); });
      }
      return;
      }
    }
    default: break;
  }
  visitFamilyKind(
      d.kind, [&](auto tag) { emitFamilyStage<Lane>(tag, lane, tables, d, stages, s, io, epilogue); },
      [&]() {
        const std::string message = "RowDispatch: " + missingCentralProgramReason(d.kind);
        THROW_EXCEPTION(message.c_str());
      });
}

inline void throwUnadmitted(const char* what, const std::string& name, const RouteVerdict& verdict) {
  const std::string& why = verdict.text();
  const std::string message = std::string(what) + " " + name + " reached emission unadmitted: " + why;
  THROW_EXCEPTION(message.c_str());
}

// The proof line every emitted member logs exactly once, after its last
// stage: "<lane>: <op> is generated from KernelSpec <row>". This is the ONE
// source-generation witness point (KernelLaneCoverage.h). It records the
// actual native identity and full bound storage signature, not a row-wide
// success. Device compilation still follows: only its successful completion
// may publish COMPILED, and only successful execution may publish EXECUTED.
inline void logGenerated(const char* laneName, const RowDispatch& d) {
  const KernelSpec* spec = d.programSpec != nullptr ? d.programSpec : d.row;
  DSP_DIAG(COMPILE, "%s: %s is generated from KernelSpec %s", laneName, memberName(d).c_str(),
           spec != nullptr ? spec->name.c_str() : "<none>");
  // What the kernel holding this member actually reached on the lane: the
  // witness a primitive-level test reads, so a row named for a primitive
  // proves that primitive was emitted, not merely that its op ran. It is the
  // union of the dispatch's per-stage slots (EmissionEvidence.h), each filed
  // when its stage ended, with the application counts on their own
  // EMITTED_COUNTS line -- or a typed UNWITNESSED line per stage this process
  // did not emit. A lane that reuses stages independently (Vulkan's per-stage
  // pipelines) holds a LaneEmittedWitnessScope open and publishes it itself,
  // with each stage's cache tier, once every stage is resolved.
  if (!laneEmittedWitnessOpen()) logEmittedWitness(laneName, d, "", 0, {}, false);
  // The device's declared float numeric properties this member runs under
  // (DeviceProfile.h's FloatEnvironment), next to its proof line, the way a
  // permitted TF32 contraction reading is part of its contract tuple.
  const DeviceProfile& device = admissionDevice(d);
  const std::string numeric = floatEnvironmentNumericProperties(device, d.compute);
  if (!numeric.empty())
    DSP_DIAG(COMPILE, "%s: %s numeric properties on device %s: %s", laneName, memberName(d).c_str(),
             device.deviceId.empty() ? device.engine.c_str() : device.deviceId.c_str(), numeric.c_str());
  if (laneName != nullptr && spec != nullptr) recordCentralEmissionWitness(laneName, d);
}

}  // namespace row_dispatch

// The proof line's cache-hit form, for a lane that reuses a module it already
// built from emitDispatch / emitDispatchRange for this dispatch instead of
// emitting again: "<lane>: <op> is generated from KernelSpec <row> (cached)",
// with the same lane / op / row naming as the emission line. `laneName` is
// the lane's TensorLaneTable seal name (tables.tensors.laneName()).
inline void logGeneratedFromCache(const char* laneName, const RowDispatch& dispatch) {
  const KernelSpec* spec = dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row;
  DSP_DIAG(COMPILE, "%s: %s is generated from KernelSpec %s (cached)", laneName,
           row_dispatch::memberName(dispatch).c_str(), spec != nullptr ? spec->name.c_str() : "<none>");
  // The reused module's stages were emitted earlier in this process, or not: the union of their slots with
  // " (cached)", or an UNWITNESSED line per stage never emitted here. Nothing (and no lock) when COMPILE
  // diagnostics are off.
  logEmittedWitness(laneName, dispatch, "", 0, {}, true);
  if (laneName != nullptr && spec != nullptr)
    recordCentralLaneEvidence(laneName, dispatch, CentralLaneEvidenceStage::CACHE_REUSED);
}
inline void logGeneratedFromCache(const char* laneName, const std::vector<RowDispatch>& members) {
  for (const RowDispatch& member : members) logGeneratedFromCache(laneName, member);
}

// ── section 3 / 4 / 5 / 5b templates ───────────────────────────────────────

template <typename Lane>
bool contractExpandsFor(const KernelLane<Lane>& tables, const DeviceProfile& device, MatmulProgramKind association,
                        const std::vector<const SlotOperand*>& operands, DataType compute, ContractGeometry geometry,
                        const std::vector<ContractSignature>& requested) {
  if (!tables.tensors.emitsContract(geometry)) return true;
  if (association == MatmulProgramKind::SERIAL_FMA) return true;
  for (const SlotOperand* operand : operands) {
    if (operand == nullptr) return true;
    const DataType presented = row_dispatch::contractPresentedType(tables, *operand, compute);
    if (presented == DataType::UNKNOWN) return true;
    if (!tables.traits.contractEmitsOutsideMatrixUnit && operand->quantFormat == QuantFormat::NONE &&
        !device.matrixUnitTypes.empty() &&
        std::find(device.matrixUnitTypes.begin(), device.matrixUnitTypes.end(), presented) ==
            device.matrixUnitTypes.end())
      return true;
  }
  if (requested.empty()) return !tables.tensors.coversType(TensorOp::CONTRACT, compute);
  for (const ContractSignature& signature : requested)
    if (!tables.tensors.contractRejection(signature).empty()) return true;
  return false;
}

template <typename Lane>
bool dispatchExpandsContract(const KernelLane<Lane>& tables, const RowDispatch& dispatch, ContractGeometry geometry) {
  // A contraction outside a MATMUL (a carried einsum part) has no operand
  // types here; only the geometry decides it.
  if (dispatch.kind != RowProgramKind::MATMUL) return !tables.tensors.emitsContract(geometry);
  const DeviceProfile& device = row_dispatch::admissionDevice(dispatch);
  const MatmulAddressing& a = dispatch.matmulAddressing;
  std::vector<int> inputs{a.leftInput};
  inputs.insert(inputs.end(), a.rightInputs.begin(), a.rightInputs.end());
  std::vector<const SlotOperand*> operands;
  operands.reserve(inputs.size());
  for (int input : inputs) {
    if (input < 0 || static_cast<size_t>(input) >= dispatch.slot.inputs.size()) return true;
    operands.push_back(&dispatch.slot.inputs[static_cast<size_t>(input)]);
  }
  // The tuples admission then requests: a whole-space lane's presented ones
  // (laneContractSignature), a streamed lane's authored ones
  // (dispatchContractSignature).
  std::vector<ContractSignature> requested;
  for (size_t right = 0; right < a.rightInputs.size(); ++right)
    requested.push_back(LaneWholeSpace<Lane>::value ? row_dispatch::laneContractSignature(tables, dispatch, right)
                                                    : dispatchContractSignature(dispatch, right));
  return contractExpandsFor(tables, device, dispatch.matmul.kind, operands, dispatch.compute, geometry, requested);
}

template <typename Lane>
ContractOrder matmulStreamedContractOrder(const KernelLane<Lane>& tables, const RowDispatch& d,
                                          const KernelStage& stage) {
  const ContractGeometry geometry = contractGeometryOf(programPresentation(tables, stage));
  ContractOrder order = dispatchContractOrder(d, dispatchExpandsContract(tables, d, geometry), tables.traits);
  if (geometry == ContractGeometry::ROW_LANES && order.expand && stage.lanes > 1 &&
      kernel_templates::powerOfTwo(stage.lanes) && d.matmul.kind == MatmulProgramKind::TILED_DOT &&
      d.matmulProgram.associationTree == 0 && d.matmulAddressing.k >= stage.lanes) {
    order.tile = stage.lanes;
    order.laneAccumulated = true;
  }
  return order;
}

template <typename Lane>
KernelStages dispatchStages(const RowDispatch& dispatch, const KernelLane<Lane>& tables) {
  ResolvedProgramCall call;
  std::string reason;
  if (row_dispatch::mappedCall(tables, dispatch, call, reason)) return mappedProgramStages(dispatch);
  return dispatchStages(dispatch, tables.traits);
}

// The slot-input ordinals a lane declaring `traits` is handed guard-normalized
// as INT32 operands (LaneTableTraits::guardNormalizedInt32Controls,
// row_dispatch::positionControlNormalized), ascending and distinct. Empty for a
// lane that declares none or a row without a position program. Admission,
// the emission probe and the backend's own operand binding all read this one
// answer, so the operand the lane is told to read is the operand it is fed.
inline std::vector<int> guardNormalizedControlInputs(const RowDispatch& dispatch, const LaneTableTraits& traits) {
  std::vector<int> inputs;
  if (!traits.guardNormalizedInt32Controls || !hasPositionProgram(dispatch.kind)) return inputs;
  for (size_t output = 0; output < dispatch.slot.outputs.size(); ++output) {
    const PositionProgram p = positionProgramOf(dispatch, output);
    if (!p.supported()) continue;
    for (size_t control = 0; control < p.controls.size(); ++control) {
      const int input = p.controls[control].first;
      if (row_dispatch::positionControlNormalized(p, dispatch, control, &traits) &&
          std::find(inputs.begin(), inputs.end(), input) == inputs.end())
        inputs.push_back(input);
    }
  }
  std::sort(inputs.begin(), inputs.end());
  return inputs;
}

template <typename Lane>
DispatchKernel dispatchKernelOf(const RowDispatch& dispatch, const KernelLane<Lane>& tables) {
  DispatchKernel kernel = dispatchKernelOf(dispatch);
  // A guard-normalized control is an INT32 edge of the lane's program.
  for (int input : guardNormalizedControlInputs(dispatch, tables.traits))
    kernel.inputs.at(static_cast<size_t>(input)).type = DataType::INT32;
  // A backward pair's program is its parts' programs, in stage order.
  if (stagesAsMatmul(dispatch.kind) && !dispatch.matmulParts.empty()) {
    for (const RowDispatch& part : dispatch.matmulParts) {
      const std::string fingerprint = dispatchKernelOf(part, tables).programFingerprint;
      kernel.programFingerprint += std::to_string(fingerprint.size()) + ":" + fingerprint;
    }
    return kernel;
  }
  ResolvedProgramCall call;
  std::string reason;
  if (row_dispatch::mappedCall(tables, dispatch, call, reason)) kernel.programFingerprint = call.fingerprint;
  std::vector<ResolvedProgramCall> regions;
  if (row_dispatch::contractRegions(tables, dispatch, regions, reason))
    for (const auto& region : regions)
      kernel.programFingerprint += std::to_string(region.fingerprint.size()) + ":" + region.fingerprint;
  if constexpr (LaneWholeSpace<Lane>::value && HasMappedProgramCall<Lane>::value) {
    if (dispatch.kind == RowProgramKind::MATMUL) {
      const auto views = row_dispatch::wholeMatmulInputs(dispatch);
      std::vector<int> inputs{dispatch.matmulAddressing.leftInput};
      inputs.insert(inputs.end(), dispatch.matmulAddressing.paramInputs.begin(), dispatch.matmulAddressing.paramInputs.end());
      inputs.insert(inputs.end(), dispatch.matmulAddressing.rightInputs.begin(), dispatch.matmulAddressing.rightInputs.end());
      const auto append = [&](const StaticTensorPresentation& view, DataType storage, QuantFormat quant) {
        std::vector<ResolvedProgramCall> calls;
        if (resolveStaticPresentation(view, storage, quant, row_dispatch::admissionDevice(dispatch), tables.mappings, calls, reason))
          for (const auto& call : calls) kernel.programFingerprint += std::to_string(call.fingerprint.size()) + ":" + call.fingerprint;
      };
      for (size_t i = 0; i < views.size(); ++i) {
        const auto& operand = dispatch.slot.inputs.at(static_cast<size_t>(inputs[i]));
        append(views[i].presentation, operand.type, operand.quantFormat);
      }
      const MatmulCanonical canonical = matmulCanonical(dispatch.matmulAddressing);
      append(inverseStaticPresentation(matmulWholePresentation(dispatch.matmulAddressing.output, canonical.output,
          canonical.outputComponents).presentation), dispatch.storage, QuantFormat::NONE);
    }
  }
  return kernel;
}

// ADR-0141 "One strided element address" (declared in RowDispatch.h section 5a).
template <typename Lane>
typename Lane::Index stridedElementOffset(Lane& lane, const SlotOperand& operand, int argument,
                                          const std::vector<typename Lane::Index>& coords) {
  using Index = typename Lane::Index;
  if (coords.size() != operand.shape.size() || operand.shape.size() != operand.strides.size())
    THROW_EXCEPTION("stridedElementOffset: coords.size() must equal operand.shape.size() and operand.strides.size()");
  static_assert(!HasArgumentExtent<Lane>::value || HasArgumentStride<Lane>::value,
                "a lane that reads run-time extents reads run-time strides too (RowDispatch.h section 5a)");
  static_assert(!HasRuntimeStrides<Lane>::value || HasArgumentStride<Lane>::value,
                "runtimeStrides qualifies argumentStride (RowDispatch.h section 5a)");
  // ADR-0194: an argument whose extents are run-time values keeps every axis.
  bool runtime = false;
  if constexpr (HasArgumentExtent<Lane>::value) runtime = lane.runtimeExtents(argument);
  // A zero literal stride is dropped only where argumentStride returns that
  // literal; a run-time stride may be nonzero for the same plan.
  bool liveStrides = true;
  if constexpr (HasRuntimeStrides<Lane>::value) liveStrides = lane.runtimeStrides(argument);
  std::vector<Index> terms;
  terms.reserve(operand.shape.size() + 1);
  for (size_t d = 0; d < operand.shape.size(); ++d) {
    if (!runtime && operand.shape[d] <= 1) continue;  // the size-1-axis rule: never contributes.
    if constexpr (HasArgumentStride<Lane>::value) {
      if (!liveStrides && operand.strides[d] == 0) continue;
      terms.push_back(lane.multiply(coords[d], lane.argumentStride(argument, static_cast<int>(d))));
    } else {
      if (operand.strides[d] == 0) continue;
      terms.push_back(lane.multiply(coords[d], lane.constant(operand.strides[d])));
    }
  }
  if constexpr (HasArgumentBase<Lane>::value) terms.push_back(lane.argumentBase(argument));
  if (terms.empty()) return lane.constant(0);
  Index sum = terms[0];
  for (size_t i = 1; i < terms.size(); ++i) sum = lane.add(sum, terms[i]);
  return sum;
}

template <typename Lane>
typename Lane::Index coordinatesInside(Lane& lane, const std::vector<LongType>& shape,
                                       const std::vector<typename Lane::Index>& coords) {
  if (coords.size() != shape.size())
    THROW_EXCEPTION("coordinatesInside: coords.size() must equal shape.size()");
  typename Lane::Index inside = lane.constant(1);
  for (size_t d = 0; d < shape.size(); ++d) {
    inside = lane.multiply(inside, lane.less(lane.constant(-1), coords[d]));
    inside = lane.multiply(inside, lane.less(coords[d], lane.constant(shape[d])));
  }
  return inside;
}

template <typename Lane>
typename Lane::Index coordinatesInside(Lane& lane, const SlotOperand& operand, int argument,
                                       const std::vector<typename Lane::Index>& coords) {
  if constexpr (HasArgumentExtent<Lane>::value) {
    if (lane.runtimeExtents(argument)) {
      if (coords.size() != operand.shape.size())
        THROW_EXCEPTION("coordinatesInside: coords.size() must equal the operand's rank");
      typename Lane::Index inside = lane.constant(1);
      for (size_t d = 0; d < coords.size(); ++d) {
        inside = lane.multiply(inside, lane.less(lane.constant(-1), coords[d]));
        inside = lane.multiply(inside, lane.less(coords[d], lane.argumentExtent(argument, static_cast<int>(d))));
      }
      return inside;
    }
  }
  return coordinatesInside(lane, operand.shape, coords);
}

// Shared ADR-0205 slice coordinate insertion helper for storeTensorSlice across compiled lanes: replaces axis when
// `coords` already carries full output rank or inserts at `axis` when `coords` holds inner slice rank (rank - 1).
template <typename Index>
inline std::vector<Index> spliceSliceCoordinate(const std::vector<Index>& coords, size_t rank, int axis,
                                                const Index& sliceIndex, const char* laneName) {
  if (axis < 0 || static_cast<size_t>(axis) >= rank) {
    THROW_EXCEPTION((std::string(laneName) + ": storeTensorSlice slice axis out of range").c_str());
  }
  std::vector<Index> fullCoords;
  if (coords.size() == rank) {
    fullCoords = coords;
    fullCoords[static_cast<size_t>(axis)] = sliceIndex;
  } else if (coords.size() + 1 == rank) {
    fullCoords.reserve(rank);
    for (size_t a = 0; a < static_cast<size_t>(axis); ++a) fullCoords.push_back(coords[a]);
    fullCoords.push_back(sliceIndex);
    for (size_t a = static_cast<size_t>(axis); a < coords.size(); ++a) fullCoords.push_back(coords[a]);
  } else {
    THROW_EXCEPTION((std::string(laneName) + ": storeTensorSlice coordinate rank mismatch").c_str());
  }
  return fullCoords;
}

template <typename Lane>
KernelShapeTable<typename Lane::Index> readKernelShapeTable(Lane& lane, const DispatchKernel& kernel) {
  KernelShapeTable<typename Lane::Index> table;
  if (kernel.shapeTableInput < 0) return table;
  if constexpr (!LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("readKernelShapeTable: the lane bridges no table word to an index (ADR-0194)");
  } else {
    const RuntimeShapeTableLayout& layout = kernel.shapeTableLayout;
    if (layout.inputs() > kernel.inputs.size() || layout.outputs() != kernel.outputs.size())
      THROW_EXCEPTION("readKernelShapeTable: the table's records do not name the kernel's operands");
    const size_t arguments = kernel.inputs.size() + kernel.outputs.size();
    table.present.assign(arguments, 0);
    table.extents.resize(arguments);
    table.strides.resize(arguments);
    const auto word = [&](int32_t w) {
      return LaneIndexBridge<Lane>::index(lane, lane.loadTensor(kernel.shapeTableInput, {lane.constant(w)}));
    };
    const auto fill = [&](size_t argument, const ShapeTableOperandRef& ref) {
      for (int32_t axis = 0; axis < layout.rank(ref); ++axis) {
        table.extents[argument].push_back(word(layout.extentWord(ref, axis)));
        table.strides[argument].push_back(word(layout.strideWord(ref, axis)));
      }
      table.present[argument] = 1;
    };
    for (size_t input = 0; input < layout.inputs(); ++input)
      fill(input, ShapeTableOperandRef{ShapeTableOperandKind::INPUT, static_cast<int32_t>(input)});
    for (size_t output = 0; output < layout.outputs(); ++output)
      fill(kernel.inputs.size() + output, ShapeTableOperandRef{ShapeTableOperandKind::OUTPUT, static_cast<int32_t>(output)});
    // The runtime integral scalars of the call (ruling 4551550c), per member (ADR-0194 R2): each member's words past
    // its own size words.
    table.arguments.resize(layout.arguments());
    for (const DispatchKernel::MemberArgumentWords& span : kernel.memberArguments) {
      if (span.start > span.integralScalars || span.integralScalars > span.end || span.end > layout.arguments())
        THROW_EXCEPTION("readKernelShapeTable: a member's argument words fall outside the table's");
      for (size_t argument = span.integralScalars; argument < span.end; ++argument)
        table.arguments[argument] = word(layout.argumentWord(argument));
    }
    table.memberArguments = kernel.memberArguments;
  }
  return table;
}

// ADR-0194 section 5 "Stage row counts": the stage's row count as the lane's
// Index. A stage with no rowExtents counts its plan-time rows; one that names
// extents counts their product, read through argumentExtent from the records
// readKernelShapeTable filled, so the count is a value of the call. The lane
// reads the table before it emits the bound (the bound precedes the row body
// in every lane's text). dispatchStages proved the live product equals
// stage.rows, which the host keeps sizing the launch from.
template <typename Lane>
typename Lane::Index stageRowCount(Lane& lane, const KernelStage& stage) {
  if (stage.rowExtents.empty()) return lane.constant(stage.rows);
  typename Lane::Index count{};
  if constexpr (!HasArgumentExtent<Lane>::value) {
    THROW_EXCEPTION("stageRowCount: the lane reads no extent from a SHAPE_TABLE (ADR-0194)");
  } else {
    for (size_t e = 0; e < stage.rowExtents.size(); ++e) {
      const KernelStageExtent& extent = stage.rowExtents[e];
      if (!lane.runtimeExtents(extent.argument))
        THROW_EXCEPTION("stageRowCount: the stage counts its rows from an argument the kernel's SHAPE_TABLE holds "
                        "no record of");
      typename Lane::Index word = lane.argumentExtent(extent.argument, extent.axis);
      count = e == 0 ? word : lane.multiply(count, word);
    }
  }
  return count;
}

// operandStorageRejection's roundedOutputRejection decline below is stamped
// with kLaneRoundingHeldWidePrefix (RowDispatch.h section 4).

template <typename Lane>
RouteVerdict operandStorageRejection(const KernelLane<Lane>& tables, const RowDispatch& dispatch) {
  const std::string lane = tables.tensors.laneName();
  // A guard-normalized control is an INT32 edge of the lane, whatever integral
  // storage its array has: the backend reads its host value and feeds the
  // normalized INT32 (LaneTableTraits::guardNormalizedInt32Controls).
  const std::vector<int> normalized = guardNormalizedControlInputs(dispatch, tables.traits);
  for (size_t i = 0; i < dispatch.slot.inputs.size(); ++i) {
    const SlotOperand& input = dispatch.slot.inputs[i];
    if (std::find(normalized.begin(), normalized.end(), static_cast<int>(i)) != normalized.end()) continue;
    if (tables.tensors.holdsInput(input.type)) continue;
    if (dispatch.storageOnly())
      return lane + " storage-only copy input " + std::to_string(i) + " does not hold " +
             DataTypeUtils::asString(input.type) + " exactly";
    return lane + " input " + std::to_string(i) + " storage " + DataTypeUtils::asString(input.type) +
           " is not held exactly";
  }
  for (size_t k = 0; k < dispatch.slot.outputs.size(); ++k) {
    const SlotOperand& output = dispatch.slot.outputs[k];
    if (dispatch.storageOnly()) {
      if (tables.tensors.holdsInput(output.type)) continue;
      return lane + " storage-only copy output " + std::to_string(k) + " does not hold " +
             DataTypeUtils::asString(output.type) + " exactly";
    }
    if (tables.tensors.holdsOutput(output.type)) continue;
    const std::string which = lane + " output " + std::to_string(k) + " storage " + DataTypeUtils::asString(output.type);
    const DataType wide = tables.tensors.roundedOutputCarrier(output.type);
    if (wide != DataType::UNKNOWN) {
      // Only a contraction's emission holds the wide value (dispatchStage's
      // MATMUL case stores its accumulator as laneOutputStorage). Every other
      // writer -- another program kind, a staged program's row-call or REDUCE
      // part, a combine -- narrows its result to the declared storage inside the
      // island through the lane's own NARROW token, which is the eager store's
      // one rounding, so nothing of it is held wide and there is no proof to ask.
      // A staged program (MATMUL or ROW_GRAPH) is judged by the writer of THIS
      // output (outputStoreOf).
      if (row_dispatch::outputStoreOf(dispatch, k) == row_dispatch::OutputStore::NARROWED) continue;
      // The backend rounds the wide value at its island boundary, which only
      // a lane holding whole values has.
      if (!tables.traits.wholeSpace) return which + " is held rounded at an island boundary, which a streamed lane lacks";
      const std::string rounded = roundedOutputRejection(dispatch, k, wide);
      if (!rounded.empty())
        return RouteVerdict::decline(RouteCause::LANE_ROUNDING_HELD_WIDE,
                                     std::string(kLaneRoundingHeldWidePrefix) + which + " is held only as one " +
                                         DataTypeUtils::asString(wide) + " rounding: " + rounded);
      continue;
    }
    return which + " is not computed exactly";
  }
  return "";
}

// The dispatcher's gather sources (ExprGatherSources) over `inputs`, the
// operands a gather of the kernel loads, with `tables`' WIDEN legality.
template <typename Lane>
ExprGatherSources dispatchGatherSources(const KernelLane<Lane>& tables, const std::vector<SlotOperand>& inputs) {
  ExprGatherSources sources;
  sources.storage.reserve(inputs.size());
  for (const SlotOperand& input : inputs) sources.storage.push_back(input.type);
  const auto* tensors = &tables.tensors;
  sources.widenRejection = [tensors](DataType from, DataType to) {
    return tensors->conversionRejection(TensorOp::WIDEN, from, to);
  };
  return sources;
}

// The position-leaf limit of one dispatch (ExprPositionLimitScope): the largest element count or extent of any slot
// operand, saturating at LongType's max. Every output coordinate is below an output extent, every extent is one of
// them, and every reduced position is below a reduced input's element count, so each lies in [0, it]. An ADR-0194
// admission bound (section 4): read from this plan's described shapes, never part of an artifact's text or identity.
inline LongType dispatchPositionLimit(const RowDispatch& dispatch) {
  constexpr LongType kMax = std::numeric_limits<LongType>::max();
  LongType limit = 0;
  auto operand = [&](const SlotOperand& o) {
    LongType elements = 1;
    for (const LongType extent : o.shape) {
      limit = std::max(limit, extent);
      elements = extent <= 0 ? 0 : (elements > kMax / extent ? kMax : elements * extent);
    }
    limit = std::max(limit, elements);
  };
  for (const SlotOperand& o : dispatch.slot.inputs) operand(o);
  for (const SlotOperand& o : dispatch.slot.outputs) operand(o);
  return limit;
}

// The dispatch admissions this thread has run outside a dry-run probe (probeDepth() == 0): emitDispatch /
// emitDispatchRange read the difference across one emission for their EMISSION_ADMISSIONS line. Observation only.
inline uint64_t& emissionAdmissionCount() {
  static thread_local uint64_t count = 0;
  return count;
}

namespace row_dispatch {
// How many dispatch admissions one internal emission ran: "<lane>: <op> EMISSION_ADMISSIONS n stages=S members=M",
// one per member however many stages it has. Built only when COMPILE diagnostics are on.
inline void logEmissionAdmissions(const char* laneName, const RowDispatch& first, uint64_t admissions, size_t stages,
                                  size_t members) {
  DSP_DIAG(COMPILE, "%s: %s EMISSION_ADMISSIONS %llu stages=%zu members=%zu", laneName, memberName(first).c_str(),
           static_cast<unsigned long long>(admissions), stages, members);
}
}  // namespace row_dispatch

template <typename Lane>
RouteVerdict admitDispatch(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch) {
  if (probeDepth() == 0) ++emissionAdmissionCount();
  try {
    // A lane exception is a defect in that lane, never this dispatch's decline:
    // the catch below rethrows it in production and returns it as the census's
    // cell only inside a KernelSpecCensusProbeScope (CensusProbeScope.h), the
    // same rule admitSlot's emission probe follows (productionEmissionVerdict).
    // The guard keeps THROW_EXCEPTION's error context from outliving a census
    // trial (ErrorContextProbeGuard.h). A planner that asks a lane directly
    // (TritonSegmentPlanner.cpp's tritonRangeRejection) has no guard of its own.
    const ErrorContextProbeGuard callerError;
    const RouteVerdict storage = operandStorageRejection(tables, dispatch);
    if (!storage.empty()) return storage;
    // A broadcast output view never reaches a lane: dispatchSlot / dispatchRowGraph refuse the slot once
    // (broadcastOutputRejection, ADR-0141), so no lane asks it again (ADR-0201 deletion log).
    if ((dispatch.slot.opTraits & ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE) != 0 && !tables.traits.dataDependentExtents)
      return std::string(tables.tensors.laneName()) + " sizes no data-dependent result extent, which " +
             row_dispatch::memberName(dispatch) + " produces (ADR-0144)";
    // The operands the lane's emission reads (dispatchKernelOf): a guard-normalized
    // control is an INT32 edge.
    const std::vector<int> normalized = guardNormalizedControlInputs(dispatch, tables.traits);
    std::vector<SlotOperand> presented;
    if (!normalized.empty()) {
      presented = dispatch.slot.inputs;
      for (int input : normalized) presented.at(static_cast<size_t>(input)).type = DataType::INT32;
    }
    ExprGatherSourcesScope gathered(
        dispatchGatherSources(tables, normalized.empty() ? dispatch.slot.inputs : presented));
    ExprPositionLimitScope positionLimit(dispatchPositionLimit(dispatch));
    return row_dispatch::admitSlot(lane, tables, dispatch);
  } catch (const std::exception& e) {
    if (!kernelSpecCensusAbsorbsDefect()) throw;
    return std::string(tables.tensors.laneName()) + " admission of " + row_dispatch::memberName(dispatch) +
           " failed: " + e.what();
  }
}

template <typename Lane>
RouteVerdict admitDispatchCached(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch) {
  thread_local std::string keyBuf;
  RouteVerdict cached;
  uint64_t stamp = 0;
  bool cacheable = false;
  if (lookupAdmitDispatchCache(static_cast<const void*>(&tables), dispatch, &cached, keyBuf, stamp, &cacheable)) {
    if (probeDepth() == 0) ++emissionAdmissionCount();
    return cached;
  }
  RouteVerdict verdict = admitDispatch(lane, tables, dispatch);
  if (cacheable) {
    storeAdmitDispatchCache(keyBuf, stamp, verdict);
  }
  return verdict;
}

// The extent of the output one stage of `kernel` writes: kernel.outputs[part]
// for a stage that names an output (a position program's or a reduction's
// output, a normalization's rows or parameter gradient), else the first
// output. A dispatch with several outputs emits one stage per output, so a
// whole-space lane sizes its positions per stage from here -- never from
// outputs[0] alone. A lane holding outputs or scratch as values keeps what
// earlier stages wrote: they are the dispatch's, read by later stages and
// published together after its last stage.
inline const std::vector<LongType>& stageOutputShape(const DispatchKernel& kernel, const KernelStage& stage) {
  static const std::vector<LongType> scalar;
  // A stated space, rank 0 included (KernelStage::spaceIsStated: a composed part's own result).
  if (stage.spaceIsStated()) return stage.space;
  if (kernel.outputs.empty()) return scalar;
  const bool named = stage.part >= 0 && static_cast<size_t>(stage.part) < kernel.outputs.size();
  return kernel.outputs[named ? static_cast<size_t>(stage.part) : 0].shape;
}

namespace row_dispatch {

// RowDispatch.h (e): a stage runs stage.rows invocations. A lane that emits a
// program covers them with the one launch beginKernel opens, so the stage body
// is emitted once. A lane that executes as it is driven (the reference
// interpreter) has no launch: it declares
//   void runInvocations(LongType rows, const std::function<void()>& body);
// and runs the body once per invocation, its row() being that invocation.
template <typename Lane, typename = void>
struct LaneRunsInvocations : std::false_type {};
template <typename Lane>
struct LaneRunsInvocations<Lane, std::void_t<decltype(std::declval<Lane&>().runInvocations(
                                     LongType{}, std::declval<const std::function<void()>&>()))>> : std::true_type {};

template <typename Lane>
void runStageInvocations(Lane& lane, const KernelStage& stage, const std::function<void()>& body) {
  if constexpr (LaneRunsInvocations<Lane>::value)
    lane.runInvocations(stage.rows, body);
  else
    body();
}

// The scratch ordinals a staged matmul program's stage writes: a part's output scratch (partOutputScratch, a GEMM
// part's MatmulAddressing::outputScratch, a REDUCE part's ReduceContract::outputScratch -- the fields
// RowDispatchStages.cpp's scratchOrdinalsOf reads) or a combine's scratch output. Empty for any other stage.
inline std::vector<int> stagedScratchWrites(const RowDispatch& d, const KernelStage& stage) {
  std::vector<int> written;
  if (stage.part < 0) return written;
  const size_t index = static_cast<size_t>(stage.part);
  if (index < d.matmulParts.size()) {
    const RowDispatch& part = d.matmulParts[index];
    if (part.partOutputScratch >= 0) written.push_back(part.partOutputScratch);
    for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks)
      if (sink.scratch >= 0) written.push_back(sink.scratch);
    if (part.matmulAddressing.outputScratch >= 0) written.push_back(part.matmulAddressing.outputScratch);
    for (const ReduceContract& r : part.reduceOutputs)
      if (r.outputScratch >= 0) written.push_back(r.outputScratch);
  } else if (index - d.matmulParts.size() < d.matmulCombines.size()) {
    const MatmulScratchCombine& combine = d.matmulCombines[index - d.matmulParts.size()];
    if (matmulCombineWritesScratch(combine.output)) written.push_back(matmulCombineScratchOrdinal(combine.output));
  }
  return written;
}

}  // namespace row_dispatch

// One stage of an ADMITTED dispatch, over the stages its caller already resolved (dispatchStages): the stage body
// every emission path shares -- the lane's type binding, the record clear at each stage's entry, the kernel, the
// stage's slot (rememberEmittedStage) at its end, and the proof line at the last stage. Admission is its caller's: emitDispatchStage per entry, emitDispatch once per dispatch.
template <typename Lane>
void emitAdmittedDispatchStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch,
                               const KernelStages& stages, size_t stage) {
  if (stage >= stages.stages.size()) THROW_EXCEPTION("emitDispatchStage: the stage is not one of the dispatch's");
  const KernelStage& current = stages.stages[stage];
  const DispatchKernel kernel = dispatchKernelOf(dispatch, tables);
  const DeviceProfile& device = row_dispatch::admissionDevice(dispatch);
  AdmissionDeviceScope scope(device);
  RouteVerdict failure = bindLaneTypes(lane, dispatchLaneTypes(dispatch, current));
  if (!failure.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), failure);
  // Every stage records afresh; its record is filed into its own slot when it ends.
  clearEmittedPrimitives();
  failure = lane.beginKernel(kernel, current, stages.scratch);
  if (!failure.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), failure);
  lane.bindSlot(kernel);
  // What the compiled program holds while its tokens are emitted (ADR 0162).
  ProgramPresentationScope presented(programPresentation(tables, current));
  ExprGatherSourcesScope gathered(dispatchGatherSources(tables, kernel.inputs));
  // The position-leaf limit admitDispatch proved the dispatch's derived positions under: a template re-admits its
  // program (emitKernelExprMap) and must run the same proof (checkComposedExprLane), never an unbounded one.
  ExprPositionLimitScope positionLimit(dispatchPositionLimit(dispatch));
  row_dispatch::runStageInvocations(lane, current, [&]() {
    std::vector<std::vector<typename Lane::Value>> edges(1);
    row_dispatch::emitMemberStage(lane, tables, dispatch, stages, stage, row_dispatch::slotWiring(dispatch), edges,
                                  std::function<void()>());
  });
  lane.endKernel();
  // This stage's slot, replaced (a looped stage keeps its last emission: one stage, one body). A stage that threw
  // above filed nothing.
  if (const char* laneName = tables.tensors.laneName())
    rememberEmittedStage(laneName, dispatch, kEmittedDispatchProgram, stage, stages.stages.size());
  if (stage + 1 == stages.stages.size()) row_dispatch::logGenerated(tables.tensors.laneName(), dispatch);
}

// One stage of `dispatch` entered on its own (a lane that builds one module per stage: Triton, Vulkan's carriers):
// admitted here, once per entry.
template <typename Lane>
void emitDispatchStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, size_t stage) {
  const RouteVerdict why = admitDispatch(lane, tables, dispatch);
  if (!why.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), why);
  emitAdmittedDispatchStage(lane, tables, dispatch, dispatchStages(dispatch, tables), stage);
}

template <typename Lane>
void emitDispatch(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch) {
  const KernelStages stages = dispatchStages(dispatch, tables);
  if (!stages.ok()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), stages.rejection);
  // Admitted ONCE for every stage below. Admission answers for the tables, the dispatch and its device, none of which
  // a stage changes, and the lane types it binds are rebound by each stage (emitAdmittedDispatchStage).
  const uint64_t admissionsBefore = emissionAdmissionCount();
  const RouteVerdict why = admitDispatch(lane, tables, dispatch);
  if (!why.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), why);
  const auto logAdmissions = [&]() {
    row_dispatch::logEmissionAdmissions(tables.tensors.laneName(), dispatch,
                                        emissionAdmissionCount() - admissionsBefore, stages.stages.size(), 1);
  };
  // Fresh per dispatch, never reused (see WholeSpaceScratchTable's own doc,
  // RowDispatch.h): backs every stage's whole-space scratch combine/part/
  // reduce/alias-reshape read or write this one dispatch emits.
  // Sized by the stage plan's own scratch pool as well as the matmul scratch: a separable convolution's
  // intermediates (dispatchSeparableConvolutionParts' scratchElements, RowDispatchStages.cpp programStages)
  // are stage scratch with no matmulScratchTypes entry. A staged matmul's own scratch leads that pool, so
  // the larger of the two covers both.
  WholeSpaceScratchTable<typename Lane::Value> wholeSpaceScratch(
      std::max(dispatch.matmulScratchTypes.size(), stages.scratch.size()));
  WholeSpaceScratchScope<typename Lane::Value> wholeSpaceScratchScope(wholeSpaceScratch);
  // Only a lane whose traits run stage loops reaches here with one (dispatchStages declines it everywhere
  // else). A lane that emits a stage loop as a region of its own module (LaneStageLoopRegion: CPU-MLIR's one
  // scf.for around the range's stage kernels in fused_kernel) emits every stage once, in declared order, inside
  // its loops' regions (stageLoopRegions), so the module never grows with the trip count.
  if constexpr (LaneStageLoopRegion<Lane>::value) {
    if (!stages.loops.empty()) {
      std::vector<StageLoopEvent> events;
      const std::string regions = stageLoopRegions(stages, events);
      if (!regions.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), regions);
      for (const StageLoopEvent& event : events) {
        switch (event.kind) {
          case StageLoopEvent::Kind::STAGE:
            emitAdmittedDispatchStage(lane, tables, dispatch, stages, event.index);
            break;
          case StageLoopEvent::Kind::LOOP_BEGIN: {
            const std::string failure = lane.beginStageLoop(stages.loops.at(event.index));
            if (!failure.empty())
              row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), failure);
            break;
          }
          case StageLoopEvent::Kind::LOOP_END:
            lane.endStageLoop();
            break;
        }
      }
      logAdmissions();
      return;
    }
  }
  // Every other stage-loop lane is an interpreter: the stages in launch order (stageLaunchOrder), a loop's range
  // repeating in place, each emitted stage executed as it is emitted, so a repeated range never grows a compiled
  // module.
  std::vector<size_t> order;
  const std::string nesting = stageLaunchOrder(stages, order);
  if (!nesting.empty()) row_dispatch::throwUnadmitted("dispatch", row_dispatch::memberName(dispatch), nesting);
  for (size_t s : order) {
    // A loop program writes an ordinal more than once BY CONSTRUCTION: a carried value's seed and every round's
    // copy-back, and every body ordinal once per round (RowGraphMaterializer, RowDispatchSelect.cpp). On a
    // whole-space lane, whose scratch is a value table that refuses a second producer, the stage's own writes
    // rebind its ordinals; a straight-line program keeps the single-producer check.
    if constexpr (LaneWholeSpace<Lane>::value) {
      if (!stages.loops.empty())
        for (int ordinal : row_dispatch::stagedScratchWrites(dispatch, stages.stages[s]))
          if (ordinal >= 0 && static_cast<size_t>(ordinal) < wholeSpaceScratch.size())
            wholeSpaceScratch[static_cast<size_t>(ordinal)].reset();
    }
    emitAdmittedDispatchStage(lane, tables, dispatch, stages, s);
  }
  logAdmissions();
}

template <typename Lane>
RouteVerdict admitDispatchRange(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                                const std::vector<LongType>& segmentOutputs) {
  try {
    // Same contract as admitDispatch: a lane exception is rethrown in production
    // and is the census's cell only inside a KernelSpecCensusProbeScope.
    const ErrorContextProbeGuard callerError;
    if (members.empty()) return "the range has no member";
    // Each member by the one native-region rule (nativeRegionAdmission, ADR-0200 WU-0.3): a member whose admission is
    // a native supply on a lane with a registered native-region mechanism is one region of the segment (ADR-0141
    // §7.3), exactly as admitMemberOnLane admits it for the planner's per-slot ask.
    for (size_t m = 0; m < members.size(); ++m) {
      const RouteVerdict admission = admitDispatchCached(lane, tables, members[m]);
      const RouteVerdict why = nativeRegionAdmission(members[m], admission,
                                                     row_dispatch::nativeSupplyOf(tables, members[m], admission),
                                                     tables.traits.nativeRegions != nullptr, tables.tensors.laneName(),
                                                     nullptr);
      if (!why.empty())
        return why.within("member " + std::to_string(m) + " (" + row_dispatch::memberName(members[m]) + "): ");
    }
    const DeviceProfile& device = row_dispatch::admissionDevice(members.front());
    AdmissionDeviceScope scope(device);
    std::vector<SlotOperand> outputs;
    for (const RowDispatch& member : members)
      outputs.insert(outputs.end(), member.slot.outputs.begin(), member.slot.outputs.end());
    const std::string workingSet = dispatchWorkingSetRejection(outputs, device);
    if (!workingSet.empty()) return RouteVerdict::decline(RouteCause::WORKING_SET, workingSet);
    // A value held at one storage type and read or written at the other inside
    // the range (ADR-0141 storage views) is one range only on a lane with a
    // bit-exact retype of its own. Asked before the delegation/outside-kernel
    // early admit below, which checks no edge between members; a refusal here
    // makes the segment builder cut the segment before the reader.
    if (members.size() > 1 && !tables.traits.retypesStorageViewsInRange) {
      const std::string retype = storageRetypeEdgeRejection(members);
      if (!retype.empty()) return retype;
    }
    // A delegation lane emits each member as its own vendor node, wired by
    // tensors in the vendor graph; a lane that declares
    // rangeCompiledOutsideDispatchKernel (LaneTableTraits) likewise builds one
    // node per member in its own lazy whole-graph outside this dispatch-kernel
    // model entirely (MLX: MlxGraphBackend::compileSegment never calls
    // emitDispatchRange/emitDispatchRangeStage at all, so this legality check
    // never gates what it actually emits) -- only a lane whose own emission
    // goes through emitDispatchRange/emitDispatchRangeStage right here needs
    // planDispatchRange's producer + MAP-epilogue shape.
    // ADR-0194 R1: several members holding a SHAPE_TABLE share the range kernel's one table
    // (appendRangeShapeTable) only on a lane whose binder stages it; every other lane -- a delegation or
    // outside-kernel lane included -- runs each such member as its own dispatch, as before the range table existed.
    if (members.size() > 1 && !tables.traits.bindsRangeShapeTable)
      for (size_t m = 0; m < members.size(); ++m)
        for (size_t state = 0; state < members[m].runtimeState.size(); ++state)
          if (runtimeStateContent(members[m], state) == RuntimeStateContent::SHAPE_TABLE)
            return RouteVerdict::decline(
                RouteCause::PROGRAM_TEMPLATE,
                "member " + std::to_string(m) + " (" + row_dispatch::memberName(members[m]) +
                    ") carries a SHAPE_TABLE, which " + std::string(tables.tensors.laneName()) +
                    " binds only per dispatch (LaneTableTraits::bindsRangeShapeTable, ADR-0194 R1)");
    if (members.size() == 1 || tables.traits.kind == LaneKind::DELEGATION ||
        tables.traits.rangeCompiledOutsideDispatchKernel)
      return RouteVerdict::admit();
    const DispatchRangePlan plan = planDispatchRange(members, segmentOutputs);
    if (!plan.ok()) return plan.rejection;
    const KernelStages stages = dispatchRangeStages(members, plan, tables.traits);
    if (!stages.ok()) return stages.rejection;
    // Every MAP member the producer does not run is emitted from its own stages in the range kernel's numbering
    // (emitAdmittedDispatchRangeStage's mapMembers): an extent that numbering cannot name declines here.
    for (size_t m = 0; m < members.size(); ++m) {
      if (static_cast<int>(m) == plan.producer) continue;
      const KernelStages own = dispatchRangeMemberStages(members, plan, tables.traits, m);
      if (!own.ok()) return own.rejection;
    }
    return dispatchStageWidthRejection(stages, tables.traits);
  } catch (const std::exception& e) {
    if (!kernelSpecCensusAbsorbsDefect()) throw;
    return std::string(tables.tensors.laneName()) + " range admission failed: " + e.what();
  }
}

// One stage of an ADMITTED multi-member range, over the plan and stages its caller already resolved
// (planDispatchRange, dispatchRangeStages): the range's shared stage body, as emitAdmittedDispatchStage is a
// dispatch's. Admission is its caller's: emitDispatchRangeStage per entry, emitDispatchRange once per range.
template <typename Lane>
void emitAdmittedDispatchRangeStage(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                                    const DispatchRangePlan& plan, const KernelStages& stages, size_t stage) {
  if (stage >= stages.stages.size()) THROW_EXCEPTION("emitDispatchRangeStage: the stage is not one of the range's");
  const KernelStage& current = stages.stages[stage];
  const DeviceProfile& device = row_dispatch::admissionDevice(members.front());
  AdmissionDeviceScope scope(device);
  const size_t first = plan.producer >= 0 ? static_cast<size_t>(plan.producer) : 0;
  RouteVerdict failure = bindLaneTypes(lane, dispatchLaneTypes(members[first], current));
  if (!failure.empty()) row_dispatch::throwUnadmitted("range", row_dispatch::memberName(members[first]), failure);
  // Every stage records afresh; its record is filed into each member's slot for it when it ends.
  clearEmittedPrimitives();
  failure = lane.beginKernel(plan.kernel, current, stages.scratch);
  if (!failure.empty()) row_dispatch::throwUnadmitted("range", row_dispatch::memberName(members[first]), failure);
  lane.bindSlot(plan.kernel);
  // What the compiled program holds while its tokens are emitted (ADR 0162).
  ProgramPresentationScope presented(programPresentation(tables, current));
  ExprGatherSourcesScope gathered(dispatchGatherSources(tables, plan.kernel.inputs));
  std::vector<std::vector<typename Lane::Value>> edges;
  const auto wiringOf = [&](size_t m) {
    row_dispatch::MemberWiring wiring;
    wiring.inputs = plan.inputs.at(m);
    wiring.outputs = plan.outputs.at(m);
    wiring.member = static_cast<int>(m);
    return wiring;
  };
  // The MAP members after `from`, each at the current position (the
  // producer's stored element, or the chain's one position), each in its own
  // type binding.
  const auto mapMembers = [&](size_t from) {
    for (size_t m = from; m < members.size(); ++m) {
      if (static_cast<int>(m) == plan.producer) continue;
      // The member whose SHAPE_TABLE words the lane reads while it emits (ADR-0194 R2).
      const RangeMemberScope memberScope(static_cast<int>(m));
      const RowDispatch& member = members[m];
      // The position-leaf limit the member was admitted under (admitDispatchRange admits each member once, through
      // admitDispatch): its template re-admits the same proof.
      const ExprPositionLimitScope memberLimit(dispatchPositionLimit(member));
      // Its own stages with their SHAPE_TABLE row extents in the range kernel's numbering: the kernel bound here is
      // the range's (plan.kernel), never the member's own.
      const KernelStages own = dispatchRangeMemberStages(members, plan, tables.traits, m);
      if (!own.ok()) row_dispatch::throwUnadmitted("range member", row_dispatch::memberName(member), own.rejection);
      const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(member, own.stages.back()));
      if (!bound.empty()) row_dispatch::throwUnadmitted("range member", row_dispatch::memberName(member), bound);
      row_dispatch::emitMemberStage(lane, tables, member, own, own.stages.size() - 1, wiringOf(m), edges,
                                    std::function<void()>());
    }
  };
  row_dispatch::runStageInvocations(lane, current, [&]() {
    // Each invocation's edges are its own: one row's member values.
    edges.assign(members.size(), {});
    if (plan.producer < 0) {
      mapMembers(0);
    } else {
      const size_t producer = static_cast<size_t>(plan.producer);
      const bool last = stage + 1 == stages.stages.size();
      const std::function<void()> epilogue = last ? std::function<void()>([&]() { mapMembers(producer + 1); })
                                                  : std::function<void()>();
      const RangeMemberScope producerScope(static_cast<int>(producer));
      const ExprPositionLimitScope producerLimit(dispatchPositionLimit(members[producer]));
      row_dispatch::emitMemberStage(lane, tables, members[producer], stages, stage, wiringOf(producer), edges,
                                    epilogue);
    }
  });
  lane.endKernel();
  // The range kernel's stage, filed under every member's identity (each member's witness is the range kernel's
  // record), replacing only that stage's slot. A stage that threw above filed nothing.
  if (const char* laneName = tables.tensors.laneName()) {
    const std::string program = emittedRangeProgram(laneName, members);
    for (const RowDispatch& member : members)
      rememberEmittedStage(laneName, member, program, stage, stages.stages.size());
  }
  if (stage + 1 == stages.stages.size())
    for (const RowDispatch& member : members) row_dispatch::logGenerated(tables.tensors.laneName(), member);
}

// Inline evaluation of a fused range's trailing MAP epilogue members (producer + 1 .. end)
// at one scalar position `row` inside an already-open producer kernel (e.g. Vulkan collapsed
// direct-dequant `ggml_qmatmul`), feeding `producerValue` directly through `edges[producer][0]`
// without materializing scratch or launching a second dispatch across a compute barrier.
template <typename Lane>
void emitDispatchRangeMapEpilogueInline(Lane& lane, const KernelLane<Lane>& tables,
                                        const std::vector<RowDispatch>& members,
                                        const DispatchRangePlan& plan, const KernelStages& stages,
                                        typename Lane::Index row, const typename Lane::Value& producerValue) {
  const DeviceProfile& device = row_dispatch::admissionDevice(members.front());
  AdmissionDeviceScope scope(device);
  const size_t producer = static_cast<size_t>(plan.producer);
  const KernelStage& epStage = stages.stages.back();
  lane.attachInlineRowKernel(plan.kernel, epStage, row);
  lane.bindSlot(plan.kernel);
  ProgramPresentationScope presented(programPresentation(tables, epStage));
  ExprGatherSourcesScope gathered(dispatchGatherSources(tables, plan.kernel.inputs));
  std::vector<std::vector<typename Lane::Value>> edges(members.size());
  edges[producer] = {producerValue};
  if (!plan.outputs.at(producer).empty() && plan.outputs.at(producer)[0] >= 0) {
    const int outTarget = plan.outputs.at(producer)[0];
    const auto& outShape = members[producer].slot.outputs[0].shape;
    const char outOrder = members[producer].slot.outputs[0].order;
    DispatchIO<Lane> pIo{lane};
    const auto coords = pIo.outputCoordinates(0, outShape, row, outOrder);
    lane.storeTensor(outTarget, coords, producerValue);
  }
  for (size_t m = producer + 1; m < members.size(); ++m) {
    const RangeMemberScope memberScope(static_cast<int>(m));
    const RowDispatch& member = members[m];
    const ExprPositionLimitScope memberLimit(dispatchPositionLimit(member));
    const KernelStages own = dispatchRangeMemberStages(members, plan, tables.traits, m);
    if (!own.ok()) row_dispatch::throwUnadmitted("range member", row_dispatch::memberName(member), own.rejection);
    const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(member, own.stages.back()));
    if (!bound.empty()) row_dispatch::throwUnadmitted("range member", row_dispatch::memberName(member), bound);
    row_dispatch::MemberWiring wiring;
    wiring.inputs = plan.inputs.at(m);
    wiring.outputs = plan.outputs.at(m);
    wiring.member = static_cast<int>(m);
    row_dispatch::emitMemberStage(lane, tables, member, own, own.stages.size() - 1, wiring, edges,
                                  std::function<void()>());
  }
}

// One stage of a range entered on its own (Triton's per-stage modules, Vulkan's per-stage carriers): admitted here,
// once per entry. A one-member range's member was admitted by admitDispatchRange itself, so it is not admitted again.
template <typename Lane>
void emitDispatchRangeStage(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                            const std::vector<LongType>& segmentOutputs, size_t stage) {
  const RouteVerdict why = admitDispatchRange(lane, tables, members, segmentOutputs);
  if (!why.empty()) row_dispatch::throwUnadmitted("range", members.empty() ? "" : row_dispatch::memberName(members[0]), why);
  if (members.size() == 1) {
    emitAdmittedDispatchStage(lane, tables, members.front(), dispatchStages(members.front(), tables), stage);
    return;
  }
  const DispatchRangePlan plan = planDispatchRange(members, segmentOutputs);
  emitAdmittedDispatchRangeStage(lane, tables, members, plan, dispatchRangeStages(members, plan, tables.traits), stage);
}

template <typename Lane>
void emitDispatchRange(Lane& lane, const KernelLane<Lane>& tables, const std::vector<RowDispatch>& members,
                       const std::vector<LongType>& segmentOutputs) {
  if (members.size() == 1) {
    emitDispatch(lane, tables, members.front());
    return;
  }
  // Admitted ONCE for every stage below (admitDispatchRange: each member once, then the range's own checks).
  const uint64_t admissionsBefore = emissionAdmissionCount();
  const RouteVerdict why = admitDispatchRange(lane, tables, members, segmentOutputs);
  if (!why.empty()) row_dispatch::throwUnadmitted("range", members.empty() ? "" : row_dispatch::memberName(members[0]), why);
  const DispatchRangePlan plan = planDispatchRange(members, segmentOutputs);
  if (!plan.ok()) row_dispatch::throwUnadmitted("range", members.empty() ? "" : row_dispatch::memberName(members[0]),
                                                plan.rejection);
  const KernelStages stages = dispatchRangeStages(members, plan, tables.traits);
  if (!stages.ok()) row_dispatch::throwUnadmitted("range", row_dispatch::memberName(members[0]), stages.rejection);
  // Fresh per range, same reasoning as emitDispatch above. Only the range's
  // one MATMUL producer member (plan.producer, DispatchRangePlan's own
  // single-producer invariant) ever owns staged scratch; every other member
  // is a MAP epilogue with no scratch ordinals of its own.
  // The range's stage plan pool covers a non-matmul producer's stage scratch too (emitDispatch above).
  WholeSpaceScratchTable<typename Lane::Value> wholeSpaceScratch(std::max(
      plan.producer >= 0 ? members[static_cast<size_t>(plan.producer)].matmulScratchTypes.size() : size_t{0},
      stages.scratch.size()));
  WholeSpaceScratchScope<typename Lane::Value> wholeSpaceScratchScope(wholeSpaceScratch);
  for (size_t s = 0; s < stages.stages.size(); ++s) emitAdmittedDispatchRangeStage(lane, tables, members, plan, stages, s);
  row_dispatch::logEmissionAdmissions(tables.tensors.laneName(), members.front(),
                                      emissionAdmissionCount() - admissionsBefore, stages.stages.size(), members.size());
}

// ── section 6 ──────────────────────────────────────────────────────────────

template <typename Lane>
RegisteredLaneTables buildErasedLaneTableEntry(const char* engineName, const KernelLane<Lane>& (*tables)()) {
  if (engineName == nullptr || tables == nullptr)
    THROW_EXCEPTION("lane table registration: null engine or table accessor");
  RegisteredLaneTables entry;
  entry.engine = engineName;
  entry.resolveMapping = &row_dispatch::erasedResolveMapping<Lane>;
  entry.accessor = reinterpret_cast<ErasedLaneAccessor>(tables);
  entry.admit = &row_dispatch::erasedAdmit<Lane>;
  entry.admitRange = &row_dispatch::erasedAdmitRange<Lane>;
  entry.exprPrimitive = &row_dispatch::erasedExprPrimitive<Lane>;
  entry.tensorPrimitive = &row_dispatch::erasedTensorPrimitive<Lane>;
  entry.matmulContractEmitted = &row_dispatch::erasedMatmulContractEmitted<Lane>;
  entry.reduceFoldsInLibraryOrder = &row_dispatch::erasedReduceFoldsInLibraryOrder<Lane>;
  entry.suppliesType = &row_dispatch::erasedSuppliesType<Lane>;
  entry.tensorCoveredTypes = &row_dispatch::erasedTensorCoveredTypes<Lane>;
  entry.exprDtypeDomain = &row_dispatch::erasedExprDtypeDomain<Lane>;
  entry.tensorDtypeDomain = &row_dispatch::erasedTensorDtypeDomain<Lane>;
  entry.suppliedToken = &row_dispatch::erasedSuppliedToken<Lane>;
  entry.nativeSupply = &row_dispatch::erasedNativeSupply<Lane>;
  entry.traits = &row_dispatch::erasedTraits<Lane>;
  entry.ownTraits = &row_dispatch::erasedTraits<Lane>;
  entry.indexRegionMismatch = &row_dispatch::erasedIndexRegionMismatch<Lane>;
  entry.vendorOpList = &row_dispatch::erasedVendorOpList<Lane>;
  // ADR-0141 Phase 2: a compile-time fact about Lane itself, not a runtime
  // observation -- true the moment this TU registers the engine, regardless
  // of whether any admitSlot call for it has run yet (EmissionProbe.h).
  entry.hasProbeEmission = HasProbeEmission<Lane>::value;
  // The same kind of fact: whether Lane claims the kernel status record (LaneKernelStatus).
  entry.recordsKernelStatus = LaneKernelStatus<Lane>::available;
  return entry;
}

template <typename Lane>
bool registerLaneTables(const char* engineName, const KernelLane<Lane>& (*tables)()) {
  return registerErasedLaneTables(buildErasedLaneTableEntry<Lane>(engineName, tables));
}

// Checkable-only registration (RowDispatch.h section 6b doc comment): seals
// and exposes Lane's tables for the catalog gate / consistency checks ONLY.
// Builds the identical erased entry registerLaneTables<Lane> builds, but
// inserts it into registerCheckableLaneTableEntry's separate registry, so
// registering a lane here can never make its engine answer a planner
// admission query (findLaneTables/admitOnRegisteredLane never read it).
template <typename Lane>
bool registerCheckableLaneTables(const char* engineName, const KernelLane<Lane>& (*tables)()) {
  return registerCheckableLaneTableEntry(buildErasedLaneTableEntry<Lane>(engineName, tables));
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H
