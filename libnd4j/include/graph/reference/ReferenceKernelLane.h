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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCEKERNELLANE_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCEKERNELLANE_H

// The two reference lanes of the KernelSpec dispatcher (ADR-0141's reference
// lane). Registered nowhere (registerLaneTables is never called
// for them -- they are not a production or coverage lane, ADR-0141 KEEP
// them out of the COVERAGE census): ReferenceLaneHarness constructs their
// KernelLane<Lane> tables itself and drives admitDispatch / emitDispatch
// directly, exactly the way every other lane is driven, over the SAME
// central dispatcher every production lane answers to.
//
// RefWholeLane presents each operand as one whole-tensor Value (wholeSpace =
// true, Index == Value): it EMITs REDUCE and CONTRACT directly instead of
// building them from HALVES/SELECT/CHUNK/LOOP, so its own fold and the
// streamed lane's SERIAL_FMA-expanded fold are two independently written
// implementations of the same math -- exactly the comparison this lane pair
// exists to make. RefStreamedLane presents each operand through CHUNK /
// POSITIONS / READ / TAKE / LOOP (LaneFoldOrder::HOST_CHUNKS), and lets the
// central templates EXPAND REDUCE and CONTRACT from those primitives (the
// same expansion a real SIMT lane with no reduction/tensor-core primitive
// uses), so a bit-exact diff between the two lanes isolates one EMIT
// statement's bug from a template-expansion bug shared by both.
//
// Neither lane ever builds IR: a RefValue holds real element bits a C++
// statement recomputes immediately (ReferenceArithmetic.h). The harness
// supplies real operand arrays through primeInputs()/takeOutputs() -- outside
// the documented per-lane interface, since nothing in RowDispatch.h's section
// 5 lane concept hands a lane real data; every compiled lane gets its real
// buffers from a second, backend-specific channel (CpuExprLane::arguments,
// MLX's own array capture) that this reference lane does not need because it
// never has to survive past one process's one call.

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/reference/ReferenceValue.h>

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

using sd::kernelspec::DispatchKernel;
using sd::kernelspec::ExprGraph;
using sd::kernelspec::KernelLane;
using sd::kernelspec::KernelScratch;
using sd::kernelspec::KernelStage;
using sd::kernelspec::LaneTypes;
using sd::kernelspec::SlotOperand;
using sd::kernelspec::TensorLaneTable;
using sd::kernelspec::ExprLaneTable;

// Everything RefWholeLane and RefStreamedLane share: the data channel, the
// mechanical token/leaf bindings (b)/(c)/(d)/(f)/(g)/(h)/(i)/(k) of RowDispatch.h
// section 5, which are identical regardless of wholeSpace (the
// coordinate -> flat-offset rule is the operand's own declared shape, and the
// harness, not a device, owns every buffer either lane reads or writes).
// RefWholeLane and RefStreamedLane differ only in (e) beginKernel/endKernel,
// (j) positions/leader, and which TensorOp tokens they EMIT vs EXPAND vs
// REJECT -- exactly the three things the design calls out as lane-specific.
struct RefLaneCore {
  using Value = RefValue;
  using Index = RefValue;

  bool integral = false;
  int computeValueBits = 0;
  DataType compute = DataType::UNKNOWN;
  DataType storage = DataType::UNKNOWN;
  int inputTotal = 0;
  std::vector<double> scalarValues;
  // The SCALAR_INTEGRAL values (KernelExpr.h) bindTypes bound from LaneTypes::integralScalars: the call's exact INT64
  // extents and arguments, read per invocation, never folded into anything.
  std::vector<LongType> integralScalarValues;
  std::vector<Value> boundInputs;  // ExprLaneTable INPUT leaves (bind())

  // The harness's real-data channel. `suppliedInputs` is set once, before
  // emitDispatch, positionally matching DispatchKernel::inputs (dispatchKernelOf
  // builds it from the dispatch's own SlotDescriptor order, and this
  // reference lane only ever drives a single, non-range RowDispatch).
  // `stageOutputs` /
  // `stageScratch` persist across every stage of one dispatch -- beginKernel
  // resizes them, never reassigns -- so a multi-stage position program
  // (split/split_v, one stage per output) keeps every earlier stage's write.
  std::vector<RefValue> suppliedInputs;
  std::vector<RefValue> stageOutputs;
  // Whether stageOutputs[k] holds content: the output array's prior content the harness seeded (runLane's
  // priorOutputs), or a stage's store (storeTensor sets it; beginKernelCore clears it with the buffer it re-allocates).
  // loadOutputTensor THROWs on an output with neither -- the StableHLO lane's rule (StableHloKernelExprEmitter.cpp
  // loadOutputTensor) -- never reads the zero-initialised buffer as content.
  std::vector<char> stageOutputWritten;
  std::vector<RefValue> stageScratch;
  std::vector<SlotOperand> inputLayouts;
  std::vector<SlotOperand> outputLayouts;
  std::vector<KernelScratch> scratchLayouts;
  std::vector<std::function<Value(Index, char)>> boundStreams;
  KernelStage currentStage;
  // The shape the open stage's positions span: kernelspec::stageOutputShape(kernel, stage) -- the stage's explicit
  // space when it writes a mutable input rather than a declared output (kv_scatter_dynamic's cache groups, whose only
  // declared output is the [5] status record), else the output the stage names, else output 0 -- captured with
  // currentStage by beginKernelCore, the same authority CpuKernelExprLane's stageSpace holds; output 0's shape after
  // bindSlot. OUTPUT_COORD, OUTPUT_EXTENT and RefWholeLane's position vector decompose against it.
  std::vector<LongType> stageSpace;
  bool kernelOpen = false;
  // The bound dispatch's own DispatchKernel::name ("member row names,
  // '+'-joined"), captured by beginKernelCore/bindSlot: the one row/member
  // identifier this lane has access to, used only as refRequireToken's
  // "row" context string in its own error messages.
  std::string rowName;
  // The lane's MAP position (RowDispatch.h (j)): the position the innermost
  // enclosing positions() body is at; outside any positions() body, the row.
  // READ / OFFSET / BELOW address from it (mapPosition()).
  RefValue currentPosition;
  // RefStreamedLane: the invocation runInvocations is running (RowDispatch.h
  // (e)) -- its row(). Never changed by positions().
  RefValue currentRow;
  // The open PER_LANE WHEN region (PredicateScope::PER_LANE, RefStreamedLane only): its live invocations, a BOOL
  // value of one bit per invocation or one broadcast bit -- the region's predicate ANDed with any enclosing one's.
  // Empty outside every region. Every load and store of the region takes it lane by lane, as Triton's region mask
  // joins each masked tl.load / tl.store (TritonKernelExprLane.cpp perLaneRegion): a dead invocation reads 0 and
  // writes nothing. predicateRegions refuses a row collective (positions sweep, leader region, chunked fold) inside.
  RefValue laneMask;
  PredicateRegions predicateRegions;
  // Whether invocation `invocation` of an access spanning `invocations` is live in the open PER_LANE region (true
  // outside every region). A mask spanning other lanes than the access throws: there is no per-lane meaning to guess.
  bool laneLive(size_t invocation, size_t invocations, const char* site) const;

  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram), bound by
  // KernelTemplates.h for the duration of a needsReducePosition pass's own .map() call --
  // on RefLaneCore, not either derived struct, because both RefWholeLane and RefStreamedLane
  // reach BOTH helpers depending on which pass of a RowDispatch they are running, not only the
  // one their own wholeSpace would suggest: RefWholeLane's emitStreamedContract-free REDUCE
  // emits straight to emittedPass, but a multi-pass program can still route an individual pass
  // through expandedPass/foldStep (the generic per-element fold) on either lane, and
  // RefStreamedLane's emitStreamedContract (a CONTRACT's own accumulation) reduces through
  // emittedPass the same way the whole-space lanes' REDUCE emit does. The whole-space fields
  // mirror MLX/OpenVINO/ACL/NNAPI's lane structs (e.g. AclKernelExprLane.cpp's
  // kexprReducePosition); reduceFoldPosition mirrors CpuKernelExprLane.cpp/
  // TritonKernelExprLane.cpp/NvrtcKernelExprLane.h/PtxKernelExprLane.h/SpirvExprLane.h/
  // StableHloKernelExprEmitter.cpp's per-element lanes.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  std::optional<Value> reduceFoldPosition;

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalarValues.size()); }
  int integerWidth() const { return integral ? computeValueBits : 0; }
  DataType accumulatorType() const { return compute; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, verbatim -- same field accumulatorType() above already
  // holds it in -- and a SCALAR_PARAM ordinal's bound value.
  DataType boundCompute() const { return compute; }
  double scalarValue(int ordinal) const { return scalarValues.at(static_cast<size_t>(ordinal)); }
  // The lane concept the emitter's post-emission cross-check and the node policy read (KernelExprEmitter.h's
  // LaneHeldValueTypes): the DataType `value` holds. A RefValue carries its own exact type -- never a register
  // that cannot tell two types apart -- so the answer is that type (UNKNOWN for a value no statement has
  // produced).
  DataType exprValueType(const Value& value) const { return value.type; }

  void bind(const ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
    boundInputs = std::move(values);
  }

  std::string bindTypes(const LaneTypes& types);

  // Shared beginKernel/endKernel body; RefWholeLane/RefStreamedLane each call
  // this from their own beginKernel/endKernel (named exactly that, as the
  // lane concept requires) and add nothing else.
  std::string beginKernelCore(const DispatchKernel& kernel, const KernelStage& stage,
                              const std::vector<KernelScratch>& scratch);
  void endKernelCore();
  void bindSlot(const DispatchKernel& kernel);

  // (g) ONE load and ONE store, through the operand's own declared shape
  // (dense C-order strides computed from it -- every array the harness
  // builds is C-contiguous, ReferenceSampleInstance.cpp). Both address
  // through stridedElementOffset (RowDispatch.h section 5a) and guard with
  // coordinatesInside, and THROW on an out-of-range coordinate instead of
  // returning 0 / dropping the write: the oracle must never mask a template
  // bug.
  Value loadTensor(int input, const std::vector<Index>& coords);
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value);
  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Value& ordinal,
                        const Value& value);

  // HasOutputRead (RowDispatch.h): per-element read-back of a real output
  // this SAME dispatch already wrote in an earlier stage (ADR-0156 v3's
  // staged matmul parts naming a sibling node's real output directly,
  // RangeSource::outputBound). Both lanes share this one definition exactly
  // the way they share loadTensor/storeTensor above: RefStreamedLane calls
  // it with real per-element coords, RefWholeLane with an empty `coords`
  // (loadTensor's own coords.empty() shortcut already returns the whole
  // array that way, and the output this reads was fully written -- by an
  // earlier stage, in matmulExecutionOrder -- before any later stage can
  // name it, so a whole-tensor read of the finished array is exact).
  Value loadOutputTensor(int output, const std::vector<Index>& coords);

  // HasInputWrite (RowDispatch.h, DispatchIO::writeInput): the in-place write of an INPUT argument, the mirror of
  // storeTensor for the operand a row writes through instead of a declared output (kv_scatter_dynamic's static
  // caches, dot_product_attention_v2's KV caches). The harness's data channel IS this lane's copy of that array, so the
  // write lands in suppliedInputs[input] and every later loadTensor of the input in this dispatch reads it -- the
  // in-place semantic native has on one buffer. Both lanes share this one definition exactly as they share
  // loadTensor/storeTensor: RefStreamedLane writes real per-element coordinates, RefWholeLane an empty `coords`
  // (the whole tensor). Every input ordinal written is kept in `writtenInputs`: the harness compares each against
  // native's own post-run array and, for an eager call, publishes it into the caller's input array.
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value);
  std::vector<int> writtenInputs;

  // The argumentStride hook stridedElementOffset detects (HasArgumentStride,
  // RowDispatch.h section 5a): this lane's dense-C-order layout authority for
  // the kernel argument at flat ordinal `argument` (kernel.inputs then
  // kernel.outputs) -- deliberately independent of that argument's own,
  // possibly-stale SlotOperand::strides.
  Index argumentStride(int argument, int axis);

  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent): the open kernel's
  // SHAPE_TABLE records, read at beginKernelCore (readKernelShapeTable). An
  // argument the table holds is bounded by its run-time extents, and
  // argumentStride forms its dense-C strides from them -- this lane's own
  // layout authority over the call's extents, never the plan's and never the
  // device strides the table also carries.
  Index argumentExtent(int argument, int axis);
  bool runtimeExtents(int argument) const;
  KernelShapeTable<Index> shapeTable;
  std::vector<std::vector<Index>> shapeTableDenseStrides;

  // (h) the stream binding.
  void bindStream(int stream, std::function<Value(Index, char)> load);
  const std::function<Value(Index, char)>& stream(int index) const;

  // (i) index arithmetic. Index == Value: every op is the same elementwise
  // integer arithmetic ReferenceArithmetic.h gives an ExprOp statement.
  // row() is each derived lane's own (RefWholeLane / RefStreamedLane).
  Index mapPosition() const;
  Index constant(LongType v) const;
  Index add(Index lhs, Index rhs) const;
  Index subtract(Index lhs, Index rhs) const;
  Index multiply(Index lhs, Index rhs) const;
  Index divide(Index lhs, Index rhs) const;
  Index remainder(Index lhs, Index rhs) const;
  Index less(Index lhs, Index rhs) const;
  Index lessEqual(Index lhs, Index rhs) const;
  Index logicalAnd(Index lhs, Index rhs) const;
  Index logicalOr(Index lhs, Index rhs) const;
  Index select(Index condition, Index lhs, Index rhs) const;
  Index negativeInfinity() const;

  // (k) scratch.
  Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const Value& value);
  // ADR-0141 storage views across scratch (HasScratchRetype): `value` reinterpreted at `to`, a type of its width.
  Value retypeScratch(const Value& value, DataType to) const;
};

// ── RefWholeLane ─────────────────────────────────────────────────────────────
struct RefWholeLane : RefLaneCore {
  static constexpr bool wholeSpace = true;

  std::string beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                          const std::vector<KernelScratch>& scratch) {
    const std::string why = beginKernelCore(kernel, stage, scratch);
    if (!why.empty()) return why;
    primeOutputPosition();
    return "";
  }
  void endKernel() { endKernelCore(); }

  // (j) schedule regions. A whole-space lane's positions()/leader() run
  // sequentially and unconditionally: there is no row of cooperating SIMT
  // lanes to spread work across or synchronize (every value already holds
  // the whole tensor), so leader() simply runs its body once and positions()
  // runs body(constant(i)) for i in [0, extent).
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  // Sets currentPosition (RefLaneCore) to the open stage's own whole flat
  // position vector -- one INT64 element per element of stageSpace,
  // holding its own flat index -- so ExprOp::OUTPUT_COORD
  // (exprOutputCoord, ReferenceKernelLane.cpp) decomposes a real per-element
  // coordinate on this dispatch instead of whatever a prior one left behind.
  void primeOutputPosition();
  // Every value is the whole tensor, so there is no row: row() is the map
  // position, as it always was for this lane.
  Index row() const { return currentPosition; }

  // (k) scratch, whole-tensor form. A value that is one scalar is stored and loaded exactly as RefLaneCore does (the
  // scalar-position programs address a buffer element by element); a value that is a whole tensor (the scan program's
  // intermediate between its two steps, KernelScratch cell 0) is held whole in the cell it is stored at, and a load of
  // that cell returns it, as MlxExprLane's scratchSlots hold a whole array per cell.
  Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const Value& value);
  std::vector<std::vector<RefValue>> wholeScratch;  // by plan scratch ordinal, then cell

  // ── the tensorized carried region (TensorizedCarriedRegion.h) ──────────────────────────────────────────────────
  //
  // This lane holds each operand as one whole tensor, so it runs the carried programs (recurrent scan, dense
  // recurrence, random permutation), the whole-space token programs, the tensorized scans (cumsum, cumprod, cumsum_bp,
  // cumprod_bp, cumprod_bp_scan) and top-k as compositions over the primitives below, as MLX, StableHLO and OpenVINO
  // do, and the streamed presentation of the same rows (per-invocation positions, per-row scalar programs) must agree
  // with it bit for bit. Each primitive is a real C++ loop over real element bits with native's own semantics, and none
  // masks an out-of-range or duplicate address: the oracle throws where a lane's device would read or write garbage.
  // A loop of any length is one trace (the lane states no kTraceRounds), so there is no tensorizedRealize.
  struct TensorizedCarriedRegionProvider {};
  using Values = std::vector<Value>;
  using LoopBody = std::function<Values(const Values&, const Value&)>;
  void tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const;
  void tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const;
  std::vector<LongType> tensorizedIndexShape(const Value& index) const;
  Value tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) const;
  Value tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) const;
  Value tensorizedIndexAdd(const Value& left, const Value& right) const;
  Value tensorizedIndexScale(const Value& value, LongType scale) const;
  Value tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) const;
  Value tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                         const Value& offsets, const std::vector<LongType>& iterationShape, LongType sourceElements,
                         LongType iterationElements) const;
  Value tensorizedCoordinate(const std::vector<LongType>& shape, size_t axis) const;
  Value tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                                const Value& offsets, const std::vector<LongType>& iterationShape,
                                const Value& updates, LongType sourceElements, LongType iterationElements) const;
  Values tensorizedLoop(LongType rounds, Values carried, const LoopBody& body) const;
  // stablehlo.pad's contract (ScanStageHooks.h / TokenTensorPrograms.h): `axis` grows by low + high, a negative side
  // crops, a new position holds `padValue`.
  Value padAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis, LongType low,
                LongType high, const Value& padValue) const;
  Value reverseAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis) const;
  // ScanStageHooks.h's serial scans: the identity-seeded prefix scan native's helpers/cpu/prefix.cpp folds one element
  // at a time (ADD, MUL), and the AFFINE recurrence S[0] = b[0], S[k] = a[k] * S[k-1] + b[k] with the multiply rounded
  // before the add (cumprodBpScan), over operands the hook has already lagged and flipped.
  bool scansSequentially() const { return true; }
  Value sequentialScanAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                           ScanMonoid monoid, bool reverse, bool exclusive) const;
  Value sequentialAffineScanAxis(const Value& a, const Value& b, const std::vector<LongType>& shape, DataType type,
                                 size_t axis) const;
  // TokenTensorPrograms.h's ordered sorts: every line of `axis` ascending, or largest first when `descending`, NaN the
  // greatest value; sortPairsAxis permutes `payload` by one stable ascending sort of `keys`.
  Value sortAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                 bool descending) const;
  std::pair<Value, Value> sortPairsAxis(const Value& keys, const Value& payload, const std::vector<LongType>& shape,
                                        DataType keyType, DataType payloadType, size_t axis) const;

  static const KernelLane<RefWholeLane>& table();
};

// ── RefStreamedLane ──────────────────────────────────────────────────────────
struct RefStreamedLane : RefLaneCore {
  static constexpr bool wholeSpace = false;

  std::string beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                          const std::vector<KernelScratch>& scratch) {
    return beginKernelCore(kernel, stage, scratch);
  }
  void endKernel() { endKernelCore(); }

  // This lane runs every row's `stage.lanes` cooperating invocations as one
  // sequential C++ loop instead of real SIMT lanes (there is no hardware
  // here to parallelize over): leader() always runs its body (there is only
  // ever "one" lane live at a time), and positions() runs body(position) for
  // each position in turn. This reproduces the EXPANSION templates'
  // mathematical fold order exactly (the fold order itself -- ReduceOrder /
  // ContractOrder -- is what the central template controls via LOOP/CHUNK;
  // this lane only ever executes one of those rounds at a time), but is not
  // a claim that real hardware SIMT divergence/barrier timing is modeled.
  // positions(): stage.lanes == 0 runs body(row()) once (the row IS the
  // position, RowDispatch.h (e)); otherwise body(position) for each position
  // in turn. The enclosing map position is restored after.
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  // RowDispatch.h (e) for a lane with no launch: the stage body once per
  // invocation r in [0, rows), with row() == r (CpuExprLane's row loop,
  // executed instead of emitted).
  void runInvocations(LongType rows, const std::function<void()>& body);
  Index row() const;

  // KernelTemplates.h's contiguousChunkedPass Lane hook (~:3322-3364):
  // dispatches `chunks` calls to `foldBody` and returns their FoldStates in
  // t = 0..chunks-1 order. This lane runs them sequentially (correctness
  // over concurrency; the reference lane's whole purpose is a deterministic
  // single-threaded oracle).
  std::vector<std::vector<Value>> parallelChunks(LongType chunks, int width,
                                                 const std::function<std::vector<Value>(LongType)>& foldBody);

  static const KernelLane<RefStreamedLane>& table();
};

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCEKERNELLANE_H
