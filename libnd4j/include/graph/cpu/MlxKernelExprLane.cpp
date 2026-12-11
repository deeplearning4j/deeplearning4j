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

//
// MLX lane of the KernelExpr meta emitter (ADR-0141): an admitted elementwise
// slot is generated from its KernelSpec body by kernelspec::emitExpr, and this
// file only supplies the MLX op for each ExprOp.
//
// Native EXP is supplied at its shared ExprOp boundary: MLX's polynomial is
// not platform-libm-exact. Association-sensitive REDUCE and CONTRACT programs
// similarly use a native CPU-island graph node, not a vendor approximation.
// Where other MLX primitives differ from the ExprOp contract, statements compose MLX ops
// instead: minimum / maximum do not order -0 and +0, round is ties-to-even,
// remainder is the floor modulo, and there is no trunc. MLX's exp, sin, cos
// and erf are approximations that hold only on a core range (exp flushes
// below 2^-126, sin and cos lose the quadrant past 2^32 pi/4 and the sign of
// -0, erf is Abramowitz & Stegun 7.1.26), so SIN and COS reduce their
// argument with the shared Payne-Hanek template and call MLX's op only on
// the core range. ERF/ERFC compose the shared fdlibm ExprGraphs; EXP supplies
// a native CPU island at its primitive boundary. FP64 profiles retain float64
// arithmetic and stored bits. A device with no native f64 (Metal) has DOUBLE
// legalized by this lowering (TypeLegalization::FP64_SOFT_EXACT, ADR-0184): a
// DOUBLE value is held as the uint64 array of its IEEE binary64 bit pattern and every
// operation on it is the exact soft binary64 (kernelspec/SoftFloat64.h, bound to MLX
// arrays by MlxSoftFloat64.h) -- integer arithmetic only, so no float instruction
// executes for a DOUBLE and the device's float controls cannot change a result, and
// never a narrower float (MlxExprLane::doubleSoft). The float64 operands and results
// of a slot are views of those patterns at the region boundary on MLX's CPU stream
// (emitMlxKernelExprSlot). A DOUBLE operation with no exact soft evaluation here (the
// libm elementary functions) is declined by MlxComputeScope::admit, never evaluated
// in a narrower type.
// An FP8 value, which MLX has no dtype for, is held as its UINT8 code and widened
// to FLOAT32 / narrowed back by the central FP8 compositions (ConversionCompositions.h,
// TypeLegalization::FP8_WIDEN_NARROW), on every MLX device.
// Floating nodes honor their own shared F32/F64 precision scopes. An INTEGRAL body computes in its
// integer storage type and is bit-exact: same-dtype MLX integer ops other than
// divide do not promote, and DIV / SHL / SHR run the central
// composeIntegerQuotient / composeIntegerShift (ConversionCompositions.h,
// ADR-0154) over this lane's own MlxConversionLane adapter, which absorbs
// floor_divide's own rounding and MLX's C shift semantics into the one
// framework contract instead of a lane-private copy of it.
//

#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxKernelExprLane.h>
#include <graph/cpu/MlxIRBuilder.h>
#include <graph/cpu/MlxKernelRegion.h>
#include <graph/cpu/MlxSoftFloat64.h>
#include <graph/cpu/CpuIslandSupplier.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/PositionWordComposition.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/MlxElements.h>
#include <graph/kernelspec/NanFirstPosition.h>
#include <graph/kernelspec/NodePolicyTemplates.h>
#include <graph/kernelspec/OrderRegionMapping.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>
#include <graph/reference/ReferenceLibmAuthority.h>
#include <helpers/shape.h>
#include <system/common.h>
#include <types/saturating_cast.h>

#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/backend/cpu/encoder.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <map>
#include <vector>

namespace mx = mlx::core;

namespace sd {
namespace graph {

namespace {

using kernelspec::ExprNode;
using kernelspec::ExprOp;

struct MlxExprLane {
  // Every Value holds a whole lazy tensor (LaneWholeSpace); it must agree with
  // the wholeSpace=true registered on mlxKernelLane(), or admitSlot declines
  // every slot.
  static constexpr bool wholeSpace = true;
  // kernelspec::LaneExpandsOrderedReduce: this EMIT-mode REDUCE lane runs the central expanded
  // fold (expandedPass's lanes/group tree, or presentedChunkedPass's contiguous-chunks-then-LINEAR-
  // merge) whenever the dispatcher resolves a non-trivial ReduceOrder -- rms_norm/l2_normalize/
  // skip_rms_norm's row-block tiers, or a whole-array REDUCE/LOSS_REDUCTION row large enough that
  // native CPU threads it -- and keeps its own mx::sum/prod/max/min primitive and ordered fold region
  // (reduceKept below) only for the trivial sequential order every other row resolves.
  static constexpr bool kExpandsOrderedReduce = true;
  // kernelspec::LaneFoldsChunksInProgram: this lane's Value already holds the whole lazy tensor
  // (wholeSpace above), so presentedChunkedPass's per-chunk fold runs directly, in order, inside
  // this one graph-build call -- no lane dispatch, the same whole-space-tensor-invocation shape
  // StableHloKernelExprEmitter.cpp's own kFoldsChunksInProgram documents for its CHUNK-based
  // streamed fold.
  static constexpr bool kFoldsChunksInProgram = true;
  // kernelspec::LaneFoldsOrderedWhole (KernelTemplates.h): a value pass in either host order this lane receives -- the
  // contiguous chunks {1, 1, 1, chunks} or a row kernel's lane tree {lanes, group, 1, 0} -- whose slots are SUM / PROD /
  // MAX / MIN (with extras, a MAX / MIN start away from the identity, NaN-first), or (lane tree) MOMENTS folds through
  // canFoldOrderedWhole() / foldOrderedWhole() in that order's exact association, in a number of MLX nodes independent
  // of the extent and of the chunk count: reshaped row blocks folded by the ordered region (MlxKernelRegion.h),
  // reduceKept's first-extreme pick, or the ordered Welford fold (INC-831c). presentedChunkedPass's and expandedPass's
  // leaf-per-element frontier is O(extent) nodes; only ONLINE_SOFTMAX keeps it. The same fact gives a program of
  // first-extreme index passes (ARGMAX / ARGMIN) the TRIVIAL order (dispatchFoldOrder through
  // LaneTableTraits::foldsOrderFreeIndexWhole; ADR-0182's pick is the same in every order), so reduceKept's whole-slice
  // argmax / argmin serves it. A position carrier, or a last-on-tie / none-unless-positive pick, in a non-trivial order
  // needs POSITIONS (admitPasses), which this lane rejects, so neither reaches a fold here.
  static constexpr bool kFoldsOrderedWhole = true;

  // mx::array has no default constructor; the walk default-constructs one
  // value per node before emitting it.
  struct Value {
    std::optional<mx::array> held;
    // Literal provenance travels with the emitted value, including values
    // inside shared compositions. Node indices never refer to another graph.
    std::optional<double> literal;
    Value() = default;
    Value(const mx::array& a) : held(a) {}
    Value(mx::array&& a) : held(std::move(a)) {}
    const mx::array& value() const { return held.value(); }
    mx::array& value() { return held.value(); }
    const mx::array& operator*() const { return value(); }
    mx::array& operator*() { return value(); }
    const mx::array* operator->() const { return &value(); }
    mx::array* operator->() { return &value(); }
    explicit operator bool() const { return held.has_value(); }
  };

  // kFoldsOrderedWhole's two members (declared after Value, which they name).
  bool canFoldOrderedWhole(const kernelspec::ReducePass& pass, const kernelspec::ReduceOrder& order) const;
  std::vector<Value> foldOrderedWhole(kernelspec::ReduceMonoid monoid, bool nanFirst, const Value* start,
                                      const Value& mapped, const std::vector<LongType>& shape, LongType count,
                                      const kernelspec::ReduceOrder& order) const;

  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<Value> inputs;  // in the compute type
  // The dispatch's real tensor inputs, by ordinal (loadTensor, INPUT_GATHER),
  // seeded once per dispatch, never rebound.
  std::vector<mx::array> kernelInputs;
  // The current MAP's tensor operands, by its own stream index (bindStream),
  // read by READ/TAKE. A staged row-call part numbers its streams from 0, so
  // these never alias kernelInputs (OpenVinoKernelExprLane.cpp keeps the same
  // two stores).
  std::map<int, mx::array> streams;
  // The type an output's STORAGE_ROUND rounds through (bindTypes): the storage type itself. A DOUBLE storage stays DOUBLE
  // even where the lowering holds it as its uint64 pattern (doubleSoft): its round trip is kexprStorageRound's exact
  // conversion. An FP8 storage stays FP8: its UINT8 byte code is rounded by the central FP8 composition.
  DataType storageType = DataType::FLOAT32;
  // FLOAT32, the shared integer storage type of an INTEGRAL invocation, float64 for a DOUBLE on a device that has f64, and
  // for a DOUBLE on one that has none (softCompute) uint64: the array of the binary64 bit pattern.
  mx::Dtype compute = mx::float32;
  // `compute` as the typed plan names it: the type tokenIota's positions are held in and an emitted fold accumulates in,
  // which the central span rule (positionSpanRejection via LaneAccumulator) checks at admission and emission alike and
  // the table's per-monoid REDUCE coverage (coversMonoid) is declared over. It is the bound compute type, DOUBLE
  // included: the soft binary64 is exactly as wide, and rounds exactly as, the device's own f64 would.
  DataType positionType = DataType::FLOAT32;
  DataType accumulatorType() const { return positionType; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type bindTypes below bound -- the type the row
  // computes in, DOUBLE whichever array holds it -- and a SCALAR_PARAM ordinal's value.
  DataType boundType = DataType::FLOAT32;
  DataType boundCompute() const { return boundType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  // ADR-0184 (DeviceProfile.h's TypeLegalization::FP64_SOFT_EXACT): set by bindTypes when the device has no native f64
  // and this lowering legalizes DOUBLE. Every DOUBLE value is then the uint64 array of its IEEE binary64 bit pattern and
  // every operation on one is the exact soft binary64 (kernelspec/SoftFloat64.h over MlxSoftFloat64.h): integer
  // arithmetic only, so the device's float controls (subnormal flushing, contraction) cannot change a result, and never
  // a narrower float. emitMlxKernelExprSlot views a float64 operand or result as / from its pattern at the region
  // boundary, on MLX's CPU stream.
  bool doubleSoft = false;
  // doubleSoft and the compute type of the node being emitted is DOUBLE (bindTypes for the walk's own, MlxComputeScope::
  // scope for a node's computeType scope): the arrays its statement reads are patterns and it computes them with the soft
  // binary64. `compute` is uint64 then, and every question the lane asks of it as a float type (computeWidth,
  // integerWidth) is answered for DOUBLE.
  bool softCompute = false;
  // Set by bindTypes for a storage-only FP8 binding (LaneTypes::storageOnly): `compute` is uint8 because the lane holds
  // the storage's own UINT8 code, but the value it stands for is the FP8 float boundType names. As with softCompute,
  // every question the lane asks of it as a type (integerWidth) is answered for that float, so a FILL literal resolves
  // as a float constant that literalValue encodes as the exact FP8 code, never as an integer constant of FLOAT8.
  bool storageCode = false;
  // Set by bindTypes: the device's float comparisons are not IEEE-exact (Metal flushes subnormals), so a float MAX /
  // MIN / ARGMAX / ARGMIN fold decides its comparisons on the operands' order key (mlxsoft::orderKey over
  // kernelspec::monotoneKey, the integer key an IEEE comparison orders by) instead of the library's float compare.
  // Declared to the table through comparesFloatFoldsOnBits (mlxTensorTable).
  bool comparesOnBits = false;
  // Set by bindTypes: whether the slot's device computes on host memory (MLX's CPU backend) rather than on a GPU
  // backend. It is the class of the slot's own DeviceProfile (profileIsHostClass), which MlxGraphBackend builds from
  // the stream it chose for the slot (mlxEmissionCandidatesForPlacement), so the class a slot is admitted for is the
  // class of the stream it runs on: admission reads it here and emitMlxKernelExprSlot checks the stream it is handed
  // against it. A profile that restricts neither engine nor device has no class of its own and takes the process's. The
  // decisions that depend on the class per node -- a bounded loop's realization (MlxComputeScope::admit) -- read this
  // field, never the process's default device. The tables' own per-class choices are made once, from
  // mlxregion::processDeviceIsHost(), the authority the stream selection reads too.
  bool hostClass = mlxregion::processDeviceIsHost();
  // KernelExprEmitter.h's LaneCarriesValueTypes: a UINT64 array stands for the DOUBLE the typed plan holds the value as
  // when the lowering holds DOUBLE as its bit pattern. exprValueType keeps answering the representation, and the central
  // bit predicates (emitPredicateOnBits) read the type a carried value stands for from the plan.
  bool exprValueCarries(DataType actual, DataType held) const {
    return doubleSoft && held == DataType::DOUBLE && actual == DataType::UINT64;
  }
  bool integral = false;
  // Admission binds only metadata and must not create a device queue.
  std::optional<mx::Stream> executionStream;

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  int computeWidth() const {
    return integral ? integerWidth() : (compute == mx::float64 || softCompute) ? 64 : 32;
  }
  // The same central kernelspec::mlxStorageElements() reverse lookup
  // storageOf (below) wraps, then the width ElementTypeTable.h (ADR-0154)
  // already knows for that DataType -- not a locally re-derived per-Val
  // width table. (storageOf itself is declared later in this file, so this
  // calls the table directly rather than forward-referencing it.)
  int integerWidth() const {
    // A float walk whose compute is DOUBLE held as its uint64 pattern is no integer walk, whatever its array's dtype;
    // neither is a storage-only FP8 binding held as its uint8 code.
    if (softCompute || storageCode) return 0;
    const DataType type = kernelspec::mlxStorageElements().dataTypeOf(compute);
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
    return info.isInteger() ? info.valueBits : 0;
  }
  // The kernel templates' binding (KernelTemplates.h).
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
    inputs = std::move(values);
  }

  // The ExprGraph the walk is emitting right now, rebound by emitExpr's own ExprGraphScope through the bindExprGraph
  // hook (KernelExprEmitter.h; NvrtcExprLane::graph is the same field): the top-level composed body, or -- once per
  // BOUNDED_LOOP node -- that node's own standalone body. A BOUNDED_LOOP statement finds its ExprLoopBody through it
  // (nodeIndexOf), and admission reads the body to decide whether the ordered loop region prints it.
  mutable const kernelspec::ExprGraph* graph = nullptr;
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* next) const {
    const kernelspec::ExprGraph* previous = graph;
    graph = next;
    return previous;
  }
  // `node`'s index within the bound graph, or -1 when it is not one of that graph's nodes.
  int32_t nodeIndexOf(const ExprNode& node) const {
    if (graph == nullptr) return -1;
    const std::vector<ExprNode>& nodes = graph->nodes();
    if (nodes.empty()) return -1;
    const ExprNode* base = nodes.data();
    if (&node < base || &node >= base + nodes.size()) return -1;
    return static_cast<int32_t>(&node - base);
  }

  // Track B (whole-lane per-position design, §3.2): the generic mapped-call hook every
  // HasMappedProgramCall<Lane> lane supplies (KernelTemplates.h). mlxKernelLane() registers only
  // TRANSLATE-route ORDER/1 mappings (mlxOrderApiMappings below), so this lane never receives a
  // DELEGATE call; defined out of line, next to mlxOrderApiMappings, after mlxExprTable/mlxTensorTable.
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands);

  // The primitives the central walk decides a float comparison / truth test
  // with on a Metal device, whose comparisons flush subnormals
  // (KernelExprEmitter.h's LaneBitPredicates; defined after
  // MlxConversionLane below).
  struct MlxConversionLane exprConversionLane();
  DataType exprValueType(const Value& value) const;
  static const mx::array& exprConversionValue(const Value& value) { return value.value(); }

  // ---------------------------------------------------------------------
  // RowDispatch.h section 5: the ONE per-lane interface the central
  // dispatcher drives. MLX is a wholeSpace lane (LaneTableTraits::wholeSpace,
  // set on mlxKernelLane() below): every Value already holds the whole lazy
  // tensor, so the presented templates (emitReduce/emitNorm/emitContract/
  // emitKernelExprMap, already used above) never call positions/leader/
  // bindStream/the Index hooks/loadScratch/storeScratch. They are still
  // implemented for real, not stubbed: admitDispatchRange/emitDispatchRange's
  // shared DispatchIO<Lane> adapter (RowDispatch.h) addresses the whole
  // interface unconditionally when MLX chains into a multi-slot range.
  using Index = Value;

  std::vector<Value> kernelOutputs;              // bound by beginKernel, filled by storeTensor
  std::vector<std::vector<Value>> scratchSlots;  // bound by beginKernel, read/written by load/storeScratch
  // The row's real output arity (slot.wiring.numOutputs), set by the caller
  // (emitMlxKernelExprSlot / the admission probe) before kernelspec::emitDispatch
  // ever runs. beginKernel sizes kernelOutputs off this -- never off a single
  // call's own kernel.outputs.size() alone, which is one DispatchKernel/stage's
  // own view and is not guaranteed to already equal the row's full arity the
  // first time beginKernel runs -- so the vector is sized once, up front, to
  // what storeTensor is actually allowed to index, and storeTensor can then
  // bounds-check instead of silently growing or truncating.
  size_t totalOutputs = 0;
  // The stage beginKernel most recently opened (kernelspec::KernelStage::part),
  // kept only to name it in storeTensor's out-of-range error.
  int currentStagePart = -1;
  // The open stage's output extent (stageOutputShape), bound by beginKernel: the one place this
  // wholeSpace lane learns the kernel's real index space before any
  // statement runs. ExprOp::POSITION_WORD (below) is the only leaf that
  // reads it -- every other leaf/operator already has its shape from a
  // bound operand.
  std::vector<LongType> outputExtent;
  bool outputExtentBound = false;  // {} is a valid scalar shape, not an unbound sentinel.

  // ExprOp::REDUCE_POSITION's state (ReduceContract.h's matchPositionProgram): KernelTemplates.h's
  // emittedPass binds the pass's own pre-reduction shape and reduced axes here, for the duration of one
  // REDUCE pass's .map() call only -- this wholeSpace lane has no per-element loop position to read, so
  // it builds its own position tensor from these (kexprReduceOrdinal below), the same reason
  // POSITION_WORD/OUTPUT_COORD above arange() the whole index space instead of reading a loop induction
  // variable.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // KernelTemplates.h's foldStep also instantiates over this lane (ConvolutionGemmTemplates.h's
  // GEMM-scheduled CONVOLUTION rows reduce their accumulation through emitStreamedContract, which
  // reaches foldStep the same way a per-element EXPAND lane does) even though this lane's own
  // REDUCE_POSITION rows never take that path: needed only so foldStep<MlxExprLane> type-checks,
  // never populated.
  std::optional<Value> reduceFoldPosition;

  // kernelspec::TensorizedCarriedRegion<MlxExprLane> provider primitives
  // (TensorizedCarriedRegion.h): the row-major offset fold ExprOp::INPUT_GATHER
  // needs is KernelSpec's own linearOffsets, built once centrally instead of
  // copied into this lane. This lane supplies only the flatten/take primitive
  // (tensorizedGather) and plain elementwise INT64 index arithmetic -- the
  // runtime coordinate domain mx::take's own flat-index argument already used
  // (kexprInputGather below used to build it inline), never `positionType`
  // (which tracks lane.compute, not the gather index domain). Defined
  // out-of-line below, after mlxShape/frameworkShape.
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
  // The rest of the provider surface. The marker below is one switch read by
  // two families: ScanStageHooks.h's tensorized SCAN (padAxis/reverseAxis,
  // sequentialScanAxis) and CarriedStageHooks.h's whole-space SRU region,
  // whose emission instantiates for every lane carrying the marker and so
  // needs tensorizedCoordinate/tensorizedLoop/tensorizedScatterUnique.
  // MLX's graph has no loop primitive: tensorizedLoop unrolls a loop into the
  // lazy graph, one copy of its body per round. A trace therefore holds
  // kTraceRounds rounds, and a program with a longer loop (the permutation
  // program, RandomStageHooks.h) runs it in stages of that many rounds that end
  // with tensorizedRealize (TensorizedCarriedRegion.h, the trace extent).
  struct TensorizedCarriedRegionProvider {
    static constexpr LongType kTraceRounds = kernelspec::kTensorizedUnrolledRounds;
  };
  using Values = std::vector<Value>;
  using LoopBody = std::function<Values(const Values&, const Value&)>;
  Value tensorizedCoordinate(const std::vector<LongType>& shape, size_t axis) const;
  Value tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                                const Value& offsets, const std::vector<LongType>& iterationShape,
                                const Value& updates, LongType sourceElements, LongType iterationElements) const;
  Values tensorizedLoop(LongType rounds, Values carried, const LoopBody& body) const;
  // The end of one trace stage (TensorizedCarriedRegion::realize): the tuple's tensors are computed, so the next stage's
  // graph starts from values and does not hold the rounds this one unrolled. Defined after tensorizedLoop.
  Values tensorizedRealize(Values carried) const;
  Value padAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis, LongType low,
                LongType high, const Value& padValue) const;
  Value reverseAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis) const;
  // ScanStageHooks.h's serial-scan provider: the identity-seeded prefix scan
  // native's prefix.cpp folds one element at a time, realized by the ordered
  // scan region (MlxKernelRegion.h) on every MLX device: MLX's own cumsum /
  // cumprod on its CPU backend, whose scan.cpp folds one element at a time,
  // and a one-thread-per-line kernel on a GPU, whose own scan regroups the
  // line. scansSequentially() therefore holds on every device.
  bool scansSequentially() const;
  Value sequentialScanAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                           kernelspec::ScanMonoid monoid, bool reverse, bool exclusive) const;
  // The serial AFFINE counterpart (cumprod_bp, cumprod_bp_scan): S[0] = b[0], S[k] = a[k] * S[k-1] + b[k] along `axis`
  // over operands the hook has lagged and flipped, the multiply rounded before the add. MLX has no scan primitive that
  // carries an affine recurrence, so the line is the ordered affine scan region (MlxKernelRegion.h): unrolled up to the
  // region's bound, one serial host primitive beyond it on MLX's CPU backend, one device thread per line on a GPU
  // stream -- a bounded number of MLX nodes whatever the extent.
  Value sequentialAffineScanAxis(const Value& a, const Value& b, const std::vector<LongType>& shape, DataType type,
                                 size_t axis) const;
  // TokenTensorPrograms.h's ordered sorts (token_tensor::HasTokenSorts): sortAxis orders every line of `axis` ascending,
  // or largest first when `descending`, NaN the greatest value (last ascending, first descending); sortPairsAxis
  // permutes `payload` by one stable ascending sort of `keys`, a tied key keeping its input order. MLX's own mx::sort /
  // mx::argsort / mx::take_along_axis, one statement each on every device.
  Value sortAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                 bool descending) const;
  std::pair<Value, Value> sortPairsAxis(const Value& keys, const Value& payload, const std::vector<LongType>& shape,
                                        DataType keyType, DataType payloadType, size_t axis) const;

  // (d) ONE type binding -- defined out-of-line below, right after
  // integralComputeDtype, which it reuses verbatim.
  std::string bindTypes(const kernelspec::LaneTypes& types);

  // (e) signature / module begin and end. MLX opens no device module (its
  // "kernel" is a lazy graph node, graph-built inline): this only sizes the
  // output/scratch storage the beginKernel..endKernel span uses.
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch) {
    if (!executionStream) return "MLX execution stream is not bound";
    // The outputs and scratch are the dispatch's: a later stage reads what an
    // earlier one wrote, and one stage per output keeps the others' values.
    // Size kernelOutputs ONCE, off the row's full output arity (totalOutputs,
    // set by the caller before emission starts) rather than off kernel.outputs
    // (this call's own DispatchKernel/stage view, which is not guaranteed to
    // already report every output the row will ever address) -- so a later
    // stage can never find the vector smaller than the row's real arity, and
    // storeTensor below can bounds-check instead of growing or truncating.
    const size_t required = std::max(kernelOutputs.size(), std::max(kernel.outputs.size(), totalOutputs));
    if (required != kernelOutputs.size()) kernelOutputs.resize(required, Value());
    currentStagePart = stage.part;
    if (scratchSlots.size() != scratch.size()) {
      scratchSlots.assign(scratch.size(), {});
      for (size_t s = 0; s < scratch.size(); ++s)
        scratchSlots[s].assign(static_cast<size_t>(std::max<LongType>(0, scratch[s].elements)), Value());
    }
    outputExtentBound = !kernel.outputs.empty();
    outputExtent = kernelspec::stageOutputShape(kernel, stage);
    return "";
  }
  void endKernel() {}

  // (f) bindSlot: the kernel's tensor inputs are already lazy MLX arrays in
  // `kernelInputs`, pushed by the caller before dispatch (emitMlxKernelExprSlot).
  // There is no second value path to bind here.
  void bindSlot(const kernelspec::DispatchKernel&) {}

  // (g) ONE load and ONE store. A wholeSpace lane's `coords` is always
  // empty: the whole tensor.
  Value loadTensor(int input, const std::vector<Index>& coords) {
    if (!coords.empty()) THROW_EXCEPTION("MLX whole-tensor lane cannot load a scalar coordinate");
    return Value(kernelInputs.at(static_cast<size_t>(input)));
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    if (!coords.empty()) THROW_EXCEPTION("MLX whole-tensor lane cannot store a scalar coordinate");
    // `output` is the row's global output index (beginKernel's own comment:
    // "one stage per output"). kernelOutputs was already sized once, up
    // front, to the row's real arity (beginKernel's `required`), so an
    // in-range index here is never a sizing artifact of which stage opened
    // last -- bounds-check and fail closed (never grow/accept silently) so a
    // genuinely bad index is reported, not masked.
    const size_t index = static_cast<size_t>(output);
    if (index >= kernelOutputs.size())
      THROW_EXCEPTION(("MLX storeTensor: stage " + std::to_string(currentStagePart) + " wrote output " +
                       std::to_string(output) + ", outside the dispatch's " +
                       std::to_string(kernelOutputs.size()) + "-output arity").c_str());
    kernelOutputs[index] = value;
  }

  // (g') The in-place write and the read-back it pairs with (kernelspec::LaneInputWrite: HasInputWrite and
  // HasOutputRead, which DispatchIO::writeInput / readOutput reach). A whole-tensor lane writes an input ONCE, as the
  // whole updated tensor (`coords` is empty): the value must be the operand's own shape and storage type, a later load of
  // that input in this program reads it (the in-place semantic), and writtenInputs hands it to emitMlxKernelExprSlot's
  // caller, which publishes it into the input's array (MlxGraph::writtenInputs).
  std::map<int, Value> writtenInputs;
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
    if (!coords.empty()) THROW_EXCEPTION("MLX whole-tensor lane cannot store a scalar coordinate into an input");
    const size_t index = static_cast<size_t>(input);
    if (input < 0 || index >= kernelInputs.size())
      THROW_EXCEPTION(("MLX storeInputTensor: input " + std::to_string(input) + " is outside the dispatch's " +
                       std::to_string(kernelInputs.size()) + " inputs").c_str());
    if (!value) THROW_EXCEPTION("MLX storeInputTensor: the program wrote no value");
    if (value.value().dtype() != kernelInputs[index].dtype() || value.value().shape() != kernelInputs[index].shape())
      THROW_EXCEPTION(("MLX storeInputTensor: the value written to input " + std::to_string(input) +
                       " differs from the operand's shape or storage type").c_str());
    kernelInputs[index] = value.value();
    writtenInputs.insert_or_assign(input, value);
  }
  // The content an output's array held before the slot, supplied by the caller for an output the program reads
  // before it has written it (MlxKernelExprIo::priorOutput); read once and kept.
  std::function<std::shared_ptr<void>(int)> priorOutput;
  std::map<int, Value> priorOutputs;
  // The output as the program holds it: the value an earlier stage stored, else its prior content. `coords` empty is
  // the whole tensor; one coordinate per axis is that element (C order), a scalar.
  Value loadOutputTensor(int output, const std::vector<Index>& coords) {
    const size_t index = static_cast<size_t>(output);
    if (output < 0 || index >= kernelOutputs.size())
      THROW_EXCEPTION(("MLX loadOutputTensor: output " + std::to_string(output) + " is outside the dispatch's " +
                       std::to_string(kernelOutputs.size()) + "-output arity").c_str());
    Value whole = kernelOutputs[index];
    if (!whole) {
      const auto kept = priorOutputs.find(output);
      if (kept != priorOutputs.end()) {
        whole = kept->second;
      } else {
        if (!priorOutput)
          THROW_EXCEPTION(("MLX loadOutputTensor: output " + std::to_string(output) +
                           " is read before this program writes it, and the caller bound no prior content for it")
                              .c_str());
        const std::shared_ptr<void> held = priorOutput(output);
        if (!held) THROW_EXCEPTION("MLX loadOutputTensor: the output's prior content is unbound");
        whole = Value(*static_cast<const mx::array*>(held.get()));
        priorOutputs.insert_or_assign(output, whole);
      }
    }
    if (coords.empty()) return whole;
    const mx::array& array = whole.value();
    if (coords.size() != array.ndim())
      THROW_EXCEPTION("MLX loadOutputTensor: a scalar read names one coordinate per axis of the output");
    Index flat = constant(0);
    int64_t stride = 1;
    for (size_t axis = array.ndim(); axis-- > 0;) {
      flat = add(flat, multiply(coords[axis], constant(stride)));
      stride *= array.shape(static_cast<int>(axis));
    }
    return Value(mx::take(mx::flatten(array, executionStream.value()), flat.value(), executionStream.value()));
  }

  // SCATTER_INDEX is the central owner-computes program on this lane, as on every lane
  // (ADR-0128, "Graph backends"): no mx::scatter* primitive stands in for it.

  // (h) the stream binding every READ / TAKE / CHUNK statement loads
  // through. A wholeSpace lane's loader ignores `position`/`order` and
  // returns the whole operand once, into the same `streams` storage the
  // READ/TAKE statements already address -- never a second load path.
  void bindStream(int stream, std::function<Value(Index, char)> load) {
    if (stream < 0) THROW_EXCEPTION("MlxKernelExprLane: negative stream binding");
    // The loader may read a real input (loadTensor -> kernelInputs), never
    // this map, so binding one stream never changes another's source.
    streams.insert_or_assign(stream, load(row(), 'c').value());
  }

  // (i) the index arithmetic the central coordinate programs address
  // through. Repurposed from this file's former standalone IndexLane helper
  // (deleted: ADR-0141 ripped out the per-category drivers it served only),
  // kept here as this lane's one Index primitive.
  Index row() { return constant(0); }
  Index constant(LongType v) { return Value(mx::array(static_cast<int64_t>(v), mx::int64)); }
  Index add(Index a, Index b) { return Value(mx::add(a.value(), b.value(), executionStream.value())); }
  Index subtract(Index a, Index b) { return Value(mx::subtract(a.value(), b.value(), executionStream.value())); }
  Index multiply(Index a, Index b) { return Value(mx::multiply(a.value(), b.value(), executionStream.value())); }
  // Non-negative flat-index decomposition: floor_divide/remainder, the same
  // convention kexprDivide below documents for INTEGRAL DIV.
  Index divide(Index a, Index b) { return Value(mx::floor_divide(a.value(), b.value(), executionStream.value())); }
  Index remainder(Index a, Index b) { return Value(mx::remainder(a.value(), b.value(), executionStream.value())); }
  Index less(Index a, Index b) { return Value(mx::less(a.value(), b.value(), executionStream.value())); }
  Index select(Index c, Index a, Index b) { return Value(mx::where(c.value(), a.value(), b.value(), executionStream.value())); }

  // (j) the schedule regions. MLX's one invocation covers `extent` positions
  // as `extent` lazy graph constants, and runs every `leader` body
  // unconditionally: MLX has no cooperating-lane group to elect a leader
  // from (stage.lanes is always <= 1 on this lane).
  void positions(LongType extent, const std::function<void(Index)>& body) {
    for (LongType i = 0; i < extent; ++i) body(constant(i));
  }
  void leader(const std::function<void()>& body) { body(); }

  // (k) scratch, passed as kernel arguments after the outputs. `element` is
  // a lazy Index; indexToHost evaluates it once to address scratchSlots --
  // the one case this lane evaluates a graph node before the caller does.
  Value loadScratch(int scratch, Index element) {
    return scratchSlots.at(static_cast<size_t>(scratch)).at(indexToHost(element));
  }
  void storeScratch(int scratch, Index element, const Value& value) {
    scratchSlots.at(static_cast<size_t>(scratch)).at(indexToHost(element)) = value;
  }
  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge): `value` reinterpreted at
  // `to`, a type of its storage width (mx::view). Defined after heldStorage, which it names.
  Value retypeScratch(const Value& value, DataType to);

  static size_t indexToHost(const Index& idx) {
    mx::array held = idx.value();
    return static_cast<size_t>(held.item<int64_t>());
  }
};

using MlxExprArgs = kernelspec::ExprStatementArgs<MlxExprLane::Value>;

const mx::array& operand(const MlxExprLane::Value* value) { return value->value(); }

mx::array computeConstant(double value) { return mx::array(static_cast<float>(value), mx::float32); }

DataType storageOf(mx::Dtype dtype);
// Forward declarations: defined later in this file (the same merged
// translation-unit anonymous namespace), needed here by MlxConversionLane
// (below kexprDirect) so the INTEGRAL DIV / SHL / SHR contract can reuse the
// one literal-building and dtype-mapping primitive every other MLX statement
// already uses instead of a third copy.
mx::array literalInDtype(double value, mx::Dtype target, const mx::Stream& stream);
mx::Dtype tokenStorage(DataType type);
// Needed here by kexprInputGather (below kexprReduceOrdinal), for the gathered operand's own
// std::vector<LongType> shape ahead of this file's later definition.
std::vector<LongType> frameworkShape(const mx::array& value);
// Needed here by literalValue (below kexprInput), for a resolved ExprLiteral's
// own `literal.type` -- the position carrier's INT64 regardless of the row's
// ambient compute type (ADR-0154) -- rather than assuming `lane.compute`.
bool integralComputeDtype(DataType type, mx::Dtype& dtype);
// The MLX dtype a compute type runs in and whether it is an INTEGRAL compute: the one decode both
// MlxExprLane::bindTypes and a node's computeType scope (MlxComputeScope) use. `doubleSoft`: DOUBLE is the uint64
// array of its binary64 bit pattern (TypeLegalization::FP64_SOFT_EXACT, MlxExprLane::doubleSoft).
bool computeScopeDtype(DataType type, mx::Dtype& dtype, bool& integral, bool doubleSoft);
// An FP8 value (carried as its UINT8 code; MLX has no FP8 dtype).
bool mlxIsFp8(DataType type);
// kexprStorageRound (below) narrows/widens through this, the same
// composeNarrowFloat/composeSaturatingFloatToInt/composeIntegerToFloat
// dispatcher tokenNarrow/tokenWiden already use, instead of a second,
// hand-rolled mx::astype round trip.
mx::array convertTo(const mx::array& value, DataType source, mx::Dtype target, const mx::Stream& stream);
// convertTo over the types a conversion statement names: an FP8 end (a UINT8 code, which a dtype cannot name) runs the
// central FP8 compositions (composeToFp8Bits / composeFromFp8Bits / composeFp8Truth / composeBoolToFp8Bits), and a DOUBLE
// end under `doubleSoft` is the uint64 pattern the lowering holds it as, converted exactly by the soft binary64
// (softConvert). Every other pair is convertTo.
mx::array convertBetween(const mx::array& value, DataType source, DataType target, bool doubleSoft,
                         const mx::Stream& stream);
// The soft binary64 (kernelspec/SoftFloat64.h over MlxSoftFloat64.h, ADR-0184) over the uint64 pattern arrays this lane
// holds its DOUBLE values as: one operation of the shared definition per call, each exact -- integer arrays only, so no
// float instruction runs and the device's float controls cannot change a result. Defined after convertBetween.
mx::array softBinaryOp(ExprOp op, const mx::array& a, const mx::array& b, const mx::Stream& stream);
mx::array softUnaryOp(ExprOp op, const mx::array& x, const mx::Stream& stream);
mx::array softCompareOp(ExprOp op, const mx::array& a, const mx::array& b, const mx::Stream& stream);
// The pattern of the double `value`, as a scalar array.
mx::array softLiteral(double value);
// `value`, held in `source`, converted into `target`, where one end is a DOUBLE held as its pattern (the framework's
// conversion rules, each exact).
mx::array softConvert(const mx::array& value, DataType source, DataType target, const mx::Stream& stream);
// The one MLX same-width bit-reinterpretation primitive (mx::view). Every
// private bit trick in this lane (rawTruth, MlxTrigPrimitives::bits/
// fromBits) and this lane's ExprOp::BITCAST / ConversionLane::bitcast
// statements route through this instead of repeating mx::view inline.
mx::array mlxBitcast(const mx::array& x, mx::Dtype to, const mx::Stream& stream) { return mx::view(x, to, stream); }

// A constant in the lane's compute type. KernelSpec::validate admits only
// integer constants every type of an INTEGRAL signature holds, and integer
// scalars arrive truncated (roundToStorage). An integral constant is the
// central rule's bit pattern (ReduceContract.h integralConstantBits,
// ADR-0154): a reduction's -inf / +inf identity sentinel becomes the type's
// own min / max (static_cast<int64_t>(-inf) was undefined behavior here), a
// finite value its two's-complement bits.
mx::array laneConstant(const MlxExprLane& lane, double value) {
  // A floating constant takes the bound compute type exactly, the same way
  // the integral branch below builds its constant directly in lane.compute
  // (mx::array's own value-converting (T, Dtype) constructor, which already
  // handles float16/bfloat16/float32/float64 the same as every integer
  // width). This used to route through computeConstant (hardcoded FLOAT32)
  // for every non-DOUBLE, non-integral lane: a FILL/SCALAR_FILL row whose
  // dispatch binds compute straight to HALF or BFLOAT16 (ones_as/zeros_as/
  // create -- RowDispatchStages.cpp's dispatchLaneTypes default, no FLOAT32
  // promotion the way an ordinary arithmetic MAP row's own compute binding
  // gets) then built its fill value in FLOAT32, which tokenFill's
  // mx::full(shape, laneConstant(...), stream) handed straight to the
  // output: an MLX result dtype that disagreed with the declared HALF/
  // BFLOAT16 storage ("MLX dispatch output does not match its declared
  // shape/storage", KernelSpecLaneRowParityTest MLX/fill_as,ones_as,zeros_as
  // HALF/BFLOAT16). computeConstant itself stays FLOAT32-hardcoded for its
  // other callers (MlxTrigPrimitives::c and the sign-handling helper below),
  // which deliberately want MLX's own FLOAT32 polynomial precision
  // regardless of the ambient lane.
  // A DOUBLE the lowering holds as its pattern takes the pattern of the constant.
  if (!lane.integral) return lane.softCompute ? softLiteral(value) : mx::array(value, lane.compute);
  const DataType type = storageOf(lane.compute);
  const uint64_t bits = kernelspec::integralConstantBits(value, type);
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  if (!info.isSigned()) return mx::array(bits, lane.compute);
  // Sign-extend the width's bits, so the signed construction holds the value.
  const int width = info.valueBits;
  const uint64_t sign = width >= 64 ? 0 : (uint64_t{1} << (width - 1));
  const int64_t extended =
      width >= 64 ? static_cast<int64_t>(bits) : static_cast<int64_t>(bits ^ sign) - static_cast<int64_t>(sign);
  return mx::array(extended, lane.compute);
}

MlxExprLane::Value kexprInput(MlxExprLane& lane, const MlxExprArgs& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}

// A literal the walk resolved (ExprStatementArgs::literal): an integer's
// exact two's-complement bits (literal.bits, already ReduceContract.h's
// integralConstantBits -- the central resolveExprLiteral's one call replaces
// what used to be this lane's own per-statement laneConstant call), sign-
// extended into the value mx::array's integer constructor needs (MLX's
// value-converting constructor takes a genuine signed/unsigned value, not a
// raw bit pattern -- this lane's own physical carrier fact, laneConstant's
// former sign-extension step), at the MLX dtype of `literal.type` itself:
// INT64 for the position carrier regardless of the row's own ambient compute
// type (ADR-0154), the row's own integral compute dtype otherwise (the two
// agree whenever the literal is not a position carrier). A float literal
// (never a position carrier: those are always literal.integral) takes
// `literal.value` directly, at `lane.compute` -- always equal to
// `literal.type` in that case.
mx::array literalValue(const MlxExprLane& lane, const kernelspec::ExprLiteral& literal) {
  // A storage-only FP8 binding (MlxExprLane::bindTypes) holds its values as the FP8 UINT8 code: a float literal there
  // is the code of the literal's exact FP8 rounding, converted from its binary64 pattern by the central FP8 composition
  // (composeToFp8Bits over the soft binary64, integer arithmetic only, so exact on every device).
  if (!literal.integral && mlxIsFp8(lane.boundType))
    return convertBetween(softLiteral(literal.value), DataType::DOUBLE, lane.boundType, /*doubleSoft=*/true,
                          lane.executionStream.value());
  if (!literal.integral) return lane.softCompute ? softLiteral(literal.value) : mx::array(literal.value, lane.compute);
  mx::Dtype dtype = mx::bool_;
  if (!integralComputeDtype(literal.type, dtype))
    THROW_EXCEPTION("MlxKernelExprLane: literal has no MLX integer dtype");
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(literal.type);
  if (!info.isSigned()) return mx::array(literal.bits, dtype);
  const int width = info.valueBits;
  const uint64_t sign = width >= 64 ? 0 : (uint64_t{1} << (width - 1));
  const int64_t extended = width >= 64 ? static_cast<int64_t>(literal.bits)
                                       : static_cast<int64_t>(literal.bits ^ sign) - static_cast<int64_t>(sign);
  return mx::array(extended, dtype);
}

MlxExprLane::Value kexprConstant(MlxExprLane& lane, const MlxExprArgs& args) {
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  MlxExprLane::Value result(literalValue(lane, literal));
  result.literal = literal.value;
  return result;
}

// The statement's numeric domain from the typed plan (ADR-0161): a position node (batch_to_space /
// depth_to_space / space_to_batch / space_to_depth) is INT64 even when the walk's data compute type is
// UINT64, a float, or soft DOUBLE.
DataType mlxStatementDomain(const MlxExprLane& lane, const MlxExprArgs& args) {
  if (args.position) return DataType::INT64;
  const DataType opType = args.operandTypeOf(0);
  if (opType != DataType::UNKNOWN) return opType;
  if (args.held != DataType::UNKNOWN) return args.held;
  return lane.boundCompute();
}

// INTEGRAL meanings of the shared unary ops: rounding is the identity on an
// integer, NEG wraps (0 - x, which MLX also defines for unsigned types), and
// ABS of the minimum wraps to itself.
MlxExprLane::Value kexprIntegralUnary(const MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& x = operand(args.a);
  const mx::array zero = mx::array(int64_t{0}, x.dtype());
  switch (args.node.op) {
    case ExprOp::NEG: return mx::subtract(zero, x, stream);
    case ExprOp::ABS: return mx::where(mx::less(x, zero, stream), mx::subtract(zero, x, stream), x, stream);
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::RINT:
    case ExprOp::TRUNC:
    case ExprOp::STORAGE_ROUND: return x;
    default: break;
  }
  THROW_EXCEPTION("MlxKernelExprLane: KernelExpr op has no integral MLX statement");
  return x;
}

// The soft binary64 of a DOUBLE operation MLX maps directly (kexprDirect): IEEE ADD / SUB / MUL, the square root, NEG /
// ABS and the integral roundings, each exact. Every other op of a DOUBLE has no soft form in this lowering and
// MlxComputeScope::admit declined it before it reached a statement.
MlxExprLane::Value softDirect(const MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& x = operand(args.a);
  switch (args.node.op) {
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL: return softBinaryOp(args.node.op, x, operand(args.b), stream);
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::SQRT:
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::RINT:
    case ExprOp::ROUND:
    case ExprOp::TRUNC: return softUnaryOp(args.node.op, x, stream);
    default: break;
  }
  const std::string message = std::string("MlxKernelExprLane: a DOUBLE ") + kernelspec::exprOpName(args.node.op) +
                              " has no exact soft binary64 form on a device with no f64";
  THROW_EXCEPTION(message.c_str());
  return x;
}

// MLX ops whose contract is the ExprOp's.
MlxExprLane::Value kexprDirect(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& x = operand(args.a);
  const DataType domain = mlxStatementDomain(lane, args);
  const bool domainIntegral = kernelspec::elementTypeInfo(domain).isInteger();
  if (domainIntegral && args.b == nullptr) return kexprIntegralUnary(lane, args);
  // A DOUBLE the lowering holds as its bit pattern computes the op with the soft binary64, never an MLX float primitive.
  if (!domainIntegral && (lane.softCompute || (lane.doubleSoft && domain == DataType::DOUBLE)))
    return softDirect(lane, args);
  switch (args.node.op) {
    case ExprOp::NEG: return mx::negative(x, stream);
    case ExprOp::ABS: return mx::abs(x, stream);
    case ExprOp::FLOOR: return mx::floor(x, stream);
    case ExprOp::CEIL: return mx::ceil(x, stream);
    case ExprOp::SQRT: return mx::sqrt(x, stream);
    case ExprOp::LOG: return mx::log(x, stream);
    case ExprOp::EXP: {
      if (!mlxregion::streamIsHost(stream) && x.dtype() == mx::float32) {
        // Metal's expf flushes subnormal outputs (x < -87.3365f, e.g. sdExp's -88.0f clamp -> 6.0546e-39f)
        // to 0.0f. Shift subnormal-range inputs up by 25*ln(2) using an exact hi+lo split so x + hi has
        // zero rounding error for every float32 in [-104, -87] (ULP = 2^-17; hi = 2271305 * 2^-17 =
        // 17.32868194580078125f, lo = 25*ln(2) - hi = -2.431802148514569e-6, exp(lo) = 0.9999975682008083f),
        // then scale down by exact 2^-25 in IEEE binary32 integer bits (round-to-nearest-even) so
        // subnormals are preserved accurately regardless of device flush-to-zero behavior.
        const mx::array normal = mx::exp(x, stream);
        const mx::array shifted = mx::multiply(
            mx::exp(mx::add(x, mx::array(17.32868194580078125f, mx::float32), stream), stream),
            mx::array(0.9999975682008083f, mx::float32),
            stream);
        const mx::array bits = mlxBitcast(shifted, mx::uint32, stream);
        const mx::array u0 = mx::array(0u, mx::uint32);
        const mx::array u1 = mx::array(1u, mx::uint32);
        const mx::array u23 = mx::array(23u, mx::uint32);
        const mx::array u26 = mx::array(26u, mx::uint32);
        const mx::array expField = mx::right_shift(bits, u23, stream);
        const mx::array isNormalOut = mx::greater_equal(expField, u26, stream);
        const mx::array isSubnormalOut =
            mx::logical_and(mx::greater(expField, u1, stream), mx::less(expField, u26, stream), stream);
        const mx::array normalBits = mx::subtract(bits, mx::array(25u << 23, mx::uint32), stream);
        const mx::array sig = mx::bitwise_or(mx::bitwise_and(bits, mx::array(0x007FFFFFu, mx::uint32), stream),
                                             mx::array(0x00800000u, mx::uint32), stream);
        const mx::array r = mx::where(isSubnormalOut, mx::subtract(u26, expField, stream), u1, stream);
        const mx::array q = mx::right_shift(sig, r, stream);
        const mx::array half = mx::left_shift(u1, mx::subtract(r, u1, stream), stream);
        const mx::array rem = mx::bitwise_and(sig, mx::subtract(mx::left_shift(u1, r, stream), u1, stream), stream);
        const mx::array lsb = mx::bitwise_and(q, u1, stream);
        const mx::array roundUp =
            mx::logical_or(mx::greater(rem, half, stream),
                           mx::logical_and(mx::equal(rem, half, stream), mx::not_equal(lsb, u0, stream), stream),
                           stream);
        const mx::array subBits = mx::where(roundUp, mx::add(q, u1, stream), q, stream);
        const mx::array scaledBits = mx::where(isNormalOut, normalBits, mx::where(isSubnormalOut, subBits, u0, stream), stream);
        const mx::array subnormal = mlxBitcast(scaledBits, mx::float32, stream);
        return mx::where(mx::less(x, mx::array(-87.0f, mx::float32), stream), subnormal, normal, stream);
      }
      return mx::exp(x, stream);
    }
    case ExprOp::EXPM1: return mx::expm1(x, stream);
    case ExprOp::LOG1P: return mx::log1p(x, stream);
    case ExprOp::TANH: return mx::tanh(x, stream);
    case ExprOp::TAN: return mx::tan(x, stream);
    case ExprOp::ASIN: return mx::arcsin(x, stream);
    case ExprOp::ACOS: return mx::arccos(x, stream);
    case ExprOp::ATAN: return mx::arctan(x, stream);
    case ExprOp::SINH: return mx::sinh(x, stream);
    case ExprOp::COSH: return mx::cosh(x, stream);
    case ExprOp::ASINH: return mx::arcsinh(x, stream);
    case ExprOp::ACOSH: return mx::arccosh(x, stream);
    case ExprOp::ATANH: return mx::arctanh(x, stream);
    // round is rint on both MLX backends: ties to even.
    case ExprOp::RINT: return mx::round(x, 0, stream);
    // BOOL compute never reaches these: the walk expands its arithmetic into
    // native's per-op bool narrowing (exprIntegralCompositionFor).
    case ExprOp::ADD: return mx::add(x, operand(args.b), stream);
    case ExprOp::SUB: return mx::subtract(x, operand(args.b), stream);
    case ExprOp::MUL: return mx::multiply(x, operand(args.b), stream);
    case ExprOp::POW: return mx::power(x, operand(args.b), stream);
    // arctan2(a, b): a is the ordinate, as libm's atan2(y, x).
    case ExprOp::ATAN2: return mx::arctan2(x, operand(args.b), stream);
    default: break;
  }
  THROW_EXCEPTION("MlxKernelExprLane: KernelExpr op has no direct MLX statement");
  return x;
}

// This lane's ConversionLane (kernelspec/ConversionCompositions.h): the
// primitives composeIntegerQuotient / composeIntegerShift / composeTruth /
// composeIeeeCompareBits / composeSaturatingFloatToInt / composeNarrowFloat /
// composeIntegerToFloat need, as MLX array ops, so every one of those central
// compositions (ADR-0154) runs once instead of a second hand-written copy of
// it per lane: INTEGRAL DIV / SHL / SHR, the bit-pattern predicates
// (composeTruth, and composeIeeeCompareBits, which the central walk runs for
// every float CMP_* on a Metal device whose comparisons flush --
// KernelExprEmitter.h's emitPredicateOnBits), and (convertTo, below) the
// saturating float -> integer rule, the float narrowing / canonical-NaN rule,
// and the integer -> float rounding-to-odd rule that this lane used to
// reimplement by hand (saturatingFloatToInt / mlxFloatRoundedToOdd /
// narrowFloatDeviceNan, deleted). unary is only ever NEG (ExprOp), negating
// a signed integer's rounded-to-odd magnitude back
// (composeRoundToOddIntegerToFloat, a FLOAT type by then).
struct MlxConversionLane {
  const mx::Stream& stream;
  // The lane holds DOUBLE as its uint64 binary64 pattern (MlxExprLane::doubleSoft): a DOUBLE constant or bitcast target is
  // a pattern word, and a conversion that reads or writes a DOUBLE is the soft binary64's (convertBetween).
  bool soft = false;

  // The dtype `type` is held in over this lane's carriers.
  mx::Dtype heldIn(DataType type) const { return soft && type == DataType::DOUBLE ? mx::uint64 : tokenStorage(type); }
  mx::array constant(double value, DataType type) const {
    return soft && type == DataType::DOUBLE ? softLiteral(value) : literalInDtype(value, tokenStorage(type), stream);
  }
  mx::array bitcast(const mx::array& x, DataType, DataType to) const { return mlxBitcast(x, heldIn(to), stream); }
  mx::array unary(ExprOp op, const mx::array& x, DataType type) const {
    // A DOUBLE held as its pattern negates through the soft binary64 (a flipped sign bit, NaN payload kept).
    if (soft && type == DataType::DOUBLE) return softUnaryOp(op, x, stream);
    if (op == ExprOp::NEG) return mx::negative(x, stream);
    THROW_EXCEPTION("MlxConversionLane: unsupported unary");
    return x;
  }
  // The low storage-width bits of `bits`, reinterpreted as `type`.
  mx::array bitsConstant(uint64_t bits, DataType type) const {
    const mx::Dtype target = heldIn(type);
    switch (kernelspec::elementTypeInfo(type).storageBits) {
      case 8: return mlxBitcast(mx::array(static_cast<uint8_t>(bits)), target, stream);
      case 16: return mlxBitcast(mx::array(static_cast<uint16_t>(bits)), target, stream);
      case 32: return mlxBitcast(mx::array(static_cast<uint32_t>(bits)), target, stream);
      default: return mlxBitcast(mx::array(static_cast<uint64_t>(bits)), target, stream);
    }
  }
  // Float widening only (the central predicates widen a narrower fold
  // operand); exact in MLX's astype. A DOUBLE end of a lane that holds DOUBLE as its pattern converts through the soft
  // binary64 instead (the central predicates meet a DOUBLE operand beside a narrower float one).
  mx::array convert(const mx::array& x, DataType from, DataType to) const {
    if (soft && (from == DataType::DOUBLE || to == DataType::DOUBLE)) return convertBetween(x, from, to, true, stream);
    return mx::astype(x, tokenStorage(to), stream);
  }
  // DIV: MLX's floor_divide is not provably truncating for every signed
  // integer dtype/backend (historically this lane normalized it by hand, see
  // the comment this struct replaces below); normalize its quotient toward
  // zero whenever its remainder's sign disagrees with the dividend's, so the
  // primitive composeIntegerQuotient calls is the real C truncating quotient
  // regardless of floor_divide's own rounding. A no-op for unsigned operands
  // (floor and truncate coincide there: the sign check is always false).
  // composeIntegerQuotient only ever calls this with a divisor that is
  // neither 0 nor, for a signed type, -1, so no divide-by-zero reaches here.
  // ADD / MUL / BIT_OR added for composeRoundToOddIntegerToFloat (an
  // INTEGER_TO_FLOAT narrowing into BFLOAT16, below), which this struct did
  // not previously need to run.
  mx::array binary(ExprOp op, const mx::array& a, const mx::array& b, DataType type) const {
    // The arithmetic of a DOUBLE held as its pattern is the soft binary64's, never an integer add of the words.
    if (soft && type == DataType::DOUBLE) return softBinaryOp(op, a, b, stream);
    switch (op) {
      case ExprOp::ADD: return mx::add(a, b, stream);
      case ExprOp::SUB: return mx::subtract(a, b, stream);
      case ExprOp::MUL: return mx::multiply(a, b, stream);
      case ExprOp::BIT_AND: return mx::bitwise_and(a, b, stream);
      case ExprOp::BIT_OR: return mx::bitwise_or(a, b, stream);
      case ExprOp::SHL: return mx::left_shift(a, b, stream);
      case ExprOp::SHR: return mx::right_shift(a, b, stream);
      case ExprOp::DIV: {
        const mx::array q = mx::floor_divide(a, b, stream);
        const mx::array r = mx::subtract(a, mx::multiply(q, b, stream), stream);
        const mx::array zero = mx::array(int64_t{0}, q.dtype());
        const mx::array floored = mx::logical_and(
            mx::not_equal(r, zero, stream),
            mx::not_equal(mx::less(r, zero, stream), mx::less(a, zero, stream), stream), stream);
        return mx::where(floored, mx::add(q, mx::array(int64_t{1}, q.dtype()), stream), q, stream);
      }
      default: break;
    }
    THROW_EXCEPTION("MlxConversionLane: unsupported binary");
    return a;
  }
  // Integer operands in the central compositions that decide on bits (composeIntegerQuotient, composeTruth,
  // composeIeeeCompareBits): Metal's integer comparisons never flush. A DOUBLE held as its pattern is compared by the
  // soft binary64 (ordered, false on NaN except NE): its words are not ordered like the numbers they hold.
  mx::array compare(ExprOp op, const mx::array& a, const mx::array& b, DataType type) const {
    if (soft && type == DataType::DOUBLE) return softCompareOp(op, a, b, stream);
    switch (op) {
      case ExprOp::CMP_LT: return mx::less(a, b, stream);
      case ExprOp::CMP_LE: return mx::less_equal(a, b, stream);
      case ExprOp::CMP_GT: return mx::greater(a, b, stream);
      case ExprOp::CMP_GE: return mx::greater_equal(a, b, stream);
      case ExprOp::CMP_EQ: return mx::equal(a, b, stream);
      case ExprOp::CMP_NE: return mx::not_equal(a, b, stream);
      default: break;
    }
    THROW_EXCEPTION("MlxConversionLane: unsupported compare");
    return a;
  }
  mx::array select(const mx::array& p, const mx::array& a, const mx::array& b, DataType) const {
    return mx::where(p, a, b, stream);
  }
  mx::array logical(ExprOp op, const mx::array& a, const mx::array& b) const {
    if (op == ExprOp::OR) return mx::logical_or(a, b, stream);
    if (op == ExprOp::AND) return mx::logical_and(a, b, stream);
    THROW_EXCEPTION("MlxConversionLane: logical supports AND / OR only");
    return a;
  }
};

MlxConversionLane MlxExprLane::exprConversionLane() { return MlxConversionLane{executionStream.value(), doubleSoft}; }

DataType MlxExprLane::exprValueType(const Value& value) const { return storageOf(value->dtype()); }

// MLX's divide is true division, a float even on integers; INTEGRAL DIV is
// the framework's C truncating quotient (x / 0 = 0, MIN / -1 = MIN) --
// composeIntegerQuotient (ConversionCompositions.h) over MlxConversionLane
// above, whose binary(DIV) absorbs the floor_divide normalization this
// statement used to perform by hand.
MlxExprLane::Value kexprDivide(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& a = operand(args.a);
  const mx::array& b = operand(args.b);
  const DataType domain = mlxStatementDomain(lane, args);
  if (kernelspec::elementTypeInfo(domain).isInteger()) {
    MlxConversionLane m{stream};
    return kernelspec::composeIntegerQuotient(m, a, b, domain);
  }
  if (lane.softCompute || (lane.doubleSoft && domain == DataType::DOUBLE))
    return softBinaryOp(ExprOp::DIV, a, b, stream);
  return mx::divide(a, b, stream);
}

// fmod: the dividend's sign, -0 included. remainder is the floor modulo (fmod,
// then the divisor added when the signs differ); on |a| and |b| the signs
// agree, so it is fmod(|a|, |b|). a's sign bit is set when a < 0 or 1 / a < 0
// (a == -0).
//
// Why this is exact, not a floor-formula approximation: MLX's float Remainder
// kernels (CPU and Metal) evaluate r = fmod(x, y) through the platform fmod
// and only then add y when r != 0 and r's sign differs from y's. With both
// operands non-negative that correction never fires, so the value here is the
// platform fmod(|a|, |b|) itself. An IEEE fmod is exact (its result is always
// representable, whatever the quotient's magnitude), so a large quotient loses
// nothing, and fmod(|a|, +inf) = |a| keeps native's fmod(x, +-inf) = x once the
// sign is restored below. NaN operands, an infinite dividend and a zero divisor
// give NaN through fmod itself. The edge-case matrix (subnormals, +-inf, +-0,
// NaN, large quotients) lives in MlxElementwiseReduceNormLaneTest. A
// floor-based x - y*floor(x/y) would be wrong for large quotients and for
// an infinite divisor; this lane never uses one.
MlxExprLane::Value kexprFmod(MlxExprLane& lane, const MlxExprArgs& args) {
  if (lane.softCompute)
    THROW_EXCEPTION("MlxKernelExprLane: FMOD of a DOUBLE has no exact soft binary64 form on a device with no f64");
  const auto& stream = lane.executionStream.value();
  const mx::array& a = operand(args.a);
  const mx::array& b = operand(args.b);
  if (!mlxregion::streamIsHost(stream)) return mlxregion::exactFmod(a, b, stream);
  const mx::array r = mx::remainder(mx::abs(a, stream), mx::abs(b, stream), stream);
  // zero/one in the lane's own compute type (laneConstant), not a hardcoded
  // FLOAT32 computeConstant: under a DOUBLE lane this kept `a`'s sign test
  // and the 1/a probe for a==-0 at full float64 precision instead of
  // comparing against a mixed-width FLOAT32 literal (floormod/mod, part of
  // the MLX/DOUBLE bit-exactness fix).
  const mx::array zero = laneConstant(lane, 0.0);
  const mx::array signBit = mx::logical_or(mx::less(a, zero, stream), mx::less(mx::divide(laneConstant(lane, 1.0), a, stream), zero, stream), stream);
  return mx::where(signBit, mx::negative(r, stream), r, stream);
}

// reducedExp/powerOfTwo (MLX's own Cody-Waite exp reduction, used only by the
// now-deleted kexprErf/kexprErfc below) were deleted with them
// erf/erfc compose() on the GPU class into
// KernelExprMath.cpp's shared composeErfFdlibm instead of
// calling a lane-private exp reduction (the CPU class maps both to the exact
// libm leaf). That composition's own nested EXP node resolves to this lane's
// EXP mapping (the libm leaf on the CPU class, mx::exp on the GPU class under
// the MLX_DEVICE bound declared in TranscendentalUlpBounds.h), never through
// reducedExp, which only ever backed the erf/erfc helpers deleted with it.
// Likewise
// `polynomial` (an unused Horner helper -- never called even before this
// change) and `floatFromBits` (unused; reduceQuarterTurns below inlines its
// own memcpy) are deleted as dead code the same audit found alongside them.

mx::array unsigned32(uint32_t value) { return mx::array(value, mx::uint32); }
mx::array unsigned64(uint64_t value) { return mx::array(value, mx::uint64); }

// Primitive map for the shared Payne-Hanek template (KernelExprMath.h's
// composeSinCos<Width>, composePayneHanek, composeSinCosKernels,
// composeCodyWaiteMedium). `width` is the IEEE compute width the template is
// instantiated at -- 32 or 64, read from kexprSinCos's own lane.computeWidth()
// -- and every bit/integer carrier and float constant below is sized off it,
// never hardcoded: Vulkan's VulkanF64Math.cpp already instantiates the same
// shared template at composeSinCos<64> over its own width-correct MathEmitter,
// so the template itself supports 64-bit exactly; this primitive map used to
// be the ONLY one here, fixed at mx::uint32/mx::float32, and composeSinCos<32>
// was the ONLY instantiation this lane ever requested -- which silently
// bit-reinterpreted a DOUBLE (8-byte) operand through a 4-byte carrier
// whenever a 64-bit lane (e.g. LGAMMA/DIGAMMA/POLYGAMMA's sin(pi*x) Euler
// reflection term) reached SIN/COS: MLX's view() multiplies the trailing
// shape axis by the width ratio when narrowing an element type (ops.cpp's
// documented contract), corrupting the array's shape before any arithmetic
// ran. No table, range reduction, polynomial or op-specific algorithm is
// authored by this lane either way.
struct MlxTrigPrimitives {
  const mx::Stream& stream;
  int width = 32;
  mx::Dtype uintType() const { return width == 64 ? mx::uint64 : mx::uint32; }
  mx::Dtype sintType() const { return width == 64 ? mx::int64 : mx::int32; }
  mx::Dtype realType() const { return width == 64 ? mx::float64 : mx::float32; }
  // literalInDtype (forward-declared above): exact at `realType()`, never a
  // float32 literal silently widened back (which would round the fdlibm
  // polynomial/Payne-Hanek constants at 24 bits before a 64-bit computation
  // ever saw them).
  mx::array c(double x) { return literalInDtype(x, realType(), stream); }
  mx::array ci(int64_t x) {
    return width == 64 ? unsigned64(static_cast<uint64_t>(x)) : unsigned32(static_cast<uint32_t>(x));
  }
  mx::array cu(uint64_t x) { return width == 64 ? unsigned64(x) : unsigned32(static_cast<uint32_t>(x)); }
  mx::array bits(const mx::array& x) { return mlxBitcast(x, uintType(), stream); }
  mx::array fromBits(const mx::array& x) { return mlxBitcast(x, realType(), stream); }
  mx::array iadd(const mx::array& x, const mx::array& y) { return mx::add(x, y, stream); }
  mx::array isub(const mx::array& x, const mx::array& y) { return mx::subtract(x, y, stream); }
  mx::array imul(const mx::array& x, const mx::array& y) { return mx::multiply(x, y, stream); }
  mx::array iand(const mx::array& x, const mx::array& y) { return mx::bitwise_and(x, y, stream); }
  mx::array ior(const mx::array& x, const mx::array& y) { return mx::bitwise_or(x, y, stream); }
  mx::array ixor(const mx::array& x, const mx::array& y) { return mx::bitwise_xor(x, y, stream); }
  mx::array ishl(const mx::array& x, const mx::array& y) { return mx::left_shift(x, y, stream); }
  mx::array ishru(const mx::array& x, const mx::array& y) { return mx::right_shift(x, y, stream); }
  mx::array ishr(const mx::array& x, const mx::array& y) {
    const mx::Dtype s = sintType();
    return mx::view(mx::right_shift(mx::view(x, s, stream), mx::astype(y, s, stream), stream), uintType(), stream);
  }
  mx::array ieq(const mx::array& x, const mx::array& y) { return mx::equal(x, y, stream); }
  mx::array iult(const mx::array& x, const mx::array& y) { return mx::less(x, y, stream); }
  mx::array islt(const mx::array& x, const mx::array& y) {
    const mx::Dtype s = sintType();
    return mx::less(mx::view(x, s, stream), mx::view(y, s, stream), stream);
  }
  mx::array both(const mx::array& p, const mx::array& q) { return mx::logical_and(p, q, stream); }
  mx::array either(const mx::array& p, const mx::array& q) { return mx::logical_or(p, q, stream); }
  mx::array select(const mx::array& p, const mx::array& x, const mx::array& y) { return mx::where(p, x, y, stream); }
  mx::array toUnsignedFloat(const mx::array& x) { return mx::astype(x, realType(), stream); }
  // The carrier read as a signed integer (math/LogarithmCompositions.h's exponents and subnormal significands).
  mx::array toFloat(const mx::array& x) { return mx::astype(mx::view(x, sintType(), stream), realType(), stream); }
  // Each float primitive below is its own lazy MLX op, evaluated by its own kernel (this lane builds no mx::compile
  // region, and MLX's Metal kernels are built with -fno-fast-math, mlx/backend/metal/kernels/CMakeLists.txt): no
  // multiply and add can be contracted into one rounding across them, which is what the fma-free compositions
  // (composeLogarithmInBase, ADR-0196) need for bit identity with native.
  mx::array mul(const mx::array& x, const mx::array& y) { return mx::multiply(x, y, stream); }
  mx::array add(const mx::array& x, const mx::array& y) { return mx::add(x, y, stream); }
  mx::array sub(const mx::array& x, const mx::array& y) { return mx::subtract(x, y, stream); }
  mx::array div(const mx::array& x, const mx::array& y) { return mx::divide(x, y, stream); }
  mx::array neg(const mx::array& x) { return mx::negative(x, stream); }
  // ExprOp::FMA's contract: x * y + z with ONE rounding. The reduction's error-free products read the exact product
  // error through it, which a multiply followed by an add rounds away, so the fused region (MlxKernelRegion.h) is
  // std::fma on MLX's CPU backend and the device's own fused instruction on a GPU.
  mx::array fma(const mx::array& x, const mx::array& y, const mx::array& z) {
    return mlxregion::fusedMultiplyAdd(mx::astype(x, realType(), stream), mx::astype(y, realType(), stream),
                                       mx::astype(z, realType(), stream), stream);
  }
  // Only composeCodyWaiteMedium's width==64 path (e_rem_pio2.c's medium
  // reduction, taken below the 2^20 pi/2 near bound) needs these two; the
  // width==32 instantiation never calls them, but both are width-generic
  // regardless.
  mx::array floor(const mx::array& x) { return mx::floor(x, stream); }
  mx::array toInt(const mx::array& x) { return mx::astype(x, sintType(), stream); }
  // Arrays have no branches: both sides are built and selected.
  template <typename Near, typename Far>
  kernelspec::TrigReduction<mx::array> branch(const mx::array& p, Near whenTrue, Far whenFalse) {
    const auto t = whenTrue();
    const auto f = whenFalse();
    return {mx::where(p, t.hi, f.hi, stream), mx::where(p, t.lo, f.lo, stream), mx::where(p, t.n, f.n, stream)};
  }
};

// sin and cos: MLX's are Cephes', whose uint32 quadrant overflows past
// 2^32 pi/4 (NaN by 1e30), whose 3-part pi/4 holds to |x| of a few thousand,
// and whose sin drops the sign of -0. KernelExprMath.h's composeSinCos<Width>
// over the primitives above instead: one reduction, the shared fdlibm
// kernels. Width is the lane's own bound compute width (32 for FLOAT32/HALF/
// BFLOAT16, 64 for DOUBLE -- MlxExprLane::computeWidth()), matching exactly
// how VulkanF64Math.cpp/VulkanOpLowerings.cpp pick between composeSinCos<64>
// and composeSinCos<32> for the same shared template: DOUBLE gets the real
// 64-bit Payne-Hanek/Cody-Waite reduction over MlxTrigPrimitives{stream, 64},
// never the 32-bit one over a reinterpreted 64-bit operand.
MlxExprLane::Value kexprSinCos(MlxExprLane& lane, const MlxExprArgs& args) {
  if (lane.softCompute)
    THROW_EXCEPTION("MlxKernelExprLane: SIN / COS of a DOUBLE has no exact soft binary64 form on a device with no f64");
  const auto& stream = lane.executionStream.value();
  const int width = lane.computeWidth();
  const mx::array& x = operand(args.a);
  // composeSinCos<Width> takes its Lane by non-const reference, so the
  // primitive map must be a named lvalue, not a temporary.
  MlxTrigPrimitives primitives{stream, width};
  const auto both = width == 64 ? kernelspec::composeSinCos<64>(primitives, x)
                                 : kernelspec::composeSinCos<32>(primitives, x);
  return args.node.op == ExprOp::SIN ? both.first : both.second;
}

// LOG10 / LOG2 on the GPU class (ADR-0196): the project's one log10 / log2, composeLogarithmInBase<Width> over the
// primitives above, so the device returns native's bits (faithful at binary32, ADR-0196 decision 5). The binary32
// leaf is add / sub / mul and bit operations only -- no division, no fused multiply-add. The CPU class keeps the exact
// leaf (MlxLibmPrimitive -> refLibmAuthorityUnaryAt -> the same composition).
MlxExprLane::Value kexprLogarithmInBase(MlxExprLane& lane, const MlxExprArgs& args) {
  if (lane.softCompute)
    THROW_EXCEPTION("MlxKernelExprLane: LOG10 / LOG2 of a DOUBLE has no exact soft binary64 form on a device with no f64");
  const auto& stream = lane.executionStream.value();
  const int width = lane.computeWidth();
  const mx::array& x = operand(args.a);
  const kernelspec::LogarithmBase base =
      args.node.op == ExprOp::LOG10 ? kernelspec::LogarithmBase::TEN : kernelspec::LogarithmBase::TWO;
  MlxTrigPrimitives primitives{stream, width};
  return width == 64 ? kernelspec::composeLogarithmInBase<64>(primitives, x, base)
                     : kernelspec::composeLogarithmInBase<32>(primitives, x, base);
}

// The MLX CPU backend's own sin/cos/exp/erf (mlx/backend/cpu/simd/math.h's
// sincos, Cephes exp, PyTorch-vec256 erf) are not glibc: for the CPU class
// they do not agree with native's libm (random_gamma's nested cos was off by
// 3-4 ulp on MLX), so that class evaluates them through the exact libm leaf
// below. The GPU class's mx::exp is MLX's own device kernel, held to the ULP
// declared for (MLX_DEVICE, EXP, output dtype) in TranscendentalUlpBounds.h;
// its sin/cos and the error-function pair stay on the portable compositions
// (composeSinCos, composeErfFdlibm/composeErfcFdlibm). Every OTHER
// kexprDirect leaf (log/expm1/log1p/tanh/tan/
// asin/acos/atan/sinh/cosh/asinh/acosh/atanh/pow/atan2) forwards to
// std::<fn> for the scalar Simd<T,1> this build's generic (no Accelerate, no
// NEON) simd/base_simd.h always instantiates (max_size<T> == 1 there), which
// on Linux glibc is the SAME call native's platformmath.h p_* wrappers make.
// One MLX array-graph node, evaluated through the SAME
// refLibmAuthorityUnaryAt dispatch native's own reference lane uses
// (ReferenceLibmAuthority.h) at this lane's bound compute dtype (float32 or
// float64 -- HALF/BFLOAT16 already widen to float32 before any Expr
// statement runs, scopedComputeNodePolicy/MlxComputeScope above). CPU-only
// by construction: mlxExprTable() below only ever maps an ExprOp to this
// primitive on the CPU-classified branch, so eval_gpu is unreachable.
class MlxLibmPrimitive : public mx::Primitive {
 public:
  MlxLibmPrimitive(ExprOp op, mx::Stream stream) : mx::Primitive(stream), op_(op) {}
  const char* name() const override { return kernelspec::exprOpName(op_); }
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& input : inputs) encoder.set_input_array(input);
    mx::array& output = outputs[0];
    output.set_data(mx::allocator::malloc(output.nbytes()));
    encoder.set_output_array(output);
    encoder.dispatch([op = op_, input = inputs[0], output]() mutable {
      const size_t n = input.size();
      if (input.dtype() == mx::float64) {
        const double* in = input.data<double>();
        double* out = output.data<double>();
        for (size_t i = 0; i < n; ++i) out[i] = kernelspec::reference::refLibmAuthorityUnaryAt<double>(op, in[i]);
      } else {
        const float* in = input.data<float>();
        float* out = output.data<float>();
        for (size_t i = 0; i < n; ++i) out[i] = kernelspec::reference::refLibmAuthorityUnaryAt<float>(op, in[i]);
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    THROW_EXCEPTION("MlxLibmPrimitive: CPU-exact libm primitive reached GPU execution after admission");
  }

 private:
  ExprOp op_;
};

// Builds one MlxLibmPrimitive node for args.node.op: table-driven through
// refLibmAuthorityUnaryAt rather than a per-op switch here, so mapping
// another libm-backed ExprOp through this mechanism (mlxExprTable() below)
// needs only a registration line, never new code in this function.
// mx::contiguous mirrors emitMlxNativeSupplier's own operand staging below:
// NativeSlotRegion-style primitives require dense input, a broadcast/
// transpose is materialized by MLX's own lazy scheduler first.
MlxExprLane::Value kexprLibmUnary(MlxExprLane& lane, const MlxExprArgs& args) {
  if (lane.softCompute)
    THROW_EXCEPTION("MlxKernelExprLane: a libm function of a DOUBLE has no exact soft binary64 form on a device with no f64");
  const auto& stream = lane.executionStream.value();
  const mx::array x = mx::contiguous(operand(args.a), false, stream);
  return mx::array(x.shape(), x.dtype(), std::make_shared<MlxLibmPrimitive>(args.node.op, stream), {x});
}

// erf: MLX's is Abramowitz & Stegun 7.1.26, an absolute error of 1.5e-7
// erf/erfc used to be hand-ported here (a float32 minimax fit for erf, an
// fdlibm port for erfc); both now compose into KernelExprMath.cpp's shared
// fdlibm-derived composeErfFdlibm/composeErfcFdlibm (see mlxExprTable's
// .compose(ExprOp::ERF)/.compose(ExprOp::ERFC) registration above), so there
// is no lane-local body left to define here.

// A literal in exactly `target`'s dtype. BOOL's truthiness is computed in
// C++ rather than via mx::astype(..., bool_): Metal's cast-to-bool kernel
// flushes a subnormal float32 / bfloat16 source to false instead of true
// (ml-explore/mlx#4205, see tokenNarrow's comment above), a hazard that does
// not exist for a plain `double != 0.0` compare. Every other target is
// reached by astype from a same-category scalar: an int64_t for the signed
// widths or a uint64_t for the unsigned ones (both exact down to any
// narrower integer width, mirroring laneConstant's integral branch), or a
// float32 for float16 / bfloat16 / float32 (also exact). Reused by
// MlxConversionLane::constant (composeIntegerQuotient / composeIntegerShift)
// as well as this lane's own selection/truthiness zero.
mx::array literalInDtype(double value, mx::Dtype target, const mx::Stream& stream) {
  if (target == mx::bool_) return mx::array(value != 0.0);
  if (mx::issubdtype(target, mx::signedinteger)) return mx::array(static_cast<int64_t>(value), target);
  if (mx::issubdtype(target, mx::unsignedinteger)) return mx::array(static_cast<uint64_t>(value), target);
  // A float64 literal is the binary64 value itself: through a float32 scalar it would be rounded to 24 bits first
  // (composeSinCos<64>'s fdlibm constants, composeLogarithmInBase<64>'s tables, a DOUBLE token's literal).
  // Observable only on an f64-capable GPU-class device (MLX's CUDA backend): the CPU class maps SIN / COS / LOG10 /
  // LOG2 to the exact libm leaf (MlxLibmPrimitive), so MlxTrigPrimitives never runs there, and its one float64 route
  // here, MlxConversionLane::constant, carries no constant whose float32 rounding changes a result -- the saturating
  // DOUBLE -> INT32 / INT64 clamp ceilings (2^31 - 1, 2^63 - 1024) round up to 2^31 / 2^63, with no double between,
  // and patchMax selects max(Z) from there. Metal has no f64 (softCompute). The bit-exact test waits for MLX-CUDA /
  // macOS CI.
  if (target == mx::float64) return mx::array(value, mx::float64);
  return mx::astype(mx::array(static_cast<float>(value)), target, stream);
}

// Native truthiness of `x` in its own dtype: the central composeTruth
// (ConversionCompositions.h) over this lane's MlxConversionLane, decided on
// the storage bits so Metal's flushing cast-to-bool and float compares
// (ml-explore/mlx#4205, registered as the device fact
// FloatEnvironment::comparisonsPreserveSubnormals = false in
// MlxGraphBackend.cpp) never reach it. Both signed zeros are false; every
// other encoding, NaNs included, is true. On that device the central walk
// emits ExprOp::TRUTH itself (KernelExprEmitter.h's emitPredicateOnBits);
// kexprTruth below serves the other MLX devices, and kexprLogical /
// kexprSelect / a NARROW to BOOL call this on their own operands.
// `type` is the type `x` is held in where its array cannot say (an FP8 code is a UINT8 array: composeTruth over FLOAT8
// reads the code's magnitude bits, so both zeros are false and every NaN code is true).
mx::array rawTruth(const mx::array& x, DataType type, const mx::Stream& stream) {
  MlxConversionLane m{stream};
  return kernelspec::composeTruth(m, x, type);
}

mx::array rawTruth(const mx::array& x, const mx::Stream& stream) { return rawTruth(x, storageOf(x.dtype()), stream); }

// The type `value`, the operand `child` of `args`' node, is held in as the typed plan states it. An array names a width
// and a kind, and an FP8 value is its UINT8 code and a DOUBLE the lowering holds as its bit pattern is a uint64 array: the
// plan (or, for a selection predicate read unwidened, its raw storage type) says which; every other value is its array's
// own type.
DataType mlxOperandType(const MlxExprArgs& args, int32_t child, const mx::array& value) {
  const DataType raw = args.rawTruthinessOf(child);
  if (mlxIsFp8(raw)) return raw;
  const DataType held = args.heldTypeOf(child);
  if (mlxIsFp8(held)) return held;
  if (held == DataType::DOUBLE && value.dtype() == mx::uint64) return DataType::DOUBLE;
  return storageOf(value.dtype());
}

// The truth value of the operand `child` of `args`' node (rawTruth over the type the plan holds it in).
mx::array operandTruth(const MlxExprArgs& args, int32_t child, const mx::array& value, const mx::Stream& stream) {
  return rawTruth(value, mlxOperandType(args, child, value), stream);
}

// ExprOp::TRUTH (truthy(), KernelSpecOpTable.cpp): native truthiness of `a`
// in its own storage type -- rawTruth above, tested directly on
// operand(args.a) rather than a re-typed zero, exactly the operand() a raw
// (unwidened) selection-predicate INPUT already holds. This is the one path
// a raw predicate now reaches an equality-shaped test (KernelSpecOpTable.cpp:
// "every lane implements that one primitive ... instead of special-casing a
// CMP_NE whose operand may be an unwidened predicate"), so kexprCompare below
// no longer special-cases a raw-vs-zero comparison: truthy() never emits
// CMP_NE/CMP_EQ directly any more.
MlxExprLane::Value kexprTruth(MlxExprLane& lane, const MlxExprArgs& args) {
  return operandTruth(args, args.node.a, operand(args.a), lane.executionStream.value());
}

// ExprOp::BITCAST swaps same-width IEEE/integer representations regardless
// of the ambient compute binding. It uses the same mlxBitcast/mx::view
// primitive as rawTruth and MlxTrigPrimitives.
// ExprOp::CONVERT (ADR-0165 step 2): the array's own dtype already names its
// current storage (storageOf(value.dtype()), the same lookup kexprBitcast
// below already uses), so this lane needs no lane.graph child-inspection
// side channel the way the text-emitting lanes (NVRTC/PTX/Triton) do -- a
// lane implements CONVERT only by dispatching to the ConversionCompositions.h
// composition it already uses for explicit casts (convertTo, below).
MlxExprLane::Value kexprConvert(MlxExprLane& lane, const MlxExprArgs& args) {
  const mx::array& value = operand(args.a);
  // The source is the type the plan holds the operand in where the array cannot say (an FP8 code is a UINT8 array, a
  // soft DOUBLE a uint64 one); the target is the type the node converts to, over the carriers this lane holds values in
  // (convertBetween).
  const DataType from = mlxOperandType(args, args.node.a, value);
  const DataType to = kernelspec::exprConvertTarget(args.node);
  return convertBetween(value, from, to, lane.doubleSoft, lane.executionStream.value());
}

MlxExprLane::Value kexprBitcast(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& value = operand(args.a);
  // A DOUBLE the lowering holds as its binary64 pattern (MlxExprLane::doubleSoft) IS its bits: the reinterpretation into
  // the signed integer of its width reads the pattern as that integer, and a 64-bit integer read as a DOUBLE is the
  // pattern itself -- a view of the same word either way, exactly what native's BITCAST of a double is.
  if (lane.doubleSoft) {
    if (mlxOperandType(args, args.node.a, value) == DataType::DOUBLE)
      return mlxBitcast(value, mx::int64, lane.executionStream.value());
    if (args.held == DataType::DOUBLE) return mlxBitcast(value, mx::uint64, lane.executionStream.value());
  }
  const bool floating = mx::issubdtype(value.dtype(), mx::floating);
  const int bits = kernelspec::elementTypeInfo(storageOf(value.dtype())).storageBits;
  const mx::Dtype target = floating ? (bits == 64 ? mx::int64 : bits == 32 ? mx::int32 : mx::int16)
                                      : (bits == 64 ? mx::float64 : bits == 32 ? mx::float32 : mx::float16);
  return mlxBitcast(value, target, lane.executionStream.value());
}

// Ordered IEEE comparisons: false on NaN except NE, -0 == +0. A raw
// (unwidened) predicate only ever reaches an equality-shaped test through
// ExprOp::TRUTH (kexprTruth above), never this statement directly, so both
// operands here are already in lane.compute and no dtype-mismatch rebuild is
// needed.
MlxExprLane::Value kexprCompare(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& a = operand(args.a);
  const mx::array& b = operand(args.b);
  // Two DOUBLE patterns order by the soft binary64's IEEE comparison (false on NaN except NE, -0 == +0), never by the
  // unsigned integer order their words happen to have. A position comparison stays integer even in a soft DOUBLE walk.
  const DataType opType = args.operandTypeOf(0);
  if (lane.softCompute && !args.position && (opType == DataType::UNKNOWN || opType == DataType::DOUBLE))
    return softCompareOp(args.node.op, a, b, stream);
  switch (args.node.op) {
    case ExprOp::CMP_LT: return mx::less(a, b, stream);
    case ExprOp::CMP_LE: return mx::less_equal(a, b, stream);
    case ExprOp::CMP_GT: return mx::greater(a, b, stream);
    case ExprOp::CMP_GE: return mx::greater_equal(a, b, stream);
    case ExprOp::CMP_EQ: return mx::equal(a, b, stream);
    case ExprOp::CMP_NE: return mx::not_equal(a, b, stream);
    default: break;
  }
  THROW_EXCEPTION("MlxKernelExprLane: KernelExpr op is not an MLX comparison");
  return a;
}

MlxExprLane::Value kexprLogical(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  switch (args.node.op) {
    case ExprOp::NOT: return mx::logical_not(operandTruth(args, args.node.a, operand(args.a), stream), stream);
    case ExprOp::AND:
      return mx::logical_and(operandTruth(args, args.node.a, operand(args.a), stream),
                             operandTruth(args, args.node.b, operand(args.b), stream), stream);
    case ExprOp::OR:
      return mx::logical_or(operandTruth(args, args.node.a, operand(args.a), stream),
                            operandTruth(args, args.node.b, operand(args.b), stream), stream);
    default: break;
  }
  THROW_EXCEPTION("MlxKernelExprLane: KernelExpr op is not an MLX logical op");
  return operand(args.a);
}

MlxExprLane::Value kexprSelect(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  return mx::where(operandTruth(args, args.node.a, operand(args.a), stream), operand(args.b), operand(args.c), stream);
}

// A bounded loop, realized by the ordered loop region (MlxKernelRegion.h) on every device class. On a GPU stream one
// thread per element runs the loop body, printed from the loop's own standalone ExprGraph, until that element's
// continue flag is false: a per-element early exit, exact, in a node count that does not depend on the cap. A loop of at
// most the region's unroll bound on any stream builds one copy of the body per round through this lane's own walk
// (args.loopStep), each element keeping its values once it has stopped. A longer loop on MLX's CPU backend runs the
// same rounds in stages of that bound, the host computing the carried values at each stage's end
// (tensorizedRealize, the lane's own stage realization) and stopping as soon as no element is active, so the graph
// holds one stage whatever the cap and the result is native's per-element early exit. A longer loop on a GPU stream is
// the kernel, and one that does not print was declined at admission (MlxComputeScope::admit).
MlxExprLane::Value kexprBoundedLoop(MlxExprLane& lane, const MlxExprArgs& args) {
  if (!args.loopInitial || !args.loopOutputs || !args.loopStep || args.loopCap < 0)
    THROW_EXCEPTION("MLX BOUNDED_LOOP requires its cap, carried values and body");
  const auto& stream = lane.executionStream.value();
  const int32_t index = lane.nodeIndexOf(args.node);
  if (index < 0) THROW_EXCEPTION("MLX BOUNDED_LOOP is not a node of the graph bound to the lane");
  const kernelspec::ExprLoopBody& definition = lane.graph->loopBody(index);
  mlxregion::LoopRegion region;
  region.cap = args.loopCap;
  region.scope = lane.compute;
  region.integral = lane.integral;
  // A DOUBLE scope of a device with no f64 runs the body over bit patterns with the soft binary64 (the region prints it).
  region.soft = lane.softCompute;
  region.body = &definition.body;
  for (const MlxExprLane::Value& value : *args.loopInitial) region.initial.push_back(operand(&value));
  if (lane.outputExtentBound)
    for (LongType dim : lane.outputExtent) region.extent.push_back(static_cast<int64_t>(dim));
  region.inputs = lane.kernelInputs;
  region.step = [&](const std::vector<mx::array>& carried) {
    const std::vector<MlxExprLane::Value> held(carried.begin(), carried.end());
    const std::vector<MlxExprLane::Value> next = args.loopStep(held);
    if (next.size() != carried.size() + 1)
      THROW_EXCEPTION("MLX BOUNDED_LOOP body must return carried values and continue");
    std::vector<mx::array> values;
    values.reserve(next.size());
    for (size_t i = 0; i < carried.size(); ++i) values.push_back(operand(&next[i]));
    values.push_back(rawTruth(operand(&next.back()), stream));
    return values;
  };
  // The staged form's stage end (a loop longer than the unroll bound on MLX's CPU backend): the lane's own realization
  // of the tensors that cross a trace stage. The admission probe's graph is never evaluated, so there it hands back
  // placeholders and the region stops after one stage (LoopRegion::evaluates).
  region.realize = [&](std::vector<mx::array> crossing) {
    const std::vector<MlxExprLane::Value> held(crossing.begin(), crossing.end());
    const std::vector<MlxExprLane::Value> realized = lane.tensorizedRealize(held);
    std::vector<mx::array> values;
    values.reserve(realized.size());
    for (const MlxExprLane::Value& value : realized) values.push_back(value.value());
    return values;
  };
  const std::vector<mx::array> finals = mlxregion::boundedLoop(region, stream);
  args.loopOutputs->assign(finals.begin(), finals.end());
  return {};
}

// A conversion barrier at the op's own storage precision mid-expression (STORAGE_ROUND, KernelExpr.h: round to
// the op's storage dtype, then return to compute dtype): the shared composeStorageRoundFrom over this lane's own
// MlxConversionLane. The operand is rounded from the type it is held in -- a computeType scope can make it wider
// than the node's compute type: affine_grid's coordinate runs in a 64-bit scope inside a FLOAT32 body and leaves
// it through this barrier (SpatialTransformStageHooks.h, affineGridNormalizeExpr) -- and the result is held in
// lane.compute, the type the typed plan holds the node in (ADR-0161; typeExprWalk's STORAGE_ROUND rule): the
// walk's compute type, or the node's own scope. A 64-bit operand therefore never reaches a later product through
// mx's type promotion, and a DOUBLE lane (compute == storage == mx::float64, ADR-0141's exact value-routing
// exception for a body with no floating arithmetic) keeps its rounded value at float64. Every (storage, compute)
// pair reaching this barrier is one bindTypes (above) admitted for the lane as a whole, so there is nothing left
// for this statement to decline on its own. An INTEGRAL body holds its value in its storage type already (the
// walk resolves an unscoped STORAGE_ROUND of an INTEGRAL walk as the identity), so the statement is the identity
// there.
MlxExprLane::Value kexprStorageRound(MlxExprLane& lane, const MlxExprArgs& args) {
  const mx::array& x = operand(args.a);
  if (lane.integral) return x;
  // The conversion lane holds a DOUBLE the way this lane does (a pattern under doubleSoft), so the central composition's
  // conversions, comparisons and selects over a DOUBLE are the soft binary64's. The operand's type is the plan's where its
  // array cannot say (a uint64 array is a DOUBLE pattern, a uint8 one an FP8 code), and the compute type the plan's.
  MlxConversionLane m = lane.exprConversionLane();
  const DataType held = lane.doubleSoft ? mlxOperandType(args, args.node.a, x) : storageOf(x.dtype());
  const DataType compute = lane.softCompute ? DataType::DOUBLE : storageOf(lane.compute);
  // An FP8 storage rounds in the type the barrier rounds from (composeStorageRoundFrom: the compute type, or the operand's
  // own where it is a float wider than none); a DOUBLE there is the soft binary64's pattern, which the central FP8
  // composition reads exactly (the round-to-odd FLOAT32 leg composeToFp8Bits performs for a DOUBLE source, then the one
  // RNE to the FP8 code -- native's own two-step, never a second rounding of a rounded value).
  // lane.storageType is the type the output's arrays hold (bindTypes): an FP8 storage rounds through the central FP8
  // composition (its UINT8 code, then back).
  return kernelspec::composeStorageRoundFrom(m, x, held, lane.storageType, compute);
}

MlxExprLane::Value kexprBitwise(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& a = operand(args.a);
  switch (args.node.op) {
    case ExprOp::BIT_AND: return mx::bitwise_and(a, operand(args.b), stream);
    case ExprOp::BIT_OR: return mx::bitwise_or(a, operand(args.b), stream);
    case ExprOp::BIT_XOR: return mx::bitwise_xor(a, operand(args.b), stream);
    case ExprOp::BIT_NOT: return mx::bitwise_invert(a, stream);
    default: break;
  }
  THROW_EXCEPTION("MlxKernelExprLane: KernelExpr op is not an MLX bitwise op");
  return a;
}

// ExprOp::POSITION_WORD leaf (KernelExpr.h:389-391): word 0 (args.node.index
// == 0) is the low 32 bits, word 1 the high 32 bits, of the DESTINATION
// element's own flat C-order linear index. CPU-MLIR/Vulkan's per-invocation
// lanes read this off their own loop induction variable (lane.position), a
// single scalar; this lane is wholeSpace (every Value already holds the
// whole tensor, never one position at a time), so it builds the WHOLE
// index-space array once: arange(0, n, uint64) reshaped to the shape --
// an mx::array is logical C order (tokenTake's own comment above), so
// element i of the flattened arange already IS output position i's flat
// index. The shape is lane.outputExtent, bound by beginKernel from the
// stage's own output (stageOutputShape) BEFORE any statement runs -- never a sibling
// operand's shape (a bound INPUT happens to be widened to the same index
// space today, but that is MapTemplates.h's widening rule, not this leaf's
// own contract, and would silently diverge from the destination the moment
// that rule changes). The word is the shared Philox counter split
// (PositionWordComposition.h's composePositionWord over MlxConversionLane, the
// one definition the MLIR lanes call too), in the type the typed plan holds the
// node in (args.held, never re-derived here): a block-decode body builds
// positionWord under an INT64 computeType scope inside a float walk
// (BlockDecodeCompositions.cpp), the plan holds it INT64 (KernelExprTyping.cpp),
// and MlxComputeScope::result converts only a float result, so the leaf itself
// must return the plan's type. A float walk's unscoped node, held in a float type
// the word has no meaning in, keeps UINT32.
MlxExprLane::Value kexprPositionWord(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  if (!lane.outputExtentBound)
    THROW_EXCEPTION("MlxKernelExprLane: POSITION_WORD ran before beginKernel bound an output extent");
  mx::Shape shape;
  LongType n = 1;
  for (LongType dim : lane.outputExtent) {
    shape.push_back(static_cast<mx::ShapeElem>(dim));
    n *= dim;
  }
  const mx::array positions = mx::reshape(mx::arange(0.0, static_cast<double>(n), mx::uint64, stream), shape, stream);
  MlxConversionLane conversion = lane.exprConversionLane();
  const DataType wordType =
      args.held != DataType::UNKNOWN && kernelspec::elementTypeInfo(args.held).isInteger() ? args.held : DataType::UINT32;
  return kernelspec::composePositionWord(conversion, positions, DataType::UINT64, args.node.index, wordType);
}

// A count leaf (OUTPUT_COORD, OUTPUT_EXTENT, REDUCE_POSITION: the uint64 arange/fill below) in the type the typed plan
// holds the node in. A node the plan holds in an integer leaves in that integer in EVERY walk: an INTEGRAL invocation's
// positions (typeExprWalk's position pass, never wrapped into a narrower integer compute first: an INT8 row's
// coordinate 300 is 300, as native's INT64 is), and a float or soft-DOUBLE invocation's REDUCE_POSITION, which the plan
// holds at INT64 whatever the walk computes in (FirstIndex / LastIndex). A node the plan holds in a float takes the
// compute type: a non-negative count has an exact float value. A DOUBLE this lowering holds as its binary64 pattern gets
// the pattern of the exact count.
mx::array mlxCountLeaf(const MlxExprLane& lane, const MlxExprArgs& args, const mx::array& count) {
  const auto& stream = lane.executionStream.value();
  if (args.held != DataType::UNKNOWN && kernelspec::elementTypeInfo(args.held).isInteger())
    return mx::astype(count, tokenStorage(args.held), stream);
  if (lane.softCompute) return convertBetween(count, DataType::UINT64, DataType::DOUBLE, true, stream);
  return mx::astype(count, lane.compute, stream);
}

// ExprOp::OUTPUT_COORD (ADR-0134): the destination element's own coordinate along output axis
// `args.node.index`. Unlike POSITION_WORD (which needs the whole flat index, so it arange()s every
// position), this wholeSpace lane builds the coordinate directly: arange(extent[axis]) reshaped to put
// that extent on `axis` and 1 on every other axis, then broadcast to the full output shape -- an mx::array
// is logical C order, so this already is each output position's own axis-`axis` coordinate, with no
// flat-index decomposition needed. Converted to the compute type (mx::astype): a non-negative count has
// an exact float value, so OUTPUT_COORD has both meanings, unlike the integral-only POSITION_WORD/MUL_HI.
// A negative index counts from the end (kernelspec::exprOutputCoordAxis against the bound output extent),
// so outputCoord(-1) reads the last axis at any rank.
MlxExprLane::Value kexprOutputCoord(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  if (!lane.outputExtentBound)
    THROW_EXCEPTION("MlxKernelExprLane: OUTPUT_COORD ran before beginKernel bound an output extent");
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, lane.outputExtent.size());
  if (axis < 0) THROW_EXCEPTION("MlxKernelExprLane: OUTPUT_COORD axis is out of the output's own rank");

  mx::Shape fullShape, axisShape;
  for (size_t d = 0; d < lane.outputExtent.size(); ++d) {
    const auto dim = static_cast<mx::ShapeElem>(lane.outputExtent[d]);
    fullShape.push_back(dim);
    axisShape.push_back(static_cast<size_t>(axis) == d ? dim : static_cast<mx::ShapeElem>(1));
  }
  const LongType extent = lane.outputExtent[static_cast<size_t>(axis)];
  mx::array coord = mx::reshape(mx::arange(0.0, static_cast<double>(extent), mx::uint64, stream), axisShape, stream);
  coord = mx::broadcast_to(coord, fullShape, stream);
  return mlxCountLeaf(lane, args, coord);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` -- the bound the coordinate kexprOutputCoord
// just above builds stays below, the same value for every element. This wholeSpace lane holds the whole output
// shape (lane.outputExtent, bound by beginKernel from the stage's own output before any statement runs), so the
// leaf is that axis's extent filled over the full output shape, in the one count type OUTPUT_COORD's arange builds
// (uint64) and converted exactly as that coordinate is: mx::astype to the compute type, or, under a DOUBLE this
// lowering holds as its binary64 pattern, the pattern of the exact count (convertBetween). The axis is resolved by
// the one resolver OUTPUT_COORD uses (kernelspec::exprOutputCoordAxis against the bound output extent), so a
// negative index counts from the end and outputExtent(-1) reads the last axis at any rank.
MlxExprLane::Value kexprOutputExtent(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  if (!lane.outputExtentBound)
    THROW_EXCEPTION("MlxKernelExprLane: OUTPUT_EXTENT ran before beginKernel bound an output extent");
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, lane.outputExtent.size());
  if (axis < 0) THROW_EXCEPTION("MlxKernelExprLane: OUTPUT_EXTENT axis is out of the output's own rank");
  mx::Shape fullShape;
  for (LongType dim : lane.outputExtent) fullShape.push_back(static_cast<mx::ShapeElem>(dim));
  const mx::array extent = mx::full(
      fullShape, mx::array(static_cast<uint64_t>(lane.outputExtent[static_cast<size_t>(axis)]), mx::uint64), stream);
  return mlxCountLeaf(lane, args, extent);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's emittedPass binds
// lane.reduceFoldShape/reduceFoldAxes for the duration of this pass's own .map() call -- the pass's own
// pre-reduction shape and which of its axes are reduced (RowDispatch.cpp's admitGeometry already proves
// them ascending and distinct). This wholeSpace lane builds the position directly, the same way
// OUTPUT_COORD builds one output axis's coordinate: one arange(extent[axis]) per reduced axis, reshaped/
// broadcast to the full shape, each weighted by that axis's own C-order stride AMONG JUST THE REDUCED
// AXES and folded together -- a per-axis-stride fold over just the reduced axes of this pass's own
// presented shape, rather than every axis of one operand (ExprOp::INPUT_GATHER's own row-major offset,
// which routes through KernelSpec's TensorizedCarriedRegion::gather instead).
MlxExprLane::Value kexprReduceOrdinal(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  if (!lane.reduceFoldBound)
    THROW_EXCEPTION("MlxKernelExprLane: REDUCE_POSITION reached before emittedPass bound a reduce fold shape");
  const std::vector<LongType>& shape = lane.reduceFoldShape;
  const std::vector<int>& axes = lane.reduceFoldAxes;
  if (axes.empty()) THROW_EXCEPTION("MlxKernelExprLane: REDUCE_POSITION reached with no reduced axes bound");
  mx::Shape fullShape;
  for (LongType dim : shape) fullShape.push_back(static_cast<mx::ShapeElem>(dim));
  std::vector<uint64_t> strides(axes.size(), 1);
  for (size_t ri = 1; ri < axes.size(); ++ri) {
    const size_t i = axes.size() - 1 - ri;
    strides[i] = strides[i + 1] * static_cast<uint64_t>(shape[static_cast<size_t>(axes[i + 1])]);
  }
  auto axisCoord = [&](int axis) {
    mx::Shape axisShape;
    for (size_t d = 0; d < shape.size(); ++d)
      axisShape.push_back(static_cast<size_t>(axis) == d ? static_cast<mx::ShapeElem>(shape[d])
                                                           : static_cast<mx::ShapeElem>(1));
    mx::array coord = mx::reshape(
        mx::arange(0.0, static_cast<double>(shape[static_cast<size_t>(axis)]), mx::uint64, stream), axisShape, stream);
    return mx::broadcast_to(coord, fullShape, stream);
  };
  mx::array position = axisCoord(axes[0]);
  if (strides[0] != 1) position = mx::multiply(position, mx::array(strides[0], mx::uint64), stream);
  for (size_t i = 1; i < axes.size(); ++i) {
    mx::array term = axisCoord(axes[i]);
    if (strides[i] != 1) term = mx::multiply(term, mx::array(strides[i], mx::uint64), stream);
    position = mx::add(position, term, stream);
  }
  return mlxCountLeaf(lane, args, position);
}

// ExprOp::INPUT_GATHER (ADR-0134/ADR-0141): args.gatherCoords gives one already-emitted runtime Value per
// axis of input `args.gatherInput`, shaped lane.outputExtent (the whole output shape, like every other MAP
// node here) -- unlike this lane's own loadTensor (throws "MLX whole-tensor lane cannot load a scalar
// coordinate" the moment coords is non-empty), ExprGather's coordinates are already whole tensors, not
// per-position host scalars. The row-major offset fold (and the rank-0 "flat index 0" case) is KernelSpec's
// own TensorizedCarriedRegion::gather; this lane supplies only the flatten-and-take primitive
// (tensorizedGather above) and the coordinates' conversion into mx::int64, the runtime index domain
// mx::take's own flat-index argument already used. Reads lane.kernelInputs directly, exactly like loadTensor
// above. Returns the element in its stored type: the walk converts it (KernelExprEmitter.h's
// ExprGatherSources).
MlxExprLane::Value kexprInputGather(MlxExprLane& lane, const MlxExprArgs& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("MlxKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  if (!lane.outputExtentBound)
    THROW_EXCEPTION("MlxKernelExprLane: INPUT_GATHER ran before beginKernel bound an output extent");
  const auto& stream = lane.executionStream.value();
  const mx::array& raw = lane.kernelInputs.at(static_cast<size_t>(args.gatherInput));
  const std::vector<LongType> shape = frameworkShape(raw);
  if (shape.size() != args.gatherCoords->size())
    THROW_EXCEPTION("MlxKernelExprLane: INPUT_GATHER coordinate count does not match input rank");
  std::vector<MlxExprLane::Value> coordinates(args.gatherCoords->size());
  // A coordinate is an integer position; one the body computed as a DOUBLE the lowering holds as its pattern converts to
  // the integer through the soft binary64 (the same saturating truncation a float64 coordinate's astype is).
  const kernelspec::ExprGather* gather = nullptr;
  if (lane.doubleSoft) {
    const int32_t self = lane.nodeIndexOf(args.node);
    if (self >= 0) gather = &lane.graph->gatherInfo(self);
  }
  for (size_t axis = 0; axis < coordinates.size(); ++axis) {
    const mx::array& coordinate = operand(&(*args.gatherCoords)[axis]);
    const bool soft = gather != nullptr && axis < gather->axisValues.size() &&
                      args.heldTypeOf(gather->axisValues[axis]) == DataType::DOUBLE;
    coordinates[axis] = soft ? convertBetween(coordinate, DataType::DOUBLE, DataType::INT64, true, stream)
                             : mx::astype(coordinate, mx::int64, stream);
  }
  return kernelspec::TensorizedCarriedRegion<MlxExprLane>(lane).gather(
      MlxExprLane::Value(raw), shape, storageOf(raw.dtype()), coordinates, lane.outputExtent);
}

// MLX's shifts are C's: a count of bits(T) or more is undefined there.
// composeIntegerShift (ConversionCompositions.h) clamps the count, reads it
// as unsigned at T's width (ops.h sdShiftLeft / sdShiftRight, so a negative
// count is out of range too) and selects the out-of-range result (0 for SHL
// and unsigned SHR, the sign fill for signed SHR) over MlxConversionLane's
// mapped SHL/SHR/compare/select/bitcast -- the same contract this lane used
// to hand-roll per call.
MlxExprLane::Value kexprShift(MlxExprLane& lane, const MlxExprArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& a = operand(args.a);
  const mx::array& n = operand(args.b);
  MlxConversionLane m{stream};
  return kernelspec::composeIntegerShift(m, a, n, mlxStatementDomain(lane, args), args.node.op == ExprOp::SHL);
}

// Why a DOUBLE `op` has no exact evaluation in this lowering on a device with no f64, empty when the soft binary64
// (kernelspec/SoftFloat64.h) evaluates it: every op that is not libm-backed (IEEE arithmetic and the square root, ordering,
// selection, logic, conversion) and the five integral roundings (SoftFloat64::roundIntegral). A libm elementary function
// -- exp, log, the trigonometric and hyperbolic families, the error functions, pow, atan2, fmod and remainder -- is a
// libm's result, not an IEEE operation's: no exact form of it is registered here, so a row that reaches one is declined
// and never computed in a narrower type.
std::string softDoubleDecline(ExprOp op) {
  switch (op) {
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::RINT:
    case ExprOp::TRUNC: return "";
    default: break;
  }
  if (kernelspec::exprMathFunction(op).arity == 0) return "";
  return std::string("a DOUBLE ") + kernelspec::exprOpName(op) +
         " is a libm function with no exact soft binary64 form, and this device has no f64";
}

// MLX evaluates each lazy arithmetic primitive separately. This graph lane
// does not use mx::compile (whose fusion could contract adjacent primitives),
// so a node's scalar-precision/noContraction boundary is already its typed
// MLX result. Keep the policy explicit: the shared matmul epilogue requires
// it even for the unscaled, unbiased case.
//
// Shared precision scopes preserve each floating node's native width,
// including F32/F64 boundaries within one program. A node's computeType scope
// holds in an INTEGRAL program too (KernelExpr.h; the float32
// primitive exprIntegralComposition/exprIntegralWideStorageComposition gives
// EXP / ATAN2 / ...): its integer operands convert in, and its result now
// leaves the scope through an explicit ExprOp::CONVERT pair the walk built
// in-graph (composeIntegralFloatReturn, KernelExprMath.cpp; ADR-0165
// Decision 1, step 2) -- kexprConvert's own saturating-aware dispatch, never
// this scope's operand()/scope() policy. FP64 admission names the device
// capability.
struct MlxComputeScope : kernelspec::DefaultComputeScope<MlxExprLane> {
  static kernelspec::RouteVerdict admit(const MlxExprLane& lane, const ExprNode& node) {
    // Both classes realize a BOUNDED_LOOP through the ordered loop region (kexprBoundedLoop): a host stream unrolls up to
    // the region's bound and runs longer loops in stages whatever the body, a GPU stream needs a cap short enough to
    // unroll or a scope and a body that print as a device kernel. The statement and this admission read the one
    // predicate, with the class of the slot's own device (MlxExprLane::hostClass, bindTypes), so a loop admitted here is
    // a loop built on the stream the slot runs on. The loop runs in the node's own scope when it has one, and in the
    // walk's otherwise.
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const int32_t index = lane.nodeIndexOf(node);
      if (index >= 0) {
        mx::Dtype loopScope = lane.compute;
        bool loopIntegral = lane.integral;
        bool loopSoft = lane.softCompute;
        if (node.computeType != DataType::UNKNOWN) {
          mx::Dtype ownScope = loopScope;
          bool ownIntegral = loopIntegral;
          if (computeScopeDtype(node.computeType, ownScope, ownIntegral, lane.doubleSoft)) {
            loopScope = ownScope;
            loopIntegral = ownIntegral;
            loopSoft = lane.doubleSoft && node.computeType == DataType::DOUBLE;
          }
        }
        const kernelspec::ExprLoopBody& definition = lane.graph->loopBody(index);
        const std::string reason = mlxregion::loopRegionDecline(definition.body, definition.cap, loopScope,
                                                                loopIntegral, lane.hostClass, loopSoft);
        if (!reason.empty())
          return kernelspec::RouteVerdict::decline(
              kernelspec::RouteCause::PRIMITIVE_ADMISSION, kernelspec::routeExprPrimitive(node.op),
              std::string(kernelspec::kEngineMlx) + " cannot run a bounded loop of " + std::to_string(definition.cap) +
                  " iterations as a device kernel: " + reason);
      }
    }
    if (node.computeType != DataType::UNKNOWN) {
      mx::Dtype scopeDtype = mx::float32;
      bool scopeIntegral = false;
      if (!computeScopeDtype(node.computeType, scopeDtype, scopeIntegral, lane.doubleSoft))
        return kernelspec::RouteVerdict::decline(
            kernelspec::RouteCause::PRIMITIVE_DTYPE, kernelspec::routeExprPrimitive(node.op),
            std::string(kernelspec::kEngineMlx) + " cannot scope " + kernelspec::exprOpName(node.op) + " to " +
                DataTypeUtils::asString(node.computeType));
    }
    // A DOUBLE scope on a device with no f64 is legalized, not declined (ADR-0184): the node's own scope, else the walk's,
    // is computed by the exact soft binary64 over the DOUBLE's bit pattern (MlxExprLane::doubleSoft), for every op the
    // soft binary64 has a form of. The one an op has none of is declined with that reason, never evaluated narrower.
    if (lane.doubleSoft &&
        (node.computeType == DataType::DOUBLE || (node.computeType == DataType::UNKNOWN && lane.softCompute))) {
      const std::string why = softDoubleDecline(node.op);
      if (!why.empty())
        return kernelspec::RouteVerdict::decline(
            kernelspec::RouteCause::PRIMITIVE_ADMISSION, kernelspec::routeExprPrimitive(node.op),
            std::string(kernelspec::kEngineMlx) + " cannot emit " + kernelspec::exprOpName(node.op) + ": " + why);
    }
    if (node.computeType == DataType::DOUBLE && !lane.doubleSoft) {
      const auto missing = kernelspec::admissionDeviceLacks(
          kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::FP64));
      if (!missing.empty())
        return kernelspec::RouteVerdict::decline(
                   kernelspec::RouteCause::PRIMITIVE_DEVICE, kernelspec::routeExprPrimitive(node.op),
                   std::string(kernelspec::kEngineMlx) + " cannot emit " + kernelspec::exprOpName(node.op) + ": " +
                       missing)
            .withCapability(static_cast<int>(kernelspec::DeviceCapability::FP64));
    }
    return kernelspec::RouteVerdict();
  }
  // Every unscoped node of a float walk runs through the policy too (registered with everyNode, below):
  // the typed plan (ADR-0161) reads an unscoped node's operands in their common type when they agree and
  // in the walk's compute otherwise, and this lane realizes that conversion (operand(), below) exactly as
  // CPU-MLIR's emitTypedPrimitive does, rather than letting mx's own promotion pick the wider type (a
  // float64 operand would otherwise carry float64 through every later product). An unscoped node of an
  // INTEGRAL walk converts nothing, so it passes through untouched.
  static bool passThrough(const MlxExprLane& lane, const ExprNode& node) {
    return node.computeType == DataType::UNKNOWN && lane.integral;
  }
  static void scope(MlxExprLane& scoped, const MlxExprLane&, const ExprNode& node) {
    if (node.computeType == DataType::UNKNOWN) return;  // an unscoped node keeps the walk's own compute
    mx::Dtype scopeDtype = mx::float32;
    bool scopeIntegral = false;
    if (!computeScopeDtype(node.computeType, scopeDtype, scopeIntegral, scoped.doubleSoft))
      THROW_EXCEPTION("MLX node scope reached a compute type the lane's admission declined");
    scoped.compute = scopeDtype;
    scoped.integral = scopeIntegral;
    scoped.softCompute = scoped.doubleSoft && node.computeType == DataType::DOUBLE;
  }
  static void scopeAdmission(MlxExprLane& scoped, const MlxExprLane& outer, const ExprNode& node) {
    scope(scoped, outer, node);
  }
  static Value operand(MlxExprLane& scoped, const MlxExprLane& outer, const Args& args, int32_t child,
                       const Value& value) {
    if (!value) return value;
    const int slot = child == args.node.a ? 0 : child == args.node.b ? 1 : 2;
    // A conversion that reads or produces a DOUBLE the lowering holds as its bit pattern (MlxExprLane::doubleSoft) is the
    // soft binary64's, between the types the plan names: a uint64 array cannot say whether it is a pattern. Only the
    // conversions the plan reads in a float type are made here (a float into another, or an integer of an INTEGRAL walk
    // into a scoped float), as for every other type; a condition or position the plan reads as another type is left as
    // the lane holds it.
    if (scoped.doubleSoft && child >= 0) {
      const DataType from = args.heldTypeOf(child);
      const DataType to = args.operandTypeOf(slot);
      if (from == DataType::DOUBLE || to == DataType::DOUBLE) {
        if (from == DataType::UNKNOWN || to == DataType::UNKNOWN || !kernelspec::elementTypeInfo(to).isFloat())
          return value;
        const kernelspec::ElementTypeInfo& source = kernelspec::elementTypeInfo(from);
        const bool integerIntoScope =
            args.node.computeType != DataType::UNKNOWN && outer.integral && source.isInteger();
        if (!source.isFloat() && !integerIntoScope) return value;
        return convertBetween(*value, from, to, true, scoped.executionStream.value());
      }
    }
    // An integer operand the plan reads as another integer converts to that type, for a scoped and an unscoped node
    // alike, in a float walk and an INTEGRAL one: a BITCAST's signed pattern under an unsigned scope
    // (ExprGraphConversionLane::bitcast types it signed, and its consumers are scoped nodes that read it in their own
    // scope), any integer value an integer-scoped node reads, and the value operand beside a position in an unscoped
    // node of an INTEGRAL walk (the policy's passThrough hands it here exactly where the plan's types differ). Left as
    // the lane holds it, a UINT64 value beside an INT64 position reached mx::add / mx::divide as uint64, and MLX's
    // promotion lattice made the node float32 where the typed plan (ADR-0161) holds it INT64; the plan, not mx,
    // picks the common integer type. Integer to integer wraps or extends by the source's signedness
    // (ConversionLane::convert). The source is the type the plan holds the operand in where the array cannot say
    // (mlxOperandType: an FP8 code, a soft DOUBLE pattern), so neither is mistaken for an integer. A position this lane
    // holds as a uint64 array and the plan reads as INT64 converts too: a bit-identical reinterpretation of a
    // non-negative count. A raw predicate never reaches here (the node policy's convert lambda returns it in its
    // storage before calling Scope::operand).
    if (child >= 0) {
      const DataType from = mlxOperandType(args, child, *value);
      const DataType to = args.operandTypeOf(slot);
      if (to != DataType::UNKNOWN && from != to && kernelspec::elementTypeInfo(from).isInteger() &&
          kernelspec::elementTypeInfo(to).isInteger())
        return scoped.exprConversionLane().convert(*value, from, to);
    }
    if (args.node.computeType == DataType::UNKNOWN) {
      // An unscoped float node: the operand in the float type the plan reads it in
      // (ExprStatementArgs::operandTypeOf). A position or condition the plan reads in another type is left as this
      // lane holds it; an integer the plan reads as another integer converted above.
      const DataType to = args.operandTypeOf(slot);
      if (to == DataType::UNKNOWN || !kernelspec::elementTypeInfo(to).isFloat() ||
          !mx::issubdtype(value->dtype(), mx::floating))
        return value;
      mx::Dtype target = mx::float32;
      bool integral = false;
      if (!computeScopeDtype(to, target, integral, scoped.doubleSoft) || integral) return value;
      return mx::astype(*value, target, scoped.executionStream.value());
    }
    const bool numeric = mx::issubdtype(value->dtype(), mx::floating) ||
                         (outer.integral && mx::issubdtype(value->dtype(), mx::integer));
    if (!numeric) return value;
    return mx::astype(*value, scoped.compute, scoped.executionStream.value());
  }
  // No more args.scopeExit branch here (ADR-0165 step 2): the
  // function-boundary family's own float-scoped node (this statement's
  // `value`) now feeds an explicit CONVERT(storage) node the walk built
  // in-graph (composeIntegralFloatReturn, KernelExprMath.cpp), which this
  // lane's kexprConvert already narrows through convertTo's
  // SATURATING_FLOAT_TO_INT rule -- converting here too (the old plain
  // mx::astype) would narrow the same value twice, with the wrong
  // (non-saturating) rule the second time.
  static Value result(MlxExprLane& scoped, const MlxExprLane& outer, const Args& args, Value value) {
    if (args.booleanResult) return value;  // a predicate holds no float to convert
    // An unscoped node's result is the statement's own: the walk's cross-check (requireHeldValueType)
    // reports one that does not hold the plan's type; nothing converts it here.
    if (args.node.computeType == DataType::UNKNOWN) return value;
    // A soft DOUBLE scope's statements return the patterns the plan holds the node in; there is no array type to convert.
    if (scoped.softCompute) return value;
    return operand(scoped, outer, args, -1, value);
  }
};

const kernelspec::ExprLaneTable<MlxExprLane>& mlxExprTable() {
  static const kernelspec::ExprLaneTable<MlxExprLane> table = [] {
    kernelspec::ExprLaneTable<MlxExprLane> lane;
    kernelspec::scopedComputeNodePolicy<MlxExprLane, MlxComputeScope>(lane, /*everyNode=*/true);
    lane.map(ExprOp::INPUT, kexprInput)
        .map(ExprOp::SCALAR_PARAM, kexprConstant)
        .map(ExprOp::CONST_F, kexprConstant)
        .map(ExprOp::SELECT, kexprSelect)
        .map(ExprOp::STORAGE_ROUND, kexprStorageRound)
        // MIN/MAX are native's sd_min/sd_max ternaries (composeMinTernary/
        // composeMaxTernary), never mx::minimum/maximum and their NaN rule.
        .compose(ExprOp::MIN)
        .compose(ExprOp::MAX)
        // ROUND (halves away from zero) and TRUNC: central
        // composeRoundHalfAway / composeTrunc (KernelExprMath.cpp) expand
        // into ABS/FLOOR/CEIL/SELECT/comparisons/ADD/SUB/MUL/NEG, every one
        // of which this lane already maps directly (kexprSelect,
        // kexprCompare, kexprDirect), so both compose here instead of the
        // lane's former hand-written towardZero-based programs.
        .compose(ExprOp::ROUND)
        .compose(ExprOp::TRUNC)
        .map(ExprOp::FMOD, kexprFmod)
        // REMAINDER (IEEE-754 remainder, ties-to-even): composeRemainderFloat
        // (KernelExprMath.cpp) expands into two FMOD evaluations, which this
        // lane already maps exactly via kexprFmod above. Do NOT map REMAINDER
        // directly to mx::remainder: despite the name, MLX's mx::remainder is
        // floor/Python-modulo (sign follows the divisor, quotient rounded via
        // floor), which kexprFmod's own comment documents and routes around --
        // it is not IEEE remainder and would silently produce the wrong value
        // for negative operands and the ties-to-even boundary alike.
        .compose(ExprOp::REMAINDER)
        // EXP is assigned per device class in the branch below. The CPU class
        // maps it to the exact libm leaf (kexprLibmUnary). The GPU class maps
        // it to mx::exp, evaluated by MLX's own device kernels, which may
        // differ from native by the ULP declared for (MLX_DEVICE, EXP, output
        // dtype) in TranscendentalUlpBounds.h. A nested EXP node -- one
        // composeExprGraphToFixpoint introduces by expanding a different
        // composed op's body -- reaches that same mapped primitive.
        .map(ExprOp::DIV, kexprDivide);
    // The ops this lane evaluates through MLX's own array primitive on every
    // device class. A libm-backed one (kernelspec::exprMathFunction) stays on
    // that primitive on the CPU class too: MLX's CPU backend forwards each of
    // them to std::<fn> for the scalar Simd<T,1> this build instantiates, the
    // SAME call native's libm makes, so there is nothing for an exact leaf to
    // add.
    const std::vector<ExprOp> direct = {
        ExprOp::NEG,   ExprOp::ABS,   ExprOp::FLOOR, ExprOp::CEIL,  ExprOp::SQRT,  ExprOp::LOG,   ExprOp::EXPM1,
        ExprOp::LOG1P, ExprOp::TAN,   ExprOp::ASIN,  ExprOp::ACOS,  ExprOp::ATAN,  ExprOp::SINH,  ExprOp::COSH,
        ExprOp::ASINH, ExprOp::ACOSH, ExprOp::ATANH, ExprOp::RINT,  ExprOp::ADD,   ExprOp::SUB,   ExprOp::MUL,
        ExprOp::POW,   ExprOp::ATAN2};
    // ROUND and TRUNC are libm-backed too but compose centrally above.
    const std::vector<ExprOp> composedAbove = {ExprOp::ROUND, ExprOp::TRUNC};
    const auto listed = [](const std::vector<ExprOp>& ops, ExprOp op) {
      for (ExprOp candidate : ops)
        if (candidate == op) return true;
      return false;
    };
    // Device choice happens here, once, at table-construction time, from the
    // one device authority (mlxregion::processDeviceIsHost(): the class of this
    // process's one fixed MLX device, which MlxGraphBackend's stream selection
    // reads too, so every stream a slot runs on is of the class these tables
    // were built for) rather than inside a per-node handler. The CPU-classified table runs every
    // SIN/COS/EXP/ERF/ERFC node -- top-level or nested (random_gamma's own
    // gammaAttemptForm cos(), RandomGenerationContract.cpp; a sigmoid's or
    // gelu's inner exp) -- through MlxLibmPrimitive, the exact native libm
    // leaf (kexprLibmUnary above). A GPU-classified table (Metal, or MLX's
    // CUDA backend, which has no host libm to call into) keeps the portable
    // compositions: composeSinCos<Width> for sin/cos, composeLogarithmInBase<Width>
    // for log10/log2 (kexprLogarithmInBase, native's bits, ADR-0196), mx::exp for exp (a
    // top-level or a nested node, within the MLX_DEVICE ULP bound declared in
    // TranscendentalUlpBounds.h), and the shared fdlibm ports
    // (composeErfFdlibm/composeErfcFdlibm, KernelExprMath.cpp) for erf/erfc,
    // whose internal exp step is that same mapped mx::exp.
    if (mlxregion::processDeviceIsHost()) {
      // Every libm-backed unary op NOT evaluated by one of the primitives
      // above -- the ones MLX's own CPU kernel is not libm for (sincos, Cephes
      // exp, PyTorch-vec256 erf) or has no kernel for at all -- is the exact
      // libm leaf. The set is the central predicate's (the CPU lane's own libm
      // loop asks the same question, CpuKernelExprLane.cpp), not a list spelled
      // here: a libm-backed op added centrally reaches this class as the exact
      // leaf, and the GPU-class branch below must then state its assignment.
      for (int ordinal = 0; ordinal < kernelspec::kExprOpCount; ++ordinal) {
        const auto op = static_cast<ExprOp>(ordinal);
        if (kernelspec::exprMathFunction(op).arity != 1 || listed(direct, op) || listed(composedAbove, op)) continue;
        lane.map(op, kexprLibmUnary);
      }
    } else {
      lane.map(ExprOp::SIN, kexprSinCos)
          .map(ExprOp::COS, kexprSinCos)
          .map(ExprOp::EXP, kexprDirect)
          .map(ExprOp::TANH, kexprDirect)
          .map(ExprOp::LOG10, kexprLogarithmInBase)
          .map(ExprOp::LOG2, kexprLogarithmInBase)
          .compose(ExprOp::ERF)
          .compose(ExprOp::ERFC);
    }
    // ExprOp::FMA: left unassigned here -- its own central composition
    // (another agent's work, KernelExprMath.cpp) reaches only ADD/SUB/MUL,
    // every one mapped directly below (kexprDirect), so seal()'s
    // composite-outcome derivation (ensureCompositeOutcome) composes it
    // without any hand declaration here.
    for (ExprOp op : direct) lane.map(op, kexprDirect);
    for (ExprOp op : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ,
                      ExprOp::CMP_NE})
      lane.map(op, kexprCompare);
    for (ExprOp op : {ExprOp::NOT, ExprOp::AND, ExprOp::OR}) lane.map(op, kexprLogical);
    for (ExprOp op : {ExprOp::BIT_AND, ExprOp::BIT_OR, ExprOp::BIT_XOR, ExprOp::BIT_NOT}) lane.map(op, kexprBitwise);
    lane.map(ExprOp::SHL, kexprShift).map(ExprOp::SHR, kexprShift);
    // MLX has no native widening-multiply primitive; KernelExprMath.cpp's
    // composeMulHi expands into BIT_AND/SHR/MUL/ADD, all mapped above.
    lane.compose(ExprOp::MUL_HI);
    // EXP_SCALED: this lane maps SINH/COSH directly to mx::sinh/mx::cosh
    // above (the kexprDirect loop), so it never actually reaches
    // composeSinhScalar/composeCoshScalar's narrow-width EXP_SCALED token --
    // but every lane still assigns every op (seal()'s exhaustiveness rule),
    // and ADR-0141 defaults every lowering lane's composite ops to compose()
    // rather than hand-port. composeExpScaled (KernelExprMath.cpp) expands
    // into the same ADD/MUL/DIV/SELECT/comparisons/FLOOR/RINT this lane
    // already maps for EXP's own Cody-Waite composition, so composing here
    // costs nothing even though it is currently unreachable from this lane's
    // own tables.
    lane.compose(ExprOp::EXP_SCALED);
    lane.map(ExprOp::POSITION_WORD, kexprPositionWord);
    lane.map(ExprOp::OUTPUT_COORD, kexprOutputCoord);
    lane.map(ExprOp::OUTPUT_EXTENT, kexprOutputExtent);
    // INPUT_GATHER (ADR-0134/0141): mapped above (kexprInputGather) via mx::take over a flattened operand,
    // the same idiom tokenTake already uses for a computed position -- this lane's own loadTensor (above)
    // throwing on a non-empty coords list was never the only coordinate path available; args.gatherCoords
    // gives real per-axis whole-tensor Values this leaf folds into one flat index itself.
    lane.map(ExprOp::INPUT_GATHER, kexprInputGather);
    lane.map(ExprOp::REDUCE_POSITION, kexprReduceOrdinal);
    // LGAMMA/DIGAMMA/POLYGAMMA:
    // unlike oneDNN Graph/ACL/NNAPI/OpenVINO, this lane maps FLOOR, LOG,
    // SIN/COS (kexprSinCos), TAN, RINT, POW, ADD/SUB/MUL/DIV, every CMP_*
    // comparison and AND/OR/NOT directly (kexprDirect/kexprCompare/
    // kexprLogical above), never supplies them, so every primitive
    // composeLgamma/composeDigamma/composePolygamma (KernelExprMath.cpp,
    // including composeZeta's two ExprOp::POW calls) reaches is a real DSL
    // statement here. All three compose cleanly, the same way the five
    // GPU/CPU-MLIR lanes already do.
    lane.compose(ExprOp::LGAMMA).compose(ExprOp::DIGAMMA).compose(ExprOp::POLYGAMMA);
    // BOUNDED_LOOP / IGAMMA / IGAMMAC: MLX's graph has no control-flow
    // primitive, so the lane realizes the loop through the ordered loop region
    // (MlxKernelRegion.h) on EVERY device class -- ADR-0184: every lowering lane
    // implements every primitive, and a supplied primitive is never counted as
    // admitted. kexprBoundedLoop hands the loop to the region, which picks what
    // the slot's stream runs exactly: one copy of the loop's own standalone body
    // per round when the cap is at most the unroll bound, in stages of that
    // bound on MLX's CPU backend (the host computes the carried values at each
    // stage's end and stops once no element is active, so the graph holds one
    // stage whatever the cap), and one device thread per element running the
    // body until that element's continue flag is false on a GPU stream. All of
    // them are native's per-element early exit, in a node count that does not
    // depend on the cap (composeIgamma/composeIgammac cap at 2000, and
    // MlxGraphBackend::executeSegment rebuilds the graph on every call).
    // MlxComputeScope::admit declines a loop a GPU stream cannot run (a body
    // the kernel dialect cannot print), so the rows this table admits are the
    // rows the region builds. IGAMMA and IGAMMAC compose into the loop (ADR-0141
    // single source): the catalog gate rejects a hand-declared supply()/reject()
    // of a composite op, and this table declares none.
    lane.map(ExprOp::BOUNDED_LOOP, kexprBoundedLoop);
    lane.compose(ExprOp::IGAMMA).compose(ExprOp::IGAMMAC);
    // INPUT_SHIFTED is framework-handled (KernelExprEmitter.h's
    // frameworkHandled/seal() exhaustiveness exemption): RowDispatch.cpp's
    // dispatchSlot rewrites every INPUT_SHIFTED(i, offset) leaf into an
    // INPUT of an extra tensor whose loader it binds through bindStream to
    // the shifted read before any lane walks the body, so no lane maps or
    // rejects it -- a statement here would never be consulted.
    // BITCAST uses mx::view into the opposite same-width representation.
    lane.map(ExprOp::BITCAST, kexprBitcast);
    // TRUTH (truthy(), KernelSpecOpTable.cpp): kexprTruth's rawTruth call,
    // exact in the operand's own storage type regardless of Metal's
    // cast-to-bool/compare subnormal-flushing defect (rawTruth's own
    // comment) -- the one DSL entry point every lane must assign (seal()
    // below throws otherwise).
    lane.map(ExprOp::TRUTH, kexprTruth);
    lane.map(ExprOp::CONVERT, kexprConvert);
    lane.seal(kernelspec::kEngineMlx);
    return lane;
  }();
  return table;
}

// storageOf/resultDtype/integerDtype read the one vendor-wide ElementKind ->
// mx::Dtype table (ADR-0154; kernelspec::mlxStorageElements(), kernelspec/
// MlxElements.h) -- the same table MlxIRBuilder.cpp's `dtype()` uses, so
// this lane no longer carries its own copy of the thirteen-entry
// correspondence. DOUBLE (mx::float64) IS in that table (storageOf must
// recover DataType::DOUBLE from lane.compute/lane.storage whenever this
// lane's own exact-DOUBLE value-routing path, bindTypes/tokenStorage below,
// is active); resultDtype/integerDtype keep their original explicit
// type-class guards ahead of the lookup, so DOUBLE still never succeeds
// through either of them -- the narrowing is that admission guard, not a
// second, narrower table.

// The storage dtype an MLX array holds; UNKNOWN for complex64, which no
// framework type is.
DataType storageOf(mx::Dtype dtype) { return kernelspec::mlxStorageElements().dataTypeOf(dtype); }

// Storage results for the FLOAT32 arithmetic lane. Integer compute, exact
// DOUBLE value routing and constant-generation storage are separate policies;
// this function must not be used as the backend's storage-capability test.
bool resultDtype(DataType type, mx::Dtype& dtype) {
  if (type != DataType::HALF && type != DataType::BFLOAT16 && type != DataType::FLOAT32 && type != DataType::BOOL)
    return false;
  return kernelspec::mlxStorageElements().find(type, dtype);
}

// The MLX dtype of an integer storage type, for INTEGRAL compute.
bool integerDtype(DataType type, mx::Dtype& dtype) {
  if (!kernelspec::elementTypeInfo(type).isInteger()) return false;
  return kernelspec::mlxStorageElements().find(type, dtype);
}

// The MLX dtype of an INTEGRAL invocation's compute type: one of the eight
// arithmetic integer widths (integerDtype), or BOOL for a selection's
// BOOL-value row (KernelSpecOpTable.cpp's selectionSignature: x, y and z
// all BOOL, z copies x's or y's storage unchanged) -- a selection's own
// integral contract, not an arithmetic one, so there is no sign to track.
// mx::bool_ is this lane's BOOL compute/storage type either way --
// tokenStorage (below) already resolves BOOL the same way through
// resultDtype for the storage side.
bool integralComputeDtype(DataType type, mx::Dtype& dtype) {
  if (type == DataType::BOOL) {
    dtype = mx::bool_;
    return true;
  }
  return integerDtype(type, dtype);
}

// Whether `type` is an FP8 value: MLX has no FP8 dtype, so the lane holds its UINT8 code and widens / narrows it
// through the central FP8 compositions (TypeLegalization::FP8_WIDEN_NARROW, ADR-0184).
bool mlxIsFp8(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

// ADR-0141: DOUBLE compute runs real float64 arithmetic end to end on every device whose
// DeviceProfile reports fp64 (MLX's CPU backend; no MLX GPU stream, Metal or CUDA, accepts float64 --
// mlx/array.cpp, applyMlxDeviceFacts). This is not limited to a body with no
// floating arithmetic: kexprDirect's ADD/SUB/MUL/... dispatch straight to mx::add/mx::subtract/
// mx::multiply/... on float64 operands, which MLX computes exactly on these devices, and
// kexprStorageRound's narrow-to-storage/widen-to-compute round trip widens back to lane.compute
// (float64 here), never a hardcoded FLOAT32, so a DOUBLE body's STORAGE_ROUND barriers no longer
// re-narrow its bits. A device with no f64 (every MLX GPU device) has DOUBLE legalized instead (ADR-0184,
// TypeLegalization::FP64_SOFT_EXACT): `doubleSoft` makes DOUBLE the uint64 array of its binary64 bit pattern, computed by
// the exact soft binary64 -- never a narrower float.
bool computeScopeDtype(DataType type, mx::Dtype& dtype, bool& integral, bool doubleSoft) {
  integral = integralComputeDtype(type, dtype);
  if (integral) return true;
  if (type == DataType::DOUBLE) {
    dtype = doubleSoft ? mx::uint64 : mx::float64;
    return true;
  }
  return resultDtype(type, dtype);
}

// The class of the MLX device a slot's DeviceProfile describes: MLX's CPU backend (host memory) or a GPU backend.
// MlxGraphBackend builds a slot's profile from the stream it chose, so a profile that names its device states its own
// class (hostMemory). A profile that restricts neither engine nor device (DeviceProfile::unrestricted: a host lane or an
// offline sample, which withholds nothing) states none -- hostMemory is false on it only because nothing set it -- so
// it takes the class of the process's MLX device, the class the lane's tables are built for.
bool profileIsHostClass(const kernelspec::DeviceProfile& device) {
  return device.unrestricted() ? mlxregion::processDeviceIsHost() : device.hostMemory;
}

// RowDispatch.h section 5(d): row/compute/storage/scalars -> this lane's own
// types (DOUBLE's float64 compute on a device with fp64, its exact soft binary64 over the bit pattern on one without;
// resultDtype / integerDtype / DOUBLE / the FP8 byte code for storage) -- the one type binding every
// family, MAP / REDUCE / NORM / MATMUL alike, dispatches through. The device's hardware facts are its
// profile's; what its lowering legalizes is its engine's registration (registerEngineTypeLegalizations,
// below), so the representation follows the same predicate admission asked (DeviceProfile::legalizes).
std::string MlxExprLane::bindTypes(const kernelspec::LaneTypes& types) {
  auto named = [&](std::string why) {
    return (types.row != nullptr ? types.row->name + ": " : std::string()) + why;
  };
  doubleSoft = types.device.legalizes(kernelspec::TypeLegalization::FP64_SOFT_EXACT);
  hostClass = profileIsHostClass(types.device);
  const kernelspec::FloatEnvironment& environment = types.device.floatEnvironment;
  comparesOnBits = !environment.comparisonsPreserveSubnormals || !environment.preservesInfNan;
  mx::Dtype computeDtype = mx::float32;
  storageCode = types.storageOnly && mlxIsFp8(types.compute);
  if (storageCode) {
    // A storage-only binding (LaneTypes::storageOnly: a literal fill of the storage itself, TensorizedRegion::fullOutput)
    // runs no arithmetic, so it names no compute: it holds the storage's own representation, an FP8 value's UINT8
    // code -- the exemption bindLaneTypes's CENTRAL_COMPUTE_TYPE check makes centrally. Its literal is that code
    // (literalValue); every value written into it is narrowed to the storage first (scatterOutput).
    computeDtype = mx::uint8;
    integral = false;
  } else if (!computeScopeDtype(types.compute, computeDtype, integral, doubleSoft)) {
    return named("MLX computes in FLOAT32, an integer/BOOL type, or DOUBLE (float64, or its exact soft binary64 where the device has none), not " +
                 DataTypeUtils::asString(types.compute));
  }
  compute = computeDtype;
  softCompute = doubleSoft && types.compute == DataType::DOUBLE;
  mx::Dtype storageDtype = mx::float32;
  if (types.storage == DataType::DOUBLE) {
    storageDtype = doubleSoft ? mx::uint64 : mx::float64;
  } else if (mlxIsFp8(types.storage)) {
    storageDtype = mx::uint8;
  } else if (!resultDtype(types.storage, storageDtype) && !integerDtype(types.storage, storageDtype)) {
    return named("MLX cannot hold storage type " + DataTypeUtils::asString(types.storage));
  }
  // An FP8 storage is its UINT8 code and a soft DOUBLE storage a uint64 pattern: the plan's type names both.
  storageType = (mlxIsFp8(types.storage) || types.storage == DataType::DOUBLE) ? types.storage : storageOf(storageDtype);
  boundType = types.compute;
  positionType = types.compute;
  scalars = types.scalars;
  return "";
}

// static_cast<F>(value) for an array of `source` storage into `target`
// (any MLX dtype this lane holds): every rule but BOOL and int -> int is the
// shared ConversionCompositions.h rule for (source, storageOf(target))
// (ADR-0154), over this lane's own MlxConversionLane (above) -- the same
// adapter DIV/SHL/SHR already run. This used to be three hand-rolled copies
// (saturatingFloatToInt, mlxFloatRoundedToOdd, narrowFloatDeviceNan, deleted
// with their isFloat16Bit/isWideInteger/mlxDeviceNanBits helpers); every one
// of their constants came from the same saturatingConversionPlan /
// storageNarrowingOf / canonicalNanBits this header's compositions already
// read, so the swap changes no admitted pair's constants, only who computes
// the steps between them. Two behaviors move to match the composition
// exactly, both already true of every other lowering lane (StableHLO,
// CPU-MLIR, Vulkan):
//  - a 32/64-bit integer into HALF no longer detours through the round-to-odd
//    FLOAT32 step: composeIntegerToFloat only inserts it for a BFLOAT16
//    destination (storageNarrowingOf), and the plain conversion already
//    agrees -- every integer HALF holds finite (|x| <= 65504 < 2^24) is exact
//    in FLOAT32, so the two steps a plain int -> HALF astype takes are both
//    exact or share the same single rounding; anything larger overflows to
//    +-inf either way.
//  - DOUBLE into HALF/BFLOAT16 now takes the round-to-odd FLOAT32 step
//    (composeNarrowFloat's storageNarrowingOf: DOUBLE always needs it below
//    32 bits) that this lane's own narrowFloatDeviceNan skipped, going
//    straight from DOUBLE to the 16-bit target in one astype; that plain
//    double rounding can differ from the shared rule in the last bit, so this
//    was this lane's own gap against the native-parity reference every other
//    lane is tested against, not a deliberate difference -- fixed by routing
//    through the composition instead of carrying a second copy of it here.
// BOOL is still rawTruth/composeTruth (Metal's cast-to-bool kernel flushes a
// subnormal source, see rawTruth's own comment); int -> int is still MLX's
// own astype (Metal's static_cast<U>(src[0]), exactly native's truncate /
// sign- or zero-extend, which conversionRuleOf's INTEGER_WRAP needs no
// composition for).
mx::array convertTo(const mx::array& value, DataType source, mx::Dtype target, const mx::Stream& stream) {
  if (target == mx::bool_) return rawTruth(value, stream);
  const DataType to = storageOf(target);
  MlxConversionLane m{stream};
  switch (kernelspec::conversionRuleOf(source, to)) {
    case kernelspec::ConversionRule::SATURATING_FLOAT_TO_INT:
      return kernelspec::composeSaturatingFloatToInt(m, value, source, to);
    // The one central float conversion (composeFloatConversion, ADR-0154): astype keeps a HALF
    // NaN's payload, which widens to the one canonical NaN; a narrowing rounds once.
    case kernelspec::ConversionRule::FLOAT_NARROW:
    case kernelspec::ConversionRule::FLOAT_WIDEN:
      return kernelspec::composeFloatConversion(m, value, source, to);
    case kernelspec::ConversionRule::INTEGER_TO_FLOAT:
      return kernelspec::composeIntegerToFloat(m, value, source, to);
    default:
      return mx::astype(value, target, stream);
  }
}

// ADR-0184: a conversion between the types a plan names, over the values this lane holds them as. An FP8 end is a
// UINT8 code, which a dtype cannot name: every conversion from or to one -- BOOL's truth included, a DOUBLE source or
// target the widest float there is -- is the central byte-held composition (round to nearest even,
// E4M3FN saturating, canonical NaN; FP8_NARROW and the exact widening; a DOUBLE source the round-to-odd FLOAT32 leg
// the composition itself performs, composeToFp8Bits/composeRoundToOddDoubleToFloat), never astype; FP8 -> integer is
// the exact FLOAT32 decode under the saturating float rule (composeFromFp8Bits, SATURATING_FLOAT_TO_INT). The
// composition's conversions read a DOUBLE the way this lane holds it (MlxConversionLane's soft flag), so the pair is
// exact wherever DOUBLE is the soft binary64 too. A DOUBLE with no FP8 end converts on either end through the soft
// binary64 (softConvert): exact, rounded once, the framework's NaN and saturation rules. Every other pair is
// convertTo.
mx::array convertBetween(const mx::array& value, DataType source, DataType target, bool doubleSoft,
                         const mx::Stream& stream) {
  if (mlxIsFp8(source) || mlxIsFp8(target)) {
    if (source == target) return value;
    // The DOUBLE end as this lane holds it: float64 on a device with fp64, the soft binary64's uint64 pattern otherwise.
    MlxConversionLane m{stream, doubleSoft};
    if (target == DataType::BOOL) return kernelspec::composeFp8Truth(m, value);
    if (source == DataType::BOOL) return kernelspec::composeBoolToFp8Bits(m, value, target);
    if (mlxIsFp8(target)) return kernelspec::composeToFp8Bits(m, value, source, target);
    return kernelspec::composeFromFp8Bits(m, value, source, target);
  }
  if (doubleSoft && (source == DataType::DOUBLE || target == DataType::DOUBLE))
    return softConvert(value, source, target, stream);
  return convertTo(value, source, tokenStorage(target), stream);
}

// ── the soft binary64 over this lane's arrays (ADR-0184) ────────────────────────────────────────────────────────────
// A DOUBLE of a device with no f64 is the uint64 array of its IEEE bit pattern (MlxExprLane::doubleSoft). Each function
// below is one operation of the shared definition (kernelspec/SoftFloat64.h, bound to MLX arrays by MlxSoftFloat64.h),
// exact and built of integer arrays only: no float instruction runs for a DOUBLE, so the device's float controls
// (subnormal flushing, contraction, signed-zero handling) cannot change a result.

mx::array softLiteral(double value) { return mx::array(mlxsoft::doubleBits(value), mx::uint64); }

mx::array softBinaryOp(ExprOp op, const mx::array& a, const mx::array& b, const mx::Stream& stream) {
  mlxsoft::Soft soft(stream);
  const mlxsoft::Word x(a), y(b);
  switch (op) {
    case ExprOp::ADD: return soft.add(x, y).value();
    case ExprOp::SUB: return soft.sub(x, y).value();
    case ExprOp::MUL: return soft.mul(x, y).value();
    case ExprOp::DIV: return soft.div(x, y).value();
    default: break;
  }
  const std::string message =
      std::string("MlxKernelExprLane: the soft binary64 has no binary ") + kernelspec::exprOpName(op);
  THROW_EXCEPTION(message.c_str());
  return a;
}

mx::array softUnaryOp(ExprOp op, const mx::array& x, const mx::Stream& stream) {
  mlxsoft::Soft soft(stream);
  using Rounding = mlxsoft::Soft::Rounding;
  const mlxsoft::Word v(x);
  switch (op) {
    case ExprOp::NEG: return soft.negf(v).value();
    case ExprOp::ABS: return soft.absf(v).value();
    case ExprOp::SQRT: return soft.sqrt(v).value();
    case ExprOp::FLOOR: return soft.roundIntegral(v, Rounding::FLOOR).value();
    case ExprOp::CEIL: return soft.roundIntegral(v, Rounding::CEIL).value();
    case ExprOp::RINT: return soft.roundIntegral(v, Rounding::ROUND_EVEN).value();
    case ExprOp::ROUND: return soft.roundIntegral(v, Rounding::ROUND_AWAY).value();
    case ExprOp::TRUNC: return soft.roundIntegral(v, Rounding::TRUNC).value();
    default: break;
  }
  const std::string message =
      std::string("MlxKernelExprLane: the soft binary64 has no unary ") + kernelspec::exprOpName(op);
  THROW_EXCEPTION(message.c_str());
  return x;
}

// The ordered IEEE comparison of two patterns: false on NaN except NE, -0 == +0 (the contract kexprCompare states).
mx::array softCompareOp(ExprOp op, const mx::array& a, const mx::array& b, const mx::Stream& stream) {
  mlxsoft::Soft soft(stream);
  using Predicate = mlxsoft::Soft::Predicate;
  Predicate predicate = Predicate::AlwaysFalse;
  switch (op) {
    case ExprOp::CMP_LT: predicate = Predicate::OLT; break;
    case ExprOp::CMP_LE: predicate = Predicate::OLE; break;
    case ExprOp::CMP_GT: predicate = Predicate::OGT; break;
    case ExprOp::CMP_GE: predicate = Predicate::OGE; break;
    case ExprOp::CMP_EQ: predicate = Predicate::OEQ; break;
    case ExprOp::CMP_NE: predicate = Predicate::UNE; break;
    default: THROW_EXCEPTION("MlxKernelExprLane: the soft binary64 compares with CMP_* only");
  }
  return soft.compare(predicate, mlxsoft::Word(a), mlxsoft::Word(b)).value();
}

// The soft binary64's format of the float type `type` (the binary64 itself included).
kernelspec::SoftFloatFormat softFormatOf(DataType type) {
  switch (type) {
    case DataType::DOUBLE: return kernelspec::kSoftF64;
    case DataType::FLOAT32: return kernelspec::kSoftF32;
    case DataType::HALF: return kernelspec::kSoftF16;
    case DataType::BFLOAT16: return kernelspec::kSoftBF16;
    default: break;
  }
  const std::string message = "MlxKernelExprLane: no soft binary64 format for " + DataTypeUtils::asString(type);
  THROW_EXCEPTION(message.c_str());
  return kernelspec::kSoftF64;
}

// A conversion that reads or produces a DOUBLE held as its pattern, by the framework's rules (conversionRuleOf), each
// exact: a narrowing rounds once to nearest even straight from the 52-bit fraction (no double rounding through a wider
// intermediate), the narrow target pins its canonical NaN where it declares one (FLOAT32 keeps the payload, as a hardware
// conversion does), a HALF NaN widens to halfWidenedNanBits, an integer converts with the saturating truncation (NaN 0)
// and into DOUBLE with one rounding to nearest even, and BOOL is the truth of the bits. A DOUBLE <-> FP8 pair never
// reaches here: convertBetween routes every FP8 end through the central composition first, whose round-to-odd FLOAT32
// leg for a DOUBLE source is native's own conversion (never a second rounding of a rounded value).
mx::array softConvert(const mx::array& value, DataType source, DataType target, const mx::Stream& stream) {
  if (source == target) return value;
  mlxsoft::Soft soft(stream);
  if (source == DataType::DOUBLE) {
    if (target == DataType::BOOL) return rawTruth(value, DataType::DOUBLE, stream);
    const mlxsoft::Word x(value);
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(target);
    if (info.isFloat()) {
      const kernelspec::SoftFloatFormat format = softFormatOf(target);
      mlxsoft::Word bits = soft.narrow(x, format);
      if (target != DataType::FLOAT32 && info.canonicalNanBits != 0)
        bits = soft.Sel(soft.isNaN(x), soft.c(info.canonicalNanBits), bits);
      return mx::view(mx::astype(bits.value(), format.width() == 32 ? mx::uint32 : mx::uint16, stream),
                      tokenStorage(target), stream);
    }
    if (info.isInteger())
      return mx::astype(soft.toInteger(x, info.valueBits, info.isSigned()).value(), tokenStorage(target), stream);
    const std::string message = "MlxKernelExprLane: no soft conversion of a DOUBLE into " + DataTypeUtils::asString(target);
    THROW_EXCEPTION(message.c_str());
    return value;
  }
  if (target != DataType::DOUBLE) THROW_EXCEPTION("MlxKernelExprLane: softConvert converts a DOUBLE on one end");
  if (source == DataType::BOOL) return mx::where(value, softLiteral(1.0), softLiteral(0.0), stream);
  // An FP8 value widens exactly into FLOAT32 (the central composition), and FLOAT32 widens exactly into DOUBLE.
  if (mlxIsFp8(source))
    return softConvert(convertBetween(value, source, DataType::FLOAT32, false, stream), DataType::FLOAT32,
                       DataType::DOUBLE, stream);
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(source);
  if (info.isFloat()) {
    const kernelspec::SoftFloatFormat format = softFormatOf(source);
    const mx::array word =
        mx::astype(mx::view(value, format.width() == 32 ? mx::uint32 : mx::uint16, stream), mx::uint64, stream);
    mlxsoft::Word widened = soft.extend(mlxsoft::Word(word), format);
    // A HALF NaN widens to the one pinned pattern (halfWidenedNanBits): a lane's plain widening keeps the payload.
    if (source == DataType::HALF)
      widened = soft.Sel(soft.isNaN(widened), soft.c(kernelspec::halfWidenedNanBits(DataType::DOUBLE)), widened);
    return widened.value();
  }
  if (info.isInteger()) {
    const bool isSigned = info.isSigned();
    const mx::array wide = isSigned ? mx::view(mx::astype(value, mx::int64, stream), mx::uint64, stream)
                                    : mx::astype(value, mx::uint64, stream);
    return soft.fromInteger(mlxsoft::Word(wide), isSigned).value();
  }
  const std::string message = "MlxKernelExprLane: no soft conversion of " + DataTypeUtils::asString(source) + " into a DOUBLE";
  THROW_EXCEPTION(message.c_str());
  return value;
}


mx::Shape mlxShape(const std::vector<LongType>& shape) {
  mx::Shape converted;
  for (LongType dim : shape) converted.push_back(static_cast<mx::ShapeElem>(dim));
  return converted;
}

std::vector<LongType> frameworkShape(const mx::array& value) {
  std::vector<LongType> shape;
  shape.reserve(value.ndim());
  for (auto dim : value.shape()) shape.push_back(static_cast<LongType>(dim));
  return shape;
}

// kernelspec::TensorizedCarriedRegion<MlxExprLane> provider primitives
// (declared above). The runtime coordinate domain is plain MLX INT64 --
// mx::take's own flat-index type -- never `positionType` (lane.compute).
void MlxExprLane::tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
  // The value is held in the type's own array, or in its carrier: an FP8 value as its UINT8 code, a DOUBLE the
  // lowering holds as its uint64 pattern array.
  const DataType actual = storageOf(value.value().dtype());
  const bool holds = actual == type || exprValueCarries(actual, type) || (mlxIsFp8(type) && actual == DataType::UINT8);
  if (frameworkShape(value.value()) != shape || !holds)
    THROW_EXCEPTION("MlxKernelExprLane: tensorized carried value differs from its shape/type contract");
}
void MlxExprLane::tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
  if (frameworkShape(index.value()) != shape || index.value().dtype() != mx::int64)
    THROW_EXCEPTION("MlxKernelExprLane: tensorized index differs from its shape/type contract");
}
std::vector<LongType> MlxExprLane::tensorizedIndexShape(const Value& index) const {
  return frameworkShape(index.value());
}
MlxExprLane::Value MlxExprLane::tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) const {
  return mx::full(mlxShape(shape), mx::array(static_cast<int64_t>(value), mx::int64), executionStream.value());
}
MlxExprLane::Value MlxExprLane::tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) const {
  return mx::broadcast_to(scalar.value(), mlxShape(shape), executionStream.value());
}
MlxExprLane::Value MlxExprLane::tensorizedIndexAdd(const Value& left, const Value& right) const {
  return mx::add(left.value(), right.value(), executionStream.value());
}
MlxExprLane::Value MlxExprLane::tensorizedIndexScale(const Value& value, LongType scale) const {
  return mx::multiply(value.value(), mx::array(static_cast<int64_t>(scale), mx::int64), executionStream.value());
}
MlxExprLane::Value MlxExprLane::tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) const {
  mx::Dtype dtype = mx::float32;
  if (mlxIsFp8(type)) {
    dtype = mx::uint8;  // an FP8 value is its UINT8 code
  } else if (type == DataType::DOUBLE && doubleSoft) {
    dtype = mx::uint64;  // a DOUBLE the lowering holds is its pattern array: zeros are +0.0
  } else if (!kernelspec::mlxStorageElements().find(type, dtype)) {
    THROW_EXCEPTION("MlxKernelExprLane: tensorized empty value has no MLX element type");
  }
  return mx::zeros(mlxShape(shape), dtype, executionStream.value());
}
// The same flatten-and-take idiom this lane's INPUT_GATHER always used: `offsets` already carries
// `iterationShape` (built entirely from tensorizedIndexConstant/Add/Scale above), so mx::take's own
// result shape is already the iteration domain -- no explicit reshape on either side.
MlxExprLane::Value MlxExprLane::tensorizedGather(const Value& source, const std::vector<LongType>& /*sourceShape*/,
                                                 DataType /*type*/, const Value& offsets,
                                                 const std::vector<LongType>& /*iterationShape*/,
                                                 LongType /*sourceElements*/, LongType /*iterationElements*/) const {
  const auto& stream = executionStream.value();
  const mx::array flat = mx::flatten(source.value(), stream);
  return mx::take(flat, offsets.value(), stream);
}
// One INT64 iota along `axis`, broadcast over every other axis of `shape`.
MlxExprLane::Value MlxExprLane::tensorizedCoordinate(const std::vector<LongType>& shape, size_t axis) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: tensorized coordinate axis is out of range");
  const auto& stream = executionStream.value();
  const mx::array positions = mx::arange(0.0, static_cast<double>(shape[axis]), 1.0, mx::int64, stream);
  std::vector<LongType> column(shape.size(), 1);
  column[axis] = shape[axis];
  return mx::broadcast_to(mx::reshape(positions, mlxShape(column), stream), mlxShape(shape), stream);
}
// tensorizedGather's write mirror: TensorizedCarriedRegion's scatterUnique
// contract already proves `offsets` in bounds and unique.
MlxExprLane::Value MlxExprLane::tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape,
                                                        DataType /*type*/, const Value& offsets,
                                                        const std::vector<LongType>& /*iterationShape*/,
                                                        const Value& updates, LongType /*sourceElements*/,
                                                        LongType /*iterationElements*/) const {
  const auto& stream = executionStream.value();
  const mx::array scattered = mx::put_along_axis(mx::flatten(source.value(), stream), mx::flatten(offsets.value(), stream),
                                                 mx::flatten(updates.value(), stream), 0, stream);
  return mx::reshape(scattered, mlxShape(sourceShape), stream);
}
// Every Value is a whole lazy array and `rounds` is a trace-time bound, so
// the loop unrolls into the graph.
MlxExprLane::Values MlxExprLane::tensorizedLoop(LongType rounds, Values carried, const LoopBody& body) const {
  if (rounds < 0) THROW_EXCEPTION("MlxKernelExprLane: tensorized loop has negative extent");
  for (LongType round = 0; round < rounds; ++round) carried = body(carried, tensorizedIndexConstant({}, round));
  return carried;
}
// A trace stage's end: a loop unrolls into the graph, so the program that runs a loop longer than this lane's trace
// extent (kTraceRounds) cuts it into stages and the tensors that cross a stage are computed here, which lets MLX drop the
// rounds that produced them.
MlxExprLane::Values MlxExprLane::tensorizedRealize(Values carried) const {
  std::vector<mx::array> arrays;
  arrays.reserve(carried.size());
  for (const Value& value : carried) arrays.push_back(value.value());
  mx::eval(arrays);
  return carried;
}
// stablehlo.pad's contract: `axis` grows by low + high, a negative side crops.
// mx::pad takes only non-negative widths, so crop with mx::slice first.
MlxExprLane::Value MlxExprLane::padAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/,
                                        size_t axis, LongType low, LongType high, const Value& padValue) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: padAxis axis is out of range");
  if (shape[axis] + low + high < 0) THROW_EXCEPTION("MlxKernelExprLane: padAxis crops past the axis extent");
  const auto& stream = executionStream.value();
  mx::array result = value.value();
  if (low < 0 || high < 0) {
    mx::Shape start(shape.size(), 0);
    mx::Shape stop = mlxShape(shape);
    start[axis] = static_cast<mx::ShapeElem>(low < 0 ? -low : 0);
    stop[axis] = static_cast<mx::ShapeElem>(shape[axis] - (high < 0 ? -high : 0));
    result = mx::slice(result, start, stop, stream);
  }
  if (low > 0 || high > 0) {
    const mx::Shape before{static_cast<mx::ShapeElem>(low > 0 ? low : 0)};
    const mx::Shape after{static_cast<mx::ShapeElem>(high > 0 ? high : 0)};
    result = mx::pad(result, std::vector<int>{static_cast<int>(axis)}, before, after, padValue.value(), "constant",
                     stream);
  }
  return result;
}
MlxExprLane::Value MlxExprLane::reverseAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/,
                                            size_t axis) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: reverseAxis axis is out of range");
  return mx::flip(value.value(), static_cast<int>(axis), executionStream.value());
}
bool MlxExprLane::scansSequentially() const { return true; }
// The identity-seeded scan is the ordered scan region (MlxKernelRegion.h), on every MLX device: MLX's own cumsum /
// cumprod on its CPU backend (backend/cpu/scan.cpp folds one element at a time: an EXCLUSIVE scan starts at the
// identity, an INCLUSIVE one copies its first element, so the region pads one identity at the start of the line), and
// one device thread per line on a GPU, whose own scan regroups the line. Native's fold (helpers/cpu/prefix.cpp) starts
// the running value at the identity, so a leading -0.0 scans to +0.0 under ADD and a signalling NaN is quieted by MUL.
MlxExprLane::Value MlxExprLane::sequentialScanAxis(const Value& value, const std::vector<LongType>& shape,
                                                   DataType type, size_t axis, kernelspec::ScanMonoid monoid,
                                                   bool reverse, bool exclusive) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: sequential scan axis is out of range");
  // A DOUBLE held as its pattern scans through the soft binary64, one element at a time like any other fold.
  return mlxregion::orderedScan(monoid, value.value(), static_cast<int>(axis), reverse, exclusive,
                                executionStream.value(), doubleSoft && type == DataType::DOUBLE);
}
// cumprodBpScan's recurrence over operands the hook has lagged (and flipped for a reverse row): S[0] = b[0] with no
// operation, so a -0.0 or an inf * 0 never reaches it, and S[k] = a[k] * S[k-1] + b[k], the multiply rounded before the
// add (scanProgramOfAffine's combineB). MLX has no scan primitive that carries an affine recurrence and its own cumsum /
// cumprod fold one monoid only, so the line is the ordered affine scan region (MlxKernelRegion.h), which realizes it in
// the one way the slot's stream runs exactly and in a bounded number of MLX nodes whatever the extent: one slice, one
// multiply and one add per position up to the region's unroll bound (each its own MLX node, so no device fuses the
// multiply into the add), one serial host primitive on MLX's CPU backend beyond it, one device thread per line on a GPU
// stream. The region reports the nodes it built through DSP diagnostics (category JIT, "mlx.region").
MlxExprLane::Value MlxExprLane::sequentialAffineScanAxis(const Value& a, const Value& b,
                                                         const std::vector<LongType>& shape, DataType type,
                                                         size_t axis) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: sequential scan axis is out of range");
  return mlxregion::orderedAffineScan(a.value(), b.value(), static_cast<int>(axis), executionStream.value(),
                                      doubleSoft && type == DataType::DOUBLE);
}
// MLX sorts NaN last, so the ascending sort is the order the contract states and the descending one its mirror; a
// value-only sort has no tie to order, so the flip is exact.
MlxExprLane::Value MlxExprLane::sortAxis(const Value& value, const std::vector<LongType>& shape, DataType type,
                                         size_t axis, bool descending) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: sortAxis axis is out of range");
  const auto& stream = executionStream.value();
  const int line = static_cast<int>(axis);
  // A DOUBLE held as its pattern orders by its IEEE order key (NaN the greatest), never by the unsigned word; the sorted
  // line is the patterns permuted by that order, so every NaN and signed zero keeps its bits.
  const mx::array ascending =
      doubleSoft && type == DataType::DOUBLE
          ? mx::take_along_axis(value.value(),
                                mx::argsort(mlxsoft::orderKey(value.value(), true, false, stream), line, stream), line,
                                stream)
          : mx::sort(value.value(), line, stream);
  return descending ? mx::flip(ascending, line, stream) : ascending;
}
// One stable ascending argsort of the keys moves both operands by the same index array, so a tie keeps its input order in
// both and the pair cannot disagree with itself.
std::pair<MlxExprLane::Value, MlxExprLane::Value> MlxExprLane::sortPairsAxis(
    const Value& keys, const Value& payload, const std::vector<LongType>& shape, DataType keyType,
    DataType /*payloadType*/, size_t axis) const {
  if (axis >= shape.size()) THROW_EXCEPTION("MlxKernelExprLane: sortPairsAxis axis is out of range");
  const auto& stream = executionStream.value();
  const int line = static_cast<int>(axis);
  // DOUBLE keys held as patterns order by their IEEE order key (NaN the greatest); both operands move by that one index.
  const mx::array order = mx::argsort(doubleSoft && keyType == DataType::DOUBLE
                                          ? mlxsoft::orderKey(keys.value(), true, false, stream)
                                          : keys.value(),
                                      line, stream);
  return {Value(mx::take_along_axis(keys.value(), order, line, stream)),
          Value(mx::take_along_axis(payload.value(), order, line, stream))};
}

// The declarations are checked where they are made: a whole-space lane owes native's serial floating scans, and a lane
// that loses one of these primitives would fall back to the central "has no serial scan primitive" decline without a
// word.
static_assert(kernelspec::scan_stage::tensorized::HasSequentialScanAxis<MlxExprLane>::value &&
                  kernelspec::scan_stage::tensorized::HasSequentialAffineScanAxis<MlxExprLane>::value,
              "MlxExprLane must declare the serial scans: scansSequentially, sequentialScanAxis and "
              "sequentialAffineScanAxis");
static_assert(kernelspec::token_tensor::HasTokenRegion<MlxExprLane>::value,
              "MlxExprLane must declare the whole-space token region: the carried-region provider, sortAxis / "
              "sortPairsAxis and sequentialScanAxis / scansSequentially");

using kernelspec::ReduceMonoid;

// ── tensor tokens (KernelTemplates.h) ───────────────────────────────────────
//
// The REDUCE template and the normalization template are kernelspec's; the
// lane supplies the MLX op for each tensor token. MLX reduces with its own
// sum / prod / max / min, whose internal fold order is not promised to match
// native's -- the ADR-0141 contract this lane holds itself to is raw-bit
// equality, not an ulp bound. A SUM/PROD-class pass with a floating
// accumulator is therefore association-sensitive
// (kernelspec::reduceAssociationSensitive, ReduceContract.h/.cpp): native's
// declared REDUCE/1 association is kReduceSequentialFoldPolicy
// (RowDispatch.h) -- one element at a time, in the reduced axes' own C
// order, rounding every partial to storage before the next combine. On every
// MLX device this lane never calls mx::sum/mx::prod directly for one: it
// folds through the ordered fold region (MlxKernelRegion.h, reduceKept below),
// one element at a time in index order over the central step graph. MLX's CPU
// backend runs it through mx::cumsum/mx::cumprod, which mlx/backend/cpu/
// scan.cpp's contiguous_scan/strided_scan implement as a plain one-element-at-
// a-time loop (op(*(output-stride), *input), never a tree); a short extent is
// one MLX node per step; a GPU stream runs a kernel with one thread per slice,
// because MLX's own GPU scans regroup the line (Metal's backend/metal/kernels/
// scan.h folds through simd_prefix_inclusive_sum/_product, a SIMD-group
// hardware prefix scan; the CUDA backend's backend/cuda/scan.cu folds through
// cooperative_groups::scan, a block/warp parallel scan -- both real for this
// project, since MLX_BUILD_METAL=ON drives the Apple artifact and
// MLX_BUILD_CUDA=ON drives this project's own cuda-chip artifact). Each is
// bit-identical to native's sequential fold, the fold every row whose
// dispatcher-resolved ReduceOrder is the trivial {1,1,1,0} declares. A row
// whose resolved order is NOT trivial (rms_norm/l2_normalize/skip_rms_norm's
// row-block tiers, or a whole-array REDUCE/LOSS_REDUCTION row large enough
// that native CPU threads it) never reaches reduceKept's SUM/PROD case at all:
// kernelspec::LaneExpandsOrderedReduce on this lane's MlxExprLane (declared
// below) makes KernelTemplates.h's own runPasses EXPAND that pass instead,
// through expandedPass's lanes/group tree or presentedChunkedPass's
// contiguous-chunks-then-LINEAR-merge (foldOrderedWhole below realizes
// both through the same region) -- bit-identical to that row's own
// association, built once centrally rather than copied into this lane. A
// reduced axis that is not a power of two is first PADded once to the next one
// (tokenPad, below; KernelTemplates.h admitGeometry/runPasses), its positions
// past the count masked to the pass identity by the fold itself: native's
// partials all start at the identity, so a short row is the halving tree over
// identity-padded slots. The sequential fold above is only the trivial-order
// case, never a norm row's. MAX/MIN, BOOL OR/AND and an exact same-mode
// integer SUM/PROD are never association-sensitive (mx::sum/mx::prod fold
// them exactly regardless of order) and keep emitting through the plain
// primitive on every device.

using MlxTokenArgs = kernelspec::TensorTokenArgs<MlxExprLane::Value>;

std::vector<MlxExprLane::Value> tokenValue(mx::array value) { return {std::move(value)}; }

mx::Shape tokenShape(const std::vector<LongType>& shape) {
  mx::Shape converted;
  for (LongType dim : shape) converted.push_back(static_cast<mx::ShapeElem>(dim));
  return converted;
}

// The MLX dtype a storage type is held in: a float the lane writes, or an
// integer position. DOUBLE is float64, the dtype of a device that has one; a lane that legalizes DOUBLE
// (MlxExprLane::doubleSoft) asks heldStorage. An FP8 value is its UINT8 code (TypeLegalization::FP8_WIDEN_NARROW):
// MLX has no FP8 dtype.
mx::Dtype tokenStorage(DataType type) {
  if (type == DataType::DOUBLE) return mx::float64;
  if (mlxIsFp8(type)) return mx::uint8;
  mx::Dtype dtype = mx::float32;
  if (resultDtype(type, dtype) || integerDtype(type, dtype)) return dtype;
  const std::string message = "MlxKernelExprLane: MLX holds no " + DataTypeUtils::asString(type) + " value";
  THROW_EXCEPTION(message.c_str());
  return dtype;
}

// The MLX dtype a value of `type` is held in by a lane whose DOUBLE is its uint64 binary64 pattern where `doubleSoft` is
// set.
mx::Dtype heldStorage(DataType type, bool doubleSoft) {
  return type == DataType::DOUBLE && doubleSoft ? mx::uint64 : tokenStorage(type);
}

// ADR-0141 storage views across scratch: a scratch value is the array stored into it, held in its storage dtype
// (heldStorage: an FP8 code is uint8, a BOOL bool_, a DOUBLE float64 or, under doubleSoft, its uint64 pattern),
// reinterpreted at the dtype `to` is held in by mlxBitcast (mx::view), the lane's one same-width reinterpretation. A
// width change is never a retype (stagedScratchRetypeRejection refuses it). A reinterpreted literal is another
// number, so the literal provenance does not travel.
MlxExprLane::Value MlxExprLane::retypeScratch(const Value& value, DataType to) {
  const mx::Dtype target = heldStorage(to, doubleSoft);
  if (value->dtype() == target) return value;
  if (kernelspec::elementTypeInfo(storageOf(value->dtype())).storageBits != kernelspec::elementTypeInfo(to).storageBits)
    THROW_EXCEPTION("MlxKernelExprLane: a scratch storage retype changes the element width");
  return Value(mlxBitcast(value.value(), target, executionStream.value()));
}

std::vector<MlxExprLane::Value> tokenWiden(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  return tokenValue(convertBetween(operand(&args.operands[0]), args.type, lane.boundType, lane.doubleSoft, stream));
}

std::vector<MlxExprLane::Value> tokenNarrow(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& x = operand(&args.operands[0]);
  // convertBetween lowers numeric truthiness through integer storage bits on all
  // devices, including Metal; there is no backend-specific admission gap.
  const DataType from = args.from != DataType::UNKNOWN ? args.from : lane.boundType;
  return tokenValue(convertBetween(x, from, args.type, lane.doubleSoft, stream));
}

std::vector<MlxExprLane::Value> tokenFill(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  return tokenValue(mx::full(tokenShape(args.shape), literalValue(lane, args.resolvedLiteral()), stream));
}

// The structural primitives the template expands READ / OFFSET / BELOW from
// (KernelTemplates.h expandRead, Emitter::offset / Emitter::below): MLX's own
// transpose, flatten-and-slice, and arange. No position arithmetic here.
std::vector<MlxExprLane::Value> tokenPermute(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& value =
      args.operands.empty() ? lane.streams.at(args.stream) : operand(&args.operands[0]);
  if (!args.axes.empty()) return tokenValue(mx::transpose(value, std::vector<int>(args.axes), stream));
  if (args.order == 'f' && value.ndim() > 1) return tokenValue(mx::transpose(value, stream));
  return tokenValue(value);
}

std::vector<MlxExprLane::Value> tokenPrefix(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  mx::array flat = mx::flatten(operand(&args.operands[0]), stream);
  if (args.bound >= 0 && static_cast<LongType>(flat.size()) != args.bound)
    flat = mx::slice(flat, {0}, {static_cast<int>(args.bound)}, stream);
  return tokenValue(std::move(flat));
}

std::vector<MlxExprLane::Value> tokenIota(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const int axis = args.axes.at(0);
  const mx::array counts = mx::arange(static_cast<int>(args.shape.at(static_cast<size_t>(axis))), stream);
  // An exact count, in the compute type: a DOUBLE held as its pattern gets the pattern of that integer.
  const mx::array positions =
      lane.softCompute ? convertBetween(mx::astype(counts, mx::uint64, stream), DataType::UINT64, DataType::DOUBLE, true, stream)
                       : mx::astype(counts, lane.compute, stream);
  return tokenValue(mx::reshape(positions, tokenShape(args.shape), stream));
}

std::vector<MlxExprLane::Value> tokenBroadcast(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  return tokenValue(mx::broadcast_to(operand(&args.operands[0]), tokenShape(args.shape), stream));
}

// PAD (TensorOp::PAD): operands[0] extended along its last axis with the resolved constant up to the last
// extent of args.shape (mx::pad, constant mode, high side only: the operand's positions keep their place). The
// fold masks the added positions to the pass identity, so the constant is never observed.
std::vector<MlxExprLane::Value> tokenPad(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& value = operand(&args.operands[0]);
  if (value.ndim() < 1 || args.shape.size() != static_cast<size_t>(value.ndim()))
    THROW_EXCEPTION("MlxKernelExprLane: PAD presented a shape of another rank than its operand");
  const int axis = static_cast<int>(value.ndim()) - 1;
  const LongType held = static_cast<LongType>(value.shape(axis));
  const LongType extent = args.shape.back();
  if (extent < held) THROW_EXCEPTION("MlxKernelExprLane: PAD presented a width narrower than its operand");
  if (extent == held) return tokenValue(value);
  return tokenValue(mx::pad(value, std::vector<int>{axis}, mx::Shape{0}, mx::Shape{static_cast<mx::ShapeElem>(extent - held)},
                            literalValue(lane, args.resolvedLiteral()), "constant", stream));
}

std::vector<MlxExprLane::Value> tokenReshape(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  return tokenValue(mx::reshape(operand(&args.operands[0]), tokenShape(args.shape), stream));
}

std::vector<MlxExprLane::Value> tokenHalves(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  std::vector<mx::array> parts = mx::split(operand(&args.operands[0]), 2, args.axes[0], stream);
  return {std::move(parts[0]), std::move(parts[1])};
}

std::vector<MlxExprLane::Value> tokenSelect(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  return tokenValue(
      mx::where(operand(&args.operands[0]), operand(&args.operands[1]), operand(&args.operands[2]), stream));
}

// LOOP (TensorOp::LOOP): `bound` rounds of `body` over `carried`, bound a
// plan-compile-time constant (KernelTemplates.h's TensorTokenArgs::bound
// doc: "LOOP runs `bound` rounds"), never a runtime tensor -- the same
// static trip count RandomStageHooks.h's repeat() (GAMMA/POISSON's bounded
// attempt loop) requires, and CarriedStageHooks.h's loop() (the
// RECURRENT_SCAN/scan family) requires the same way. MLX's graph is built
// on the host with no device-level loop op, so the rounds are realized by
// running `body` that many times while this lane's own lazy array graph is
// constructed -- exactly ReferenceKernelLane.cpp's tokenLoop (OpenVINO's
// ov::op::v5::Loop submodel and Triton's scf.for still only ever execute
// `body` `bound` times, just inside one real loop op instead of this
// lane's host-side one). Per-round freezing ("stop accepting once a
// candidate is accepted") is the caller's own job through SELECT/WHEN
// inside `body` (repeat()'s own carried `active` mask) -- LOOP itself only
// threads the carried values and never masks them. The round ordinal comes
// from this lane's own `constant()` Index primitive (section (i) above),
// the same INT64 position carrier row()/positions() already build.
std::vector<MlxExprLane::Value> tokenLoop(MlxExprLane& lane, const MlxTokenArgs& args) {
  if (args.bound < 0 || !args.body)
    THROW_EXCEPTION("MlxKernelExprLane: LOOP requires a finite nonnegative trip count and body");
  std::vector<MlxExprLane::Value> carried = args.operands;
  for (LongType round = 0; round < args.bound; ++round) {
    std::vector<MlxExprLane::Value> next = args.body(carried, lane.constant(round));
    if (next.size() != carried.size())
      THROW_EXCEPTION("MlxKernelExprLane: LOOP body changed carried arity");
    carried = std::move(next);
  }
  return carried;
}

// WHEN (TensorOp::WHEN, kernelspec::lowerWhen): MLX's graph is a pure value
// dataflow with no run-time branch primitive, but the op's own contract
// (KernelTemplates.h's TensorOp doc comment) is a VALUE rule -- `body`'s
// result where the row-uniform condition holds, the carried operands
// unchanged otherwise -- not a "skip the computation" requirement. This
// lane already reaches that exact value through mx::where for every other
// per-element freeze/select it needs (kexprSelect above; kexprBoundedLoop's
// `carried[i] = mx::where(active, next[i], carried[i], stream)` masked
// unroll), and TritonKernelExprLane.cpp's tokenWhen takes the identical
// compute-then-select route for its own PER_LANE region (mlir::arith::
// SelectOp over an unconditionally evaluated body) instead of a real
// branch -- so running `body` unconditionally and masking its outputs is
// the same technique another composing lane already uses, not a new
// per-op recipe. Only ROW_UNIFORM ever reaches this lane: it never
// declares PredicateScope::PER_LANE (no `.predicates(...)` call on this
// table), so TensorLaneTable::predicateRejection (KernelTemplates.h)
// declines PER_LANE before dispatch ever reaches tokenWhen.
std::vector<MlxExprLane::Value> tokenWhen(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  kernelspec::PredicateRegions regions;
  kernelspec::WhenPrimitives<MlxExprLane::Value> when;
  when.rowUniform = [](const MlxExprLane::Value& c) { return c; };
  when.perLane = [](const MlxExprLane::Value&) -> MlxExprLane::Value {
    THROW_EXCEPTION("MlxKernelExprLane: PER_LANE WHEN is not declared for this lane");
    return MlxExprLane::Value{};
  };
  when.branch = [&stream](const MlxExprLane::Value& holds, const std::vector<MlxExprLane::Value>& carried,
                          const MlxTokenArgs::Body& body, kernelspec::PredicateScope scope)
      -> std::vector<MlxExprLane::Value> {
    if (scope != kernelspec::PredicateScope::ROW_UNIFORM)
      THROW_EXCEPTION("MlxKernelExprLane: WHEN reaches an undeclared predicate scope");
    const std::vector<MlxExprLane::Value> next = body(carried, holds);
    if (next.size() != carried.size())
      THROW_EXCEPTION("MlxKernelExprLane: WHEN body changed carried arity");
    const mx::array& condition = operand(&holds);
    std::vector<MlxExprLane::Value> result;
    result.reserve(carried.size());
    for (size_t i = 0; i < carried.size(); ++i)
      result.push_back(mx::where(condition, operand(&next[i]), operand(&carried[i]), stream));
    return result;
  };
  return kernelspec::lowerWhen(args, regions, when);
}

// The bound input's elements in C order over its logical shape (an mx::array
// is logical, so flatten is that order), gathered at the in-range positions
// in the input's own storage.
std::vector<MlxExprLane::Value> tokenTake(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& input = lane.streams.at(args.stream);
  return tokenValue(mx::take(mx::flatten(input, stream), operand(&args.operands[0]), stream));
}

// Transposes `mapped` so every reduced axis in `axes` (ascending, per
// ReduceContract's own admitGeometry) moves last, in that same order, merged
// into one trailing axis of their product extent; every other axis keeps its
// relative order. That trailing axis then holds the reduced elements in the
// exact C order native's own nested reduction loop visits them in -- the one
// property both ARGMAX/ARGMIN's first-extreme tie-break and SUM/PROD's
// sequential fold (reduceKept below) need from this reshape.
mx::array mlxMergeReducedAxesTrailing(const mx::array& mapped, const std::vector<int>& axes,
                                      const mx::Stream& stream, mx::ShapeElem& positions) {
  std::vector<int> order;
  mx::Shape merged;
  std::vector<char> reduced(static_cast<size_t>(mapped.ndim()), 0);
  for (int axis : axes) reduced[static_cast<size_t>(axis)] = 1;
  for (int d = 0; d < static_cast<int>(mapped.ndim()); ++d) {
    if (reduced[static_cast<size_t>(d)]) continue;
    order.push_back(d);
    merged.push_back(mapped.shape(d));
  }
  positions = 1;
  for (int axis : axes) {
    order.push_back(axis);
    positions *= mapped.shape(axis);
  }
  merged.push_back(positions);
  return mx::reshape(mx::transpose(mapped, order, stream), merged, stream);
}

// This lane's policy of kernelspec::composeNanFirstPosition (NanFirstPosition.h holds the ADR-0182 contract): the MLX
// primitives on `stream`. MLX's argmax/argmin pick the lowest index on a tie, and their result on a row with a NaN is
// discarded by the composition, so the pick needs no mask.
struct MlxNanFirstPositionOps {
  using Value = mx::array;
  const mx::Stream& stream;
  bool holdsNan(const mx::array& flat) const {
    return kernelspec::reduceMonoidNanMaskApplies(mx::issubdtype(flat.dtype(), mx::floating));
  }
  mx::array isNan(const mx::array& flat) const { return mx::isnan(flat, stream); }
  mx::array maskForPick(const mx::array& flat, const mx::array&, bool) const { return flat; }
  mx::array pick(const mx::array& x, bool argmax) const {
    return argmax ? mx::argmax(x, -1, true, stream) : mx::argmin(x, -1, true, stream);
  }
  // The lowest true position: argmax of the 0/1 mask (MLX picks the lowest index on a tie).
  mx::array firstTrue(const mx::array& mask) const {
    return mx::argmax(mx::astype(mask, mx::int32, stream), -1, true, stream);
  }
  mx::array anyTrue(const mx::array& mask) const { return mx::any(mask, -1, true, stream); }
  mx::array where(const mx::array& cond, const mx::array& a, const mx::array& b) const {
    return mx::where(cond, a, b, stream);
  }
};

// The NaN-first extreme position of `flat` along its last axis, kept as size 1 (ADR-0182). The one place this lane
// decides a reduce position: ARGMAX/ARGMIN report it and MAX/MIN gather their value at it.
// `onKeys`: the row is a DOUBLE held as its pattern (`soft`: a uint64 array is not ordered like the numbers it holds), or
// the device's float comparisons flush subnormals (Metal): the position is then the first extreme of the row's ORDER KEY
// (kernelspec::monotoneKey over the integer bits, which no float environment reaches). Every NaN has the greatest key for
// MAX / ARGMAX and the least for MIN / ARGMIN, so the first extreme key IS the first NaN where there is one, and +0 and
// -0 share a key, so a zero tie takes the lowest position exactly as the float compare does. That path is decided
// before the shared composition because a DOUBLE pattern's storage (uint64) holds no NaN of its own.
mx::array mlxNanFirstPosition(const mx::array& flat, bool argmax, bool soft, bool onKeys, const mx::Stream& stream) {
  if (soft || onKeys) {
    const mx::array key = mlxsoft::orderKey(flat, soft, /*nanLeast=*/!argmax, stream);
    return argmax ? mx::argmax(key, -1, true, stream) : mx::argmin(key, -1, true, stream);
  }
  return kernelspec::composeNanFirstPosition(MlxNanFirstPositionOps{stream}, flat, argmax);
}

// The monoid over `axes` of a non-empty `mapped`, those axes kept as
// size 1. NaN-first (ADR-0182): the first NaN of a slice wins, with its exact
// bits; otherwise the strict extreme, lowest position on a tie. An index monoid
// takes the position in the C order of the reduced axes: they move last, in
// order, merge into one, and mlxNanFirstPosition picks the position there. MAX
// and MIN gather their value at that same position, so a value and the index a
// gradient routes through always agree.
// `soft`: `mapped` is the uint64 pattern array of a DOUBLE (MlxExprLane::softCompute) and folds through the soft binary64
// and the order key; `onKeys`: the device's float comparisons flush (MlxExprLane::comparesOnBits), so a float MAX / MIN /
// ARGMAX / ARGMIN decides on the order key whatever the float's width.
mx::array reduceKept(ReduceMonoid monoid, const mx::array& mapped, const std::vector<int>& axes,
                     const mx::Shape& keptShape, const mx::Stream& stream, bool soft, bool onKeys) {
  // NaN only exists for the floating storages this lane ever computes
  // in (float16 / bfloat16 / float32 / float64, or a DOUBLE held as its
  // pattern -- DOUBLE's exact compute, ADR-0141); an integer or BOOL `mapped`
  // has no NaN, and mx::max/mx::min
  // already reduce it in its own storage (the same way the SUM/PROD case
  // below's exact-accumulator branch calls mx::sum/mx::prod directly), so
  // reduce `mapped` directly for those: no float literal is mixed in, so no
  // promotion of an exact integer/BOOL MAX/MIN to float.
  const bool isFloatingCompute = soft || mapped.dtype() == mx::float16 || mapped.dtype() == mx::bfloat16 ||
                                 mapped.dtype() == mx::float32 || mapped.dtype() == mx::float64;
  // kernelspec::reduceMonoidNanMaskApplies is the one place every lane asks
  // "does this reduction's dtype have NaN to mask" -- MAX/MIN below already
  // asked it correctly (isFloatingCompute); ARGMAX/ARGMIN used to mask
  // unconditionally with a float +-inf identity, silently promoting an
  // integer `mapped` to float and losing exact int64 values above 2^24 (see
  // the shared function's own doc comment).
  const bool nanMaskApplies = kernelspec::reduceMonoidNanMaskApplies(isFloatingCompute);
  switch (monoid) {
    case ReduceMonoid::SUM:
    case ReduceMonoid::PROD: {
      // An exact (integer/BOOL) accumulator's SUM/PROD is associative
      // regardless of fold order (ReduceContract.h's
      // reduceMonoidAssociationSensitive), so mx::sum/mx::prod's own order
      // is fine. A floating accumulator is association-sensitive: fold it
      // through mlxMergeReducedAxesTrailing's C-order trailing axis, then the
      // ordered fold region (MlxKernelRegion.h) seeded with the monoid
      // identity -- one element at a time in index order, bit-identical to
      // native's declared sequential fold, signed zeros included, on MLX's CPU
      // backend and on a GPU alike. Native seeds the fold with the identity
      // (reduce_same.hpp startingValueInter: Sum 0, Prod 1), so +0 + -0.0 =
      // +0.0 and 1 * x = x quieted. This primitive only ever runs for the
      // TRIVIAL resolved order: a row whose order is not trivial (rms_norm/
      // l2_normalize/skip_rms_norm's row-block tiers, or a whole-array
      // REDUCE/LOSS_REDUCTION row large enough that native CPU threads it) is
      // EXPANDed through KernelTemplates.h's own expandedPass/
      // presentedChunkedPass instead (kernelspec::LaneExpandsOrderedReduce on
      // this lane's MlxExprLane), never through a lane-local copy of that fold
      // order here. Never mx::sum/mx::prod's own (unspecified, generally
      // tree-shaped) order.
      if (!isFloatingCompute)
        return monoid == ReduceMonoid::SUM ? mx::sum(mapped, axes, true, stream)
                                           : mx::prod(mapped, axes, true, stream);
      mx::ShapeElem positions = 1;
      const mx::array flat = mlxMergeReducedAxesTrailing(mapped, axes, stream, positions);
      return mx::reshape(mlxregion::orderedFold(monoid, flat, /*seeded=*/true, stream, soft), keptShape, stream);
    }
    case ReduceMonoid::MAX:
    case ReduceMonoid::MIN: {
      // Integer/BOOL storage has no NaN: the direct max/min stays (no promotion, exact).
      if (!nanMaskApplies)
        return monoid == ReduceMonoid::MAX ? mx::max(mapped, axes, true, stream) : mx::min(mapped, axes, true, stream);
      // NaN-first (ADR-0182): the value is the element AT the NaN-first position, so its bits (NaN payload, sign,
      // the sign of a zero) come back untouched and no -inf/+inf literal exists to promote or to mask with.
      mx::ShapeElem positions = 1;
      const mx::array flat = mlxMergeReducedAxesTrailing(mapped, axes, stream, positions);
      const mx::array position = mlxNanFirstPosition(flat, monoid == ReduceMonoid::MAX, soft, onKeys, stream);
      return mx::reshape(mx::take_along_axis(flat, position, -1, stream), keptShape, stream);
    }
    case ReduceMonoid::ARGMAX:
    case ReduceMonoid::ARGMIN: {
      // This native mx::argmax/argmin call below realizes the
      // ExprOp::REDUCE_POSITION semantic directly (its own result IS the
      // winning position), never through an ExprGraph node walk at all --
      // this lane presents its data whole and never builds the
      // comparison-loop composition other lanes' indexKeep does. That is a
      // direct emission of the primitive, not a rewrite through some other
      // composition, so it is witnessed unexpanded (false), matching
      // emittedPass's native-branch REDUCE tag rather than indexKeep's own
      // composed (true) one.
      kernelspec::noteEmittedExprOp(kernelspec::ExprOp::REDUCE_POSITION, false);
      mx::ShapeElem positions = 1;
      const mx::array flat = mlxMergeReducedAxesTrailing(mapped, axes, stream, positions);
      const bool argmax = monoid == ReduceMonoid::ARGMAX;
      // Raw arg primitive only, for a dtype with no NaN to mask: MLX's own
      // argmax/argmin already picks the first (lowest-index) occurrence of
      // the extreme value on a tie, in the array's own exact storage type --
      // no float identity, no promotion, exact for every int64 value.
      // MLX's argmax/argmin answer uint32; the typed plan holds REDUCE_POSITION as INT64 (ADR-0161) and every
      // consumer (the output NARROW included) reads it declared from INT64. The position is held in that type: a
      // non-negative count below 2^32 is the same integer in int64, and a conversion that reinterprets the source
      // at its declared width (the round-to-odd integer->BFLOAT16 path's bitcast) then reads 8-byte elements.
      const auto heldPosition = [&](const mx::array& position) {
        return mx::reshape(mx::astype(position, mx::int64, stream), keptShape, stream);
      };
      if (!nanMaskApplies)
        return heldPosition(argmax ? mx::argmax(flat, -1, true, stream) : mx::argmin(flat, -1, true, stream));
      return heldPosition(mlxNanFirstPosition(flat, argmax, soft, onKeys, stream));
    }
  }
  THROW_EXCEPTION("MlxKernelExprLane: unknown reduction monoid");
  return mapped;
}

// MOMENTS (ReduceMonoid::MOMENTS): native's SummaryStatsReduce online Welford fold of the reduced axes, which move last in
// their own order and merge into one (mlxMergeReducedAxesTrailing: the exact C order native's nested loop visits them in),
// folded one element at a time by the ordered region (mlxregion::orderedMoments) -- a device kernel on a GPU stream, an
// unrolled step graph on a short extent, a host scan on MLX's CPU backend, each rounding every operation to nearest as
// native does. The three coupled slots (n, mean, M2) come back in ReduceContract.h's slot order, each kept as size 1. The
// template presents the pass in its DOUBLE accumulator (the accumulator region rebinds this lane to it): float64 where the
// device has f64, the uint64 pattern of the binary64 where it has none, folded by the soft binary64 -- a MOMENTS pass of
// any other array is a defect, never converted here.
std::vector<MlxExprLane::Value> reduceMoments(const MlxExprLane& lane, const mx::array& mapped,
                                              const std::vector<int>& axes, const mx::Shape& keptShape,
                                              const mx::Stream& stream) {
  const bool soft = lane.softCompute;
  if (mapped.dtype() != (soft ? mx::uint64 : mx::float64))
    THROW_EXCEPTION("MlxKernelExprLane: a MOMENTS pass folds a DOUBLE accumulator, which this lane holds as float64 (a device "
                    "with f64) or as its uint64 binary64 pattern (a device without)");
  mx::ShapeElem positions = 1;
  const mx::array flat = mlxMergeReducedAxesTrailing(mapped, axes, stream, positions);
  std::vector<MlxExprLane::Value> slots;
  for (const mx::array& slot : mlxregion::orderedMoments(flat, soft, stream))
    slots.push_back(mx::reshape(slot, keptShape, stream));
  return slots;
}

// ── INC-831c: a pass folded whole in a non-trivial host order ──────────────
//
// kernelspec::LaneFoldsOrderedWhole: runPasses hands this lane each slot of a pass whose dispatcher-resolved order is
// not the trivial sequential one, and the lane folds it in that order's exact association in a number of MLX nodes
// independent of the extent and of the chunk count -- never presentedChunkedPass's / expandedPass's one node per element
// (about 30 KB of MLX graph each: a 2^20-element reduce reached 30+ GB in the admission probe). A HOST_CHUNKS lane
// receives two non-trivial orders (KernelLaneTables.h: nativeCpuReduceOrder, nativeCpuLossOrder, nativeCpuNormOrder,
// nativeNormParamOrder): the contiguous chunks {1, 1, 1, chunks} and a row kernel's lane tree {lanes, group, 1, 0}.
// Neither sets blocks.

// x[..., from:to) along the last axis.
mx::array mlxLastAxisRange(const mx::array& x, LongType from, LongType to, const mx::Stream& stream) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start.back() = static_cast<mx::ShapeElem>(from);
  stop.back() = static_cast<mx::ShapeElem>(to);
  return mx::slice(x, start, stop, stream);
}

// `head` ([..., 1], a slot's fold start) in front of every row of `rows` along the last axis: one row of the same lead
// ([..., n]) or a block of rows ([..., k, n]), which takes the start once per row.
mx::array mlxPrependStart(const mx::array& head, const mx::array& rows, const mx::Stream& stream) {
  mx::Shape target = rows.shape();
  target.back() = 1;
  const mx::array lifted = rows.ndim() > head.ndim() ? mx::expand_dims(head, -2, stream) : head;
  return mx::concatenate({mx::broadcast_to(lifted, target, stream), rows}, -1, stream);
}

// The sequential fold of every row of `rows` ([..., n], n >= 1) along its last axis from its first element -- where the
// caller puts the slot's start -- kept as [..., 1]: the central step (reduceStepOf) applied one element at a time.
//   SUM / PROD: the unseeded ordered region fold.
//   MAX / MIN: the step keeps the accumulator on a tie (a strict compare), so the fold is the row's first extreme,
//   reduceKept's pick; a NaN-first pass (ADR-0182) also stops at the first NaN, as reduceKept does. Any other MAX / MIN
//   updates as sdMax / sdMin(m, acc), where a NaN element never beats the accumulator: it acts exactly as the start
//   would, which never beats it either (the accumulator starts there and moves only to an element that strictly beats
//   it), so it is replaced by the start and the first extreme of the rest is the fold. A NaN start is the first NaN and
//   stays, as sdMax keeps it.
mx::array mlxFoldFromFirst(ReduceMonoid monoid, bool nanFirst, const mx::array& rows, const mx::Stream& stream,
                           bool soft, bool onKeys) {
  if (monoid == ReduceMonoid::SUM || monoid == ReduceMonoid::PROD)
    return mlxregion::orderedFold(monoid, rows, /*seeded=*/false, stream, soft);
  if (monoid != ReduceMonoid::MAX && monoid != ReduceMonoid::MIN)
    THROW_EXCEPTION("MlxKernelExprLane: a slot folded whole is SUM, PROD, MAX or MIN");
  const int last = static_cast<int>(rows.ndim()) - 1;
  mx::Shape kept = rows.shape();
  kept.back() = 1;
  const bool floating = soft || rows.dtype() == mx::float16 || rows.dtype() == mx::bfloat16 ||
                        rows.dtype() == mx::float32 || rows.dtype() == mx::float64;
  if (nanFirst || !floating) return reduceKept(monoid, rows, {last}, kept, stream, soft, onKeys);
  const mx::array head = mx::broadcast_to(mlxLastAxisRange(rows, 0, 1, stream), rows.shape(), stream);
  const mx::array isNan = soft ? softCompareOp(ExprOp::CMP_NE, rows, rows, stream) : mx::isnan(rows, stream);
  return reduceKept(monoid, mx::where(isNan, head, rows, stream), {last}, kept, stream, soft, onKeys);
}

// chunkedFold's association for a SUM / PROD slot: chunk t of `chunks` is ThreadsHelper::threadRange(0, count, 1, t,
// chunks)'s [from, to) -- every chunk but the last takes count / chunks positions, the last the remainder as well --
// folded from the start, then the partials merged LEFT TO RIGHT from the first (chunkedFold's foldMerge chain, native's
// `intermediate[0] = merge(intermediate[0], intermediate[e])`). The equal chunks are the rows of one reshape, so the node
// count depends on neither the extent nor the chunk count (a norm parameter gradient's, ceil(rows / 64), has no cap).
// A MAX / MIN slot needs none of this (foldOrderedWhole): each chunk's fold from the start is its first extreme, the
// start included, and the merge keeps the lower partial -- the earlier positions -- on a tie and the first NaN, so the
// chunks together fold exactly as the one sequential fold from the start.
mx::array mlxChunkedFold(ReduceMonoid monoid, const mx::array& start, const mx::array& x, LongType chunks,
                         const mx::Stream& stream, bool soft) {
  const LongType count = x.shape().back();
  const LongType per = count / chunks;
  mx::Shape partialsShape(x.shape().begin(), x.shape().end() - 1);
  partialsShape.push_back(static_cast<mx::ShapeElem>(chunks - 1));
  std::vector<mx::array> partials;
  if (per > 0) {
    mx::Shape blocks = partialsShape;
    blocks.push_back(static_cast<mx::ShapeElem>(per));
    const mx::array body = mx::reshape(mlxLastAxisRange(x, 0, (chunks - 1) * per, stream), blocks, stream);
    partials.push_back(mx::reshape(
        mlxregion::orderedFold(monoid, mlxPrependStart(start, body, stream), /*seeded=*/false, stream, soft),
        partialsShape, stream));
  } else {
    // Fewer positions than chunks: every chunk but the last is empty and holds the start.
    partials.push_back(mx::broadcast_to(start, partialsShape, stream));
  }
  const mx::array tail = mlxLastAxisRange(x, (chunks - 1) * per, count, stream);
  partials.push_back(
      mlxregion::orderedFold(monoid, mlxPrependStart(start, tail, stream), /*seeded=*/false, stream, soft));
  return mlxregion::orderedFold(monoid, mx::concatenate(partials, -1, stream), /*seeded=*/false, stream, soft);
}

// expandedPass's lane tree for one slot: lane j of W folds positions j, j + W, ... below the count, in order, from the
// start (foldStart / foldStep / foldKeep), and foldTrees then merges the W partials. With full = count / W and
// rest = count % W, lanes [0, rest) fold full + 1 positions and lanes [rest, W) fold full: two blocks of one reshape,
// [..., lanes, n] with each lane's positions along its row in order.
struct MlxLaneBlocks {
  std::optional<mx::array> longer;   // lanes [0, rest): [..., rest, full + 1]
  std::optional<mx::array> shorter;  // lanes [rest, W) when full > 0: [..., W - rest, full]
  LongType rest = 0;
};

MlxLaneBlocks mlxLaneBlocks(const mx::array& x, LongType width, const mx::Stream& stream) {
  MlxLaneBlocks blocks;
  const LongType count = x.shape().back();
  const LongType full = count / width;
  blocks.rest = count % width;
  const mx::Shape lead(x.shape().begin(), x.shape().end() - 1);
  // [..., full, W]: row k holds positions kW .. kW + W - 1, lane j's in column j.
  std::optional<mx::array> grid;
  if (full > 0) {
    mx::Shape shape = lead;
    shape.push_back(static_cast<mx::ShapeElem>(full));
    shape.push_back(static_cast<mx::ShapeElem>(width));
    grid = mx::reshape(mlxLastAxisRange(x, 0, full * width, stream), shape, stream);
  }
  if (blocks.rest > 0) {
    mx::Shape shape = lead;
    shape.push_back(1);
    shape.push_back(static_cast<mx::ShapeElem>(blocks.rest));
    const mx::array partialRow = mx::reshape(mlxLastAxisRange(x, full * width, count, stream), shape, stream);
    const mx::array rows =
        grid ? mx::concatenate({mlxLastAxisRange(*grid, 0, blocks.rest, stream), partialRow}, -2, stream) : partialRow;
    blocks.longer = mx::swapaxes(rows, -2, -1, stream);
  }
  if (grid && blocks.rest < width)
    blocks.shorter = mx::swapaxes(mlxLastAxisRange(*grid, blocks.rest, width, stream), -2, -1, stream);
  return blocks;
}

// Every lane's partial of one SUM / PROD / MAX / MIN slot, lead + [W]. A lane with no position keeps the start.
mx::array mlxLaneFold(ReduceMonoid monoid, bool nanFirst, const mx::array& start, const mx::array& x, LongType width,
                      const mx::Stream& stream, bool soft, bool onKeys) {
  const MlxLaneBlocks blocks = mlxLaneBlocks(x, width, stream);
  const mx::Shape lead(x.shape().begin(), x.shape().end() - 1);
  const auto lanes = [&lead](LongType n) {
    mx::Shape shape = lead;
    shape.push_back(static_cast<mx::ShapeElem>(n));
    return shape;
  };
  const auto fold = [&](const mx::array& rows, LongType n) {
    return mx::reshape(mlxFoldFromFirst(monoid, nanFirst, mlxPrependStart(start, rows, stream), stream, soft, onKeys),
                       lanes(n), stream);
  };
  std::vector<mx::array> parts;
  if (blocks.longer) parts.push_back(fold(*blocks.longer, blocks.rest));
  if (blocks.rest < width) {
    const LongType n = width - blocks.rest;
    parts.push_back(blocks.shorter ? fold(*blocks.shorter, n) : mx::broadcast_to(start, lanes(n), stream));
  }
  return parts.size() == 1 ? parts.front() : mx::concatenate(parts, -1, stream);
}

// Every lane's (n, mean, M2) of a MOMENTS pass, each lead + [W]: the ordered Welford fold of each lane's positions from
// the zero state (mlxregion::orderedMoments: SummaryStatsData::initialize()'s n = mean = M2 = 0); a lane with no position
// keeps that state.
std::vector<mx::array> mlxLaneMoments(const mx::array& x, LongType width, const mx::Stream& stream, bool soft) {
  const MlxLaneBlocks blocks = mlxLaneBlocks(x, width, stream);
  const mx::Shape lead(x.shape().begin(), x.shape().end() - 1);
  const auto lanes = [&lead](LongType n) {
    mx::Shape shape = lead;
    shape.push_back(static_cast<mx::ShapeElem>(n));
    return shape;
  };
  std::vector<std::vector<mx::array>> parts(3);
  const auto fold = [&](const mx::array& rows, LongType n) {
    const std::vector<mx::array> slots = mlxregion::orderedMoments(rows, soft, stream);
    if (slots.size() != parts.size()) THROW_EXCEPTION("MlxKernelExprLane: a MOMENTS fold returns (n, mean, M2)");
    for (size_t s = 0; s < parts.size(); ++s) parts[s].push_back(mx::reshape(slots[s], lanes(n), stream));
  };
  if (blocks.longer) fold(*blocks.longer, blocks.rest);
  if (blocks.rest < width) {
    const LongType n = width - blocks.rest;
    if (blocks.shorter) {
      fold(*blocks.shorter, n);
    } else {
      for (std::vector<mx::array>& slot : parts) slot.push_back(mx::zeros(lanes(n), x.dtype(), stream));
    }
  }
  std::vector<mx::array> moments;
  for (std::vector<mx::array>& slot : parts)
    moments.push_back(slot.size() == 1 ? slot.front() : mx::concatenate(slot, -1, stream));
  return moments;
}

bool MlxExprLane::canFoldOrderedWhole(const kernelspec::ReducePass& pass, const kernelspec::ReduceOrder& order) const {
  // One host order: the contiguous chunks or a lane tree, never both, never a device grid.
  const bool chunked = order.chunks > 1 && order.lanes <= 1;
  const bool laneTree = order.lanes > 1 && order.chunks <= 1;
  if (order.blocks > 1 || chunked == laneTree) return false;
  // A first-extreme index pass never arrives here in a non-trivial order (dispatchFoldOrder gives its program the trivial
  // order on this lane, LaneTableTraits::foldsOrderFreeIndexWhole). Any other index pass, or a position carrier, is
  // admitted in a non-trivial order only with POSITIONS (admitPasses), which this lane rejects: neither is folded here.
  if (kernelspec::reduceMonoidIsIndex(pass.monoid) || pass.needsReducePosition) return false;
  if (pass.monoid == ReduceMonoid::MOMENTS) {
    // The coupled (n, mean, M2) from SummaryStatsData's zero state. A MOMENTS pass never folds in host chunks
    // (KernelTemplates.h passFoldOrder drops them to the serial order).
    if (!laneTree || pass.start != 0.0 || pass.extras.size() != 2) return false;
    for (const kernelspec::ReduceExtra& extra : pass.extras)
      if (extra.monoid != ReduceMonoid::MOMENTS || extra.start != 0.0) return false;
    return true;
  }
  // Every other slot folds apart from the others (its step reads only its own accumulator). ONLINE_SOFTMAX couples
  // (max, mass) and keeps the central fold.
  const auto independent = [](ReduceMonoid monoid) {
    return monoid == ReduceMonoid::SUM || monoid == ReduceMonoid::PROD || monoid == ReduceMonoid::MAX ||
           monoid == ReduceMonoid::MIN;
  };
  if (!independent(pass.monoid)) return false;
  for (const kernelspec::ReduceExtra& extra : pass.extras)
    if (!independent(extra.monoid)) return false;
  return true;
}

std::vector<MlxExprLane::Value> MlxExprLane::foldOrderedWhole(ReduceMonoid monoid, bool nanFirst, const Value* start,
                                                              const Value& mapped, const std::vector<LongType>& shape,
                                                              LongType count, const kernelspec::ReduceOrder& order) const {
  if (shape.empty()) THROW_EXCEPTION("MlxKernelExprLane: foldOrderedWhole needs a reduced axis");
  if (count <= 0 || count > shape.back())
    THROW_EXCEPTION("MlxKernelExprLane: foldOrderedWhole folds between one position and the presented extent");
  const auto& stream = executionStream.value();
  const bool soft = softCompute;
  // The positions the fold reads: [0, count) of the reduced axis. A presented pad past the count is never folded.
  const mx::array x = mlxLastAxisRange(mapped.value(), 0, count, stream);
  const LongType width = std::min<LongType>(order.lanes, shape.back());
  if (monoid == ReduceMonoid::MOMENTS) {
    if (order.lanes <= 1) THROW_EXCEPTION("MlxKernelExprLane: a MOMENTS pass folds whole only in a lane tree");
    if (x.dtype() != (soft ? mx::uint64 : mx::float64))
      THROW_EXCEPTION("MlxKernelExprLane: a MOMENTS pass folds a DOUBLE accumulator, which this lane holds as float64 (a "
                      "device with f64) or as its uint64 binary64 pattern (a device without)");
    std::vector<Value> slots;
    for (mx::array& slot : mlxLaneMoments(x, width, stream, soft)) slots.push_back(Value(std::move(slot)));
    return slots;
  }
  if (start == nullptr) THROW_EXCEPTION("MlxKernelExprLane: a value slot folds from its start");
  const mx::array& first = start->value();
  if (first.dtype() != x.dtype())
    THROW_EXCEPTION("MlxKernelExprLane: a slot's start and its mapped elements are of different types");
  if (order.lanes > 1) return {Value(mlxLaneFold(monoid, nanFirst, first, x, width, stream, soft, comparesOnBits))};
  if (monoid == ReduceMonoid::MAX || monoid == ReduceMonoid::MIN)
    return {Value(mlxFoldFromFirst(monoid, nanFirst, mlxPrependStart(first, x, stream), stream, soft, comparesOnBits))};
  return {Value(mlxChunkedFold(monoid, first, x, order.chunks, stream, soft))};
}

// The template reduces only a non-empty operand: an empty slice is the pass's
// start, which it FILLs itself.
std::vector<MlxExprLane::Value> tokenReduce(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  const mx::array& value = operand(&args.operands[0]);
  mx::Shape kept = value.shape();
  for (int axis : args.axes) kept[static_cast<size_t>(axis)] = 1;
  if (args.monoid == ReduceMonoid::MOMENTS) return reduceMoments(lane, value, args.axes, kept, stream);
  return tokenValue(reduceKept(args.monoid, value, args.axes, kept, stream, lane.softCompute, lane.comparesOnBits));
}

// MLX's own K-contraction over the two operands CONTRACT presents. axes =
// {left K, right K}, each counted from the operand's end. The left operand's
// K axis is always -1 ([..., M, K]), which mx::matmul already contracts. The
// right operand's K axis is -2 for the canonical [..., K, N] layout, which
// mx::matmul also contracts without help, or -1 for a K-last [..., N, K] tile
// (a streamed round's), which this statement swaps into [..., K, N] first.
// `type` is the right operand's storage type; mx::matmul already runs in the
// lane's compute type, so this statement does not need it.
std::vector<MlxExprLane::Value> tokenContract(MlxExprLane& lane, const MlxTokenArgs& args) {
  const auto& stream = lane.executionStream.value();
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -2 && args.axes[1] != -1))
    THROW_EXCEPTION("MlxKernelExprLane: CONTRACT presented an axis pair this lane does not express");
  const mx::array& left = operand(&args.operands[0]);
  const mx::array& rightOperand = operand(&args.operands[1]);
  const mx::array right = args.axes[1] == -1 ? mx::swapaxes(rightOperand, -2, -1, stream) : rightOperand;
  return tokenValue(mx::matmul(left, right, stream));
}

const kernelspec::TensorLaneTable<MlxExprLane>& mlxTensorTable() {
  static const kernelspec::TensorLaneTable<MlxExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<MlxExprLane> lane;
    lane.emit(TensorOp::WIDEN, tokenWiden)
        .emit(TensorOp::NARROW, tokenNarrow)
        .emit(TensorOp::FILL, tokenFill)
        .emit(TensorOp::BROADCAST, tokenBroadcast)
        .emit(TensorOp::RESHAPE, tokenReshape)
        .emit(TensorOp::HALVES, tokenHalves)
        // READ / OFFSET / BELOW are the template's expansions over MLX's
        // transpose, flatten/slice and arange (KernelTemplates.h).
        .expand(TensorOp::BELOW)
        .expand(TensorOp::READ)
        .expand(TensorOp::OFFSET)
        // TREE_FOLD / GATHER_ROW / CLASS_POSITION (the whole-space row-statistics norm tokens, U26 unit 2) are the
        // template's compositions (KernelTemplates.h treeFoldOf / gatherRowOf / classPositionOf) over MLX's pad,
        // reshape, split, broadcast_to, where and arange, the merges and the slot pick through this lane's own
        // expression walks.
        .expand(TensorOp::TREE_FOLD)
        .expand(TensorOp::GATHER_ROW)
        .expand(TensorOp::CLASS_POSITION)
        .emit(TensorOp::PERMUTE, tokenPermute)
        .emit(TensorOp::PREFIX, tokenPrefix)
        .emit(TensorOp::IOTA, tokenIota)
        // PAD: the last-axis extension an expanded REDUCE presents a short slice at the next power of two
        // through (kernel_templates::admitGeometry / runPasses), with mx::pad.
        .emit(TensorOp::PAD, tokenPad)
        .emit(TensorOp::SELECT, tokenSelect)
        .emit(TensorOp::REDUCE, tokenReduce)
        .emit(TensorOp::CONTRACT, tokenContract)
        // tokenContract's mx::matmul contracts in the lane's compute type, and the dispatcher reads this table's
        // covered types for the CONTRACT token's operands and accumulator (never a lane rule). FLOAT32 contracts on
        // every MLX device. DOUBLE contracts in float64 where the device computes it natively: MLX's CPU matmul
        // dispatches float64 (mlx/dtype_utils.h's MLX_INTERNAL_DTYPE_SWITCH_FLOATS) to cblas_dgemm
        // (mlx/backend/cpu/gemms/cblas.cpp). Which device takes which type is that device's matrixUnitTypes
        // (applyMlxDeviceFacts / applyHostCpuDeviceFacts): MLX's CPU backend lists DOUBLE, and its GPU backends,
        // whose DOUBLE is the soft binary64's uint64 pattern, do not, so contractExpandsFor EXPANDs a DOUBLE tuple
        // there (a whole-space lane's native supply). Only the (DOUBLE, DOUBLE, DOUBLE) tuple is declared: mx::matmul
        // of two FLOAT32 operands computes in float32, so a FLOAT32-operand tuple with a DOUBLE accumulator is not
        // something this statement computes. MATRIX_UNIT: every registered MLX profile names its matmul types.
        .covers(TensorOp::CONTRACT, {DataType::FLOAT32, DataType::DOUBLE})
        .contracts({kernelspec::denseContractSignature(DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32),
                    kernelspec::denseContractSignature(DataType::DOUBLE, DataType::DOUBLE, DataType::DOUBLE)})
        .require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT)
        .emit(TensorOp::TAKE, tokenTake)
        // LOOP: tokenLoop above runs `bound` rounds of `body`, `bound` a
        // plan-compile-time constant -- RandomStageHooks.h's repeat() (the
        // GAMMA/POISSON bounded attempt loop) and CarriedStageHooks.h's
        // loop() (the RECURRENT_SCAN/scan family) both require it the same
        // way OpenVINO and Triton already do. Must be emitted before
        // presentsWholeTensors() below: that call only classifies tokens
        // still UNASSIGNED (KernelTemplates.h's classifyPresentation), and
        // LOOP is one of the four (CHUNK/POSITIONS/LOOP/PRECEDES) it would
        // otherwise auto-reject; assigning it again afterward would then
        // throw "tensor lane assigns LOOP twice" (KernelTemplates.h's
        // TensorLaneTable::assign).
        .emit(TensorOp::LOOP, tokenLoop)
        // WHEN: tokenWhen above runs `body` unconditionally and masks its
        // result with mx::where, the same value-level technique this lane
        // already uses for BOUNDED_LOOP's per-iteration freeze -- MLX has no
        // run-time branch, but WHEN's own contract never requires skipping
        // the computation, only producing its value.
        .emit(TensorOp::WHEN, tokenWhen)
        // The whole-space row-statistics lowering (emitNorm's flag-admitted branch) runs over the three expanded
        // tokens above, so the lane declares it implemented. A windowed normalization also needs WINDOW, which has
        // no composition: lrn / lrn_bp stay declined, by the typed token rejection that names WINDOW.
        .wholeSpaceNormReady()
        .presentsWholeTensors();
    // MOMENTS (variance / standard deviation, SummaryStats*, layer_norm_bp's statistics): reduceMoments above folds the
    // coupled (n, mean, M2) of native's online Welford in DOUBLE -- float64, or the soft binary64 on a device with no f64 --
    // so the lane covers MOMENTS over a DOUBLE accumulator, which the pass's accumulator region binds.
    lane.coversMonoid(kernelspec::ReduceMonoid::MOMENTS, {DataType::DOUBLE});
    // A float MAX / MIN / ARGMAX / ARGMIN decides on the integer order key wherever the device's float comparisons are not
    // IEEE-exact (reduceKept's onKeys, MlxExprLane::comparesOnBits), and a DOUBLE held as its pattern always does: no float
    // compare runs, so Metal's subnormal flushing reaches none of them.
    lane.comparesFloatFoldsOnBits();
    // A floating SUM/PROD is IMPLEMENTED on every MLX device in native order
    // (NATIVE_ORDER, ADR-0180), so this table declares no library fold order: reduceKept's SUM/PROD case
    // above folds a floating accumulator through mlxMergeReducedAxesTrailing
    // and the ordered fold region (MlxKernelRegion.h), the native-matching
    // kReduceSequentialFoldPolicy fold -- one element at a time -- on MLX's CPU
    // backend (mlx/backend/cpu/scan.cpp), as one MLX node per step for a short
    // extent, and as one device thread per slice on Metal and MLX's CUDA
    // backend, whose own scans regroup the line (see the REDUCE token comment
    // above). admitPasses's legality(REDUCE, monoid, accumulator) therefore
    // has nothing to decline for a floating SUM/PROD: a plain reduce_sum/
    // reduce_prod row whose resolved order is trivial reaches this EMIT path
    // (reduceKept's SUM/PROD case); one that is not (a row-block
    // normalization, or a whole-array row large enough that native CPU
    // threads it) is EXPANDed through KernelTemplates.h's own expandedPass/
    // presentedChunkedPass instead (kernelspec::LaneExpandsOrderedReduce,
    // below) -- neither is a CPU-island native supplier, on any device.
    // reduceKept's own doc comment above: mx::argmax/argmin pick the first
    // (lowest-index) extreme on a tie -- exactly ARGMAX/ARGMIN's own tie
    // rule (ReduceContract.h's IndexPick), and nothing else; that limitation
    // stands, unchanged, for ARGMAX/ARGMIN themselves. FIRST_MATCH/LAST_MATCH
    // no longer reach ARGMAX/ARGMIN's tie-break at all (ReduceContract.cpp's
    // matchPositionProgram folds them as plain MIN/MAX passes over a mapped
    // REDUCE_POSITION instead, admitted the same way any other MIN/MAX
    // reduction is), so there is no first-extreme limitation left to declare
    // a supplyMonoid reason for here.
    // The LOOP/WHEN carry-type rule's (KernelTemplates.h's
    // TensorLaneTable::apply/carryTypedBody) lane-generic read of a carried
    // slot's declared or produced type: this lane's own exprValueType.
    lane.declareValueType(
        +[](const MlxExprLane& l, const MlxExprLane::Value& value) -> DataType { return l.exprValueType(value); });
    lane.seal(kernelspec::kEngineMlx);
    return lane;
  }();
  return table;
}

// Track B (whole-lane per-position design §3.2, ADR-0159): TRANSLATE-route ORDER/1 registrations
// for the sort family MLX implements natively -- mx::sort/mx::argsort/mx::take_along_axis/mx::flip
// (mlx/ops.h). One row per (storage type this backend actually holds) x (paired, tad): sortRegionMapping
// itself constrains order_kind, so FULL_SORT/TAD_SORT/PAIR_SORT/PAIR_TAD_SORT each need their own row,
// exactly as a DELEGATE vendor would register one row per variant it implements (OrderRegionMapping.h).
// TOP_K / IN_TOP_K register as well (topkRegionMapping / inTopKRegionMapping, one TOP_K row per index dtype the
// op allows). They are not mx::topk, which returns only the values and documents no index pairing: they are the
// pair sort's own ranking -- helpers/top_k.h topKRanksBefore, "value descending, NaN above every value, a tie to the
// LOWER index" -- taken to its first k positions. A call's values, its indices and in_top_k's membership all read
// ONE index array (descendingRankOrder below), so they cannot disagree on a tie.
std::vector<kernelspec::ProgramApiMapping> mlxOrderApiMappings() {
  std::vector<kernelspec::ProgramApiMapping> mappings;
  for (int k = 1; k < kernelspec::kElementKindCount; ++k) {
    const DataType type = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(k));
    if (!kernelspec::mlxStorageElements().mapped(type)) continue;
    for (bool paired : {false, true})
      for (bool tad : {false, true})
        mappings.push_back(kernelspec::sortRegionMapping("mlx.core", paired ? "sort_pair" : "sort", 1, type, paired,
                                                          tad, kernelspec::ProgramRoute::TRANSLATE));
    for (DataType indexType : {DataType::INT32, DataType::INT64})
      mappings.push_back(kernelspec::topkRegionMapping("mlx.core", "top_k", 1, type, indexType,
                                                        kernelspec::ProgramRoute::TRANSLATE));
    mappings.push_back(kernelspec::inTopKRegionMapping("mlx.core", "in_top_k", 1, type,
                                                        kernelspec::ProgramRoute::TRANSLATE));
  }
  return mappings;
}

// helpers/top_k.h topKRanksBefore's order -- value descending, NaN above every value, a tie to the LOWER index -- as
// the index array that ranks `key` along `axis`. MLX sorts NaN last, so a stable ascending argsort of the REVERSED
// line ranks NaN first and keeps tied keys in reversed-original order; reversing that ranking and mapping each
// reversed position p back to (n - 1) - p restores ascending original index among ties, for NaN against NaN as well
// (legacySortComesBefore states the same descending policy). A plain flip of an ascending argsort would reverse ties.
mx::array descendingRankOrder(const mx::array& key, int axis, const mx::Stream& stream) {
  const mx::array reversedOrder = mx::argsort(mx::flip(key, axis, stream), axis, stream);
  const int last = static_cast<int>(key.shape(axis)) - 1;
  return mx::subtract(mx::array(last, reversedOrder.dtype()), mx::flip(reversedOrder, axis, stream), stream);
}

// The first `count` positions of `order` along `axis`.
mx::array leadingPositions(const mx::array& order, int axis, int count, const mx::Stream& stream) {
  mx::Shape start(order.ndim(), 0);
  mx::Shape stop = order.shape();
  stop[static_cast<size_t>(axis)] = static_cast<mx::ShapeElem>(count);
  return mx::slice(order, start, stop, stream);
}

// top_k (values, indices) and in_top_k (membership), helpers/top_k.h's contract: the k highest-ranked elements of
// each row along the LAST axis; sorted = true emits them in rank order, sorted = false the SAME selected set in
// ascending index order; in_top_k is true iff the target is in [0, width), k > 0 and fewer than k elements rank
// before (pred[r, t], t) -- exactly "t is among top_k(pred[r], k)'s indices", so an out-of-range or negative target
// matches no position and reads false.
std::vector<MlxExprLane::Value> emitMlxTopKRegion(const mx::Stream& stream, const kernelspec::ResolvedProgramCall& call,
                                                   const kernelspec::OrderRegion& region,
                                                   const std::vector<MlxExprLane::Value>& operands, bool soft) {
  const mx::array& key = operands.at(static_cast<size_t>(region.dataInput)).value();
  // `soft`: the keys are the uint64 patterns of DOUBLEs, which rank by their IEEE order key (NaN the greatest), never by the
  // unsigned word; the values the call returns are the patterns themselves, gathered at the ranked positions.
  const mx::array rank = soft ? mlxsoft::orderKey(key, true, false, stream) : key;
  std::vector<MlxExprLane::Value> results;
  if (region.kind == kernelspec::OrderKind::TOP_K) {
    if (key.ndim() < 1) THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 TOP_K input must have rank >= 1");
    const int axis = static_cast<int>(key.ndim()) - 1;
    const int width = static_cast<int>(key.shape(axis));
    if (region.k < 1 || region.k > width)
      THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 TOP_K k must be in [1, input.sizeAt(-1)]");
    mx::array top = leadingPositions(descendingRankOrder(rank, axis, stream), axis, region.k, stream);
    if (!region.sorted) top = mx::sort(top, axis, stream);
    results.emplace_back(mx::take_along_axis(key, top, axis, stream));
    results.emplace_back(mx::astype(top, tokenStorage(call.results.at(1).type), stream));
    return results;
  }
  if (key.ndim() != 2) THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 IN_TOP_K predictions must have rank 2");
  const mx::array& target = operands.at(static_cast<size_t>(region.targetInput)).value();
  const int rows = static_cast<int>(key.shape(0));
  const int width = static_cast<int>(key.shape(1));
  const int kept = std::min(std::max(region.k, 0), width);
  if (kept == 0) {
    results.emplace_back(mx::zeros(mx::Shape{rows}, mx::bool_, stream));
    return results;
  }
  const mx::array top =
      mx::astype(leadingPositions(descendingRankOrder(rank, 1, stream), 1, kept, stream), mx::int64, stream);
  const mx::array wanted = mx::reshape(mx::astype(target, mx::int64, stream), mx::Shape{rows, 1}, stream);
  results.emplace_back(mx::any(mx::equal(top, wanted, stream), 1, false, stream));
  return results;
}

// Builds the sort family's one native IR subgraph for a resolved ORDER/1 TRANSLATE call
// (kernelspec::decodeOrderRegion decodes the same attributes projectOrderRegion/dispatchProgramMetadata
// wrote, never a local re-parse). FULL_SORT/PAIR_SORT sort "the whole flattened line" (OrderRegionMapping.h)
// by reshaping to 1-D, sorting axis 0, then reshaping back -- legacy_sort's own DECLARE_SHAPE_FN keeps the
// input shape, it does not return a flattened result. TAD_SORT/PAIR_TAD_SORT sort along region.axes
// directly when it names exactly one axis (mx::sort/argsort's own axis form already preserves shape).
// Over more than one axis native sorts each TAD as one line in the TAD's own C order over the sorted dims,
// ascending (OrderTemplates.h declines the F-ordered multi-axis output, where native sorts memory order): the
// sorted dims are moved last in that order (mx::transpose), merged into one axis (mx::reshape), sorted along
// it, then split and moved back by the inverse permutation. No dim is dropped and no value changes on the way,
// and a stable sort along the merged axis breaks ties by the TAD position native breaks them by.
// PAIR_SORT/PAIR_TAD_SORT carry the companion by argsort-ing the key once and gathering both operands
// with the SAME index array (mx::take_along_axis), so the two outputs stay paired by construction;
// `descending` argsorts the reversed key and maps that index array back to original positions once,
// before either gather, rather than sorting twice.
std::vector<MlxExprLane::Value> emitMlxOrderRegion(const mx::Stream& stream,
                                                    const kernelspec::ResolvedProgramCall& call,
                                                    const std::vector<MlxExprLane::Value>& operands, bool doubleSoft) {
  const kernelspec::OrderRegion region = kernelspec::decodeOrderRegion(call);
  if (!region.ok()) THROW_EXCEPTION(("MlxKernelExprLane: ORDER/1 TRANSLATE: " + region.reason).c_str());
  using OK = kernelspec::OrderKind;
  // The call's keys are DOUBLEs held as their uint64 patterns where the lowering legalizes DOUBLE (doubleSoft): they order
  // by the IEEE order key, and the call's values move by the index that order gives.
  const bool soft = doubleSoft && call.operands.at(static_cast<size_t>(region.dataInput)).type == DataType::DOUBLE;
  if (region.kind == OK::TOP_K || region.kind == OK::IN_TOP_K)
    return emitMlxTopKRegion(stream, call, region, operands, soft);
  const bool wholeLine = region.kind == OK::FULL_SORT || region.kind == OK::PAIR_SORT;
  const bool paired = region.kind == OK::PAIR_SORT || region.kind == OK::PAIR_TAD_SORT;
  const mx::array& key = operands.at(static_cast<size_t>(region.dataInput)).value();
  const mx::Shape restoreKey = key.shape();
  int axis = 0;
  mx::array flatKey = key;
  // A multi-axis TAD sort's permutation (unsorted dims first, then the sorted dims ascending), its inverse, the
  // permuted shape and the shape with the sorted dims merged into one last axis.
  std::vector<int> permutation, inverse;
  mx::Shape permuted, merged;
  if (wholeLine) {
    flatKey = mx::reshape(key, mx::Shape{static_cast<int32_t>(key.size())}, stream);
  } else if (region.axes.size() == 1) {
    axis = region.axes[0];
  } else {
    if (region.axes.empty())
      THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 TAD_SORT TRANSLATE names no sort axis");
    const int rank = static_cast<int>(key.ndim());
    std::vector<bool> sortedDim(static_cast<size_t>(rank), false);
    for (int named : region.axes) {
      const int dim = named < 0 ? named + rank : named;
      if (dim < 0 || dim >= rank || sortedDim[static_cast<size_t>(dim)])
        THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 TAD_SORT TRANSLATE names an axis outside its operand or twice");
      sortedDim[static_cast<size_t>(dim)] = true;
    }
    int64_t line = 1;
    for (int dim = 0; dim < rank; ++dim)
      if (!sortedDim[static_cast<size_t>(dim)]) permutation.push_back(dim);
    for (int dim = 0; dim < rank; ++dim) {
      if (!sortedDim[static_cast<size_t>(dim)]) continue;
      permutation.push_back(dim);
      line *= key.shape(dim);
    }
    if (line > std::numeric_limits<int32_t>::max())
      THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 TAD_SORT TRANSLATE line exceeds an MLX extent");
    inverse.assign(static_cast<size_t>(rank), 0);
    for (int i = 0; i < rank; ++i) inverse[static_cast<size_t>(permutation[static_cast<size_t>(i)])] = i;
    const mx::array moved = mx::transpose(key, permutation, stream);
    permuted = moved.shape();
    const int kept = rank - static_cast<int>(region.axes.size());
    for (int dim = 0; dim < kept; ++dim) merged.push_back(permuted[static_cast<size_t>(dim)]);
    merged.push_back(static_cast<int32_t>(line));
    flatKey = mx::reshape(moved, merged, stream);
    axis = static_cast<int>(merged.size()) - 1;
  }
  const bool mergedAxes = !permutation.empty();
  // A merged line back in the operand's own layout: split the merged axis, then the inverse permutation.
  const auto restoreMerged = [&](const mx::array& value) {
    return mx::transpose(mx::reshape(value, permuted, stream), inverse, stream);
  };
  // Descending keeps tied keys in ascending original order (helpers/top_k.h legacySortComesBefore):
  // a stable ascending sort of the reversed line, reversed back, ranks NaN first and preserves the
  // input order of ties, which a plain flip of the ascending result would reverse.
  std::vector<MlxExprLane::Value> results;
  const mx::array rankKey = soft ? mlxsoft::orderKey(flatKey, true, false, stream) : flatKey;
  if (!paired) {
    mx::array sorted = flatKey;
    if (soft) {
      // The patterns permuted by the order of their keys: every NaN and signed zero keeps its own bits.
      const mx::array order =
          region.descending ? descendingRankOrder(rankKey, axis, stream) : mx::argsort(rankKey, axis, stream);
      sorted = mx::take_along_axis(flatKey, order, axis, stream);
    } else {
      sorted = mx::sort(region.descending ? mx::flip(flatKey, axis, stream) : flatKey, axis, stream);
      if (region.descending) sorted = mx::flip(sorted, axis, stream);
    }
    if (wholeLine) sorted = mx::reshape(sorted, restoreKey, stream);
    if (mergedAxes) sorted = restoreMerged(sorted);
    results.emplace_back(sorted);
    return results;
  }
  const mx::array& companion = operands.at(static_cast<size_t>(region.pairInput)).value();
  const mx::Shape restoreCompanion = companion.shape();
  if (mergedAxes && restoreCompanion != restoreKey)
    THROW_EXCEPTION("MlxKernelExprLane: ORDER/1 PAIR_TAD_SORT TRANSLATE companion shape differs from the key's");
  const mx::array flatCompanion =
      wholeLine    ? mx::reshape(companion, mx::Shape{static_cast<int32_t>(companion.size())}, stream)
      : mergedAxes ? mx::reshape(mx::transpose(companion, permutation, stream), merged, stream)
                   : companion;
  const mx::array idx = region.descending ? descendingRankOrder(rankKey, axis, stream) : mx::argsort(rankKey, axis, stream);
  mx::array sortedKey = mx::take_along_axis(flatKey, idx, axis, stream);
  mx::array sortedCompanion = mx::take_along_axis(flatCompanion, idx, axis, stream);
  if (wholeLine) {
    sortedKey = mx::reshape(sortedKey, restoreKey, stream);
    sortedCompanion = mx::reshape(sortedCompanion, restoreCompanion, stream);
  }
  if (mergedAxes) {
    sortedKey = restoreMerged(sortedKey);
    sortedCompanion = restoreMerged(sortedCompanion);
  }
  results.emplace_back(sortedKey);
  results.emplace_back(sortedCompanion);
  return results;
}

std::vector<MlxExprLane::Value> MlxExprLane::emitMappedCall(const kernelspec::ResolvedProgramCall& call,
                                                             const std::vector<Value>& operands) {
  if (call.route != kernelspec::ProgramRoute::TRANSLATE)
    THROW_EXCEPTION("MlxKernelExprLane: mapped call reached a route this lane never registers (TRANSLATE only)");
  // ResolvedProgramCall carries no region-name field (unlike ProgramApiMapping::semantic): every
  // registration this lane carries is api="mlx.core" ORDER/1 (mlxOrderApiMappings above), so `api`
  // is the one defensive check available, same as OpenVinoKernelExprLane.cpp's emitMappedCall
  // checks call.api == "openvino.opset" before trusting a DELEGATE call's shape.
  if (call.api != "mlx.core")
    THROW_EXCEPTION(("MlxKernelExprLane: no TRANSLATE handler registered for API " + call.api).c_str());
  return emitMlxOrderRegion(executionStream.value(), call, operands, doubleSoft);
}

const kernelspec::KernelLane<MlxExprLane>& mlxKernelLane() {
  // wholeSpace=true: every Value already holds the whole lazy tensor
  // (section 5 comment above MlxExprLane), so RowDispatch.h's generic
  // admitDispatch/emitDispatch select the presented templates
  // (emitReduce/emitNorm/emitContract/emitKernelExprMap) this lane already
  // calls, never the streamed ones (LOSS_REDUCTION has no presented
  // counterpart of its own -- its only admission, admitStreamedLossReduction,
  // requires CHUNK/LOOP, which this lane rejects below, so this lane declines
  // every LOSS_REDUCTION row, not just the whole-tensor-presented ones).
  // foldOrder is HOST_CHUNKS, not DEVICE_BLOCK: this lane EMITs REDUCE/NORM
  // with its own mx::sum/prod/max/min primitives and ordered fold region (reduceKept,
  // above) ONLY when the dispatcher resolves the trivial sequential order
  // every row gets by default; kExpandsOrderedReduce (below) makes a
  // non-trivial one (rms_norm/l2_normalize/skip_rms_norm's row-block tiers,
  // or a whole-array row large enough that native CPU threads it) run
  // through KernelTemplates.h's own expandedPass/presentedChunkedPass
  // instead -- RowDispatchStages.cpp's dispatchFoldOrder gates which native
  // association that order reproduces on this very flag (host ?
  // nativeCpu*Order : native*Order), and this lane's own parity reference
  // (MlxElementwiseReduceNormLaneTest) is always helpers-off native CPU
  // eager, never the CUDA block/grid association native*Order states. So
  // this is the one EMIT lane that declares kExpandsOrderedReduce, for
  // exactly the slice of its EMIT body association-sensitive enough to need
  // the central fold; DEVICE_BLOCK was left over from copying another lane's
  // trait literal and would silently feed this lane the wrong (device)
  // association were it ever read for that purpose. nativeRegions: a supplied slot runs as the lazy
  // MlxNativeSlotRegion primitive inside the MLX graph; central admission
  // admits it only on a profile that computes on host memory (the MLX CPU
  // stream), never on an MLX GPU device. rangeCompiledOutsideDispatchKernel:
  // MlxGraphBackend::compileSegment / MlxIRBuilder::buildGraph walk every
  // slot in a segment independently and build one MLX lazy-array node per
  // slot -- never calling emitDispatchRange/emitDispatchRangeStage or
  // planDispatchRange/DispatchRangePlan/DispatchKernel -- so this lane needs
  // none of admitDispatchRange's single-producer + MAP-epilogue legality,
  // including when a segment chains two independent REDUCE producers (e.g.
  // argmax and argmin over the same input) that model cannot express.
  static const kernelspec::KernelLane<MlxExprLane> lane{
      mlxExprTable(), mlxTensorTable(),
      kernelspec::LaneTableTraits{/*wholeSpace=*/true, kernelspec::LaneFoldOrder::HOST_CHUNKS,
                                  "MLX NativeSlotRegion primitive"}
          .declared(kernelspec::LaneKind::LOWERING)
          // MlxGraphBackend::executeSegment lands every written input before
          // any output (kernelspec::wholeSpacePublishOrder, ADR-0141).
          .publishingWrittenInputsBeforeOutputs()
          .bindingNativeRegionRandomGenerator()
          .compilingRangesOutsideDispatchKernel()
          // MlxIRBuilder::buildGraph re-views a value at its other storage
          // type with an exact mx::view: a bit-exact retype inside one range.
          .retypingStorageViewsInRange()
          // This lane has one fmaPolicy declaration for every emitted
          // primitive, CONTRACT included.
          // SEPARATE ("native and emitted primitives round independently")
          // is provable for the elementwise primitives this lane emits: no
          // mx::compile, so nothing fuses a product into a neighboring sum
          // across two separately dispatched lazy MLX kernels (MLX 0.32.4
          // builds its Metal kernels with -fno-fast-math,
          // mlx/backend/metal/kernels/CMakeLists.txt, and compiles JIT
          // kernels in MathMode::Safe, backend/common/metal_kernel.h,
          // metal/device.cpp set_compile_options). It is NOT provable for
          // CONTRACT: tokenContract (below) emits exactly one mx::matmul
          // call, whose internal K-reduction accumulation order and FMA use
          // are MLX's own GEMM kernel's decision, never inspected here --
          // the cross-kernel "nothing fuses across two dispatched kernels"
          // argument says nothing about what happens INSIDE one kernel.
          // LaneTableTraits has no per-TensorOp/ExprOp fmaPolicy override
          // today (one value for the whole lane), so until that exists this
          // declares the honest, provable value for the primitive this
          // lane's declaration is least certain about: VENDOR_DECIDES
          // ("the target's own code generator decides contraction... the
          // lane emits plain primitives and cannot state which product, if
          // any, the target fuses into a sum", FmaSumContraction.h). A
          // product-fed sum through this lane is therefore admitted only
          // under the approximate-numerics permission, same as any other
          // VENDOR_DECIDES lane (NNAPI, TPU/XLA).
          .withFmaPolicy(kernelspec::NativeFmaPolicy::VENDOR_DECIDES)
          // The CPU class calls the exact libm leaf; the GPU class's mx:: kernels are the evaluator.
          .withTranscendentalEvaluator(mlxregion::processDeviceIsHost()
                                           ? kernelspec::TranscendentalEvaluator::EXACT
                                           : kernelspec::TranscendentalEvaluator::MLX_DEVICE)
          // The position region an expanded OFFSET / BELOW enters: bindTypes
          // computes in every integer width (integralComputeDtype) over any
          // storage it holds.
          .withIndexRegionTypes({DataType::INT32, DataType::INT64})
          // emitDispatch expands KernelStages::loops via stageLaunchOrder with wholeSpaceScratch rebind.
          .runningStageLoops()
          // ADR-0202 CWU-4.2 / ADR-0201 D2: admission is compositional and the emission probe is retired
          // (LaneTableTraits::emissionProbeRetired): MLX's EMISSION_DEFECT count is 0 and its emissionDefectRegression
          // cells pass. MlxExprLane implements no probeEmission (the static_assert after mlxHasStorageType); an
          // emission defect is a production THROW (productionEmissionVerdict), never a predicted decline.
          .retiringEmissionProbe(),
      // Track B: TRANSLATE-route ORDER/1 (mlxOrderApiMappings above). KernelLane's own constructor
      // (KernelTemplates.h) would reject a DELEGATE entry here -- this lane is LaneKind::LOWERING,
      // declared above -- so every entry this vector carries must already be ProgramRoute::TRANSLATE.
      mlxOrderApiMappings()};
  return lane;
}

// What the MLX lowering converts instead of declining (ADR-0184, DeviceProfile.h's TypeLegalization); a bit is declared
// only where this lane does the conversion, so admission and the build agree. FP64_SOFT_EXACT: a device with
// no f64 (Metal) holds every DOUBLE as the uint64 array of its IEEE binary64 bit pattern and computes it EXACTLY with
// integer arrays -- the shared soft binary64 (kernelspec/SoftFloat64.h over mlxsoft) -- so no float instruction runs for a
// DOUBLE and the device's float controls cannot change a result; a DOUBLE is never narrowed to a float. Its pattern words
// need int64, which every MLX device has (DeviceProfile::legalizes), so INT64_WORD_PAIR is not claimed. FP8_WIDEN_NARROW:
// MLX has no FP8 dtype, so an FP8 value is its UINT8 code, widened and narrowed by the central FP8 compositions
// (ConversionCompositions.h) with native's rounding. The registry is idempotent and additive per engine, and function-local,
// so no static-init order across translation units can drop it.
[[maybe_unused]] const bool kMlxTypeLegalizationsDeclared = kernelspec::registerEngineTypeLegalizations(
    kernelspec::kEngineMlx, kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT) |
                                kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP8_WIDEN_NARROW));

// RowDispatch.h section 6: the one registration call -- the central
// dispatcher reads this lane's tables and traits through it, never a
// per-backend coverage/census reimplementation.
const bool kMlxLaneTablesRegistered =
    kernelspec::registerLaneTables<MlxExprLane>(kernelspec::kEngineMlx, &mlxKernelLane);

std::shared_ptr<void> holdArray(mx::array value) {
  return std::shared_ptr<void>(new mx::array(std::move(value)), [](void* p) { delete static_cast<mx::array*>(p); });
}

// How a reduction contract runs on MLX. `passthrough` means a wired empty axes
// input, which returns the data unchanged. `widen` means the data converts to
// lane.compute before the fold.
// The storage a native supplier node allocates for an output: every type MLX
// holds (mlxHasStorageType), float64 included. A native region runs only on a
// host-memory profile (the MLX CPU stream, DeviceProfile::hostsNativeRegions),
// which holds float64 exactly; the native op computes it, not MLX.
bool mlxSupplierOutputDtype(DataType type, mx::Dtype& dtype) {
  if (type == DataType::DOUBLE) {
    dtype = mx::float64;
    return true;
  }
  return resultDtype(type, dtype) || integerDtype(type, dtype);
}

// A stage whose output has zero elements writes nothing: RowDispatchTemplates.h
// emitStage returns before its io.write. On this whole-space lane that output is
// therefore still unbound after emitDispatch, and this binds each such output to
// its typed empty array (tensorizedEmptyValue, the declared storage type).
// ADR-0141 keeps empty outputs as device no-ops; this is how this lane holds one.
// Only outputs whose static extents are all known, with a zero among them, are
// bound. An output the plan elided (slot.optionalOutputs, ADR-0141) that the
// program left unwritten is bound the same way: the contract elides it under the
// same mask and runtime conditions the native slot executor honors
// (attentionAuxOutputsElided), its framework array is the payload-less
// placeholder, and MlxIRBuilder never publishes it -- the lazy zeros are never
// evaluated (VulkanSegmentRecorder.cpp binds its placeholder the same way). Any
// other unbound output still fails at its caller. The real emission calls it
// after emitDispatch (OpenVinoKernelExprLane.cpp's bindEmptyOutputs is the same
// rule).
void bindEmptyOutputs(MlxExprLane& lane, const kernelspec::RowDispatch& dispatch) {
  for (size_t k = 0; k < lane.kernelOutputs.size() && k < dispatch.slot.outputs.size(); ++k) {
    if (lane.kernelOutputs[k]) continue;
    const auto& output = dispatch.slot.outputs[k];
    bool known = true, empty = false;
    for (LongType extent : output.shape) {
      if (extent < 0) known = false;
      if (extent == 0) empty = true;
    }
    const bool elided = k < dispatch.slot.optionalOutputs.size() && dispatch.slot.optionalOutputs[k] != 0;
    if (known && (empty || elided)) lane.kernelOutputs[k] = lane.tensorizedEmptyValue(output.shape, output.type);
  }
}

}  // namespace

std::shared_ptr<void> emitMlxForward(const std::shared_ptr<void>& value, DataType outputType,
                                    const std::vector<LongType>& outputShape, const mx::Stream& stream) {
  if (!value) THROW_EXCEPTION("MLX forwarded input is unbound");
  const auto& held = *static_cast<const mx::array*>(value.get());
  return holdArray(mx::broadcast_to(convertTo(held, storageOf(held.dtype()), tokenStorage(outputType), stream), mlxShape(outputShape), stream));
}

std::vector<std::shared_ptr<void>> emitMlxKernelExprSlot(const NativeSlot& slot,
                                                         const kernelspec::RowDispatch& dispatch,
                                                         const std::vector<std::shared_ptr<void>>& inputs,
                                                         const std::vector<MlxKernelExprOutput>& outputs,
                                                         const mx::Stream& stream, std::string& reason,
                                                         MlxKernelExprIo* io) {
  reason.clear();
  auto reject = [&](std::string why) -> std::vector<std::shared_ptr<void>> {
    reason = std::move(why);
    return {};
  };

  // kernel.inputs is slot.inputs + runtimeState (dispatchKernelOf): a random
  // program loads its generator words at input slot.inputs.size().
  const size_t kernelInputs = static_cast<size_t>(slot.wiring.numInputs) + dispatch.runtimeState.size();
  if (inputs.size() != kernelInputs)
    return reject("the slot has " + std::to_string(slot.wiring.numInputs) + " inputs and " +
                  std::to_string(dispatch.runtimeState.size()) + " runtime-state operands, the graph holds " +
                  std::to_string(inputs.size()) + " values");
  if (static_cast<int>(outputs.size()) != slot.wiring.numOutputs)
    return reject("the slot has " + std::to_string(slot.wiring.numOutputs) + " outputs, the graph holds " +
                  std::to_string(outputs.size()));
  // The class a slot is admitted for is its device profile's (MlxExprLane::hostClass), and MlxGraphBackend builds that
  // profile from the stream it chose for the slot, so the two agree by construction. A slot is never emitted on a
  // stream of the other class than the one it was admitted for: the region strategies and the tables' per-class
  // mappings would then disagree about the device that runs it. A profile that restricts neither engine nor device
  // states no class (profileIsHostClass gives it the process's), so it is the one profile this check does not judge.
  if (!dispatch.slot.device.unrestricted() && mlxregion::streamIsHost(stream) != dispatch.slot.device.hostMemory)
    return reject(std::string("the slot's device profile is a ") +
                  (dispatch.slot.device.hostMemory ? "host-memory (MLX CPU backend)" : "GPU") +
                  " device and the stream it runs on is a " + (mlxregion::streamIsHost(stream) ? "CPU" : "GPU") +
                  " stream");

  MlxExprLane lane;
  lane.executionStream = stream;
  // The row's real output arity, already checked above against
  // slot.wiring.numOutputs: beginKernel sizes kernelOutputs off this once,
  // up front, rather than off whichever single stage's own DispatchKernel
  // happens to open first.
  lane.totalOutputs = outputs.size();
  // ADR-0184 (TypeLegalization::FP64_SOFT_EXACT): a device with no f64 has DOUBLE legalized by this lowering. The lane holds
  // every DOUBLE value as the uint64 array of its IEEE binary64 bit pattern (MlxExprLane::doubleSoft) and computes it with
  // the soft binary64, so the region's float64 operands -- the host stages them as float64 on MLX's CPU stream, the one place
  // the library has float64 (MlxIRBuilder.cpp) -- are viewed as their patterns there, and a DOUBLE result is viewed back as
  // the float64 its output declares. Each is one lazy node of the segment's graph, on the CPU stream, that moves no data
  // and changes no value: no DOUBLE is ever narrowed.
  const bool soft = dispatch.slot.device.legalizes(kernelspec::TypeLegalization::FP64_SOFT_EXACT);
  const mx::Stream hostStream = mx::default_stream(mx::Device(mx::Device::cpu));
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i]) return reject("input " + std::to_string(i) + " has no MLX value");
    const mx::array& held = *static_cast<const mx::array*>(inputs[i].get());
    const DataType type = storageOf(held.dtype());
    if (type == DataType::UNKNOWN) return reject("input " + std::to_string(i) + " is not held in a framework dtype");
    lane.kernelInputs.push_back(soft && held.dtype() == mx::float64 ? mlxsoft::viewAsPattern(held, hostStream) : held);
  }
  const std::string illegal = kernelspec::admitDispatch(lane, mlxKernelLane(), dispatch).text();
  if (!illegal.empty()) return reject(std::move(illegal));
  // An output the program reads before writing it reads the content its array held before the slot, from the caller.
  if (io != nullptr) lane.priorOutput = io->priorOutput;
  kernelspec::emitDispatch(lane, mlxKernelLane(), dispatch);
  bindEmptyOutputs(lane, dispatch);
  // The inputs the program wrote in place: each is the operand's own shape and storage type (storeInputTensor), a DOUBLE
  // the lane held as its pattern is viewed back as the float64 its operand holds. Only a caller that publishes them
  // (MlxKernelExprIo) can run a program that writes one: any other fails closed here, never dropping a write.
  for (const auto& written : lane.writtenInputs) {
    if (io == nullptr)
      return reject("input " + std::to_string(written.first) +
                    " is written in place and the caller publishes no written input");
    const mx::array& original = *static_cast<const mx::array*>(inputs.at(static_cast<size_t>(written.first)).get());
    mx::array result = written.second.value();
    if (soft && original.dtype() == mx::float64 && result.dtype() == mx::uint64)
      result = mlxsoft::viewAsDouble(result, hostStream);
    if (result.dtype() != original.dtype() || result.shape() != original.shape())
      return reject("MLX dispatch wrote input " + std::to_string(written.first) +
                    " with a shape or storage type its operand does not have");
    io->writtenInputs.emplace_back(written.first, holdArray(std::move(result)));
  }
  std::vector<std::shared_ptr<void>> results;
  for (size_t o = 0; o < outputs.size(); ++o) {
    const auto& value = lane.kernelOutputs.at(o);
    if (!value) return reject("MLX dispatch output does not match its declared shape/storage");
    mx::array result = *value;
    // The output's declared type, over the carriers this lane holds values in: a DOUBLE held as its pattern is viewed as
    // the float64 the output declares (no value changes), and an FP8 output is its UINT8 code.
    if (soft && outputs[o].type == DataType::DOUBLE && result.dtype() == mx::uint64)
      result = mlxsoft::viewAsDouble(result, hostStream);
    const bool holds = mlxIsFp8(outputs[o].type) ? result.dtype() == mx::uint8
                                                 : storageOf(result.dtype()) == outputs[o].type;
    if (frameworkShape(result) != outputs[o].shape || !holds)
      return reject("MLX dispatch output does not match its declared shape/storage");
    results.push_back(holdArray(std::move(result)));
  }
  return results;
}

std::string mlxDispatchRejection(const kernelspec::RowDispatch& dispatch) {
  MlxExprLane lane;
  return kernelspec::admitDispatch(lane, mlxKernelLane(), dispatch).text();
}

bool mlxHasStorageType(DataType type) {
  mx::Dtype held = mx::float32;
  // Storage is not expression-compute admission. In particular, constant
  // generation and structural views use exact float64 on MLX CPU/CUDA even
  // when a general MAP's floating arithmetic contract is FLOAT32-only. A
  // device with no f64 holds DOUBLE through the lowering's legalization
  // (MlxExprLane::doubleSoft: its uint64 binary64 pattern), and every device holds an FP8 value as its
  // UINT8 code (TypeLegalization::FP8_WIDEN_NARROW): both are storage here.
  return type == DataType::DOUBLE || mlxIsFp8(type) || resultDtype(type, held) || integerDtype(type, held);
}

// ADR-0202 CWU-4.2: MLX's emission probe is retired (mlxKernelLane()'s traits, retiringEmissionProbe). A lane marked
// retired that still declares probeEmission is a PROBE_RETIREMENT_CONFLICT at catalog init; this fails the build first.
static_assert(!kernelspec::HasProbeEmission<MlxExprLane>::value,
              "MLX's emission probe is retired: MlxExprLane may not declare probeEmission");

namespace {
// One lazy node, owned and scheduled by MLX. Never evaluate a predecessor
// here: CommandEncoder dispatch orders this native kernel AFTER MLX writes
// its inputs and BEFORE MLX consumes its outputs. The callback retains array
// handles and a by-value spec, not this primitive's lifetime or a plan slot
// -- EXCEPT `generator_`, the execution's staged copy of the slot's plan
// generator (MlxIRBuilder::MlxGraph::staging, kernelspec::RuntimeStateStaging).
// MlxGraphBackend
// rebuilds the graph from the live generator on every execution, so a
// caller's Nd4j.getRandom().setSeed() between sd.output() calls is already
// in the copy; the region advances the copy in segment order, after every
// generated draw before it, and executeSegment commits it after copyback.
class MlxNativeSlotRegion : public mx::Primitive {
 public:
  MlxNativeSlotRegion(NativeSlotRegionSpec spec, RandomGenerator* generator, mx::Stream stream)
      : mx::Primitive(stream), spec_(std::move(spec)), generator_(generator) {}
  const char* name() const override { return "NativeSlotRegion"; }
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& input : inputs) encoder.set_input_array(input);
    for (auto& output : outputs) {
      output.set_data(mx::allocator::malloc(output.nbytes()));
      encoder.set_output_array(output);
    }
    encoder.dispatch([spec = spec_, inputs, outputs, generator = generator_]() mutable {
      std::vector<NativeSlotRegionOperand> in, out;
      for (const auto& input : inputs)
        in.push_back({const_cast<void*>(input.data<void>()), storageOf(input.dtype()), frameworkShape(input)});
      for (auto& output : outputs)
        out.push_back({output.data<void>(), storageOf(output.dtype()), frameworkShape(output)});
      NativeSlotRegion region(spec);
      executeCpuIslandSupplier(region, in, out, generator);
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    THROW_EXCEPTION("MLX CPU NativeSlotRegion reached GPU execution after admission");
  }
 private:
  NativeSlotRegionSpec spec_;
  RandomGenerator* generator_;
};
}  // namespace

std::vector<std::shared_ptr<void>> emitMlxNativeSupplier(const NativeSlot& slot,
    const std::vector<std::shared_ptr<void>>& inputs, const std::vector<MlxKernelExprOutput>& outputs,
    RandomGenerator* generator, const mx::Stream& stream, std::string& reason) {
  // Central admission (admitMemberOnRegisteredLane) already required a device
  // that computes on host memory (DeviceProfile::hostsNativeRegions): only the
  // MLX CPU stream's profile does.
  // true: this lane binds the execution's staged copy of the slot's plan
  // generator (`generator`, see MlxNativeSlotRegion above) into
  // NativeSlotRegion::execute() for a stateful slot, instead of leaving it
  // unbound.
  reason = nativeSlotRegionRejection(slot, /*callerBindsRandomGenerator=*/true);
  if (!reason.empty()) return {};
  std::vector<mx::array> operands;
  std::vector<DataType> inputTypes, outputTypes;
  std::vector<std::vector<LongType>> outputShapes;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> types;
  for (const auto& input : inputs) {
    if (!input) { reason = "a native supplier input has no MLX value"; return {}; }
    const auto& held = *static_cast<const mx::array*>(input.get());
    inputTypes.push_back(storageOf(held.dtype()));
    // NativeSlotRegion's ABI is dense C order. This SDK primitive remains
    // lazy; a broadcast/transpose is materialized by MLX's own scheduler.
    operands.push_back(mx::contiguous(held, false, stream));
  }
  for (const auto& output : outputs) {
    mx::Dtype type = mx::float32;
    if (!mlxSupplierOutputDtype(output.type, type)) {
      reason = "MLX cannot hold native supplier output " + DataTypeUtils::asString(output.type);
      return {};
    }
    outputTypes.push_back(output.type);
    outputShapes.push_back(output.shape);
    shapes.push_back(mlxShape(output.shape));
    types.push_back(type);
  }
  const auto spec = nativeSlotRegionSpec(slot, inputTypes, outputTypes, outputShapes);
  // MLX's public make_arrays API requires reference-counted Primitive ownership;
  // all native objects inside the callback retain ordinary scoped ownership.
  const auto values =
      mx::array::make_arrays(shapes, types, std::make_shared<MlxNativeSlotRegion>(spec, generator, stream), operands);
  std::vector<std::shared_ptr<void>> results;
  for (const auto& value : values) results.push_back(holdArray(value));
  return results;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
