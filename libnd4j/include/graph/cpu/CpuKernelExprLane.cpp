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
// The CPU-MLIR lane: the ExprOp / TensorOp translation tables of the central
// KernelSpec dispatcher (graph/kernelspec/RowDispatch.h) for libnd4j's native
// CPU backend, plus the one per-lane interface that dispatcher drives.
//
// The lane never sees a row, a category, an op name or a template. The
// dispatcher (dispatchSlot / planDispatchRange) decides every program, stage,
// order and type; this file only answers, per primitive, the MLIR statement
// that computes it:
//
//   * ExprOp statements (cpuExprTable): every op maps to the exact arith / scf
//     op or libm call the native CPU op itself computes -- ADD/SUB/MUL/DIV/NEG
//     are `arith`'s IEEE ops, ABS/SQRT `math`'s exact lowerings, MIN/MAX
//     `arith.minimumf` / `arith.maximumf`, comparisons ordered `arith.cmpf`, and
//     every transcendental calls the libm symbol kernelspec::exprMathFunction
//     names (expf/exp, tanhf/tanh, ...), never the `math` dialect's polynomial
//     lowerings, which are not guaranteed to round identically.
//   * TensorOp statements (cpuTensorTable): CPU's Value is mlir::Value, with
//     scalar positions and real vector K tiles. READ / TAKE / CHUNK use the
//     streams the dispatcher binds, LOOP / WHEN are structured control flow,
//     and CONTRACT expands through the shared streamed template in native's
//     ascending K order, one K position per round. REDUCE expands in native
//     host thread-range order
//     (LaneFoldOrder::HOST_CHUNKS), and contiguousChunkedPass's chunks run
//     across samediff::Threads (CpuExprLane::parallelChunks).
//
// Everything the lane cannot match bit-for-bit is declined in its sealed
// tables with a named reason; an op whose program reaches such a primitive
// runs native.
//
// A kernel is emitted inside CpuIRBuilder's `fused_kernel` function: every
// dispatcher stage is one kernel whose rows (stage.rows) run inline (one row)
// or across samediff::Threads through sd_mlir_parallel_for (CpuIRBuilder.h's
// beginCpuMlirParallelFor / endCpuMlirParallelFor); loads and stores address
// each argument through its own shape and strides, biased by the
// FusedKernelAbi minimum offset.
//

#include <config.h>
#include <graph/cpu/CpuKernelExprMetadata.h>
#include <array/DataTypeUtils.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/FmaSumContraction.h>
// registerLaneTables (the metadata registration below) on every build, MLIR or not.
#include <graph/kernelspec/RowDispatchTemplates.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sd {
namespace graph {

unsigned cpuFusedKernelElementBits(DataType dtype) {
  // The CPU-MLIR storage ABI supports exactly the types the one ElementTypeTable
  // (ADR-0154) knows (never widened silently); both the membership and the bit
  // width come from that table instead of a locally re-derived case list.
  const auto& info = kernelspec::elementTypeInfo(dtype);
  return info.known() ? info.storageBits : 0;
}

// Classification sourced from the one shared element-type table (ADR-0154)
// instead of a locally re-enumerated type list: the CPU-MLIR storage ABI's
// own supported-type gate (cpuFusedKernelElementBits != 0) stays local --
// that membership IS this lane's ABI boundary -- but which of those covered
// types is float / integer / unsigned-comparing now reads the central
// ElementTypeInfo classification every other lane already reads, so a
// future element kind never needs updating two independent lists.
bool cpuFloat(DataType type) {
  return cpuFusedKernelElementBits(type) != 0 && kernelspec::elementTypeInfo(type).isFloat();
}
bool cpuInteger(DataType type) {
  return cpuFusedKernelElementBits(type) != 0 && kernelspec::elementTypeInfo(type).isInteger();
}
bool cpuUnsignedCompute(DataType type) {
  return cpuFusedKernelElementBits(type) != 0 && kernelspec::elementTypeInfo(type).comparesUnsigned();
}

std::string CpuLaneTypeMetadata::bindTypes(const kernelspec::LaneTypes& types) {
  const kernelspec::ElementTypeInfo& computeInfo = types.computeInfo();
  const bool floating = types.compute == DataType::FLOAT32 || types.compute == DataType::DOUBLE;
  const bool integer = computeInfo.isBool() || computeInfo.isInteger();
  // A storage-only binding (LaneTypes::storageOnly) carries typed values
  // unchanged: no arithmetic and no conversion runs in the region, so `compute`
  // only names the carried value type. The central dispatch binds a body-less
  // movement's rest state this way (dispatchLaneTypes: concat, pad, reshape,
  // ...) and exempts it from the narrow-compute rule (bindLaneTypes), which is
  // about arithmetic. HALF / BFLOAT16 are held here as their own f16 / bf16
  // element (the storage element this lane already loads and stores), so the
  // binding is taken instead of refused by the arithmetic rule below.
  const bool carried = types.storageOnly &&
                       (types.compute == DataType::HALF || types.compute == DataType::BFLOAT16) &&
                       cpuFusedKernelElementBits(types.compute) != 0;
  if (!floating && !integer && !carried)
    return "the CPU-MLIR lane computes in FLOAT32, DOUBLE or an integer / BOOL type, not " +
           DataTypeUtils::asString(types.compute);
  const DataType stored = types.storage == DataType::UNKNOWN ? types.compute : types.storage;
  if (cpuFusedKernelElementBits(stored) == 0)
    return "the CPU-MLIR lane holds no " + DataTypeUtils::asString(stored) + " storage";
  integral = integer;
  // The lane holds a 1-bit i1 (oneBitTruth=true): BOOL's compute width is its
  // 1-bit truth value, not its 8-bit storage byte (ElementTypeTable.h's
  // IntegralHolding, ADR-0154) -- the one place that rule now lives.
  const kernelspec::IntegralHolding holding = types.integralHolding(/*oneBitTruth=*/true);
  computeSigned = integer ? holding.isSigned : true;
  computeIntBits = integer ? holding.bits : 0;
  computeType = types.compute;
  scalars = types.scalars;
  return "";
}

std::string cpuSumRejection(const kernelspec::ExprNode& node) {
  kernelspec::FmaSumWalkPolicy policy;
  // The REGISTERED lane's trait (LaneTableTraits::fmaPolicy): an engine that
  // re-registers these tables with its own traits (Metal, a future Level Zero
  // emitter) is admitted under its override, bound by the erased admission
  // (AdmissionLaneTraitsScope, RowDispatch.h). Unbound is the cpu_mlir
  // compiler's own direct path, whose registered traits are exactly
  // CpuLaneTypeMetadata::traits() (cpuMetadataTables registers them).
  const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits();
  policy.nativeArithmetic =
      registered != nullptr ? registered->fmaPolicy : CpuLaneTypeMetadata::traits().fmaPolicy;
  return kernelspec::admitFmaSum(nullptr, node, policy);
}

std::unordered_set<int> cpuKernelExternallyVisibleOutputs(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  auto visible = GraphAnalysisUtils::computeExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots, externalInputs,
                                                                     numExternalInputs, outputSlots, totalOutputSlots);
  for (int i = startSlot; requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0 && i <= endSlot; ++i)
    for (int o = 0; o < slots[i].wiring.numOutputs; ++o) {
      const int id = slots[i].wiring.outputSlotIndices[o];
      if (std::find(requestedOutputSlotIndices, requestedOutputSlotIndices + numRequestedOutputs, id) !=
          requestedOutputSlotIndices + numRequestedOutputs)
        visible.insert(id);
    }
  return visible;
}

namespace {

// An admission-only value domain, never an IR domain. No emission/scheduling
// hooks exist on this lane. Its tables are a projection of the compiler's
// declaration above, not an alternate primitive implementation. The registry's
// legacy Statement-shaped slots have fail-closed adapters: nobody can mistake
// an admission walk for an emitted/compiled/executed artifact.
struct CpuMetadataValue {};
struct CpuMetadataLane : CpuLaneTypeMetadata, CpuLaneValueSpace<CpuMetadataValue> {
  static constexpr bool mutableTensorArguments = true;
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
  }
  // KernelTemplates.h's LaneHasParallelChunks, declared in the admission value
  // domain: the compiler lane's CpuExprLane::parallelChunks folds a chunked
  // order's contiguous ranges across samediff::Threads, so every
  // chunk-capability check (admitStreamedReduce, admitStreamedLossReduction,
  // admitKernelExprMapFold, the streamed normalization admissions) must answer
  // on these registered tables as it does on the compiler's -- the verdicts
  // cpuCompilerAdmissionDrift compares. Fails closed like the statement
  // adapters below: an admission walk never emits.
  std::vector<std::vector<Value>> parallelChunks(LongType, int,
                                                 const std::function<std::vector<Value>(LongType)>&) {
    throw std::logic_error("CPU-MLIR capability metadata cannot dispatch chunk folds; use the compiler lane");
  }
  // KernelTemplates.h's HasOutputRead, declared in the admission value domain:
  // the compiler lane's CpuExprLane::loadOutputTensor (declared at its class
  // body, defined below next to loadArgument) reads back an output this kernel
  // already wrote, so LaneTableTraits::outputReadBack (KernelLane::derivedTraits
  // = HasOutputRead<Lane>) must be true on these registered tables too:
  // dispatchStages' one read of it (RowDispatchStages.cpp, the staged part that
  // reads a sibling node's real output) would otherwise decline on cpu_mlir (and
  // on hexagon, which re-registers these same tables) a program the compiler
  // lane builds. Fails closed like the adapters around it: every call site
  // (DispatchIO::readRealOutputOperand / readOutput, CarriedStageHooks'
  // loadOutput) is an emission-time read, never reached by an admission walk.
  Value loadOutputTensor(int, const std::vector<Index>&) {
    throw std::logic_error("CPU-MLIR capability metadata cannot read back an output; use the compiler lane");
  }
  // KernelLaneTables.h's HasScratchRetype, declared in the admission value domain for the same reason: the compiler
  // lane's CpuExprLane::retypeScratch reinterprets a value crossing a scratch storage-view edge, so
  // LaneTableTraits::retypesScratchStorage (KernelLane::derivedTraits = HasScratchRetype<Lane>) must hold on these
  // registered tables too, or dispatchStages would decline on cpu_mlir (and hexagon) a program the compiler builds.
  // Fails closed: DispatchIO::retypeScratchEdge is an emission-time call, never reached by an admission walk.
  Value retypeScratch(const Value&, DataType) {
    throw std::logic_error("CPU-MLIR capability metadata cannot retype a scratch value; use the compiler lane");
  }
  // ADR-0205 HasStoreTensorSlice, declared in the admission value domain: CpuExprLane::storeTensorSlice writes one
  // slice along `axis` at device-held ordinal `ordinal`, so HasStoreTensorSlice must match CpuExprLane on admission
  // (RowDispatchTemplates.h). Fails closed: DispatchIO::write is an emission-time call, never reached on admission.
  void storeTensorSlice(int, const std::vector<Index>&, int, const Value&, const Value&) {
    throw std::logic_error("CPU-MLIR capability metadata cannot emit a slice store; use the compiler lane");
  }
};

CpuMetadataLane::Value metadataExprStatement(CpuMetadataLane&,
    const kernelspec::ExprStatementArgs<CpuMetadataLane::Value>&) {
  throw std::logic_error("CPU-MLIR capability metadata cannot emit IR; use the compiler lane");
}
CpuMetadataLane::Value metadataNodeStatement(CpuMetadataLane&,
    const kernelspec::ExprStatementArgs<CpuMetadataLane::Value>&,
    kernelspec::ExprLaneTable<CpuMetadataLane>::Statement) {
  throw std::logic_error("CPU-MLIR capability metadata cannot emit a node policy");
}
std::vector<CpuMetadataLane::Value> metadataTensorStatement(CpuMetadataLane&,
    const kernelspec::TensorTokenArgs<CpuMetadataLane::Value>&) {
  throw std::logic_error("CPU-MLIR capability metadata cannot emit a tensor primitive");
}

const kernelspec::KernelLane<CpuMetadataLane>& cpuMetadataTables() {
  static const auto exprs = [] {
    kernelspec::ExprLaneTable<CpuMetadataLane> lane;
#define SD_CPU_DECLARE(OP, STATEMENT, ADMISSION) \
    lane.map(kernelspec::ExprOp::OP, metadataExprStatement, ADMISSION);
#define SD_CPU_COMPOSE(OP) lane.compose(kernelspec::ExprOp::OP);
#define SD_CPU_LIBM(STATEMENT) \
    for (int op = 0; op < kernelspec::kExprOpCount; ++op) \
      if (kernelspec::exprMathFunction(static_cast<kernelspec::ExprOp>(op))) \
        lane.map(static_cast<kernelspec::ExprOp>(op), metadataExprStatement);
    SD_CPU_EXPR_TRANSLATIONS(CpuMetadataLane, SD_CPU_DECLARE, SD_CPU_COMPOSE, SD_CPU_LIBM)
#undef SD_CPU_DECLARE
#undef SD_CPU_COMPOSE
#undef SD_CPU_LIBM
    lane.nodePolicy(metadataNodeStatement, cpuAdmitNodePolicy<CpuMetadataLane>);
    lane.seal(kernelspec::kEngineCpuMlir);
    return lane;
  }();
  static const auto tensors = [] {
    kernelspec::TensorLaneTable<CpuMetadataLane> lane;
#define SD_CPU_DECLARE(OP, STATEMENT) lane.emit(kernelspec::TensorOp::OP, metadataTensorStatement);
#define SD_CPU_EXPAND(OP) lane.expand(kernelspec::TensorOp::OP);
    SD_CPU_TENSOR_TRANSLATIONS(SD_CPU_DECLARE, SD_CPU_EXPAND)
    lane.presentsPositions();
    SD_CPU_TENSOR_CAPABILITIES(lane)
#undef SD_CPU_DECLARE
#undef SD_CPU_EXPAND
    // The metadata tables project cpuTensorTable's declarations: LOOP's
    // run-time trip count (ADR-0194, kexprLoop's scf.for upper bound) is a fact
    // of the compiler lane, so the eager admission probe must see it too.
    // Without it the program-primitive table answers LANE_PREREQUISITE_DECLINES
    // for RUNTIME_ROW_LOOPS rows (segment_*_bp's SCATTER_INDEX stage) and the
    // CPU-MLIR eager registration probe throws, failing every eager op.
    lane.runtimeLoopRounds();
    lane.seal(kernelspec::kEngineCpuMlir);
    return lane;
  }();
  static const kernelspec::KernelLane<CpuMetadataLane> tables{exprs, tensors, CpuLaneTypeMetadata::traits()};
  return tables;
}

}  // namespace

void ensureCpuKernelLaneMetadata() {
  static const bool registered = kernelspec::registerLaneTables(kernelspec::kEngineCpuMlir, &cpuMetadataTables);
  (void)registered;
}
namespace {
[[maybe_unused]] const bool cpuMetadataRegistered = [] {
  ensureCpuKernelLaneMetadata();
  return true;
}();
}  // namespace

std::string admitCpuDispatchRange(const std::vector<kernelspec::RowDispatch>& members,
                                  const std::vector<LongType>& segmentOutputs) {
  ensureCpuKernelLaneMetadata();
  return kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineCpuMlir, members, segmentOutputs).text();
}

}  // namespace graph
}  // namespace sd

#if HAVE_MLIR

#include <graph/cpu/CpuIRBuilder.h>
#include <graph/cpu/CpuKernelExprLane.h>

#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/MlirNarrowing.h>
#include <graph/kernelspec/MlirValueHolding.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/NodePolicyTemplates.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/common.h>

#include <llvm/ADT/DenseSet.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Transforms/RegionUtils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

using kernelspec::ExprGraph;
using kernelspec::ExprNode;
using kernelspec::ExprOp;
using kernelspec::ReduceMonoid;
using kernelspec::ReduceOrder;
using kernelspec::TensorOp;
using kernelspec::TensorTokenArgs;
using kernelspec::TensorTokenMode;

// ── the lane ─────────────────────────────────────────────────────────────
//
// RowDispatch.h's section-5 lane. Default-constructed it is the admission
// lane (no builder, no IR, no device); emitCpuDispatchRange binds a builder,
// the enclosing module and fused_kernel's argument pointers for emission.
// Value is a bare mlir::Value (null by default, as every KernelExpr /
// KernelTemplates lane's Value must be); Index is an `index`-typed
// mlir::Value. Both come from CpuLaneValueSpace, the declaration the metadata
// lane shares (CpuKernelExprMetadata.h).
struct CpuExprLane : CpuLaneTypeMetadata, CpuLaneValueSpace<mlir::Value> {

  // Null on the admission lane.
  mlir::OpBuilder* builder = nullptr;
  mlir::LocationAttr loc;
  mlir::ModuleOp module;

  // bindTypes. `compute` is the type the expression / fold runs in: FLOAT32,
  // DOUBLE, or an integral invocation's integer type (i1 for BOOL).
  // `storage` is the float width STORAGE_ROUND rounds to, the compute type
  // itself for every non-float storage. `computeSigned` decides
  // DIV/SHR/MIN/MAX/compare's signed-vs-unsigned semantics. `computeIntBits` is
  // kept apart from `compute` because the admission lane holds no mlir type
  // while the shared table walk still asks integerWidth().
  mlir::Type storage;
  mlir::Type compute;
  // Null unless this exact statement is a computeType node CpuComputeScope
  // just promoted out of an INTEGRAL walk (`compute` above already holds the
  // promoted float type by then): the outer walk's own integer compute type,
  // so emitTypedPrimitive's statement wrapper can convert the real integer
  // operands in and truncate the float result back to it, the same
  // native static_cast<T>(f(static_cast<float>(x))) every other lane's
  // computeType scope mirrors (ADR-0141).
  mlir::Type promotedComputeType;
  // The storage dtype STORAGE_ROUND converts through (composeStorageRound):
  // a float or an integer / BOOL storage of a floating invocation; UNKNOWN
  // under INTEGRAL compute and for an FP8 byte code.
  DataType storageType = DataType::UNKNOWN;

  // The lane concept the emitter's post-emission cross-check and the node
  // policy read (KernelExprEmitter.h's LaneHeldValueTypes): the DataType
  // `value` holds as its MLIR element type tells it (MlirValueHolding.h),
  // which exprValueHoldsType compares with the plan's type. An `index` is a
  // position, which the plan holds as INT64 and this lane holds in its 64-bit
  // host index, so it answers INT64: a position is judged like every other node.
  // A 16-bit float is f16 / bf16 -- NARROW, TAKE, a gather and a CONVERT hold
  // the storage form, WIDEN the compute type.
  DataType exprValueType(const Value& value) const {
    if (value && mlir::getElementTypeOrSelf(value.getType()).isIndex()) return DataType::INT64;
    return kernelspec::kspecValueType(value);
  }

  // `runtimeAvailable`: sd_mlir_parallel_for resolves in the compiled
  // module's consumer (CpuIRBuilder::buildModule's flag). `parallelRuntimeAvailable`:
  // the open kernel may dispatch contiguousChunkedPass's chunks through it
  // (parallelChunks) -- only a kernel whose single row runs inline, never one
  // already inside an outlined row loop.
  bool runtimeAvailable = false;
  bool parallelRuntimeAvailable = false;

  // The expression inputs the templates bind (Emitter<Lane>::map).
  std::vector<Value> inputs;

  // fused_kernel's argument base pointers, keyed by the SlotOperand::id
  // (ArgMapping::sourceIndex) each argument binds, and fused_kernel's entry
  // block, where every scratch buffer is allocated once.
  const std::unordered_map<LongType, mlir::Value>* arguments = nullptr;
  mlir::Block* entry = nullptr;
  std::vector<mlir::Value> scratchBuffers;  // per KernelStages::scratch index; null until a stage binds it
  std::vector<mlir::Value> scratchPointers;
  std::vector<DataType> scratchTypes;
  // ADR-0144/G1: a data-dependent-extent (compaction) dispatch's own
  // host-owned scratch base pointers (CpuIRBuilder::buildModule's extra
  // fused_kernel memref arguments), in KernelStages::scratch index order --
  // null/empty for every other dispatch, which keeps allocating scratchBuffers
  // itself below exactly as before this ADR.
  const std::vector<mlir::Value>* hostScratchPointers = nullptr;

  // One argument of the open kernel, as loadTensor / storeTensor address it.
  struct Argument {
    DataType type = DataType::UNKNOWN;
    std::vector<LongType> shape;
    std::vector<LongType> strides;
    LongType elements = 0;
    mlir::Value pointer;
  };

  // The open kernel: its row region, its argument pointers (unpacked inside
  // the row loop's outlined function when it has one), the bound layouts and
  // the streams bound for the current walk.
  bool kernelOpen = false;
  bool rowLoop = false;
  CpuMlirParallelFor rowRegion;
  int stageLanes = 0;
  std::vector<int> stageScratch;
  std::vector<mlir::Value> kernelPointers;  // kernel.inputs, kernel.outputs, then stage.scratch
  size_t kernelInputCount = 0;
  size_t kernelOutputCount = 0;
  std::vector<Argument> kernelInputs;
  std::vector<Argument> kernelOutputs;
  std::vector<LongType> stageSpace;
  std::vector<std::function<Value(Index, char)>> streams;

  // ExprOp::REDUCE_POSITION (KernelExpr.h): bound by KernelTemplates.h's foldStep for the duration of one
  // REDUCE pass's step .map() call, to the SAME position Value e.positions() already builds for the
  // index-pair fold's own position slot (CPU's loop index, in KernelExpr.h's wording).
  std::optional<Value> reduceFoldPosition;
  // KernelTemplates.h's emittedPass also instantiates over this lane: a plain REDUCE row
  // reduces through foldStep/reduceFoldPosition above, but emitConvolutionGemmSchedule's
  // GEMM-scheduled CONVOLUTION/MATMUL rows reduce their accumulation through
  // emitStreamedContract, which reaches emittedPass the same way the whole-space lanes'
  // (Acl/Nnapi/OpenVino/Mlx/reference/JitSimtLane) REDUCE emit does. Needed only so
  // emittedPass<CpuExprLane> type-checks for that path; this lane's own REDUCE_POSITION
  // rows never populate it, since indexreduce always folds position-wise here.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // The body graph bound at emission (KernelExprEmitter.h's ExprGraphScope -> bindExprGraph),
  // mirroring NvrtcKernelExprLane.h / PtxKernelExprLane.h / SpirvLaneTypeState.h's own `graph`
  // field: reserved for a statement that needs to look up a sibling ExprNode by index. The
  // ADR-0154 position carrier no longer needs it -- matchPositionProgram tags the position
  // carrier's own CONST_F literals directly (ExprNode::positionCarrierConst), so kexprConstant
  // reads that tag off its own node and no SELECT/CMP_* statement inspects a sibling.
  mutable const kernelspec::ExprGraph* graph = nullptr;
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* body) const {
    const auto* previous = graph;
    graph = body;
    return previous;
  }
  mlir::Value rowIndex;
  // The MAP position READ / OFFSET / POSITIONS / CHUNK address from: the
  // innermost positions() body's `at`, row() outside one.
  mlir::Value position;

  // The kernel templates' binding (KernelTemplates.h's Emitter<Lane>::map).
  void bind(const ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
    inputs = std::move(values);
  }

  // (d) ONE type binding.
  std::string bindTypes(const kernelspec::LaneTypes& types);
  // (e) one kernel per stage.
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch);
  void endKernel();
  // A KernelStages::loops range as one scf.for in fused_kernel (LaneStageLoopRegion, emitDispatch): opened
  // between kernels at the builder's insertion point, over the loop's trips. Every stage kernel the range emits
  // lands in its body; the stage scratch beginKernel allocates stays in the entry block, outside it, so the
  // carried state survives every round. endStageLoop resumes after the loop.
  std::string beginStageLoop(const kernelspec::KernelStageLoop& loop);
  void endStageLoop();
  // (f) the open kernel's argument layouts.
  void bindSlot(const kernelspec::DispatchKernel& kernel);
  // (g) ONE load and ONE store.
  Value loadTensor(int input, const std::vector<Index>& coords);
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value);
  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Value& ordinal, const Value& value);
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value);
  Value loadOutputTensor(int output, const std::vector<Index>& coords);
  void storeArgument(int ordinal, const std::vector<Index>& coords, const Value& value);
  Value loadArgument(int ordinal, const std::vector<Index>& coords);
  // The argumentBase hook stridedElementOffset detects (HasArgumentBase,
  // RowDispatch.h section 5a): the FusedKernelAbi pointer bias
  // (constant(-stridedSpanOf(...).low)), read here instead of recomputed as
  // a private per-Argument `minimum` field. `argument` is the flat
  // kernel-argument ordinal (kernel.inputs then kernel.outputs).
  Index argumentBase(int argument);
  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent): the open kernel's
  // SHAPE_TABLE records, read once per row body in bindSlot
  // (kernelspec::readKernelShapeTable) and held as index values. An argument
  // the table holds is addressed with its run-time strides, bounded by its
  // run-time extents, and biased by its run-time -low; every other argument
  // keeps the bound operand's literals.
  Index argumentStride(int argument, int axis);
  Index argumentExtent(int argument, int axis);
  bool runtimeExtents(int argument) const;
  // HasRuntimeStrides: an argument the table does not hold is addressed with
  // the bound operand's literal strides, so its zero-stride axes drop out of
  // the text exactly as before argumentStride existed.
  bool runtimeStrides(int argument) const;
  kernelspec::KernelShapeTable<Index> shapeTable;
  // ADR-0194 section 5: the open stage, and whether its row loop waits for bindSlot. A stage that counts its rows
  // from the SHAPE_TABLE opens the loop only once bindArguments has read the table in the calling function.
  kernelspec::KernelStage openStage;
  bool deferredRowLoop = false;
  // The open stage-loop regions, innermost last (beginStageLoop / endStageLoop).
  std::vector<mlir::scf::ForOp> openStageLoops;
  // bindSlot's argument binding over kernelPointers, then the SHAPE_TABLE read through them.
  void bindArguments(const kernelspec::DispatchKernel& kernel);
  // The Argument the flat kernel-argument ordinal `argument` names (inputs
  // then outputs); argumentBase's and loadTensor's/storeTensor's shared
  // lookup.
  const Argument& argumentOf(int argument) const;
  // (h) the streams READ / TAKE / CHUNK load through.
  void bindStream(int stream, std::function<Value(Index position, char order)> load);
  const std::function<Value(Index, char)>& stream(int stream) const;
  // (i) index arithmetic.
  Index row();
  Index asIndex(Value value);
  Index constant(LongType v);
  Index add(Index lhs, Index rhs);
  Index subtract(Index lhs, Index rhs);
  Index multiply(Index lhs, Index rhs);
  Index divide(Index lhs, Index rhs);
  Index remainder(Index lhs, Index rhs);
  Index less(Index lhs, Index rhs);
  Index lessEqual(Index lhs, Index rhs);
  Index logicalAnd(Index lhs, Index rhs);
  Index logicalOr(Index lhs, Index rhs);
  Index select(Index condition, Index lhs, Index rhs);
  Index negativeInfinity();
  // (j) schedule regions.
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  // (k) scratch.
  Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const Value& value);
  // ADR-0141 storage views across scratch (HasScratchRetype): `value` reinterpreted at `to`, a type of its width.
  Value retypeScratch(const Value& value, DataType to);

  // Frees every scratch buffer beginKernel allocated, at the builder's
  // insertion point (emitCpuDispatchRange, after the last kernel).
  void releaseScratch();

  // KernelTemplates.h's contiguousChunkedPass Lane hook: dispatches
  // `chunks` calls to `foldBody` (each already specialized, at IR-build time, to its own
  // from/len literal sub-range of the whole array) across samediff::Threads instead of
  // unrolling them sequentially on one thread. Returns `chunks` width-wide FoldStates in
  // t = 0..chunks-1 order, ready for contiguousChunkedPass's existing linear foldMerge. Full
  // design in the out-of-line definition below (after this anonymous namespace closes).
  std::vector<std::vector<Value>> parallelChunks(LongType chunks, int width,
                                                 const std::function<std::vector<Value>(LongType)>& foldBody);

  // The builder, which only an emitting lane has.
  mlir::OpBuilder& ir() const;
};

using CpuExprArgs = kernelspec::ExprStatementArgs<CpuExprLane::Value>;
using CpuTensorArgs = TensorTokenArgs<CpuExprLane::Value>;

// ── scalar type / cast helpers ───────────────────────────────────────────

// The central element spelling (kernelspec/ElementTypeMlir.h, ADR-0154): BOOL
// computes as i1; FP8 has none.
mlir::Type mlirScalarType(mlir::OpBuilder& builder, DataType type) {
  if (mlir::Type result = kernelspec::kspecElementType(builder, type)) return result;
  THROW_EXCEPTION("CpuKernelExprLane: unsupported scalar storage type");
  return {};
}

mlir::Type mlirFloatType(mlir::OpBuilder& builder, DataType type) {
  mlir::Type result = mlirScalarType(builder, type);
  if (!mlir::isa<mlir::FloatType>(result)) {
    THROW_EXCEPTION("CpuKernelExprLane: expected a float storage type");
  }
  return result;
}

// ADR-0141 M1: the mlir::IntegerType and signedness of an INTEGRAL
// invocation's shared compute type. Mirrors MlxKernelExprLane.cpp's
// integerDtype and VulkanOpLowerings.cpp's kernelExprIntegerComputeType --
// the same eight storage types, no BOOL (a comparison's boolean output is a
// separate concern, resolved by mlirIntegralStorageType below).
bool mlirIntegerComputeType(mlir::OpBuilder& builder, DataType type, mlir::IntegerType& out, bool& outSigned) {
  if (!cpuInteger(type)) return false;
  out = builder.getIntegerType(cpuFusedKernelElementBits(type));
  outSigned = !cpuUnsignedCompute(type);
  return true;
}

// An INTEGRAL invocation's output storage type: i1 for a boolean-producing
// row (comparisons), otherwise the same IntegerType mlirIntegerComputeType
// resolves for every other integral row (compute == storage, KernelExpr.h's
// integral contract).
mlir::Type mlirIntegralStorageType(mlir::OpBuilder& builder, DataType type) {
  if (type == DataType::BOOL) return builder.getI1Type();
  mlir::IntegerType result;
  bool unusedSigned = true;
  if (!mlirIntegerComputeType(builder, type, result, unusedSigned)) {
    THROW_EXCEPTION("CpuKernelExprLane: unsupported integral storage type");
  }
  return result;
}

// The mlir type a tensor of storage `type` holds its elements in: f16/bf16/f32/f64,
// i1 for BOOL, or the integer type of its width. The float-storage condition mirrors
// cpuFloat(DataType) below (defined later in this file, so inlined here rather than
// forward-declared) -- HALF/BFLOAT16 hold their own narrow width in storage even though
// they never reach this lane as `compute` (nativeFloatCompute widens them to FLOAT32).
mlir::Type mlirStorageType(mlir::OpBuilder& builder, DataType type) {
  // FLOAT8 / FLOAT8_E5M2: a UINT8 code (ElementTypeMlir.h's kspecElementType
  // asStorage=true spelling), not an integral compute type -- cpuInteger()
  // (ElementTypeTable's FP8 rows are isFloat()) would reject it, so this is
  // resolved directly instead of through mlirIntegralStorageType.
  if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2) return builder.getIntegerType(8);
  // The remaining float kinds after FP8 (HALF/BFLOAT16/FLOAT32/DOUBLE) are
  // exactly ElementTypeTable's isFloat() class now that FP8 returned above,
  // not a locally re-derived four-way OR.
  if (kernelspec::elementTypeInfo(type).isFloat()) return mlirScalarType(builder, type);
  return mlirIntegralStorageType(builder, type);
}

// A primitive scope can be wider OR narrower than its neighbours or the row's
// storage. In particular f32 computation with DOUBLE storage must extend on the
// store side, not emit an invalid truncf f32 -> f64. No fast-math flags: retain
// subnormals, NaNs and signed zero through every real storage boundary.
//
// BFLOAT16 has no direct arith extf/truncf lowering to/from any width besides
// FLOAT32 on this JIT backend, and f64 narrowing straight to a 16-bit format
// double-rounds instead of matching native's single-rounding float16(double)/
// bfloat16(double) constructors -- the same two constraints
// VulkanOpLowerings.cpp's own convertFloat documents and routes around.
// Before this fix every DOUBLE-compute row fed a HALF/BFLOAT16 operand (e.g.
// floordiv/truncatediv/reversemod's doubleFloatSignature) emitted a direct
// bf16<->f64 extf/truncf (or an un-rounded-to-odd f64->f16/bf16 truncf) that
// the MLIR CPU JIT backend override failed to compile ("the MLIR CPU pipeline
// failed to JIT-compile the module"); a plain HALF(f16) <-> DOUBLE(f64) step
// is unaffected and still lowers as a single ExtFOp/TruncFOp.
//
// Every narrowing is the shared composeNarrowFloat (ConversionCompositions.h):
// one rounding, a DOUBLE into a 16-bit format through FLOAT32 rounded to odd,
// every NaN pinned to the target's canonical bits (a plain truncf lets MLIR's
// constant folder canonicalize the payload to 0x7E00 for HALF instead of
// native's 0x7FFF). A widening is exact; BFLOAT16 widens through FLOAT32.
mlir::Value convertFloat(mlir::OpBuilder& builder, mlir::Location loc, mlir::Value value, mlir::Type target) {
  if (value.getType() == target) return value;
  target = kernelspec::kspecWithElementType(value.getType(), mlir::getElementTypeOrSelf(target));
  if (value.getType() == target) return value;
  const DataType from = kernelspec::kspecFloatDataType(value.getType());
  const DataType to = kernelspec::kspecFloatDataType(target);
  kernelspec::MlirConversionLane lane{builder, loc, value.getType()};
  // The one central float conversion (composeFloatConversion, ADR-0154): a HALF NaN widens to its
  // canonical NaN, BFLOAT16 widens through FLOAT32, a narrowing rounds once and pins its NaN.
  return kernelspec::composeFloatConversion(lane, value, from, to);
}

// MlirConversionLane with this lane's float conversions (convertFloat above),
// for the shared compositions that convert at their edges.
struct CpuConversionLane : kernelspec::MlirConversionLane {
  mlir::Value convert(mlir::Value x, DataType from, DataType to) const {
    if (kernelspec::elementTypeInfo(from).isFloat() && kernelspec::elementTypeInfo(to).isFloat())
      return convertFloat(builder, loc, x, typeOf(to));
    return kernelspec::MlirConversionLane::convert(x, from, to);
  }
};

// A literal the walk or template resolved (ExprLiteral): an integer's exact
// bits in the signless integer the lane holds its type in (BOOL's i1,
// IntegralHolding oneBitTruth=true), a float in the compute type.
mlir::Value literalValue(CpuExprLane& lane, const kernelspec::ExprLiteral& literal) {
  if (literal.integral)
    return kernelspec::kspecIntegerConstant(
        *lane.builder, lane.loc, lane.builder->getIntegerType(kernelspec::integralHoldingOf(literal.type, true).bits),
        static_cast<int64_t>(literal.bits));
  auto floatType = mlir::cast<mlir::FloatType>(lane.compute);
  return lane.builder->create<mlir::arith::ConstantOp>(lane.loc, lane.builder->getFloatAttr(floatType, literal.value));
}

// ── libm dispatch ────────────────────────────────────────────────────────
//
// Every transcendental ExprOp calls the same libm symbol the native CPU op
// calls (kernelspec::exprMathFunction), not an MLIR `math`-dialect
// approximation (see the file header).

mlir::ModuleOp enclosingModule(mlir::OpBuilder& builder) {
  mlir::Operation* op = builder.getInsertionBlock()->getParentOp();
  while (op != nullptr && !mlir::isa<mlir::ModuleOp>(op)) op = op->getParentOp();
  if (op == nullptr) {
    THROW_EXCEPTION("CpuKernelExprLane: no enclosing module for a libm declaration");
    return {};
  }
  return mlir::cast<mlir::ModuleOp>(op);
}

// The libm symbol is the scalar C function: its declaration is always the
// scalar element signature, and one module meets the same symbol from scalar
// positions and from CHUNK tiles alike.
mlir::func::FuncOp declareLibm(mlir::OpBuilder& builder, mlir::ModuleOp module, const std::string& name,
                               mlir::FloatType element, int arity) {
  const std::vector<mlir::Type> args(static_cast<size_t>(arity), element);
  const auto fnType = builder.getFunctionType(args, {element});
  if (auto existing = module.lookupSymbol<mlir::func::FuncOp>(name)) {
    if (existing.getFunctionType() != fnType)
      THROW_EXCEPTION(("CpuKernelExprLane: libm symbol " + name + " is already declared with another signature").c_str());
    return existing;
  }
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto fn = builder.create<mlir::func::FuncOp>(module.getLoc(), name, fnType);
  fn.setPrivate();
  return fn;
}

// A tile operand calls the scalar symbol once per lane, the way native's loop
// does; a scalar operand calls it once.
mlir::Value callLibm(mlir::OpBuilder& builder, mlir::Location loc, const char* f32Name, const char* f64Name,
                     mlir::ValueRange args) {
  const mlir::Type type = args[0].getType();
  const auto element = mlir::cast<mlir::FloatType>(mlir::getElementTypeOrSelf(type));
  const std::string name = element.isF64() ? f64Name : f32Name;
  mlir::func::FuncOp fn = declareLibm(builder, enclosingModule(builder), name, element, static_cast<int>(args.size()));
  const auto tile = mlir::dyn_cast<mlir::VectorType>(type);
  if (!tile) return builder.create<mlir::func::CallOp>(loc, fn, args).getResult(0);
  const auto flat = mlir::VectorType::get({tile.getNumElements()}, element);
  std::vector<mlir::Value> flatArgs;
  for (const mlir::Value arg : args)
    flatArgs.push_back(builder.create<mlir::vector::ShapeCastOp>(loc, flat, arg));
  mlir::Value result = flatArgs[0];
  for (int64_t i = 0; i < tile.getNumElements(); i++) {
    std::vector<mlir::Value> lanes;
    for (const mlir::Value arg : flatArgs)
      lanes.push_back(builder.create<mlir::vector::ExtractOp>(loc, arg, std::vector<int64_t>{i}));
    const mlir::Value laneResult = builder.create<mlir::func::CallOp>(loc, fn, lanes).getResult(0);
    result = builder.create<mlir::vector::InsertOp>(loc, laneResult, result, std::vector<int64_t>{i});
  }
  return builder.create<mlir::vector::ShapeCastOp>(loc, tile, result);
}

// ── ExprOp statements (M1) ───────────────────────────────────────────────

CpuExprLane::Value kexprInput(CpuExprLane& lane, const CpuExprArgs& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}


// A compute-space literal follows the invocation's presentation (a CHUNK
// tile); the position carrier stays a position-space scalar.
CpuExprLane::Value kexprConstant(CpuExprLane& lane, const CpuExprArgs& args) {
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  mlir::Value constant = literalValue(lane, literal);
  if (literal.positionCarrier) return constant;
  for (const auto input : lane.inputs)
    if (auto tile = mlir::dyn_cast<mlir::VectorType>(input.getType()))
      return lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, tile.clone(lane.compute), constant);
  return constant;
}

CpuExprLane::Value kexprBitcast(CpuExprLane& lane, const CpuExprArgs& args) {
  const mlir::Value value = *args.a;
  const mlir::Type target = kernelspec::kspecBitcastElement(lane.ir(), mlir::getElementTypeOrSelf(value.getType()));
  if (!target) throw std::logic_error("CpuKernelExprLane: BITCAST needs a same-width IEEE representation");
  return kernelspec::kspecArithBitcast(lane.ir(), lane.loc, value,
      kernelspec::kspecWithElementType(value.getType(), target));
}

CpuExprLane::Value kexprNeg(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) return kernelspec::kspecIntegerNeg(*lane.builder, lane.loc, *args.a);
  return lane.builder->create<mlir::arith::NegFOp>(lane.loc, *args.a);
}

CpuExprLane::Value kexprAbs(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) return kernelspec::kspecIntegerAbs(*lane.builder, lane.loc, *args.a, lane.computeSigned);
  return lane.builder->create<mlir::math::AbsFOp>(lane.loc, *args.a);
}

CpuExprLane::Value kexprSqrt(CpuExprLane& lane, const CpuExprArgs& args) {
  return lane.builder->create<mlir::math::SqrtOp>(lane.loc, *args.a);
}

CpuExprLane::Value kexprAdd(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) return lane.builder->create<mlir::arith::AddIOp>(lane.loc, *args.a, *args.b);
  return lane.builder->create<mlir::arith::AddFOp>(lane.loc, *args.a, *args.b);
}

CpuExprLane::Value kexprSub(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) return lane.builder->create<mlir::arith::SubIOp>(lane.loc, *args.a, *args.b);
  return lane.builder->create<mlir::arith::SubFOp>(lane.loc, *args.a, *args.b);
}

CpuExprLane::Value kexprMul(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) return lane.builder->create<mlir::arith::MulIOp>(lane.loc, *args.a, *args.b);
  return lane.builder->create<mlir::arith::MulFOp>(lane.loc, *args.a, *args.b);
}

CpuExprLane::Value kexprDiv(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral)
    return kernelspec::kspecIntegerDiv(*lane.builder, lane.loc, *args.a, *args.b, lane.computeSigned);
  return lane.builder->create<mlir::arith::DivFOp>(lane.loc, *args.a, *args.b);
}

// truthy() (KernelSpecOpTable.cpp) now emits ExprOp::TRUTH directly
// (ADR-0154), and KernelSpec::validate's validateSignature enforces that a
// raw (unwidened) predicate operand is consumed ONLY by ExprOp::TRUTH -- so a
// CMP_NE/CMP_EQ node here never sees one, and a/b always share the
// invocation's one compute type: a needsReducePosition pass's finalize
// compares the folded INT64 accumulator against a literal kexprConstant
// already rendered at that same INT64 width (its node's own
// positionCarrierConst tag), so this statement needs no width-mismatch
// special case of its own. The former type-mismatch special case
// (kexprTruthCompare, comparing a raw storage value against a re-typed
// constant) is unreachable and removed; see CpuExprLane::kexprTruth for the
// raw-aware statement TRUTH maps to instead.
CpuExprLane::Value kexprCompare(CpuExprLane& lane, const CpuExprArgs& args) {
  // The walk's ordering (ExprStatementArgs::compare): an INTEGRAL row, or a
  // position operand at INT64 under any compute, orders as an integer.
  const kernelspec::ExprCompareOrder& order = args.compareOrder();
  if (!order.isFloat())
    return kernelspec::kspecIntegerCompare(*lane.builder, lane.loc, args.node.op, *args.a, *args.b, order.isSigned());
  mlir::arith::CmpFPredicate pred;
  switch (args.node.op) {
    case ExprOp::CMP_LT: pred = mlir::arith::CmpFPredicate::OLT; break;
    case ExprOp::CMP_LE: pred = mlir::arith::CmpFPredicate::OLE; break;
    case ExprOp::CMP_GT: pred = mlir::arith::CmpFPredicate::OGT; break;
    case ExprOp::CMP_GE: pred = mlir::arith::CmpFPredicate::OGE; break;
    case ExprOp::CMP_EQ: pred = mlir::arith::CmpFPredicate::OEQ; break;
    case ExprOp::CMP_NE: pred = mlir::arith::CmpFPredicate::UNE; break;
    default:
      THROW_EXCEPTION("CpuKernelExprLane: kexprCompare reached a non-comparison op");
      return {};
  }
  return lane.builder->create<mlir::arith::CmpFOp>(lane.loc, pred, *args.a, *args.b);
}

CpuExprLane::Value kexprSelect(CpuExprLane& lane, const CpuExprArgs& args) {
  // ADR-0154: matchPositionProgram's map select(cond, sentinel, REDUCE_POSITION) (or the reverse
  // arm order) pairs the position carrier's own always-INT64 value beside its sentinel; both arms
  // already arrive at that same INT64 width (kexprConstant renders the sentinel's
  // positionCarrierConst-tagged node directly at INT64), so this statement needs no width-mismatch
  // special case of its own.
  mlir::Value b = *args.b;
  mlir::Value c = *args.c;
  if (kernelspec::selectArmAuditTypesDiffer(args.a, &b, &c)) kernelspec::diagnoseSelectArmAudit(args.a, b, c);
  return lane.builder->create<mlir::arith::SelectOp>(lane.loc, *args.a, b, c);
}

// ExprOp::FMA: an explicit single-rounding a*b+c node (contractFmaSumGraph's
// SERIAL_FMA K-step). This lane's own ADD/MUL (kexprAdd/kexprMul above) are
// plain arith.AddFOp/MulFOp and never run any FMA-pairing lookahead at all
// (this lane's NativeFmaPolicy is SEPARATE, hardcoded, because both its JIT
// and AOT code generation lower through MLIREngine's FPOpFusion::Strict
// target -- see CpuKernelExprMetadata.h), which is exactly why
// contractFmaSumGraph's old ADD(MUL) form silently rounded twice here. A
// real mlir::math::FmaOp lowers to llvm.fma, not a split mul/add, under that
// same Strict pipeline (MLIREngine.cpp's FPOpFusion::Strict note already
// cited by rnFma's CPU case in TritonReproducibleArithmetic.cpp -- Strict
// never forms an IMPLICIT fma, but an explicit math.fma in the IR still
// lowers to the one llvm.fma intrinsic, never decomposed). Never gated by
// the lane's SEPARATE NativeFmaPolicy, which only governs whether
// kexprAdd/kexprSub's own (nonexistent, here) pattern-contraction would
// fire -- this statement always builds the real fused op for an explicit
// FMA node, Hexagon included (CpuKernelExprMetadata.h re-registers this same
// table verbatim). mlir::math::FmaOp verifies floating-point operands and has
// no integer or i1 form; no INTEGER/BOOL dtype domain is declared for FMA
// because it has no integral meaning (exprOpHasIntegralMeaning is false,
// KernelExpr.h), so KernelSpec::validate never admits it into an INTEGER or
// BOOL body.
CpuExprLane::Value kexprFma(CpuExprLane& lane, const CpuExprArgs& args) {
  return lane.builder->create<mlir::math::FmaOp>(lane.loc, *args.a, *args.b, *args.c);
}

CpuExprLane::Value kexprLogical(CpuExprLane& lane, const CpuExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::NOT: {
      mlir::Value t = lane.builder->create<mlir::arith::ConstantOp>(lane.loc, lane.builder->getBoolAttr(true));
      return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, t);
    }
    case ExprOp::AND: return lane.builder->create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::OR: return lane.builder->create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    default: break;
  }
  THROW_EXCEPTION("CpuKernelExprLane: kexprLogical reached a non-logical op");
  return {};
}

// A conversion barrier at the op's own storage mid-expression (STORAGE_ROUND,
// KernelExpr.h: round to the op's storage dtype, then return to compute
// dtype): the shared composeStorageRoundFrom from the float the operand is held
// in -- a computeType scope can make it wider than the node's compute type --
// into the op's storage dtype, a float, integer or BOOL alike, returned in
// lane.compute, the type the typed plan holds the node in (ADR-0161;
// typeExprWalk's STORAGE_ROUND rule): the walk's compute type, or the node's
// own scope.
CpuExprLane::Value kexprStorageRound(CpuExprLane& lane, const CpuExprArgs& args) {
  const DataType held = kernelspec::kspecFloatDataType(args.a->getType());
  const DataType compute = kernelspec::kspecFloatDataType(lane.compute);
  if (held == DataType::UNKNOWN || compute == DataType::UNKNOWN || lane.storageType == DataType::UNKNOWN)
    return *args.a;
  CpuConversionLane conv{{*lane.builder, lane.loc, args.a->getType()}};
  return kernelspec::composeStorageRoundFrom(conv, *args.a, held, lane.storageType, compute);
}

CpuExprLane::Value kexprLibm(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.integral) {
    // Only FLOOR/CEIL/ROUND/RINT/TRUNC are in exprOpHasIntegralMeaning among
    // this table's libm-routed ops (identity, per KernelExpr.h's integral
    // contract); KernelSpec::validate already rejects an integral body that
    // reaches any transcendental op here, so this never falls through.
    switch (args.node.op) {
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC:
        return *args.a;
      default:
        THROW_EXCEPTION("CpuKernelExprLane: kexprLibm reached a non-integral-meaning op under INTEGRAL compute");
        return {};
    }
  }
  const kernelspec::ExprMathFunction& fn = kernelspec::exprMathFunction(args.node.op);
  if (!fn) {
    THROW_EXCEPTION("CpuKernelExprLane: no libm function for this ExprOp");
    return {};
  }
  std::vector<mlir::Value> callArgs{*args.a};
  if (fn.arity == 2) callArgs.push_back(*args.b);
  return callLibm(*lane.builder, lane.loc, fn.f32, fn.f64, callArgs);
}

CpuExprLane::Value kexprBitwise(CpuExprLane& lane, const CpuExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::BIT_AND: return lane.builder->create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_OR: return lane.builder->create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_XOR: return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_NOT: {
      mlir::Value allOnes = lane.builder->create<mlir::arith::ConstantOp>(
          lane.loc, lane.builder->getIntegerAttr(args.a->getType(), -1));
      return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, allOnes);
    }
    default: break;
  }
  THROW_EXCEPTION("CpuKernelExprLane: kexprBitwise reached a non-bitwise op");
  return {};
}

// truthy() (KernelSpecOpTable.cpp) now emits ExprOp::TRUTH directly
// (ADR-0154) instead of CMP_NE against a re-typed zero: native truthiness of
// the operand, read in whatever type it is actually held in -- its own raw
// storage type when the MAP walk kept a predicate operand unwidened
// (ExprStatementArgs::rawTruthinessOf), the node's own compute type
// otherwise (args.a is already one or the other by the time this statement
// runs: emitTypedPrimitive's convert() leaves a raw/predicate operand alone
// and widens everything else to lane.compute). ConversionCompositions.h's
// composeTruth is the one definition (NaN true, +-0 false, every subnormal
// true -- the C++ bool conversion, which no comparison-based test can
// reproduce if the lane's compares ever flushed); used unconditionally here
// rather than composing the plain CMP_NE-vs-0 so this statement stays exact
// regardless of float environment.
CpuExprLane::Value kexprTruth(CpuExprLane& lane, const CpuExprArgs& args) {
  // A raw BOOL predicate keeps BOOL's one storage byte (i8), not BOOL's 1-bit
  // canonical type (kspecRawTruthDataType); any other operand is tested in the
  // type its own mlir value holds (kspecOperandDataType), never the compute
  // type by assumption -- an unmarked comparison result is i1.
  const DataType type = kernelspec::kspecOperandDataType(
      *args.a, kernelspec::kspecRawTruthDataType(*args.a, args.rawTruthinessOf(args.node.a)), lane.computeSigned);
  kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.a->getType()};
  return kernelspec::composeTruth<kernelspec::MlirConversionLane, mlir::Value>(conv, *args.a, type);
}

// A lane implements CONVERT only by dispatching to the ConversionCompositions.h
// composition it already uses for explicit casts (CpuIRBuilder::castStorage ->
// convertCpuCastValue): a lane owns no other conversion code. castStorage takes
// explicit DataType source/dest parameters (unlike this lane's own float<->float
// convertFloat, it does not infer the source from the mlir::Value's own type);
// the source is the walk's (kernelspec::exprConvertSource, KernelExprEmitter.h).
CpuExprLane::Value kexprConvert(CpuExprLane& lane, const CpuExprArgs& args) {
  const DataType from = kernelspec::exprConvertSource(*lane.graph, args, lane.boundCompute());
  const DataType to = kernelspec::exprConvertTarget(args.node);
  return CpuIRBuilder::castStorage(*lane.builder, lane.loc, *args.a, from, to, lane.builder->getContext());
}

// SHL/SHR are exprOpIsIntegralOnly -- this table entry is only ever reached
// with lane.integral set. Previously used ShRSIOp unconditionally for SHR
// (wrong for an unsigned compute type) with no shift-count clamp (poison on
// a count of bits(T) or more); kspecIntegerShift fixes both.
CpuExprLane::Value kexprShift(CpuExprLane& lane, const CpuExprArgs& args) {
  return kernelspec::kspecIntegerShift(*lane.builder, lane.loc, *args.a, *args.b, lane.computeSigned,
                                      args.node.op == ExprOp::SHL);
}

// ExprOp::MUL_HI: high half of the unsigned widening product, regardless of
// T's own signedness. arith.mului_extended is the same exact native op
// Vulkan's VulkanOpLowerings.cpp kexprMulHi maps to; the CPU-MLIR lowering
// path shares the arith dialect, so this is a map(), not a compose().
CpuExprLane::Value kexprMulHi(CpuExprLane& lane, const CpuExprArgs& args) {
  auto extended = lane.builder->create<mlir::arith::MulUIExtendedOp>(lane.loc, *args.a, *args.b);
  return extended.getHigh();
}

// ExprOp::POSITION_WORD: the destination element's own flat linear output
// index. `lane.position` is already exactly that value -- the enclosing
// positions() body's `at`, or the row itself (see the struct comment above) --
// so this leaf needs no new per-element computation, only the shared Philox
// counter split (KernelExprMlirEmitter.h's kspecPositionWord; ADR-0141 RNG
// contract, ADR-0126) into the compute type: one zero-extended 32-bit word,
// even in a 64-bit integral domain. node.index selects low (0) or high (1);
// ExprGraph::validate() rejects any other value.
CpuExprLane::Value kexprPositionWord(CpuExprLane& lane, const CpuExprArgs& args) {
  return kernelspec::kspecPositionWord(*lane.builder, lane.loc, lane.position, args.node.index, lane.compute);
}

// An `index` value (this lane's 64-bit addressing form: a position, a coordinate) as the integer type `integer`:
// one IndexCast, exact for a 64-bit target and a two's-complement wrap for a narrower one. THROWs when `integer`
// is not an integer type (BOOL included). The lane's one index -> integer rule.
mlir::Value cpuIndexAsInteger(CpuExprLane& lane, mlir::Value value, mlir::Type integer, const char* who) {
  if (!mlir::isa<mlir::IntegerType>(integer) || integer.getIntOrFloatBitWidth() == 1)
    THROW_EXCEPTION((std::string("CpuKernelExprLane: ") + who + " casts an index to a non-integer type").c_str());
  return lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, integer, value);
}

// ExprOp::OUTPUT_COORD: the destination element's own coordinate along output axis `args.node.index`,
// folded from `lane.position` (the same flat value POSITION_WORD reads) under the open kernel's own
// output-0 shape (kernelOutputs[0].shape -- KernelExprMlirEmitter.h's kspecReadAxisCoordinate; ADR-0134).
// Converted to the type the plan holds the node in: a plain IndexCast to that integer type under an integral
// row (args.held -- INT64 where the plan holds the coordinate as a position, never narrowed to a narrower
// walk type), an IndexCast to i64 then UIToFP under a float row (the coordinate is always non-negative, so
// unsigned-to-float is exact up to the compute width).
mlir::Type cpuIntegralHeldType(CpuExprLane& lane, const CpuExprArgs& args) {
  return args.held != DataType::UNKNOWN && kernelspec::elementTypeInfo(args.held).isInteger()
             ? mlirScalarType(*lane.builder, args.held)
             : lane.compute;
}

CpuExprLane::Value kexprOutputCoord(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.kernelOutputs.empty())
    THROW_EXCEPTION("CpuKernelExprLane: OUTPUT_COORD reached before the open kernel bound an output shape");
  mlir::Value coord = kernelspec::kspecReadAxisCoordinate(*lane.builder, lane.loc, lane.position,
                                                          lane.stageSpace,
                                                          static_cast<int>(args.node.index));
  if (lane.integral) return cpuIndexAsInteger(lane, coord, cpuIntegralHeldType(lane, args), "OUTPUT_COORD");
  mlir::Value asInt = lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.builder->getI64Type(), coord);
  return lane.builder->create<mlir::arith::UIToFPOp>(lane.loc, lane.compute, asInt);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` under the same shape kexprOutputCoord
// unravels `lane.position` against (lane.stageSpace -- KernelExprMlirEmitter.h's kspecOutputAxisExtent, which
// resolves a negative index from the end through exprOutputCoordAxis). The shape is frozen when the kernel is
// built, so the value is one `index` constant, converted to the row's compute type exactly as kexprOutputCoord
// converts a coordinate: a plain IndexCast under an integral row, an IndexCast to i64 then UIToFP under a float
// row (an extent is never negative, so the unsigned conversion is exact up to the compute width).
CpuExprLane::Value kexprOutputExtent(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.kernelOutputs.empty())
    THROW_EXCEPTION("CpuKernelExprLane: OUTPUT_EXTENT reached before the open kernel bound an output shape");
  const LongType extent = kernelspec::kspecOutputAxisExtent(lane.stageSpace, static_cast<int>(args.node.index));
  mlir::Value constant = lane.builder->create<mlir::arith::ConstantIndexOp>(lane.loc, extent);
  if (lane.integral) return cpuIndexAsInteger(lane, constant, cpuIntegralHeldType(lane, args), "OUTPUT_EXTENT");
  mlir::Value asInt = lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.builder->getI64Type(), constant);
  return lane.builder->create<mlir::arith::UIToFPOp>(lane.loc, lane.compute, asInt);
}

// ExprOp::SCALAR_INTEGRAL: runtime integral scalar `args.node.index` of the call (KernelExpr.h), read from the open
// kernel's SHAPE_TABLE integral word (ADR-0194, ruling 4551550c: RowDispatch::integralScalarSources, read once per
// row body by readKernelShapeTable into KernelShapeTable::arguments; R2: the emitted range member's own words,
// KernelShapeTable::memberArguments[activeRangeMember()]) -- a value of the call the plan refreshes
// before every run, never a constant of this module, so one artifact serves every argument value. Held as the exact
// INT64 the typed plan states under every walk (an integral row's position included, args.held); a float consumer
// converts it where it reads it (emitTypedPrimitive's operand conversion), never here.
CpuExprLane::Value kexprScalarIntegral(CpuExprLane& lane, const CpuExprArgs& args) {
  if (lane.kernelOutputs.empty())
    THROW_EXCEPTION("CpuKernelExprLane: SCALAR_INTEGRAL reached before the open kernel bound its arguments");
  const int member = kernelspec::activeRangeMember();
  const auto& spans = lane.shapeTable.memberArguments;
  if (member < 0 || static_cast<size_t>(member) >= spans.size() || args.node.index < 0)
    THROW_EXCEPTION("CpuKernelExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const auto& span = spans[static_cast<size_t>(member)];
  const size_t word = kernelspec::integralScalarArgumentWord(span, args.node.index);
  if (word >= span.end || word >= lane.shapeTable.arguments.size())
    THROW_EXCEPTION("CpuKernelExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  return cpuIndexAsInteger(lane, lane.shapeTable.arguments[word], cpuIntegralHeldType(lane, args), "SCALAR_INTEGRAL");
}

// ExprOp::INPUT_GATHER: reads input `args.gatherInput` at the coordinates `args.gatherCoords` already
// gives (one already-emitted value per axis of that input, in that input's own real axis order --
// ExprGraph::gatherInfo's contract; emitExpr/KernelExprEmitter.h populates both fields before calling
// this statement). Delegates directly to CpuExprLane::loadTensor (section (g)'s one computed-coordinate
// load, already shared with the WIDEN/NARROW/... tensor-level statements below): the same
// kernelspec::stridedElementOffset + raw load this lane uses for every other computed-index read, so
// INPUT_GATHER adds no new addressing primitive, only a new caller of the existing one. asIndex converts
// each already-compute-typed coordinate value into the `index`-typed value loadTensor's Index needs (see
// CpuExprLane::asIndex); out-of-range coordinates are the row's own responsibility (ExprOp::INPUT_GATHER's
// doc comment) -- this statement does not clamp. Returns the element in its stored type: the walk converts
// it (KernelExprEmitter.h's ExprGatherSources).
CpuExprLane::Value kexprInputGather(CpuExprLane& lane, const CpuExprArgs& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("CpuKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  std::vector<CpuExprLane::Index> coords;
  coords.reserve(args.gatherCoords->size());
  for (const CpuExprLane::Value& coord : *args.gatherCoords) coords.push_back(lane.asIndex(coord));
  return lane.loadTensor(args.gatherInput, coords);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's foldStep binds
// lane.reduceFoldPosition for the duration of this pass's step .map() call, to the same per-chunk position
// Value e.positions() already builds for the index-pair fold's own position slot -- CPU's own loop index.
CpuExprLane::Value kexprReduceOrdinal(CpuExprLane& lane, const CpuExprArgs&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("CpuKernelExprLane: REDUCE_POSITION reached outside a REDUCE pass's own step");
  return *lane.reduceFoldPosition;
}

// ExprOp::BOUNDED_LOOP: the shared bounded/data-dependent
// loop construct IGAMMA/IGAMMAC compose into (KernelExpr.h's ExprOp::
// BOUNDED_LOOP doc comment; KernelExprMath.cpp's composeIgammaSeries/
// composeIgammaContinuedFraction), as one scf::WhileOp following this op's
// own (K carried -> K+1: K next-carried + trailing continue flag) loopStep
// convention: args.loopStep is called once per before-region pass to get
// both the fresh continuation flag and the fresh carried values in one call
// (the one place the loop body's math -- authored once in
// composeIgamma/composeIgammac -- runs, per ExprStatementArgs::loopStep's own
// doc comment). An outer select(within, next, current) -- absent from
// composeIgammaSeries/composeIgammaContinuedFraction, which only freeze
// against their own stillOpen -- guards against taking a (loopCap+1)-th
// update when the cap is hit on a non-converged input, matching native's
// `for (i = 0; i < cap; i++)` bound exactly instead of off-by-one.
CpuExprLane::Value kexprBoundedLoop(CpuExprLane& lane, const CpuExprArgs& args) {
  mlir::OpBuilder& builder = *lane.builder;
  const mlir::Location loc = lane.loc;
  if (args.loopInitial == nullptr || args.loopOutputs == nullptr || !args.loopStep || args.loopCap < 0)
    throw std::logic_error("CpuKernelExprLane: BOUNDED_LOOP needs state, outputs, step and a nonnegative cap");
  const std::vector<mlir::Value>& initial = *args.loopInitial;
  const size_t k = initial.size();
  auto ci64 = [&](int64_t v) { return builder.create<mlir::arith::ConstantOp>(loc, builder.getI64IntegerAttr(v)); };

  std::vector<mlir::Value> init{ci64(0)};
  init.insert(init.end(), initial.begin(), initial.end());
  std::vector<mlir::Type> types;
  types.reserve(init.size());
  for (mlir::Value v : init) types.push_back(v.getType());
  std::vector<mlir::Location> locs(init.size(), loc);

  auto loop = builder.create<mlir::scf::WhileOp>(loc, types, init);
  auto* before = builder.createBlock(&loop.getBefore(), {}, types, locs);
  builder.setInsertionPointToStart(before);
  mlir::Value counter = before->getArgument(0);
  std::vector<mlir::Value> carried(before->getArguments().begin() + 1, before->getArguments().end());
  mlir::Value within =
      builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, counter, ci64(args.loopCap));
  // KernelExprEmitter.h's emitNode() calls this Statement directly for
  // BOUNDED_LOOP (bypassing the node policy (CpuComputeScope), which would otherwise rescope a
  // *copy* of `lane` -- invisible to args.loopStep's recursive emitExpr
  // walk, which closes over this same `lane` reference, not that copy).
  // Force the node's own annotated precision directly on `lane` itself for
  // exactly the loopStep call below, then restore it: every leaf/arithmetic
  // node loopStep's recursive walk reaches (composeIgammaSeries/
  // composeIgammaContinuedFraction's loop body) carries no computeType of
  // its own, so it inherits whatever `lane.compute`/`lane.integral` already
  // holds, same as CpuComputeScope would have scoped an ordinary node.
  const mlir::Type savedCompute = lane.compute;
  const bool savedIntegral = lane.integral;
  const bool savedSigned = lane.computeSigned;
  const int savedIntBits = lane.computeIntBits;
  const DataType savedType = lane.computeType;
  if (args.node.computeType != DataType::UNKNOWN) {
    cpuApplyNodeScopeState(lane, args.node);
    lane.compute = mlirScalarType(builder, args.node.computeType);
  }
  std::vector<mlir::Value> next = args.loopStep(carried);  // K next-carried + trailing continue flag
  lane.compute = savedCompute;
  lane.integral = savedIntegral;
  lane.computeSigned = savedSigned;
  lane.computeIntBits = savedIntBits;
  lane.computeType = savedType;
  if (next.size() != k + 1 || !next.back() || !next.back().getType().isInteger(1))
    throw std::logic_error("CpuKernelExprLane: BOUNDED_LOOP must return its carried values and one i1 predicate");
  for (size_t i = 0; i < k; ++i)
    if (!next[i] || next[i].getType() != carried[i].getType())
      throw std::logic_error("CpuKernelExprLane: BOUNDED_LOOP changed a carried value type");
  mlir::Value continueFlag = next.back();
  mlir::Value more = builder.create<mlir::arith::AndIOp>(loc, within, continueFlag);
  std::vector<mlir::Value> forwarded{counter};
  for (size_t i = 0; i < k; ++i)
    forwarded.push_back(builder.create<mlir::arith::SelectOp>(loc, within, next[i], carried[i]));
  builder.create<mlir::scf::ConditionOp>(loc, more, forwarded);

  auto* after = builder.createBlock(&loop.getAfter(), {}, types, locs);
  builder.setInsertionPointToStart(after);
  mlir::Value nextCounter = builder.create<mlir::arith::AddIOp>(loc, after->getArgument(0), ci64(1));
  std::vector<mlir::Value> yields{nextCounter};
  for (size_t i = 1; i < after->getArguments().size(); ++i) yields.push_back(after->getArgument(i));
  builder.create<mlir::scf::YieldOp>(loc, yields);

  builder.setInsertionPointAfter(loop);
  args.loopOutputs->assign(loop.getResults().begin() + 1, loop.getResults().end());
  return CpuExprLane::Value{};
}

using CpuExprTable = kernelspec::ExprLaneTable<CpuExprLane>;

// Keep node results in their declared precision, not the invocation's precision:
// rounding a scoped f64 result to the outer f32 after each node would destroy a
// native-double subexpression (e.g. FloorDiv). Each consumer, including an
// unannotated one, converts its numeric operands to its OWN compute precision.
// Predicates stay i1, so SELECT never casts its condition to floating point,
// and a raw predicate input keeps its storage type (CpuExprLane::kexprTruth;
// KernelSpec::validate's validateSignature guarantees only a TRUTH node's
// child can be raw here).
// A statement is elementwise and broadcasts numpy-style: a scalar operand
// meeting a K tile in another operand is that tile's splat (kexprBroadcast).
mlir::Value spreadToTile(CpuExprLane& lane, mlir::Value value, mlir::VectorType tile) {
  if (!value || !tile || mlir::isa<mlir::VectorType>(value.getType())) return value;
  return lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, tile.clone(value.getType()), value);
}

mlir::VectorType operandTile(const CpuExprArgs& args) {
  for (const mlir::Value* operand : {args.a, args.b, args.c})
    if (operand && *operand)
      if (const auto tile = mlir::dyn_cast<mlir::VectorType>(operand->getType())) return tile;
  return {};
}

CpuExprLane::Value emitTypedPrimitive(CpuExprLane& lane, const CpuExprArgs& args,
                                    CpuExprTable::Statement original) {
  const mlir::VectorType tile = operandTile(args);
  if (lane.integral) {
    const mlir::Value a = args.a ? spreadToTile(lane, *args.a, tile) : mlir::Value(),
                      b = args.b ? spreadToTile(lane, *args.b, tile) : mlir::Value(),
                      c = args.c ? spreadToTile(lane, *args.c, tile) : mlir::Value();
    CpuExprArgs spread = args;
    spread.a = args.a ? &a : nullptr;
    spread.b = args.b ? &b : nullptr;
    spread.c = args.c ? &c : nullptr;
    const auto result = original(lane, spread);
    // An index result is a position: held in the plan's integer type (INT64 for a position), never truncated to a
    // narrower walk compute type.
    if (result && result.getType().isIndex())
      return cpuIndexAsInteger(lane, result, cpuIntegralHeldType(lane, args), "an index-valued statement");
    return result;
  }
  // Operand `slot` (child node `child`) in the type the typed plan reads it in
  // (ADR-0161; ExprStatementArgs::operandTypeOf): converted exactly where the
  // child holds another type (heldTypeOf), into the plan's float type -- the
  // scope under a scoped node, the operands' common type otherwise -- never
  // into a width of this lane's own. A raw predicate keeps its storage type:
  // the walk passes it raw (rawTruthinessOf, a MAP input that skipped WIDEN),
  // and validateSignature (KernelSpec::validate) enforces that only
  // ExprOp::TRUTH ever consumes such a child, so that statement is the only
  // one that meets one. An operand the plan reads as a condition, a position
  // or an integer is only spread to the tile. An integer the plan reads as a
  // float -- the operand of a scoped node CpuComputeScope::scope promoted out
  // of an INTEGRAL walk -- converts through the signedness of the type its
  // child holds, which a signless iN does not carry.
  auto convert = [&](const mlir::Value* value, int slot, int32_t child) -> mlir::Value {
    if (!value || !*value) return {};
    const mlir::Value spread = spreadToTile(lane, *value, tile);
    if (args.rawTruthinessOf(child) != DataType::UNKNOWN) return spread;
    const DataType to = args.operandTypeOf(slot);
    const DataType from = args.heldTypeOf(child);
    const mlir::Type target = kernelspec::kspecFloatElementType(*lane.builder, to);
    if (!target || from == DataType::UNKNOWN || from == to) return spread;
    const mlir::Type element = mlir::getElementTypeOrSelf(spread.getType());
    if (mlir::isa<mlir::FloatType>(element)) return convertFloat(*lane.builder, lane.loc, spread, target);
    const auto integer = mlir::dyn_cast<mlir::IntegerType>(element);
    if (!integer) return spread;
    const mlir::Type vectorTarget = kernelspec::kspecWithElementType(spread.getType(), target);
    return integer.getWidth() == 1 || kernelspec::elementTypeInfo(from).comparesUnsigned()
               ? mlir::Value(lane.ir().create<mlir::arith::UIToFPOp>(lane.loc, vectorTarget, spread))
               : mlir::Value(lane.ir().create<mlir::arith::SIToFPOp>(lane.loc, vectorTarget, spread));
  };
  const mlir::Value a = convert(args.a, 0, args.node.a), b = convert(args.b, 1, args.node.b),
                    c = convert(args.c, 2, args.node.c);
  // The args copied whole (raw truthiness, the loop fields), only a / b / c
  // replaced (ADR-0154).
  CpuExprArgs typed = args;
  typed.a = args.a ? &a : nullptr;
  typed.b = args.b ? &b : nullptr;
  typed.c = args.c ? &c : nullptr;
  // The result is the statement's own: it returns the type the plan holds the
  // node in (a scoped node its scope, a CONVERT its target, a gather the type
  // its source holds, a raw predicate INPUT its storage type), and the walk's
  // cross-check verifies that for every node the plan decides
  // (KernelExprEmitter.h's requireHeldValueType, through exprValueType).
  // Nothing converts it here, so a statement that returns another type is
  // reported with the node, the op and both types.
  // The function-boundary family's float-scoped node feeds an explicit
  // CONVERT(storage) node the walk built in-graph (composeIntegralFloatReturn,
  // KernelExprMath.cpp), which this lane's kexprConvert already narrows
  // through CpuIRBuilder::castStorage's SATURATING_FLOAT_TO_INT rule --
  // truncating here too (a plain, non-saturating FPToSIOp/FPToUIOp) would
  // narrow the same value twice, with the wrong rule the second time.
  return original(lane, typed);
}

template <CpuExprTable::Statement Statement>
CpuExprLane::Value typedPrimitive(CpuExprLane& lane, const CpuExprArgs& args) {
  return emitTypedPrimitive(lane, args, Statement);
}


// The lane's compute-type node policy (kernelspec/NodePolicyTemplates.h,
// ADR-0154): an INTEGRAL walk runs every unannotated node unscoped; a node
// annotated with computeType runs on a copy computing in that type (f32 / f64,
// or an integer / BOOL type) --
// meaningful inside an INTEGRAL walk too (exprIntegralComposition,
// KernelExprMath.cpp, emits POW/ATAN2/EXP/LOG/... at a non-float storage as
// exactly this kind of node, mirroring native's generic
// platformmath.h p_pow<T>/p_atan2<T>/... fallback), in which case the scope
// also flips `integral` to false and records the outer integer type in
// `promotedComputeType` so emitTypedPrimitive's statement wrapper converts
// the real integer operands in and truncates the float result back out.
// noContraction is already stronger than required on this lane: no statement
// looks through a child or emits fma, no arith op carries `contract`, and both
// JIT and AOT code generation use MLIREngine's FPOpFusion::Strict target.
// These are separate correctly-rounded primitives, not an inert marker that
// downstream codegen may fuse. Do not disable graph fusion or parallel loops.
struct CpuComputeScope : kernelspec::DefaultComputeScope<CpuExprLane> {
  static kernelspec::RouteVerdict admit(const CpuExprLane&, const kernelspec::ExprNode& node) {
    return cpuAdmitComputeScope(node);
  }
  static bool passThrough(const CpuExprLane&, const kernelspec::ExprNode& node) {
    return node.computeType == DataType::UNKNOWN;
  }
  static void scope(CpuExprLane& scoped, const CpuExprLane& outer, const kernelspec::ExprNode& node) {
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(node.computeType);
    // Only a float scope is promoted out of an INTEGRAL walk: its integer operands convert in and
    // its float result truncates back to the outer integer type.
    scoped.promotedComputeType = outer.integral && info.isFloat() ? outer.compute : mlir::Type();
    scoped.compute = mlirScalarType(*outer.builder, node.computeType);
    cpuApplyNodeScopeState(scoped, node);
  }
  // scope() above needs a real builder (mlirScalarType(*outer.builder, ...)), which
  // the admission-only dry-run lane (CpuExprLane's default construction,
  // cpuCompilerAdmissionDrift) never has -- only rescope the type state here,
  // the fields a node's own per-op admission (none of today's computeType ops
  // register one) could read; cpuAdmitNodePolicy below does the same for the
  // separate metadata lane.
  static void scopeAdmission(CpuExprLane& scoped, const CpuExprLane&, const kernelspec::ExprNode& node) {
    cpuApplyNodeScopeState(scoped, node);
  }
  // Operand `child` in the INTEGER type the typed plan reads it in (KernelExprTyping.cpp: a scoped node promotes
  // its numeric operands into the scope). An integer scope (RowDispatchSelect's Int64Index, creluIndex, the
  // INPUT_LAST_AXIS_AT coordinate, an INT32 quotient) makes the scoped copy integral, and emitTypedPrimitive's
  // integral branch converts nothing, so the promotion is realized here: an integer extends by the signedness of
  // the type it is held in (BOOL, a 1-bit truth value, zero-extends) or wraps into a narrower scope, and a float
  // goes through the shared CAST composition (castStorage), the conversion kexprConvert uses. A float target is
  // left to emitTypedPrimitive's own conversion. The policy calls this only where the held type differs.
  static CpuExprLane::Value operand(CpuExprLane& scoped, const CpuExprLane&, const Args& args, int32_t child,
                                    const CpuExprLane::Value& value) {
    if (!value) return value;
    const int slot = child == args.node.a ? 0 : child == args.node.b ? 1 : 2;
    const DataType to = args.operandTypeOf(slot);
    // The hook names the child, not the slot: a node reading one child in two slots (x op x) is converted once per
    // slot with slot 0's type, which is right only when the plan reads every such slot in one type.
    const int32_t slotChildren[3] = {args.node.a, args.node.b, args.node.c};
    for (int other = slot + 1; other < 3; ++other) {
      if (slotChildren[other] != child || args.operandTypeOf(other) == to) continue;
      const std::string message = "CpuKernelExprLane: node " + std::string(kernelspec::exprOpName(args.node.op)) +
                                  " reads child " + std::to_string(child) + " in slots " + std::to_string(slot) +
                                  " and " + std::to_string(other) + " as " + DataTypeUtils::asString(to) + " and " +
                                  DataTypeUtils::asString(args.operandTypeOf(other)) +
                                  ", which one per-child conversion cannot realize";
      THROW_EXCEPTION(message.c_str());
    }
    if (!kernelspec::elementTypeInfo(to).isInteger()) return value;
    const DataType from = args.heldTypeOf(child);
    const mlir::Type valueElement = mlir::getElementTypeOrSelf(value.getType());
    const mlir::Type targetElement = mlirScalarType(*scoped.builder, to);
    const mlir::Type target = kernelspec::kspecWithElementType(value.getType(), targetElement);
    if (value.getType() == target) return value;
    // A position is this lane's `index` value (the plan holds it as INT64); it is never negative, so the plain
    // IndexCast the lane's other position conversions use is exact into any integer scope that holds it.
    if (mlir::isa<mlir::IndexType>(valueElement))
      return scoped.builder->create<mlir::arith::IndexCastOp>(scoped.loc, target, value);
    if (mlir::isa<mlir::FloatType>(valueElement))
      return CpuIRBuilder::castStorage(*scoped.builder, scoped.loc, value, kernelspec::kspecFloatDataType(value.getType()),
                                       to, scoped.builder->getContext());
    const auto integer = mlir::dyn_cast<mlir::IntegerType>(valueElement);
    if (!integer) THROW_EXCEPTION("CpuKernelExprLane: an integer-scoped operand needs an integer or float value");
    const unsigned fromBits = integer.getWidth();
    const unsigned toBits = targetElement.getIntOrFloatBitWidth();
    if (toBits < fromBits) return scoped.builder->create<mlir::arith::TruncIOp>(scoped.loc, target, value);
    const bool fromSigned = fromBits != 1 && !kernelspec::elementTypeInfo(from).comparesUnsigned() &&
                            from != DataType::BOOL;
    if (fromSigned) return scoped.builder->create<mlir::arith::ExtSIOp>(scoped.loc, target, value);
    return scoped.builder->create<mlir::arith::ExtUIOp>(scoped.loc, target, value);
  }
};

const kernelspec::ExprLaneTable<CpuExprLane>& cpuExprTable() {
  static const kernelspec::ExprLaneTable<CpuExprLane> table = [] {
    kernelspec::ExprLaneTable<CpuExprLane> lane;
#define SD_CPU_MAP(OP, STATEMENT, ADMISSION) lane.map(ExprOp::OP, STATEMENT, ADMISSION);
#define SD_CPU_COMPOSE(OP) lane.compose(ExprOp::OP);
#define SD_CPU_LIBM(STATEMENT) \
    for (int op = 0; op < kernelspec::kExprOpCount; ++op) \
      if (kernelspec::exprMathFunction(static_cast<ExprOp>(op))) lane.map(static_cast<ExprOp>(op), STATEMENT);
    SD_CPU_EXPR_TRANSLATIONS(CpuExprLane, SD_CPU_MAP, SD_CPU_COMPOSE, SD_CPU_LIBM)
#undef SD_CPU_MAP
#undef SD_CPU_COMPOSE
#undef SD_CPU_LIBM
    // everyNode: an unscoped node passes through the policy too, so an operand the typed plan reads in another
    // type than its child holds (INT64 beside a position) is converted (NodePolicyTemplates.h's passThrough branch).
    kernelspec::scopedComputeNodePolicy<CpuExprLane, CpuComputeScope>(lane, /*everyNode=*/true);
    lane.seal(kernelspec::kEngineCpuMlir);
    return lane;
  }();
  return table;
}

// ── TensorOp statements (M3) ─────────────────────────────────────────────
//
// Host reductions keep {lanes:1, group:1, blocks:1}. CONTRACT is EXPANDed
// (CpuKernelExprMetadata.h): one K position per round, a chain of its own that
// is independent of that scalar reduction order.

LongType numelOf(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}

void requireScalarShape(const std::vector<LongType>& shape, const char* op) {
  if (numelOf(shape) != 1) {
    const std::string message = std::string("CpuKernelExprLane: ") + op +
                                " reached a non-scalar shape; the CPU kernel lane is scalar-only (order={1,1,1})";
    THROW_EXCEPTION(message.c_str());
  }
}

// The DataType `lane.compute` holds: FLOAT32 or DOUBLE, or an INTEGRAL
// invocation's integer type, whose signedness the lane keeps apart because
// mlir integers are signless.
// A latent gap: a selection's own
// BOOL-value row (integralSelectionSignature(KDT_BOOL), select's and Where's
// one truthSelectionSignatures list) resolves lane.compute to i1,
// unsigned (emitCpuKernelExprSlot's own BOOL branch, mirroring
// mlirIntegralStorageType's BOOL mapping) -- width 1 fell through this
// switch's `default` and came back DataType::UINT64. The one caller
// (kexprWiden) only reaches that default when `value.getType() !=
// lane.compute`, which select/where's BOOL-value row never does (x and y are
// always already i1, same as compute), so this was unreachable for any row
// registered today, not silently wrong in a passing test -- still a real
// contract violation of this function's own doc comment above.
DataType cpuComputeDataType(const CpuExprLane& lane) {
  if (lane.compute.isF64()) return DataType::DOUBLE;
  if (mlir::isa<mlir::FloatType>(lane.compute)) return DataType::FLOAT32;
  const unsigned bits = lane.compute.getIntOrFloatBitWidth();
  switch (bits) {
    case 1: return DataType::BOOL;
    // The width+signedness -> integer DataType fact is ElementTypeTable's
    // (ADR-0154) integerDataType, not a locally re-derived ternary per width.
    case 8:
    case 16:
    case 32: return kernelspec::integerDataType(bits, lane.computeSigned);
    default: return lane.computeSigned ? DataType::INT64 : DataType::UINT64;
  }
}

// static_cast<compute>(value) of a value held in storage `args.type`. Float
// storage converts float to float; integer and BOOL storage convert through
// the one shared CAST composition (CpuIRBuilder::castStorage), unsigned for
// BOOL and UINT storage, exactly as Triton's tokenWiden does. WIDEN is pure
// type translation -- a selection's condition never reaches it: its
// predicateInputs bit (KernelTypeSignature, KernelSpec.h) makes
// MapTemplates.h's emitKernelExprMap skip WIDEN for it entirely, and the
// body's own truthy()/CMP_NE tests the raw value in its own storage type
// instead, matching native Where/select's `cond != (C)0` in the condition's
// own type C (ops/declarable/generic/boolean/where.cpp: DECLARE_TYPES(Where)
// sets input 0 to ANY; helpers/cpu/where.cpp: conditionAt<C>).
// static_cast<bool>(x) from any source: x != 0, NaN true (an unordered compare), in the i1
// this lane holds BOOL in. Truncating into i1 kept only the low bit (2 -> false), and
// castStorage's BOOL is the one-byte memref element, not this lane's i1.
// A K tile (vector) tests each element: the zero is a splat of the element type.
//
// Previously this duplicated a CMP_NE-vs-0 test locally instead of calling
// ConversionCompositions.h's composeTruth, the one TRUTH definition
// kexprTruth (above) already uses unconditionally, regardless of float
// environment (NaN true, +-0 false, every subnormal true -- the C++ bool
// conversion, which a comparison that happens to flush cannot reproduce).
// Two independent CMP_NE-vs-0 copies -- this one and kexprTruth's -- are the
// same bug waiting to diverge the moment either is touched; route both
// through the shared composition instead.
mlir::Value cpuLaneTruthy(CpuExprLane& lane, mlir::Value value) {
  kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, value.getType()};
  const DataType type = kernelspec::kspecOperandDataType(value, DataType::UNKNOWN, lane.computeSigned);
  return kernelspec::composeTruth<kernelspec::MlirConversionLane, mlir::Value>(conv, value, type);
}

std::vector<CpuExprLane::Value> kexprWiden(CpuExprLane& lane, const CpuTensorArgs& args) {
  mlir::Value value = args.operands[0];
  // A position this lane holds in addressing form -- an MLIR index: row(), constant(), a positions loop's
  // induction variable -- reaches WIDEN as a value through the identity index/value bridge (LaneIndexBridge;
  // Index == Value here, CpuLaneValueSpace). The WIDEN states the integer storage it is read in: INT64 for a norm
  // program's class position (NormStageTemplates.h normPositionValue). It is cast to that integer first, which is
  // exact for INT64 because this lane's index lowers to 64 bits (cpuIndexAsInteger, the lane's one index -> integer
  // rule; a non-integer or BOOL storage throws there). Without the cast, every conversion below would meet an
  // `index` none of them accepts: castStorage's int->float composition emitted arith.sitofp on `index`, which
  // mlir::verify rejects.
  if (value.getType().isIndex()) value = cpuIndexAsInteger(lane, value, mlirStorageType(*lane.builder, args.type), "WIDEN");
  const bool sourceFp8 = args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2;
  if (!sourceFp8 && value.getType() == lane.compute) return {value};
  if (mlir::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(value.getType())) &&
      mlir::isa<mlir::FloatType>(lane.compute))
    return {convertFloat(*lane.builder, lane.loc, value, lane.compute)};
  // A BOOL compute (i1) widens like NARROW's BOOL destination below; castStorage would hand
  // back its one-byte BOOL element instead. Decode an FP8 byte code to FLOAT32 first so -0.0
  // (0x80) tests false rather than treating the raw byte as non-zero.
  if (lane.compute.isInteger(1)) {
    if (sourceFp8) {
      value = CpuIRBuilder::castStorage(*lane.builder, lane.loc, value, args.type, DataType::FLOAT32,
                                        lane.builder->getContext());
    }
    return {cpuLaneTruthy(lane, value)};
  }
  // Every remaining case -- an integer storage widening to a wider integer
  // compute, or a float storage widening to an integer compute (e.g. a
  // count/match-count reduction's per-element select(cond, 1.0, 0.0)
  // indicator folding into an INT64 accumulator) -- is the same
  // real<->integer pair castStorage/convertCpuCastValue already lowers for
  // kexprNarrow's mirror direction below (CpuIRBuilder.cpp's
  // cpuCastFloatToInt/cpuCastIntToInt); args.type is this value's own
  // storage dtype by this function's own doc comment above, float or
  // integer, so it is already the correct sourceType either way.
  return {CpuIRBuilder::castStorage(*lane.builder, lane.loc, value, args.type, cpuComputeDataType(lane),
                                     lane.builder->getContext())};
}

std::vector<CpuExprLane::Value> kexprNarrow(CpuExprLane& lane, const CpuTensorArgs& args) {
  mlir::Value value = args.operands[0];
  // A NARROW may meet a K tile (a vector a CHUNK/BELOW read produced, e.g. a
  // contraction's leftPrologue): the conversion is per element, so every test
  // reads the element types and the target keeps the value's shape.
  const mlir::Type valueElement = mlir::getElementTypeOrSelf(value.getType());
  const mlir::Type targetElement = mlirStorageType(*lane.builder, args.type);
  mlir::Type target = kernelspec::kspecWithElementType(value.getType(), targetElement);
  // FLOAT8 / FLOAT8_E5M2, on either side, is a UINT8 code indistinguishable
  // from a plain i8 by MLIR type alone: caught here, before the same-type
  // shortcut or int<->int branch below would treat FP8 <-> i8 / E4M3FN <-> E5M2
  // as a no-op, and before the int<->int / float<->float branches would treat
  // an integer source into FP8 as a plain truncation instead of the central
  // FP8_NARROW composition (ConversionCompositions.h, ADR-0154).
  const bool targetFp8 = args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2;
  const bool sourceFp8 = args.from == DataType::FLOAT8 || args.from == DataType::FLOAT8_E5M2;
  if (args.type == DataType::BOOL) {
    if (sourceFp8) {
      value = CpuIRBuilder::castStorage(*lane.builder, lane.loc, value, args.from, DataType::FLOAT32,
                                        lane.builder->getContext());
    }
    return {cpuLaneTruthy(lane, value)};
  }
  if (targetFp8 || sourceFp8) {
    if (targetFp8 && sourceFp8 && args.type == args.from) return {value};
    DataType sourceType;
    if (sourceFp8) {
      sourceType = args.from;
    } else if (mlir::isa<mlir::FloatType>(valueElement)) {
      sourceType = kernelspec::kspecFloatDataType(value.getType());
    } else {
      const bool intSigned = args.from == DataType::UNKNOWN
                                 ? lane.computeSigned
                                 : !kernelspec::elementTypeInfo(args.from).comparesUnsigned();
      sourceType = kernelspec::kspecIntegralDataType(value, intSigned);
    }
    return {CpuIRBuilder::castStorage(*lane.builder, lane.loc, value, sourceType, args.type,
                                       lane.builder->getContext())};
  }
  if (value.getType() == target) return {value};
  if (mlir::isa<mlir::FloatType>(valueElement) && mlir::isa<mlir::FloatType>(targetElement))
    return {convertFloat(*lane.builder, lane.loc, value, target)};
  if (mlir::isa<mlir::IntegerType>(valueElement) && mlir::isa<mlir::IntegerType>(targetElement)) {
    const unsigned from = valueElement.getIntOrFloatBitWidth();
    const unsigned to = targetElement.getIntOrFloatBitWidth();
    if (to < from) return {lane.builder->create<mlir::arith::TruncIOp>(lane.loc, target, value)};
    // The value extends by the signedness of the type it is held in: the
    // NARROW's `from`, or the lane's compute type. BOOL zero-extends.
    const bool fromSigned = args.from == DataType::UNKNOWN
                                ? lane.computeSigned
                                : !kernelspec::elementTypeInfo(args.from).comparesUnsigned();
    if (to > from && fromSigned) return {lane.builder->create<mlir::arith::ExtSIOp>(lane.loc, target, value)};
    if (to > from) return {lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, target, value)};
    return {value};
  }
  if (mlir::isa<mlir::FloatType>(valueElement) || mlir::isa<mlir::FloatType>(targetElement)) {
    // A real<->integer NARROW (ADR-0141): CpuIRBuilder::castStorage -> convertCpuCastValue,
    // the one shared CAST composition (CpuIRBuilder.cpp) a body-less CAST row's own lowering
    // already runs, instead of a second float<->int conversion hand-written here. The
    // destination is args.type itself, signedness included (deriving it from `args.from` or the
    // float compute's signedness saturated a UINT8 destination as INT8). Only the held value's
    // DataType is derived: a float's from its width, an integer's from a signedness bit the bare
    // (signless) mlir::IntegerType does not carry -- `args.from` when the NARROW states it, else
    // the lane's own shared compute signedness, exactly like the int<->int branch above.
    //
    // Previously this re-derived the bit-width/signedness -> DataType mapping locally (a second,
    // independent copy of cpuComputeDataType's switch above, plus a hand-rolled isF16/isBF16/isF64
    // float check) instead of calling the one shared ElementTypeMlir.h helpers every other MLIR
    // lane (Triton, Vulkan) and this file's own kspecIntegralDataType call sites already use.
    DataType sourceType;
    if (mlir::isa<mlir::FloatType>(valueElement)) {
      sourceType = kernelspec::kspecFloatDataType(value.getType());
    } else {
      const bool intSigned = args.from == DataType::UNKNOWN
                                 ? lane.computeSigned
                                 : !kernelspec::elementTypeInfo(args.from).comparesUnsigned();
      sourceType = kernelspec::kspecIntegralDataType(value, intSigned);
    }
    return {CpuIRBuilder::castStorage(*lane.builder, lane.loc, value, sourceType, args.type,
                                       lane.builder->getContext())};
  }
  THROW_EXCEPTION("CpuKernelExprLane: NARROW reached an unsupported type pair");
  return {};
}

// The lane's two value forms (CpuLaneValueSpace): a scalar is the element at
// the invocation's current position of whatever space the token names -- the
// row's whole output space included (OFFSET / READ / TAKE present one element
// of `shape`, never `shape` itself) -- and a vector is a real K tile, which
// only CHUNK and BELOW create (host folds run at order {1,1,1}, so every fold
// lane shape is one element, and an EXPANDed CONTRACT folds one K position per
// round).
//
// FILL therefore presents its constant as one element (KernelTemplates.h's
// TensorOp contract: a lane whose elementwise statements broadcast
// numpy-style may present a FILL unbroadcast): a whole-space FILL is the
// position's element, and a K-tile FILL reaches the tile through the
// statement that meets it (SELECT below, kexprConstant for ExprOps).
std::vector<CpuExprLane::Value> kexprFill(CpuExprLane& lane, const CpuTensorArgs& args) {
  return {literalValue(lane, args.resolvedLiteral())};
}

// The lane holds a scalar value's element at the current position, and
// broadcasting a value to a scalar (size-1) target does not change that
// element: READ already took it through the scales that broadcast it. A real
// tile (a vector CHUNK / BELOW produced) meeting a wider tile shape is
// numpy-broadcast to the token's shape. A genuine scalar -- never passed
// through CHUNK/BELOW, e.g. a reduce pass's per-row finalize result
// (ContractTemplates.h's leftPrologueReadsPasses feeding a MatmulProgram's
// vectorized K-tile leftPrologue, ADR-0141) -- meeting a wider tile shape
// must still be splatted into a real vector: it is one value every tile
// position holds alike, the same role a FILL constant or a LOOP round plays
// for Triton's tokenBroadcast (mlir::triton::SplatOp) and Vulkan's/PTX-NVRTC's
// shared simtBroadcast. Returning the bare scalar unchanged here (as this
// function did before) left it to meet a real vector operand directly in a
// later arith op, which the MLIR verifier rejects ("requires the same type
// for all operands and results") the first time a program actually combines
// the two inside a vectorized tile, rather than only at scalar (position-at-
// a-time) granularity.
//
// That splat happens where the scalar meets the tile, not here: BROADCAST
// also runs in whole-space position-at-a-time programs, whose stores,
// addresses and loop predicates are scalar, and splatting there turns them
// into vectors no store or index accepts. emitTypedPrimitive splats a scalar
// operand of any ExprOp statement that meets a tile, the same numpy rule
// kexprConstant and kexprTensorSelect apply.
std::vector<CpuExprLane::Value> kexprBroadcast(CpuExprLane& lane, const CpuTensorArgs& args) {
  const auto value = args.operands[0];
  if (numelOf(args.shape) == 1) return {value};
  const auto tile = mlir::dyn_cast<mlir::VectorType>(value.getType());
  if (!tile) return {value};
  const auto target = mlir::VectorType::get(args.shape, tile.getElementType());
  if (tile == target) return {value};
  return {lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, target, value)};
}

// PAD: the operand extended along its last axis with the token's constant to args.shape.back() -- the width an
// expanded REDUCE halves a presented axis over (KernelTemplates.h's runPasses PADs each operand once, before any
// pass reads it). A K tile is the operand inserted at the origin of a splat of the constant, so every position of the
// operand keeps its place and each one past its width holds the constant (the fold's mask keeps those out). A scalar
// is the element at the current position of the operand's own space (CpuLaneValueSpace above): a position the
// operand has, never one PAD adds, so extending the space leaves it unchanged, as RESHAPE and BROADCAST leave it.
std::vector<CpuExprLane::Value> kexprPad(CpuExprLane& lane, const CpuTensorArgs& args) {
  const mlir::Value value = args.operands.at(0);
  const auto tile = mlir::dyn_cast<mlir::VectorType>(value.getType());
  if (!tile) return {value};
  const auto target = mlir::VectorType::get(args.shape, tile.getElementType());
  if (tile == target) return {value};
  const int64_t rank = tile.getRank();
  if (rank != target.getRank() || rank < 1)
    throw std::logic_error("CpuKernelExprLane: PAD changed the rank of its tile");
  for (int64_t axis = 0; axis + 1 < rank; ++axis)
    if (tile.getShape()[static_cast<size_t>(axis)] != target.getShape()[static_cast<size_t>(axis)])
      throw std::logic_error("CpuKernelExprLane: PAD changes only the last axis of its tile");
  if (tile.getShape()[static_cast<size_t>(rank - 1)] > target.getShape()[static_cast<size_t>(rank - 1)])
    throw std::logic_error("CpuKernelExprLane: PAD of a tile wider than the axis it is padded to");
  const mlir::Value constant = literalValue(lane, args.resolvedLiteral());
  if (constant.getType() != tile.getElementType())
    throw std::logic_error("CpuKernelExprLane: PAD's constant and its tile are held in different types");
  const mlir::Value fill = lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, target, constant);
  const std::vector<int64_t> offsets(static_cast<size_t>(rank), 0);
  const std::vector<int64_t> strides(static_cast<size_t>(rank), 1);
  return {lane.ir().create<mlir::vector::InsertStridedSliceOp>(lane.loc, value, fill, offsets, strides)};
}

// The stream's element at the flat index, in its `order` linearization, that
// the scales give for the lane's position (RowDispatch.h section 5 (h)).
std::vector<CpuExprLane::Value> kexprRead(CpuExprLane& lane, const CpuTensorArgs& args) {
  const mlir::Value at = kernelspec::kspecReadPosition(*lane.builder, lane.loc, lane.position, args.shape, args.scales);
  return {lane.stream(args.stream)(at, args.order)};
}

// OFFSET: bound + Σ_d c_d(index) · scales[d], in the integral compute type an
// index read's invocation computes in.
std::vector<CpuExprLane::Value> kexprOffset(CpuExprLane& lane, const CpuTensorArgs& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("CpuKernelExprLane: OFFSET reached a non-integral compute type");
    return {};
  }
  mlir::Value position = kernelspec::kspecReadPosition(*lane.builder, lane.loc, lane.position, args.shape, args.scales);
  if (args.bound != 0)
    position = lane.builder->create<mlir::arith::AddIOp>(
        lane.loc, position, lane.builder->create<mlir::arith::ConstantIndexOp>(lane.loc, args.bound));
  return {lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.compute, position)};
}

// TAKE: stream `stream`'s element at the C-order position operands[0] holds,
// in its storage type; the stream places it through the operand's layout.
std::vector<CpuExprLane::Value> kexprTake(CpuExprLane& lane, const CpuTensorArgs& args) {
  const mlir::Value at = lane.asIndex(args.operands[0]);
  return {lane.stream(args.stream)(at, 'c')};
}

// A scalar is the current position's element of whatever space the token
// names (CpuLaneValueSpace above), so reshaping it -- e.g. a per-position
// GEMM product presented back in the row's whole output shape -- leaves that
// element unchanged, as BROADCAST does.
std::vector<CpuExprLane::Value> kexprReshape(CpuExprLane& lane, const CpuTensorArgs& args) {
  const auto value = args.operands[0];
  const auto vector = mlir::dyn_cast<mlir::VectorType>(value.getType());
  if (!vector) return {value};
  if (numelOf(args.shape) != vector.getNumElements())
    throw std::logic_error("CpuKernelExprLane: RESHAPE changed the tile's element count");
  if (numelOf(args.shape) == 1) {
    const std::vector<int64_t> zero(vector.getRank(), 0);
    return {lane.ir().create<mlir::vector::ExtractOp>(lane.loc, value, zero)};
  }
  const auto target = mlir::VectorType::get(args.shape, vector.getElementType());
  if (target == vector) return {value};
  return {lane.ir().create<mlir::vector::ShapeCastOp>(lane.loc, target, value)};
}

// HALVES: the lower and upper halves of a partial tile along `axes[0]` --
// partials[0..w) and partials[w..2w), the pairing native's row-block tree
// merge (helpers/cpu/RowBlockFold.h rowBlockTreeMerge) folds, so a
// nativeRowKernel row's {lanes, group} order (nativeCpuNormOrder) merges
// here exactly as native CPU does. A one-element half is the scalar the
// lane's map takes, as RESHAPE gives it.
std::vector<CpuExprLane::Value> kexprHalves(CpuExprLane& lane, const CpuTensorArgs& args) {
  const mlir::Value value = args.operands.at(0);
  const auto vector = mlir::dyn_cast<mlir::VectorType>(value.getType());
  if (!vector) throw std::logic_error("CpuKernelExprLane: HALVES of a scalar has no halves");
  if (args.axes.size() != 1) throw std::logic_error("CpuKernelExprLane: HALVES takes exactly one axis");
  const int64_t rank = vector.getRank();
  const int64_t axis = args.axes[0];
  if (axis < 0 || axis >= rank || vector.getShape()[static_cast<size_t>(axis)] % 2 != 0)
    throw std::logic_error("CpuKernelExprLane: HALVES of an absent or odd axis");
  std::vector<int64_t> sizes(vector.getShape().begin(), vector.getShape().end());
  sizes[static_cast<size_t>(axis)] /= 2;
  std::vector<int64_t> lowerOffsets(static_cast<size_t>(rank), 0);
  std::vector<int64_t> upperOffsets(static_cast<size_t>(rank), 0);
  upperOffsets[static_cast<size_t>(axis)] = sizes[static_cast<size_t>(axis)];
  const std::vector<int64_t> strides(static_cast<size_t>(rank), 1);
  const int64_t halfElements = vector.getNumElements() / 2;
  const auto half = [&](const std::vector<int64_t>& offsets) -> mlir::Value {
    mlir::Value slice =
        lane.ir().create<mlir::vector::ExtractStridedSliceOp>(lane.loc, value, offsets, sizes, strides);
    if (halfElements != 1) return slice;
    return lane.ir().create<mlir::vector::ExtractOp>(lane.loc, slice, std::vector<int64_t>(sizes.size(), 0));
  };
  return {half(lowerOffsets), half(upperOffsets)};
}

// bound + Σ scales[i]·operands[i] (TensorTokenArgs::bound/operands/scales,
// set by Emitter::at from an Affine<Value>), materialized as an i64 scalar.
// `operands[i]` are themselves i64 (kexprLoop below hands the LOOP body its
// round as an i64), so no further casting is needed.
mlir::Value materializeAffineI64(CpuExprLane& lane, const CpuTensorArgs& args) {
  mlir::Value total =
      lane.builder->create<mlir::arith::ConstantOp>(lane.loc, lane.builder->getI64IntegerAttr(args.bound));
  for (size_t i = 0; i < args.operands.size(); ++i) {
    mlir::Value scale =
        lane.builder->create<mlir::arith::ConstantOp>(lane.loc, lane.builder->getI64IntegerAttr(args.scales[i]));
    mlir::Value operand = args.operands[i];
    if (operand.getType().isIndex())
      operand = lane.ir().create<mlir::arith::IndexCastOp>(lane.loc, lane.ir().getI64Type(), operand);
    if (!operand.getType().isInteger(64))
      throw std::logic_error("CpuKernelExprLane: affine operands must be i64 positions or indices");
    mlir::Value term = lane.builder->create<mlir::arith::MulIOp>(lane.loc, operand, scale);
    total = lane.builder->create<mlir::arith::AddIOp>(lane.loc, total, term);
  }
  return total;
}

// CHUNK's two MAP primitives: the enclosing output slice, and READ at an
// explicit C-order index. simtReadChunk owns the slice/run composition.
struct CpuMapChunkPrimitives {
  using Idx = mlir::Value;
  using Reg = mlir::Value;
  CpuExprLane& lane;

  Idx constantIdx(int64_t value) {
    return lane.builder->create<mlir::arith::ConstantIntOp>(lane.loc, value, 64);
  }
  Idx addIdx(Idx a, Idx b) { return lane.builder->create<mlir::arith::AddIOp>(lane.loc, a, b); }
  Idx mulIdx(Idx a, int64_t b) {
    return lane.builder->create<mlir::arith::MulIOp>(lane.loc, a, constantIdx(b));
  }
  Idx laneId() { return constantIdx(0); }
  Idx sliceIdx() {
    return lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.builder->getI64Type(), lane.position)
        .getResult();
  }
  Reg readAt(int stream, Idx index, const std::vector<int64_t>& space,
             const std::vector<int64_t>& scales, char order) {
    const Idx at = lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.builder->getIndexType(), index);
    return lane.stream(stream)(kernelspec::kspecReadPosition(*lane.builder, lane.loc, at, space, scales), order);
  }
};

// CHUNK: stream `args.stream`'s element at the fold position the affine
// operands give (RowDispatch.h section 5 (h): the position along the fold, in
// C order). A streamed CONTRACT's left operand is stream 0 and each
// right/weight operand stream 1 + j; REDUCE / NORM read stream 0.
std::vector<CpuExprLane::Value> kexprChunk(CpuExprLane& lane, const CpuTensorArgs& args) {
  const LongType numel = numelOf(args.shape);
  if (numel > 1) {
    // Gather the stream's independently addressed storage values into a real
    // vector tile via one runtime scf.for loop over a stack-saved stack buffer.
    // Keeping IR size O(1) independent of numel avoids exploding MLIR
    // Canonicalizer on wide reduction/norm tiles (e.g. 512-1024 lanes); using
    // flat LLVM::StackSaveOp / StackRestoreOp (instead of memref.alloca_scope)
    // avoids multi-block region verification failures after SCF->CF lowering
    // while keeping stack usage bounded in loops and capture-free in parallelChunks.
    mlir::OpBuilder& b = lane.ir();
    const mlir::Location loc = lane.loc;
    const mlir::Value base = materializeAffineI64(lane, args);
    const auto ptrType = mlir::LLVM::LLVMPointerType::get(b.getContext());
    const mlir::Value savedStack = b.create<mlir::LLVM::StackSaveOp>(loc, ptrType);
    const mlir::Value c0 = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
    const mlir::Value cNumel = b.create<mlir::arith::ConstantIndexOp>(loc, numel);
    const mlir::Value c1 = b.create<mlir::arith::ConstantIndexOp>(loc, 1);
    auto forOp = b.create<mlir::scf::ForOp>(loc, c0, cNumel, c1);
    mlir::Type elemType;
    mlir::Type storeType;
    mlir::Value toStore;
    bool isBool = false;
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(forOp.getBody()->getTerminator());
      const mlir::Value iv = forOp.getInductionVar();
      const mlir::Value iv64 = b.create<mlir::arith::IndexCastOp>(loc, b.getI64Type(), iv);
      mlir::Value at = b.create<mlir::arith::AddIOp>(loc, base, iv64);
      at = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), at);
      if (args.read.present())
        at = kernelspec::kspecReadPosition(b, loc, at, args.read.space, args.read.scales);
      mlir::Value element = lane.stream(args.stream)(at, args.read.present() ? args.read.order : 'c');
      // bf16 is raw 16-bit storage in this pipeline (BFloat16Storage.h): only a
      // scalar may carry it. Each element widens exactly to f32 before it
      // joins a tile; the template's WIDEN to the compute type follows.
      if (mlir::isa<mlir::BFloat16Type>(element.getType()))
        element = convertFloat(b, loc, element, b.getF32Type());
      elemType = element.getType();
      isBool = elemType.isInteger(1);
      storeType = isBool ? b.getI8Type() : elemType;
      toStore = isBool ? b.create<mlir::arith::ExtUIOp>(loc, storeType, element).getResult() : element;
    }
    mlir::Value buf;
    {
      mlir::OpBuilder::InsertionGuard allocGuard(b);
      b.setInsertionPoint(forOp);
      const auto bufType = mlir::MemRefType::get({numel}, storeType);
      buf = b.create<mlir::memref::AllocaOp>(loc, bufType);
    }
    {
      mlir::OpBuilder::InsertionGuard storeGuard(b);
      b.setInsertionPoint(forOp.getBody()->getTerminator());
      b.create<mlir::memref::StoreOp>(loc, toStore, buf, mlir::ValueRange{forOp.getInductionVar()});
    }
    const auto flatVecType = mlir::VectorType::get({numel}, storeType);
    mlir::Value loaded = b.create<mlir::vector::LoadOp>(loc, flatVecType, buf, mlir::ValueRange{c0});
    b.create<mlir::LLVM::StackRestoreOp>(loc, savedStack);
    if (isBool)
      loaded = b.create<mlir::arith::TruncIOp>(loc, mlir::VectorType::get({numel}, elemType), loaded);
    if (args.shape.size() != 1)
      loaded = b.create<mlir::vector::ShapeCastOp>(loc, mlir::VectorType::get(args.shape, elemType), loaded);
    return {loaded};
  }
  requireScalarShape(args.shape, "CHUNK");
  if (args.read.present()) {
    CpuMapChunkPrimitives p{lane};
    return {kernelspec::simtReadChunk(p, args.operands, args.scales, args.bound, 1, args.stream, args.read)};
  }
  const mlir::Value at = lane.builder->create<mlir::arith::IndexCastOp>(lane.loc, lane.builder->getIndexType(),
                                                                        materializeAffineI64(lane, args));
  return {lane.stream(args.stream)(at, 'c')};
}

std::vector<CpuExprLane::Value> kexprPositions(CpuExprLane& lane, const CpuTensorArgs& args) {
  requireScalarShape(args.shape, "POSITIONS");
  return {materializeAffineI64(lane, args)};
}

// BELOW: "the position along the last axis < the point a". The lane's last
// axis always holds exactly one element (position 0), so this reduces to
// `0 < bound`.
std::vector<CpuExprLane::Value> kexprBelow(CpuExprLane& lane, const CpuTensorArgs& args) {
  mlir::Value bound = materializeAffineI64(lane, args);
  mlir::Value positions;
  if (numelOf(args.shape) == 1) {
    positions = lane.ir().create<mlir::arith::ConstantIntOp>(lane.loc, 0, 64);
  } else {
    const auto type = mlir::VectorType::get(args.shape, lane.ir().getI64Type());
    std::vector<int64_t> offsets;
    for (LongType i = 0; i < numelOf(args.shape); ++i) offsets.push_back(i % args.shape.back());
    positions = lane.ir().create<mlir::arith::ConstantOp>(lane.loc,
        mlir::DenseIntElementsAttr::get(type, llvm::ArrayRef<int64_t>(offsets)));
    bound = lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, type, bound);
  }
  return {lane.ir().create<mlir::arith::CmpIOp>(lane.loc, mlir::arith::CmpIPredicate::slt, positions, bound)};
}

// SELECT is elementwise and broadcasts numpy-style: a scalar choice meeting a
// K tile (the tile's mask, or the other choice) is that tile's splat -- the
// one-element FILL a streamed template's tail round zeroes its tile with. A
// scalar condition stays scalar: arith.select takes an i1 over vector choices.
std::vector<CpuExprLane::Value> kexprTensorSelect(CpuExprLane& lane, const CpuTensorArgs& args) {
  mlir::VectorType tile;
  for (const auto& operand : args.operands)
    if (const auto vector = mlir::dyn_cast<mlir::VectorType>(operand.getType())) {
      tile = vector;
      break;
    }
  auto spread = [&](mlir::Value choice) -> mlir::Value {
    if (!tile || mlir::isa<mlir::VectorType>(choice.getType())) return choice;
    return lane.ir().create<mlir::vector::BroadcastOp>(lane.loc, tile.clone(choice.getType()), choice);
  };
  // Dress the two choices first: the audit and the one real select share the
  // broadcast values (no duplicate broadcast emission from the audit itself).
  auto trueArm = spread(args.operands[1]);
  auto falseArm = spread(args.operands[2]);
  // The arms are held in ONE form (Emitter::select): the form a program states for them (TensorTokenArgs::type --
  // the storage type of a narrowed 16-bit float or a TAKE value) is the type both hold, and an arm in another form
  // is named with both types, never converted.
  if (args.type != DataType::UNKNOWN) {
    for (const mlir::Value* arm : {&trueArm, &falseArm}) {
      const DataType held = kernelspec::kspecValueType(*arm);
      if (kernelspec::exprValueHoldsType(held, args.type)) continue;
      const std::string message = "CpuKernelExprLane: a SELECT arm holds " + DataTypeUtils::asString(held) +
                                  ", but the program states the arms as " + DataTypeUtils::asString(args.type);
      THROW_EXCEPTION(message.c_str());
    }
  }
  if (kernelspec::selectArmAuditTypesDiffer(&args.operands[0], &trueArm, &falseArm))
    kernelspec::diagnoseSelectArmAudit(&args.operands[0], trueArm, falseArm);
  return {lane.builder->create<mlir::arith::SelectOp>(lane.loc, args.operands[0], trueArm, falseArm)};
}

// PRECEDES: operands[0] < operands[1], both i64 positions (POSITIONS).
std::vector<CpuExprLane::Value> kexprPrecedes(CpuExprLane& lane, const CpuTensorArgs& args) {
  return {lane.builder->create<mlir::arith::CmpIOp>(lane.loc, mlir::arith::CmpIPredicate::slt, args.operands[0],
                                                     args.operands[1])};
}

// Region results retain their own types, not the current arithmetic binding:
// carried programs mix floating accumulators, integral positions and predicates.
std::string regionTypeText(mlir::Type type) {
  std::string name;
  llvm::raw_string_ostream text(name);
  type.print(text);
  return text.str();
}

void requireRegionResults(const std::vector<mlir::Value>& expected, const std::vector<mlir::Value>& actual,
                          const char* region) {
  if (actual.size() != expected.size())
    throw std::logic_error(std::string("CpuKernelExprLane: ") + region + " changed its carried arity");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!actual[i] || actual[i].getType() != expected[i].getType())
      throw std::logic_error(std::string("CpuKernelExprLane: ") + region + " changed a carried value type (slot " +
                             std::to_string(i) + " out as " +
                             (actual[i] ? regionTypeText(actual[i].getType()) : std::string("no value")) +
                             ", carried as " + regionTypeText(expected[i].getType()) + ")");
}

// The sd::DataType `value`'s own (signless) mlir::Type holds: the
// TensorLaneTable::declareValueType registration, the LOOP/WHEN carry-type
// rule's (KernelTemplates.h's TensorLaneTable::apply/carryTypedBody) one
// lane-generic read of a carried slot's declared or produced type. Every
// carried index/count this family's templates build is declared signed
// (matching TritonKernelExprLane.cpp's analogous tritonTensorValueType).
DataType cpuTensorValueType(const CpuExprLane&, const mlir::Value& value) {
  const DataType asFloat = kernelspec::kspecFloatDataType(value.getType());
  if (asFloat != DataType::UNKNOWN) return asFloat;
  return kernelspec::kspecIntegralDataType(value, /*isSigned=*/true);
}

// LOOP is a real scf.for, never a host-unrolled sequence.
//
// scf.for commits each carried slot's type from its starting operand. FILL
// presents its constant as one element (kexprFill), so a fold's start state
// arrives as scalars, and a round over a K tile (CHUNK / BELOW) returns the
// tile each scalar met, splatted where it met it (emitTypedPrimitive,
// kexprTensorSelect). Such a slot is that tile with every position starting at
// the one value: the loop is emitted again over the splatted start, and the
// first emission is erased. A round result that is anything else than its
// slot's type, or its scalar slot's tile, throws with both types.
std::vector<CpuExprLane::Value> kexprLoop(CpuExprLane& lane, const CpuTensorArgs& args) {
  if (args.bound < 0 || !args.body)
    throw std::logic_error("CpuKernelExprLane: LOOP needs a nonnegative bound and a body");
  mlir::OpBuilder& builder = lane.ir();
  const mlir::Location loc = lane.loc;
  mlir::Value lower = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  mlir::Value upper;
  if (args.rounds.empty()) {
    upper = builder.create<mlir::arith::ConstantIndexOp>(loc, args.bound);
  } else {
    // ADR-0194: the run-time trip count, its one element as an index.
    mlir::Value count = args.rounds.front();
    if (mlir::isa<mlir::VectorType>(count.getType()))
      count = builder.create<mlir::vector::ExtractOp>(
          loc, count, std::vector<int64_t>(mlir::cast<mlir::VectorType>(count.getType()).getRank(), 0));
    if (!count.getType().isIndex()) {
      if (!mlir::isa<mlir::IntegerType>(count.getType()))
        throw std::logic_error("CpuKernelExprLane: a run-time LOOP trip count must be integral");
      count = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), count);
    }
    upper = count;
  }
  mlir::Value step = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
  std::vector<mlir::Value> start(args.operands.begin(), args.operands.end());
  for (bool spread = false;; spread = true) {
    auto forOp = builder.create<mlir::scf::ForOp>(loc, lower, upper, step, start);
    std::vector<mlir::Type> tiles(start.size());
    bool respread = false;
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      // A result-less scf.for already owns its terminator. Emit before it,
      // rather than appending a second scf.yield to the same block.
      if (start.empty())
        builder.setInsertionPoint(forOp.getBody()->getTerminator());
      else
        builder.setInsertionPointToStart(forOp.getBody());
      mlir::Value round = builder.create<mlir::arith::IndexCastOp>(loc, builder.getI64Type(),
                                                                    forOp.getInductionVar());
      std::vector<mlir::Value> carried(forOp.getRegionIterArgs().begin(), forOp.getRegionIterArgs().end());
      std::vector<mlir::Value> next = args.body(carried, round);
      if (!spread && next.size() == carried.size()) {
        for (size_t i = 0; i < next.size(); ++i) {
          if (!next[i]) continue;
          const auto tile = mlir::dyn_cast<mlir::VectorType>(next[i].getType());
          if (tile && tile.getElementType() == carried[i].getType()) {
            tiles[i] = tile;
            respread = true;
          }
        }
      }
      if (!respread) {
        requireRegionResults(carried, next, "LOOP");
        if (!start.empty()) builder.create<mlir::scf::YieldOp>(loc, next);
      }
    }
    if (!respread) return {forOp.getResults().begin(), forOp.getResults().end()};
    forOp.erase();
    for (size_t i = 0; i < start.size(); ++i)
      if (tiles[i]) start[i] = builder.create<mlir::vector::BroadcastOp>(loc, tiles[i], start[i]);
  }
}


// WHEN executes its body only in the true region. SELECT would eagerly execute
// both sides and is not a translation of a guarded load/store or scratch write.
std::vector<CpuExprLane::Value> kexprWhen(CpuExprLane& lane, const CpuTensorArgs& args) {
  if (args.operands.empty() || !args.operands.front().getType().isInteger(1) || !args.body)
    throw std::logic_error("CpuKernelExprLane: WHEN needs an i1 condition and a body");
  mlir::OpBuilder& builder = lane.ir();
  const mlir::Value condition = args.operands.front();
  const std::vector<mlir::Value> carried(args.operands.begin() + 1, args.operands.end());
  std::vector<mlir::Type> types;
  for (const auto value : carried) types.push_back(value.getType());
  auto branch = builder.create<mlir::scf::IfOp>(lane.loc, types, condition, true);
  {
    mlir::OpBuilder::InsertionGuard guard(builder);
    if (carried.empty()) builder.setInsertionPoint(branch.thenBlock()->getTerminator());
    else builder.setInsertionPointToStart(branch.thenBlock());
    const auto next = args.body(carried, condition);
    requireRegionResults(carried, next, "WHEN");
    if (!carried.empty()) builder.create<mlir::scf::YieldOp>(lane.loc, next);
    if (!carried.empty()) {
      builder.setInsertionPointToStart(branch.elseBlock());
      builder.create<mlir::scf::YieldOp>(lane.loc, carried);
    }
  }
  return {branch.getResults().begin(), branch.getResults().end()};
}

// CONTRACT has no statement here: the table EXPANDs it (CpuKernelExprMetadata.h
// says why), so the shared streamed contraction template folds every K position
// from this lane's CHUNK / LOOP / FILL / WIDEN tokens and its scalar MUL / ADD /
// FMA statements, in native's ascending order.
const kernelspec::TensorLaneTable<CpuExprLane>& cpuTensorTable() {
  static const kernelspec::TensorLaneTable<CpuExprLane> table = [] {
    kernelspec::TensorLaneTable<CpuExprLane> lane;
#define SD_CPU_EMIT(OP, STATEMENT) lane.emit(TensorOp::OP, STATEMENT);
#define SD_CPU_EXPAND(OP) lane.expand(TensorOp::OP);
    SD_CPU_TENSOR_TRANSLATIONS(SD_CPU_EMIT, SD_CPU_EXPAND)
    lane.presentsPositions();
    SD_CPU_TENSOR_CAPABILITIES(lane)
#undef SD_CPU_EMIT
#undef SD_CPU_EXPAND
    lane.declareValueType(&cpuTensorValueType);
    // LOOP's run-time trip count (ADR-0194): kexprLoop's scf.for upper bound.
    lane.runtimeLoopRounds();
    lane.seal(kernelspec::kEngineCpuMlir);
    return lane;
  }();
  return table;
}

// The lane-wide traits: one position per invocation (not a whole-space
// value), folded in the host thread-range order native CPU reduces in
// (nativeCpuReduceOrder).
const kernelspec::KernelLane<CpuExprLane>& cpuKernelLane() {
  static const kernelspec::KernelLane<CpuExprLane> lane{
      cpuExprTable(), cpuTensorTable(), CpuLaneTypeMetadata::traits()};
  return lane;
}

// FLOAT32 and DOUBLE compute directly; HALF and BFLOAT16 compute through FLOAT32
// (nativeFloatCompute, KernelExprEmitter.cpp) with one STORAGE_ROUND back to their own storage
// width after each primitive (kexprStorageRound), exactly as native CPU computes half/bf16 ops
// through float and rounds once -- so a HALF/BFLOAT16 invocation never literally reaches this
// lane as `compute`, only as `storage`, and convertFloat (arith.extf/truncf) already
// convert f16/bf16 to/from f32 generically.

// ── RowDispatch.h section 5: the one per-lane interface ──────────────────

mlir::OpBuilder& CpuExprLane::ir() const {
  if (builder == nullptr) {
    THROW_EXCEPTION("CpuKernelExprLane: an emission hook reached the admission lane (no builder)");
  }
  return *builder;
}

std::string CpuExprLane::bindTypes(const kernelspec::LaneTypes& types) {
  const std::string reason = CpuLaneTypeMetadata::bindTypes(types);
  if (!reason.empty()) return reason;
  const DataType stored = types.storage == DataType::UNKNOWN ? types.compute : types.storage;
  if (builder == nullptr) return "";
  if (!integral) {
    compute = mlirFloatType(*builder, types.compute);
  } else if (types.compute == DataType::BOOL) {
    compute = builder->getI1Type();
  } else {
    mlir::IntegerType integerType;
    bool integerSigned = true;
    mlirIntegerComputeType(*builder, types.compute, integerType, integerSigned);
    compute = integerType;
  }
  // FLOAT8 / FLOAT8_E5M2 storage is its UINT8 code (ElementTypeMlir.h's
  // kspecElementType asStorage=true spelling), never a real MLIR FloatType:
  // cpuFloat(stored) is true for it (ElementTypeTable's FP8 rows are
  // isFloat()), but mlirFloatType() would throw trying to cast an i8 to
  // mlir::FloatType, so this storage dtype is resolved directly instead of
  // through that assertion-bearing helper.
  const bool storedFp8 = stored == DataType::FLOAT8 || stored == DataType::FLOAT8_E5M2;
  storage = storedFp8 ? builder->getIntegerType(8)
                      : (!integral && cpuFloat(stored) ? mlirFloatType(*builder, stored) : compute);
  storageType = integral || storedFp8 ? DataType::UNKNOWN : stored;
  return "";
}

std::string CpuExprLane::beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                                     const std::vector<kernelspec::KernelScratch>& scratch) {
  if (stage.lanes > 1)
    return "kernel '" + kernel.name + "' has a stage of " + std::to_string(stage.lanes) +
           " cooperating lanes per row; the CPU-MLIR lane folds each row on one thread "
           "(LaneFoldOrder::HOST_CHUNKS), so a lanes > 1 stage is a dispatcher error";
  mlir::OpBuilder& b = ir();
  if (kernelOpen) {
    THROW_EXCEPTION("CpuKernelExprLane: beginKernel while another kernel is open");
  }
  if (arguments == nullptr || entry == nullptr) {
    THROW_EXCEPTION("CpuKernelExprLane: beginKernel on a lane bound to no fused_kernel");
  }

  // The kernel's arguments in the CALLING function, in RowDispatch.h (e)'s
  // order: kernel.inputs, kernel.outputs, then the stage's scratch.
  std::vector<mlir::Value> outer;
  auto argumentOf = [&](const kernelspec::SlotOperand& operand, const char* role, size_t index) -> std::string {
    const auto found = arguments->find(operand.id);
    if (found == arguments->end())
      return "kernel '" + kernel.name + "' " + role + " " + std::to_string(index) + " (operand id " +
             std::to_string(operand.id) + ") is not a fused_kernel argument";
    outer.push_back(found->second);
    return "";
  };
  for (size_t i = 0; i < kernel.inputs.size(); ++i) {
    const std::string reason = argumentOf(kernel.inputs[i], "input", i);
    if (!reason.empty()) return reason;
  }
  for (size_t k = 0; k < kernel.outputs.size(); ++k) {
    const std::string reason = argumentOf(kernel.outputs[k], "output", k);
    if (!reason.empty()) return reason;
  }
  if (scratchBuffers.size() < scratch.size()) {
    scratchBuffers.resize(scratch.size());
    scratchPointers.resize(scratch.size());
    scratchTypes.resize(scratch.size(), DataType::UNKNOWN);
  }
  for (const int index : stage.scratch) {
    if (index < 0 || static_cast<size_t>(index) >= scratch.size()) {
      THROW_EXCEPTION("CpuKernelExprLane: a stage binds scratch its KernelStages do not declare");
    }
    const size_t at = static_cast<size_t>(index);
    if (!scratchPointers[at]) {
      if (hostScratchPointers != nullptr && at < hostScratchPointers->size() && (*hostScratchPointers)[at]) {
        // ADR-0144/G1: host-owned (a data-dependent-extent/compaction
        // dispatch's own persistent scratch ABI) -- this pointer is a
        // fused_kernel memref argument CpuIRBuilder::buildModule already
        // declared and the backend already bound for this invocation, never
        // allocated or freed here. scratchBuffers[at] stays null, so
        // releaseScratch() below never memref.dealloc's it.
        scratchPointers[at] = (*hostScratchPointers)[at];
        scratchTypes[at] = scratch[at].type;
      } else {
        const mlir::Type element = cpuFusedKernelElementType(b.getContext(), scratch[at].type);
        if (!element)
          return "kernel '" + kernel.name + "' scratch " + std::to_string(index) + " holds " +
                 DataTypeUtils::asString(scratch[at].type) + ", which no fused_kernel buffer element type holds";
        // Allocated once, in fused_kernel's entry block; releaseScratch frees it
        // after the last kernel.
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(entry);
        const auto type = mlir::MemRefType::get({std::max<LongType>(scratch[at].elements, 1)}, element);
        scratchBuffers[at] = b.create<mlir::memref::AllocOp>(loc, type);
        scratchPointers[at] = cpuMlirRawBasePointer(b, loc, scratchBuffers[at]);
        scratchTypes[at] = scratch[at].type;
      }
    }
    outer.push_back(scratchPointers[at]);
  }

  stageLanes = stage.lanes;
  stageSpace = kernelspec::stageOutputShape(kernel, stage);
  stageScratch = stage.scratch;
  kernelInputCount = kernel.inputs.size();
  kernelOutputCount = kernel.outputs.size();
  kernelInputs.clear();
  kernelOutputs.clear();
  streams.clear();
  openStage = stage;
  deferredRowLoop = false;
  if (!stage.rowExtents.empty()) {
    // ADR-0194 section 5: the row count is a value of the call, the product of SHAPE_TABLE extents, which can be
    // read only once bindSlot binds the arguments it loads through; the row loop opens there. Always the loop form:
    // whether a call has one row is a value of the call too.
    rowLoop = false;
    deferredRowLoop = true;
    kernelPointers = outer;
    rowIndex = {};
    parallelRuntimeAvailable = false;
  } else if (stage.rows == 1) {
    // One row: inline, so contiguousChunkedPass may spread its chunks.
    rowLoop = false;
    kernelPointers = outer;
    rowIndex = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
    parallelRuntimeAvailable = runtimeAvailable;
  } else {
    // Every row of a stage is independent (each row is its own invocation),
    // so the rows run across samediff::Threads; an empty stage runs none.
    // Measure work from outputs (plus stage.rows * stage.lanes), NOT raw input
    // table sizes (e.g. gather reading a 254M-element embedding table to write
    // 1024 outputs). Only contraction/reduction/conv-gemm kernels whose per-row
    // inner loop scales with an input dimension include kernel.inputs here.
    LongType maxOutputElements = stage.rows * std::max<LongType>(stage.lanes, 1);
    for (const auto& op : kernel.outputs) {
      maxOutputElements = std::max<LongType>(maxOutputElements, op.elements());
    }
    LongType maxInputElements = 0;
    for (const auto& op : kernel.inputs) {
      maxInputElements = std::max<LongType>(maxInputElements, op.elements());
    }
    const bool inputDrivenWork =
        !stage.tiledSpace.empty() ||
        kernel.name.find("matmul") != std::string::npos ||
        kernel.name.find("mmul") != std::string::npos ||
        kernel.name.find("gemm") != std::string::npos ||
        kernel.name.find("xw_plus_b") != std::string::npos ||
        kernel.name.find("dot_product_attention") != std::string::npos ||
        kernel.name.find("flash_attention") != std::string::npos ||
        kernel.name.find("reduce_") != std::string::npos ||
        (kernel.name.find("conv") != std::string::npos &&
         kernel.name.find("causal_conv1d") == std::string::npos);
    const LongType workElements =
        inputDrivenWork ? std::max(maxOutputElements, maxInputElements) : maxOutputElements;
    const LongType workPerRow = stage.rows > 0 ? (workElements / stage.rows) : 0;
    // Small stages (e.g. gather 1024, strided_slice, causal_conv1d M=1 6144x3)
    // run inline in an scf::ForOp so they never pay ~130us thread-pool futex
    // wakeup latency for ~5-15us of work (matching CpuKernelLauncher's 32768 floor).
    const bool runParallel =
        runtimeAvailable && stage.rows > 1 &&
        (workElements >= 32768 || workPerRow >= 64 || stage.lanes >= 16);
    const bool heavyCoarseRows =
        runParallel &&
        (workPerRow >= 64 || stage.lanes >= 16 || (inputDrivenWork && workElements >= 32768));
    const int64_t requestedThreads = heavyCoarseRows ? std::min<int64_t>(stage.rows, 64) : 0;
    const mlir::Value start = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
    const mlir::Value stop = b.create<mlir::arith::ConstantIndexOp>(loc, std::max<LongType>(stage.rows, 0));
    rowRegion = beginCpuMlirParallelFor(b, module, loc, cpuUniqueCpuMlirBodyName(module, "sd_mlir_kernel_rows_"),
                                        outer, start, stop, requestedThreads, runParallel);
    rowLoop = true;
    kernelPointers = rowRegion.pointers;
    rowIndex = rowRegion.inductionVar;
    parallelRuntimeAvailable = false;
  }
  position = rowIndex;
  kernelOpen = true;
  return "";
}

void CpuExprLane::endKernel() {
  if (!kernelOpen) {
    THROW_EXCEPTION("CpuKernelExprLane: endKernel with no open kernel");
  }
  if (deferredRowLoop) {
    THROW_EXCEPTION("CpuKernelExprLane: endKernel before bindSlot opened the stage's row loop");
  }
  if (rowLoop) endCpuMlirParallelFor(ir(), loc, rowRegion);
  kernelOpen = false;
  rowLoop = false;
  openStage = kernelspec::KernelStage{};
  rowRegion = CpuMlirParallelFor{};
  stageLanes = 0;
  stageScratch.clear();
  kernelPointers.clear();
  kernelInputCount = 0;
  kernelOutputCount = 0;
  kernelInputs.clear();
  kernelOutputs.clear();
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  streams.clear();
  rowIndex = {};
  position = {};
  parallelRuntimeAvailable = false;
}

std::string CpuExprLane::beginStageLoop(const kernelspec::KernelStageLoop& loop) {
  if (kernelOpen) {
    THROW_EXCEPTION("CpuKernelExprLane: beginStageLoop inside an open kernel");
  }
  if (loop.trips < 0) return "a stage loop with a negative trip count";
  mlir::OpBuilder& b = ir();
  // The loop's trips is the program's own plan value (a RowGraph LOOP's resolved count), a constant of this
  // module exactly as the program's stage row counts and scratch extents already are.
  const mlir::Value start = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
  const mlir::Value stop = b.create<mlir::arith::ConstantIndexOp>(loc, loop.trips);
  const mlir::Value step = b.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto region = b.create<mlir::scf::ForOp>(loc, start, stop, step);
  openStageLoops.push_back(region);
  b.setInsertionPoint(region.getBody()->getTerminator());
  return "";
}

void CpuExprLane::endStageLoop() {
  if (kernelOpen) {
    THROW_EXCEPTION("CpuKernelExprLane: endStageLoop inside an open kernel");
  }
  if (openStageLoops.empty()) {
    THROW_EXCEPTION("CpuKernelExprLane: endStageLoop with no open stage loop");
  }
  mlir::scf::ForOp region = openStageLoops.back();
  openStageLoops.pop_back();
  ir().setInsertionPointAfter(region);
}

void CpuExprLane::bindSlot(const kernelspec::DispatchKernel& kernel) {
  if (!kernelOpen) {
    THROW_EXCEPTION("CpuKernelExprLane: bindSlot with no open kernel");
  }
  if (kernel.inputs.size() != kernelInputCount || kernel.outputs.size() != kernelOutputCount) {
    THROW_EXCEPTION("CpuKernelExprLane: bindSlot names a different kernel than the open one");
  }
  bindArguments(kernel);
  if (!deferredRowLoop) return;
  // ADR-0194 section 5: the table was read in the calling function above; its extents' product is the row loop's
  // stop. The body (an outlined function on the parallel runtime) sees the arguments only through the loop's own
  // pointers, so they are bound, and the table read, again inside it.
  deferredRowLoop = false;
  mlir::OpBuilder& b = ir();
  const mlir::Value start = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
  const mlir::Value stop = kernelspec::stageRowCount(*this, openStage);
  rowRegion = beginCpuMlirParallelFor(b, module, loc, cpuUniqueCpuMlirBodyName(module, "sd_mlir_kernel_rows_"),
                                      kernelPointers, start, stop, 0, runtimeAvailable);
  rowLoop = true;
  kernelPointers = rowRegion.pointers;
  rowIndex = rowRegion.inductionVar;
  position = rowIndex;
  bindArguments(kernel);
}

void CpuExprLane::bindArguments(const kernelspec::DispatchKernel& kernel) {
  auto describe = [](const kernelspec::SlotOperand& operand, mlir::Value pointer) {
    Argument argument;
    argument.type = operand.type;
    argument.shape = operand.shape;
    argument.strides = operand.strides;
    argument.elements = operand.elements();
    argument.pointer = pointer;
    return argument;
  };
  kernelInputs.clear();
  kernelOutputs.clear();
  for (size_t i = 0; i < kernel.inputs.size(); ++i) kernelInputs.push_back(describe(kernel.inputs[i], kernelPointers[i]));
  for (size_t k = 0; k < kernel.outputs.size(); ++k)
    kernelOutputs.push_back(describe(kernel.outputs[k], kernelPointers[kernelInputCount + k]));
  // ADR-0194: the SHAPE_TABLE's records, read with none held (so the table's own load keeps its static
  // layout) through loadTensor, which needs the arguments bound above. Each word becomes an index once here.
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  kernelspec::KernelShapeTable<Index> table = kernelspec::readKernelShapeTable(*this, kernel);
  for (auto& words : table.extents)
    for (Index& word : words) word = asIndex(word);
  for (auto& words : table.strides)
    for (Index& word : words) word = asIndex(word);
  // Only the words readKernelShapeTable loaded: each member's SCALAR_INTEGRAL span.
  for (const auto& span : table.memberArguments)
    for (size_t argument = span.integralScalars; argument < span.end; ++argument)
      table.arguments[argument] = asIndex(table.arguments[argument]);
  shapeTable = std::move(table);
}

const CpuExprLane::Argument& CpuExprLane::argumentOf(int argument) const {
  if (argument < 0 || static_cast<size_t>(argument) >= kernelInputs.size() + kernelOutputs.size()) {
    const std::string message =
        "CpuKernelExprLane: argument " + std::to_string(argument) + ", which the bound kernel does not have";
    THROW_EXCEPTION(message.c_str());
  }
  if (static_cast<size_t>(argument) < kernelInputs.size()) return kernelInputs[static_cast<size_t>(argument)];
  return kernelOutputs[static_cast<size_t>(argument) - kernelInputs.size()];
}

// The FusedKernelAbi pointer bias (CpuIRBuilder.h / FusedKernelAbi.cpp): the
// fused_kernel memref base for this argument is buffer() + minimum, so every
// element offset stridedElementOffset computes must be biased by -minimum --
// the same `low` FusedKernelAbi::addressedElementSpan computed to shift the
// pointer, read here through stridedSpanOf instead of a second, private sum.
CpuExprLane::Index CpuExprLane::argumentBase(int argument) {
  const Argument& a = argumentOf(argument);
  if (shapeTable.holds(argument)) {
    // ADR-0194: the same -low from the run-time record. stridedSpanOf's terms: an axis of extent <= 1
    // never contributes, a negative-stride axis contributes (extent - 1) * stride at its top coordinate.
    // FusedKernelAbi shifted this call's pointer by that low of the bound array itself.
    const auto& extents = shapeTable.extents.at(static_cast<size_t>(argument));
    const auto& strides = shapeTable.strides.at(static_cast<size_t>(argument));
    Index base = constant(0);
    for (size_t d = 0; d < extents.size(); ++d) {
      const Index reaches = logicalAnd(less(constant(1), extents[d]), less(strides[d], constant(0)));
      base = add(base, select(reaches, multiply(subtract(constant(1), extents[d]), strides[d]), constant(0)));
    }
    return base;
  }
  const kernelspec::StridedSpan span = kernelspec::stridedSpanOf(a.shape, a.strides);
  if (!span.valid) {
    THROW_EXCEPTION("CpuKernelExprLane: argumentBase's strided span overflowed");
  }
  return constant(-span.low);
}

CpuExprLane::Index CpuExprLane::argumentStride(int argument, int axis) {
  if (shapeTable.holds(argument)) {
    const auto& strides = shapeTable.strides.at(static_cast<size_t>(argument));
    if (axis < 0 || static_cast<size_t>(axis) >= strides.size())
      THROW_EXCEPTION("CpuKernelExprLane: argumentStride axis out of range");
    return strides[static_cast<size_t>(axis)];
  }
  const Argument& a = argumentOf(argument);
  if (axis < 0 || static_cast<size_t>(axis) >= a.strides.size())
    THROW_EXCEPTION("CpuKernelExprLane: argumentStride axis out of range");
  return constant(a.strides[static_cast<size_t>(axis)]);
}

bool CpuExprLane::runtimeExtents(int argument) const { return shapeTable.holds(argument); }

bool CpuExprLane::runtimeStrides(int argument) const { return shapeTable.holds(argument); }

CpuExprLane::Index CpuExprLane::argumentExtent(int argument, int axis) {
  if (!shapeTable.holds(argument))
    THROW_EXCEPTION("CpuKernelExprLane: argumentExtent of an argument the kernel's shape table does not hold");
  const auto& extents = shapeTable.extents.at(static_cast<size_t>(argument));
  if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
    THROW_EXCEPTION("CpuKernelExprLane: argumentExtent axis out of range");
  return extents[static_cast<size_t>(axis)];
}

CpuExprLane::Value CpuExprLane::loadTensor(int input, const std::vector<Index>& coords) {
  if (input < 0 || static_cast<size_t>(input) >= kernelInputs.size()) {
    const std::string message = "CpuKernelExprLane: loadTensor of input " + std::to_string(input) +
                                ", which the bound kernel does not have";
    THROW_EXCEPTION(message.c_str());
  }
  return loadArgument(input, coords);
}

CpuExprLane::Value CpuExprLane::loadOutputTensor(int output, const std::vector<Index>& coords) {
  return loadArgument(static_cast<int>(kernelInputs.size()) + output, coords);
}

CpuExprLane::Value CpuExprLane::loadArgument(int ordinal, const std::vector<Index>& coords) {
  const Argument& argument = argumentOf(ordinal);
  mlir::OpBuilder& b = ir();
  const mlir::Type element = cpuFusedKernelElementType(b.getContext(), argument.type);
  if (!element) {
    THROW_EXCEPTION("CpuKernelExprLane: loadTensor of an input no fused_kernel element type holds");
  }
  kernelspec::SlotOperand descriptor;
  descriptor.shape = argument.shape;
  descriptor.strides = argument.strides;
  mlir::Value offset = kernelspec::stridedElementOffset(*this, descriptor, ordinal, coords);
  mlir::Value value = cpuMlirRawLoad(b, loc, argument.pointer, offset, element);
  // BOOL is one byte in memory and i1 in the lane.
  if (argument.type == DataType::BOOL)
    value = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, value,
                                          b.create<mlir::arith::ConstantOp>(loc, b.getIntegerAttr(element, 0)));
  return value;
}

void CpuExprLane::storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
  if (output < 0 || static_cast<size_t>(output) >= kernelOutputs.size()) {
    const std::string message = "CpuKernelExprLane: storeTensor of output " + std::to_string(output) +
                                ", which the bound kernel does not have";
    THROW_EXCEPTION(message.c_str());
  }
  storeArgument(static_cast<int>(kernelInputs.size()) + output, coords, value);
}

void CpuExprLane::storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Value& ordinal,
                                   const Value& value) {
  if (output < 0 || static_cast<size_t>(output) >= kernelOutputs.size()) {
    const std::string message = "CpuKernelExprLane: storeTensorSlice of output " + std::to_string(output) +
                                ", which the bound kernel does not have";
    THROW_EXCEPTION(message.c_str());
  }
  const int argumentOrdinal = static_cast<int>(kernelInputs.size()) + output;
  const Argument& argument = argumentOf(argumentOrdinal);
  if (argument.elements <= 0) return;
  const size_t rank = argument.shape.size();
  const Index sliceIndex = asIndex(ordinal);
  const std::vector<Index> fullCoords =
      kernelspec::spliceSliceCoordinate(coords, rank, axis, sliceIndex, "CpuKernelExprLane");
  storeArgument(argumentOrdinal, fullCoords, value);
}

void CpuExprLane::storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
  storeArgument(input, coords, value);
}

void CpuExprLane::storeArgument(int ordinal, const std::vector<Index>& coords, const Value& value) {
  const Argument& argument = argumentOf(ordinal);
  if (argument.elements <= 0) return;
  mlir::OpBuilder& b = ir();
  const mlir::Type element = cpuFusedKernelElementType(b.getContext(), argument.type);
  if (!element) {
    THROW_EXCEPTION("CpuKernelExprLane: storeTensor of an output no fused_kernel element type holds");
  }
  if (coords.size() != argument.shape.size()) {
    THROW_EXCEPTION("CpuKernelExprLane: storeTensor coordinates do not match the output's rank");
  }
  // Check the output's own coordinate extents (coordinatesInside,
  // RowDispatch.h section 5a). A flat bound alone accepts e.g. [0, N] as if
  // it were [1, 0], corrupting adjacent output storage.
  kernelspec::SlotOperand bounds;
  bounds.shape = argument.shape;
  bounds.strides = argument.strides;
  mlir::Value insideIndex = kernelspec::coordinatesInside(*this, bounds, ordinal, coords);
  mlir::Value inside = insideIndex.getType().isInteger(1)
      ? insideIndex
      : b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, asIndex(insideIndex),
                                      b.create<mlir::arith::ConstantIndexOp>(loc, 0));
  auto bounded = b.create<mlir::scf::IfOp>(loc, inside, /*withElseRegion=*/false);
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(&bounded.getThenRegion().front());
  mlir::Value stored = value;
  if (argument.type == DataType::BOOL && stored.getType().isInteger(1))
    stored = b.create<mlir::arith::ExtUIOp>(loc, element, stored);
  if (stored.getType() != element) {
    std::string valueType, storageType;
    llvm::raw_string_ostream valueStream(valueType), storageStream(storageType);
    stored.getType().print(valueStream);
    element.print(storageStream);
    // The chain of ops that carried the tile here, following each op's first
    // tile operand, so the statement that widened it is named.
    std::string chain;
    llvm::raw_string_ostream chainStream(chain);
    mlir::Operation* producer = stored.getDefiningOp();
    for (int depth = 0; producer != nullptr && depth < 8; ++depth) {
      chainStream << (depth == 0 ? "" : " <- ") << producer->getName().getStringRef();
      mlir::Operation* next = nullptr;
      for (mlir::Value operand : producer->getOperands())
        if (mlir::isa<mlir::VectorType>(operand.getType())) {
          next = operand.getDefiningOp();
          break;
        }
      producer = next;
    }
    // The kernel function so far, so the statement that widened the value is
    // readable in context.
    std::string kernelIr;
    llvm::raw_string_ostream kernelStream(kernelIr);
    mlir::Operation* function = b.getInsertionBlock() != nullptr ? b.getInsertionBlock()->getParentOp() : nullptr;
    while (function != nullptr && !mlir::isa<mlir::func::FuncOp>(function)) function = function->getParentOp();
    if (function != nullptr) function->print(kernelStream, mlir::OpPrintingFlags().printGenericOpForm(false));
    const std::string message = "CpuKernelExprLane: storeTensor value of type " + valueStream.str() +
                                " is not in argument " + std::to_string(ordinal) + "'s storage type " +
                                storageStream.str() + " (produced by " + chainStream.str() + ")\n" +
                                kernelStream.str().substr(0, 24000);
    THROW_EXCEPTION(message.c_str());
  }
  kernelspec::SlotOperand descriptor;
  descriptor.shape = argument.shape;
  descriptor.strides = argument.strides;
  mlir::Value offset = kernelspec::stridedElementOffset(*this, descriptor, ordinal, coords);
  cpuMlirRawStore(b, loc, argument.pointer, offset, stored, element);
}

void CpuExprLane::bindStream(int stream, std::function<Value(Index position, char order)> load) {
  if (stream < 0) {
    THROW_EXCEPTION("CpuKernelExprLane: bindStream of a negative stream");
  }
  if (streams.size() <= static_cast<size_t>(stream)) streams.resize(static_cast<size_t>(stream) + 1);
  streams[static_cast<size_t>(stream)] = std::move(load);
}

const std::function<CpuExprLane::Value(CpuExprLane::Index, char)>& CpuExprLane::stream(int stream) const {
  if (stream >= 0 && static_cast<size_t>(stream) < streams.size() && streams[static_cast<size_t>(stream)])
    return streams[static_cast<size_t>(stream)];
  const std::string message =
      "CpuKernelExprLane: READ / TAKE / CHUNK reached stream " + std::to_string(stream) + ", which no loader is bound to";
  THROW_EXCEPTION(message.c_str());
  static const std::function<Value(Index, char)> unbound;
  return unbound;
}

CpuExprLane::Index CpuExprLane::row() {
  if (!rowIndex) {
    THROW_EXCEPTION("CpuKernelExprLane: row() outside an open kernel");
  }
  return rowIndex;
}

CpuExprLane::Index CpuExprLane::asIndex(Value value) {
  if (value.getType().isIndex()) return value;
  // A coordinate computed in the row's float compute type (OUTPUT_COORD is
  // UIToFP under float compute) truncates to the position integer, the
  // conversion Triton's and SPIR-V's kexprInputGather and NVRTC's C cast give.
  if (mlir::isa<mlir::FloatType>(value.getType())) {
    const mlir::Value position = ir().create<mlir::arith::FPToSIOp>(loc, ir().getI64Type(), value);
    return ir().create<mlir::arith::IndexCastOp>(loc, ir().getIndexType(), position);
  }
  if (!mlir::isa<mlir::IntegerType>(value.getType())) {
    std::string type;
    llvm::raw_string_ostream spelled(type);
    value.getType().print(spelled);
    spelled.flush();
    throw std::logic_error("CpuKernelExprLane: a value of type " + type +
                           " cannot address storage (positions are scalar integers or index)");
  }
  if (value.getType().isInteger(1))
    return ir().create<mlir::arith::IndexCastUIOp>(loc, ir().getIndexType(), value);
  return ir().create<mlir::arith::IndexCastOp>(loc, ir().getIndexType(), value);
}

CpuExprLane::Index CpuExprLane::constant(LongType v) { return ir().create<mlir::arith::ConstantIndexOp>(loc, v); }

CpuExprLane::Index CpuExprLane::add(Index lhs, Index rhs) { return ir().create<mlir::arith::AddIOp>(loc, asIndex(lhs), asIndex(rhs)); }

CpuExprLane::Index CpuExprLane::subtract(Index lhs, Index rhs) {
  return ir().create<mlir::arith::SubIOp>(loc, asIndex(lhs), asIndex(rhs));
}

CpuExprLane::Index CpuExprLane::multiply(Index lhs, Index rhs) {
  return ir().create<mlir::arith::MulIOp>(loc, asIndex(lhs), asIndex(rhs));
}

CpuExprLane::Index CpuExprLane::divide(Index lhs, Index rhs) {
  return ir().create<mlir::arith::DivSIOp>(loc, asIndex(lhs), asIndex(rhs));
}

CpuExprLane::Index CpuExprLane::remainder(Index lhs, Index rhs) {
  return ir().create<mlir::arith::RemSIOp>(loc, asIndex(lhs), asIndex(rhs));
}

// 1 when lhs < rhs, else 0, as an index (zero-extended, never -1).
CpuExprLane::Index CpuExprLane::less(Index lhs, Index rhs) {
  mlir::OpBuilder& b = ir();
  mlir::Value below = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, asIndex(lhs), asIndex(rhs));
  return b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), below);
}

CpuExprLane::Index CpuExprLane::lessEqual(Index lhs, Index rhs) {
  mlir::OpBuilder& b = ir();
  mlir::Value atMost = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sle, asIndex(lhs), asIndex(rhs));
  return b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), atMost);
}

// AND/OR of two predicates. This lane's truth convention is `index` (0/1,
// less()'s own return type), not i1 -- the same convention select()'s
// condition handling already normalizes ("!= 0" when not already i1), so
// AND/OR normalize each operand the identical way before the bitwise
// combine, then cast the i1 result back to index to match less()'s output.
CpuExprLane::Index CpuExprLane::logicalAnd(Index lhs, Index rhs) {
  mlir::OpBuilder& b = ir();
  auto asBool = [&](Index v) -> mlir::Value {
    if (v.getType().isInteger(1)) return v;
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, asIndex(v),
                                         b.create<mlir::arith::ConstantIndexOp>(loc, 0));
  };
  mlir::Value anded = b.create<mlir::arith::AndIOp>(loc, asBool(lhs), asBool(rhs));
  return b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), anded);
}

CpuExprLane::Index CpuExprLane::logicalOr(Index lhs, Index rhs) {
  mlir::OpBuilder& b = ir();
  auto asBool = [&](Index v) -> mlir::Value {
    if (v.getType().isInteger(1)) return v;
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, asIndex(v),
                                         b.create<mlir::arith::ConstantIndexOp>(loc, 0));
  };
  mlir::Value ored = b.create<mlir::arith::OrIOp>(loc, asBool(lhs), asBool(rhs));
  return b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), ored);
}

// The row program's masked-score sentinel (OnlineSoftmaxTemplates.h
// softmaxMaskedScore): the same ConstantOp + getFloatAttr pair the ordinary
// float-literal path above (floatType = cast<FloatType>(compute)) uses, just
// without a caller-supplied value.
CpuExprLane::Index CpuExprLane::negativeInfinity() {
  auto floatType = mlir::cast<mlir::FloatType>(compute);
  return builder->create<mlir::arith::ConstantOp>(
      loc, builder->getFloatAttr(floatType, -std::numeric_limits<double>::infinity()));
}

CpuExprLane::Index CpuExprLane::select(Index condition, Index lhs, Index rhs) {
  mlir::OpBuilder& b = ir();
  mlir::Value predicate = condition;
  if (!condition.getType().isInteger(1))
    predicate = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, asIndex(condition),
                                              b.create<mlir::arith::ConstantIndexOp>(loc, 0));
  return b.create<mlir::arith::SelectOp>(loc, predicate, asIndex(lhs), asIndex(rhs));
}

void CpuExprLane::positions(LongType extent, const std::function<void(Index)>& body) {
  const mlir::Value enclosing = position;
  if (stageLanes == 0) {
    // One invocation per position: the row IS the position (RowDispatch.h (e)).
    position = row();
    body(position);
    position = enclosing;
    return;
  }
  if (extent == 1) {
    position = constant(0);
    body(position);
    position = enclosing;
    return;
  }
  mlir::OpBuilder& b = ir();
  auto loop = b.create<mlir::scf::ForOp>(loc, constant(0), constant(std::max<LongType>(extent, 0)), constant(1));
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    position = loop.getInductionVar();
    body(position);
  }
  position = enclosing;
}

// A row is one thread on CPU (beginKernel admits no lanes > 1 stage), so the
// leader is the row itself and no barrier follows.
void CpuExprLane::leader(const std::function<void()>& body) { body(); }

CpuExprLane::Value CpuExprLane::loadScratch(int scratch, Index element) {
  if (scratch < 0 || static_cast<size_t>(scratch) >= stageScratch.size()) {
    THROW_EXCEPTION("CpuKernelExprLane: loadScratch of scratch the stage does not bind");
  }
  mlir::OpBuilder& b = ir();
  const DataType type = scratchTypes.at(static_cast<size_t>(stageScratch[static_cast<size_t>(scratch)]));
  const mlir::Type elementType = cpuFusedKernelElementType(b.getContext(), type);
  const mlir::Value pointer = kernelPointers.at(kernelInputCount + kernelOutputCount + static_cast<size_t>(scratch));
  mlir::Value value = cpuMlirRawLoad(b, loc, pointer, asIndex(element), elementType);
  if (type == DataType::BOOL)
    value = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, value,
                                          b.create<mlir::arith::ConstantOp>(loc, b.getIntegerAttr(elementType, 0)));
  return value;
}

void CpuExprLane::storeScratch(int scratch, Index element, const Value& value) {
  if (scratch < 0 || static_cast<size_t>(scratch) >= stageScratch.size()) {
    THROW_EXCEPTION("CpuKernelExprLane: storeScratch of scratch the stage does not bind");
  }
  mlir::OpBuilder& b = ir();
  const DataType type = scratchTypes.at(static_cast<size_t>(stageScratch[static_cast<size_t>(scratch)]));
  const mlir::Type elementType = cpuFusedKernelElementType(b.getContext(), type);
  const mlir::Value pointer = kernelPointers.at(kernelInputCount + kernelOutputCount + static_cast<size_t>(scratch));
  mlir::Value stored = value;
  if (type == DataType::BOOL && stored.getType().isInteger(1))
    stored = b.create<mlir::arith::ExtUIOp>(loc, elementType, stored);
  if (stored.getType() != elementType)
    throw std::logic_error("CpuKernelExprLane: scratch store did not reach its declared storage type");
  cpuMlirRawStore(b, loc, pointer, asIndex(element), stored, elementType);
}

// ADR-0141 storage views across scratch (DispatchIO::retypeScratchEdge): the value held at its storage element
// (cpuFusedKernelElementType: an FP8 code is its i8 byte, so FP8 <-> INT8 is the identity) reinterpreted at the
// storage element of `to`. A BOOL scratch loads as its i1 truth (loadScratch), whose storage byte is that truth
// zero-extended. Two elements of one width bitcast; a width change is never a retype.
CpuExprLane::Value CpuExprLane::retypeScratch(const Value& value, DataType to) {
  mlir::OpBuilder& b = ir();
  const mlir::Type element = cpuFusedKernelElementType(b.getContext(), to);
  if (!element || !element.isIntOrFloat())
    throw std::logic_error("CpuKernelExprLane: a scratch storage retype names a type with no storage element");
  mlir::Value held = value;
  if (held.getType().isInteger(1)) held = b.create<mlir::arith::ExtUIOp>(loc, b.getIntegerType(8), held);
  if (held.getType() == element) return held;
  if (!held.getType().isIntOrFloat() || held.getType().getIntOrFloatBitWidth() != element.getIntOrFloatBitWidth())
    throw std::logic_error("CpuKernelExprLane: a scratch storage retype changes the element width");
  return b.create<mlir::arith::BitcastOp>(loc, element, held);
}

void CpuExprLane::releaseScratch() {
  mlir::OpBuilder& b = ir();
  for (const mlir::Value buffer : scratchBuffers)
    if (buffer) b.create<mlir::memref::DeallocOp>(loc, buffer);
  scratchBuffers.clear();
  scratchPointers.clear();
  scratchTypes.clear();
}

// Drift check at compile time (admission == build, ADR-0141): the registered
// tables answer on CpuMetadataLane (the admission lane, defined near the top of
// this file) and the compiler emits on CpuExprLane; both are complete here, in
// the one translation unit that holds them, so the two types' answer to "can
// this lane fold a chunked order" (kernel_templates::LaneChunkedFold) must be
// the same. Only compiled under HAVE_MLIR, the same condition that defines
// CpuExprLane and registers the metadata tables.
static_assert(kernelspec::kernel_templates::LaneChunkedFold<CpuMetadataLane>::value ==
                  kernelspec::kernel_templates::LaneChunkedFold<CpuExprLane>::value,
              "CpuMetadataLane (registered admission lane) and CpuExprLane (emitting lane) disagree on "
              "LaneChunkedFold: a chunked order would be declined by admission and built by the emitter "
              "(or the reverse); mirror the emitting lane's parallelChunks / kFoldsChunksInProgram.");

// Same drift check for the output read-back capability (KernelTemplates.h's
// HasOutputRead): the registered tables' outputReadBack is derived from the
// admission lane's type, the emitter reads back through CpuExprLane's own
// loadOutputTensor, so a staged program that reads a sibling's real output must
// be admitted on both or declined on both.
static_assert(kernelspec::HasOutputRead<CpuMetadataLane>::value == kernelspec::HasOutputRead<CpuExprLane>::value,
              "CpuMetadataLane (registered admission lane) and CpuExprLane (emitting lane) disagree on "
              "HasOutputRead: a staged program that reads a sibling node's real output would be declined by "
              "admission and built by the emitter (or the reverse); mirror the emitting lane's loadOutputTensor.");
// The same drift check for the scratch storage retype (KernelLaneTables.h's HasScratchRetype).
static_assert(kernelspec::HasScratchRetype<CpuMetadataLane>::value == kernelspec::HasScratchRetype<CpuExprLane>::value,
              "CpuMetadataLane (registered admission lane) and CpuExprLane (emitting lane) disagree on "
              "HasScratchRetype: a staged program with a scratch storage-view edge would be declined by admission "
              "and built by the emitter (or the reverse); mirror the emitting lane's retypeScratch.");
// The same drift check for the slice-granular output store (RowDispatchTemplates.h's HasStoreTensorSlice).
static_assert(kernelspec::HasStoreTensorSlice<CpuMetadataLane>::value ==
                  kernelspec::HasStoreTensorSlice<CpuExprLane>::value,
              "CpuMetadataLane (registered admission lane) and CpuExprLane (emitting lane) disagree on "
              "HasStoreTensorSlice: a RowGraph loop STORE_AT slice store would be declined by admission and built by "
              "the emitter (or the reverse); mirror the emitting lane's storeTensorSlice.");

// The remaining type-level facts admission templates branch on (RowDispatch.h /
// KernelTemplates.h detectors), same TU, same reasoning: the two types answer
// alike today, and each assert keeps the next lane edit from splitting them.
// LaneInputWrite is a composite on purpose: CpuMetadataLane declares
// mutableTensorArguments while CpuExprLane has storeInputTensor + loadOutputTensor,
// and the two routes must stay equivalent.
static_assert(kernelspec::LaneWholeSpace<CpuMetadataLane>::value == kernelspec::LaneWholeSpace<CpuExprLane>::value,
              "CpuMetadataLane and CpuExprLane disagree on LaneWholeSpace");
static_assert(kernelspec::LaneIndexBridge<CpuMetadataLane>::available ==
                  kernelspec::LaneIndexBridge<CpuExprLane>::available,
              "CpuMetadataLane and CpuExprLane disagree on LaneIndexBridge (Value vs Index)");
static_assert(kernelspec::LaneInputWrite<CpuMetadataLane>::available ==
                  kernelspec::LaneInputWrite<CpuExprLane>::available,
              "CpuMetadataLane and CpuExprLane disagree on LaneInputWrite: mirror the emitting lane's "
              "storeInputTensor / loadOutputTensor (or mutableTensorArguments)");
static_assert(kernelspec::HasMappedProgramCall<CpuMetadataLane>::value ==
                  kernelspec::HasMappedProgramCall<CpuExprLane>::value,
              "CpuMetadataLane and CpuExprLane disagree on HasMappedProgramCall");
static_assert(kernelspec::LaneAccumulator<CpuMetadataLane>::reported ==
                  kernelspec::LaneAccumulator<CpuExprLane>::reported,
              "CpuMetadataLane and CpuExprLane disagree on LaneAccumulator (accumulatorType)");
static_assert(kernelspec::kernel_templates::LaneExpandsOrderedReduce<CpuMetadataLane>::value ==
                  kernelspec::kernel_templates::LaneExpandsOrderedReduce<CpuExprLane>::value,
              "CpuMetadataLane and CpuExprLane disagree on kExpandsOrderedReduce");
static_assert(kernelspec::detail::LaneBitPredicates<CpuMetadataLane>::value ==
                  kernelspec::detail::LaneBitPredicates<CpuExprLane>::value,
              "CpuMetadataLane and CpuExprLane disagree on the bit-pattern predicate primitives");
static_assert(!kernelspec::HasProbeEmission<CpuMetadataLane>::value && !kernelspec::HasProbeEmission<CpuExprLane>::value,
              "CPU-MLIR's emission probe is retired: neither lane may declare probeEmission");

}  // namespace

// CpuExprLane::parallelChunks: contiguousChunkedPass's whole-array
// SUM/PROD-class REDUCE combine used to unroll `chunks` sequential inline folds on one thread,
// where native CPU (reduce_float.hpp::ReduceFloatFunction::execScalar) runs them on `chunks`
// real OS threads via samediff::Threads. foldBody(t)'s own IR (foldStart + streamedFold, the
// exact math contiguousChunkedPass always ran) is unchanged -- KernelTemplates.h's LOOP token
// (Emitter<Lane>::loop) and streamedFold's full/rest split both need a compile-time trip count,
// so making one chunk's own fold runtime-parameterized would mean changing that template
// infrastructure other Lanes share. What changes is only *where* each chunk's already-
// specialized IR ends up and *how many threads run it*:
//
//   1. foldBody(t) builds its IR inside a throwaway scf.if's then-region (withElse=false, a
//      real, properly-parented op -- not a detached mlir::Region -- so
//      mlir::makeRegionIsolatedFromAbove's dominance analysis has a real module to reason
//      about) instead of directly at the call site, and stores its width-wide FoldState into a
//      shared `chunks*width` results buffer (one alloca, up front) at its own literal t*width
//      offset.
//   2. mlir::makeRegionIsolatedFromAbove (mlir/Transforms/RegionUtils.h) captures whatever
//      external values that IR used (the results buffer itself, plus the kernel's raw argument
//      pointers the dispatcher-bound stream loads through -- CpuExprLane's fold statements
//      never know their identities) as new block arguments, instead of this hook hand-maintaining its own raw-pointer table
//      for them. Every chunk's foldBody captures the same external set (only its own from/len
//      literals differ internally), so this only needs to run once to know the shape every
//      chunk's outlined function shares.
//   3. The isolated block becomes a new private module-level `func.func`, taking exactly the
//      captured values as its parameters; the scaffold scf.if is erased once its block is moved
//      out.
//   4. CpuIRBuilder.cpp's emitCpuMlirParallelFor -- the same raw-pointer-table outlining this
//      lane's kernel rows already dispatch through (beginKernel) -- then runs the
//      dispatch itself: start=0, stop=chunks, numThreads=chunks, so its induction variable
//      visits every chunk index exactly once in total (scf.for semantics), split across
//      samediff::Threads worker threads the same way any other row kind is. Non-pointer
//      captures (the results buffer is a real pointer; row-relative offsets and earlier-pass
//      accumulator values are index/integer/float) ride through its pointer-table ctx via
//      toRawSlot/fromRawSlot's bitcast-and-widen round trip below. Each dispatch "element" is a
//      single chunk index; its entire body is a plain arith.cmpi/scf.if cascade (chunks is
//      capped at 64, samediff::ThreadsHelper's own cap, so this cascade is always small) that
//      calls the one matching per-chunk function -- dispatching on the loop's own induction
//      variable, not the raw threadId, since a physical thread may process more than one chunk
//      index sequentially when fewer OS threads run than chunks requested (the induction
//      variable still visits each index exactly once either way).
//   5. Once emitCpuMlirParallelFor's call returns -- synchronously, like
//      samediff::Threads::parallel_for, so every worker has already finished -- this function
//      reads the whole results buffer back, chunk by chunk, ready for contiguousChunkedPass's
//      existing linear foldMerge.
std::vector<std::vector<mlir::Value>> CpuExprLane::parallelChunks(
    LongType chunks, int width, const std::function<std::vector<mlir::Value>(LongType)>& foldBody) {
  auto ptrType = mlir::LLVM::LLVMPointerType::get(builder->getContext());
  auto i64Type = builder->getI64Type();
  mlir::ModuleOp module = cpuEnclosingModule(*builder);
  const mlir::Type resultElement = compute;

  mlir::Value widthCount = builder->create<mlir::arith::ConstantOp>(
      loc, i64Type, builder->getI64IntegerAttr(static_cast<int64_t>(chunks) * static_cast<int64_t>(width)));
  mlir::Value resultsBufPtr =
      builder->create<mlir::LLVM::AllocaOp>(loc, ptrType, resultElement, widthCount, /*alignment=*/8u);

  // Every value the dispatch ctx table carries is pointer-sized; a real pointer rides through
  // unchanged, anything else (index offsets, integer/float accumulator values) is bitcast and
  // zero-extended/truncated to i64 first. Unsupported types fail closed rather than silently
  // mishandling an unexpected capture.
  auto toRawSlot = [&](mlir::Value v) -> mlir::Value {
    mlir::Type ty = v.getType();
    if (mlir::isa<mlir::LLVM::LLVMPointerType>(ty)) return v;
    mlir::Value asI64;
    if (mlir::isa<mlir::IndexType>(ty)) {
      asI64 = builder->create<mlir::arith::IndexCastOp>(loc, i64Type, v);
    } else if (auto floatTy = mlir::dyn_cast<mlir::FloatType>(ty)) {
      const unsigned bits = floatTy.getWidth();
      mlir::Value asInt = builder->create<mlir::arith::BitcastOp>(loc, builder->getIntegerType(bits), v);
      asI64 = bits == 64 ? asInt : builder->create<mlir::arith::ExtUIOp>(loc, i64Type, asInt);
    } else if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(ty)) {
      asI64 = intTy.getWidth() == 64 ? v : builder->create<mlir::arith::ExtUIOp>(loc, i64Type, v);
    } else {
      THROW_EXCEPTION(
          "CpuExprLane::parallelChunks: an unsupported captured value type crossed the chunk-dispatch boundary");
    }
    return builder->create<mlir::LLVM::IntToPtrOp>(loc, ptrType, mlir::ValueRange{asI64});
  };
  auto fromRawSlot = [&](mlir::Value slotVal, mlir::Type originalType) -> mlir::Value {
    if (mlir::isa<mlir::LLVM::LLVMPointerType>(originalType)) return slotVal;
    mlir::Value asI64 = builder->create<mlir::LLVM::PtrToIntOp>(loc, i64Type, slotVal);
    if (mlir::isa<mlir::IndexType>(originalType)) {
      return builder->create<mlir::arith::IndexCastOp>(loc, originalType, asI64);
    }
    if (auto floatTy = mlir::dyn_cast<mlir::FloatType>(originalType)) {
      const unsigned bits = floatTy.getWidth();
      mlir::Value asInt =
          bits == 64 ? asI64 : builder->create<mlir::arith::TruncIOp>(loc, builder->getIntegerType(bits), asI64);
      return builder->create<mlir::arith::BitcastOp>(loc, floatTy, asInt);
    }
    if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(originalType)) {
      return intTy.getWidth() == 64 ? asI64 : builder->create<mlir::arith::TruncIOp>(loc, intTy, asI64);
    }
    THROW_EXCEPTION(
        "CpuExprLane::parallelChunks: an unsupported captured value type crossed the chunk-dispatch boundary");
    return {};
  };

  std::vector<mlir::func::FuncOp> chunkFns;
  std::vector<mlir::Value> capturedAtCallSite;
  std::vector<mlir::Type> capturedTypes;
  std::vector<std::vector<size_t>> chunkCaptureIndices;

  for (LongType t = 0; t < chunks; ++t) {
    mlir::OpBuilder::InsertionGuard callSiteGuard(*builder);

    // A real, properly-parented scaffold (erased once its block is extracted below) gives
    // makeRegionIsolatedFromAbove's dominance analysis an actual module to reason about --
    // unlike a detached mlir::Region, which has no parent op for it to anchor on.
    mlir::Value trueConst =
        builder->create<mlir::arith::ConstantOp>(loc, builder->getI1Type(), builder->getBoolAttr(true));
    auto scaffold = builder->create<mlir::scf::IfOp>(loc, trueConst, /*withElse=*/false);
    builder->setInsertionPointToStart(&scaffold.getThenRegion().front());

    std::vector<mlir::Value> state = foldBody(t);
    if (static_cast<int>(state.size()) != width) {
      THROW_EXCEPTION("CpuExprLane::parallelChunks: foldBody returned a FoldState of the wrong width");
    }
    for (const auto value : state)
      if (!value || value.getType() != resultElement)
        throw std::logic_error("CpuExprLane::parallelChunks: fold state differs from its bound accumulator type");
    for (int i = 0; i < width; i++) {
      mlir::Value slotIdx = builder->create<mlir::arith::ConstantIndexOp>(loc, static_cast<int64_t>(t) * width + i);
      cpuMlirRawStore(*builder, loc, resultsBufPtr, slotIdx, state[static_cast<size_t>(i)], resultElement);
    }

    mlir::IRRewriter rewriter(builder->getContext());
    llvm::SmallVector<mlir::Value> captured = mlir::makeRegionIsolatedFromAbove(rewriter, scaffold.getThenRegion());

    // Isolation owns capture discovery/order independently for each chunk. Equal counts and
    // types do not prove equal operands (two same-typed pointers can silently trade places).
    // Pack one union of actual SSA values, then retain each function's own argument mapping.
    std::vector<size_t> captureIndices;
    for (mlir::Value value : captured) {
      auto found = std::find(capturedAtCallSite.begin(), capturedAtCallSite.end(), value);
      size_t index = static_cast<size_t>(found - capturedAtCallSite.begin());
      if (found == capturedAtCallSite.end()) {
        capturedAtCallSite.push_back(value);
        capturedTypes.push_back(value.getType());
      }
      captureIndices.push_back(index);
    }
    chunkCaptureIndices.push_back(std::move(captureIndices));

    std::vector<mlir::Type> argTypes;
    for (mlir::Value v : captured) argTypes.push_back(v.getType());
    auto fnType = builder->getFunctionType(argTypes, {});
    builder->setInsertionPointToEnd(module.getBody());
    const std::string fnName = cpuUniqueCpuMlirBodyName(module, "cpu_mlir_chunk_fold_");
    auto chunkFn = builder->create<mlir::func::FuncOp>(loc, fnName, fnType);
    chunkFn.setPrivate();
    chunkFn.getBody().getBlocks().splice(chunkFn.getBody().end(), scaffold.getThenRegion().getBlocks());
    mlir::Block& chunkBlock = chunkFn.getBody().front();
    chunkBlock.getTerminator()->erase();  // drop the then-region's auto-inserted scf.yield
    builder->setInsertionPointToEnd(&chunkBlock);
    builder->create<mlir::func::ReturnOp>(loc);
    chunkFns.push_back(chunkFn);

    scaffold.erase();
  }

  std::vector<mlir::Value> rawPointersForCtx;
  for (mlir::Value v : capturedAtCallSite) rawPointersForCtx.push_back(toRawSlot(v));

  mlir::Value zeroIdx = builder->create<mlir::arith::ConstantIndexOp>(loc, 0);
  mlir::Value chunksIdx = builder->create<mlir::arith::ConstantIndexOp>(loc, static_cast<int64_t>(chunks));
  const std::string dispatchName = cpuUniqueCpuMlirBodyName(module, "cpu_mlir_chunk_dispatch_");

  // This hook used to hardcode true here, which forced a sd_mlir_parallel_for
  // reference into every module built for the whole-array SUM/PROD-class reduce path -- including
  // Hexagon's AOT lane (HexagonIRBuilder.cpp passes parallelRuntimeAvailable=false into
  // CpuIRBuilder::buildModule precisely because that symbol is never resolvable in its
  // vendor-compiled libhexagon_mlir_runtime.so payload). Honoring the member instead means false
  // takes emitCpuMlirParallelFor's existing sequential branch: a plain inline scf.for calling this
  // same dispatch body directly (threadIdArg=0, rawPointersForCtx passed straight through, no
  // pack/unpack round trip, no sd_mlir_parallel_for declaration or call at all), still visiting
  // chunk index 0..chunks-1 in order through iv exactly like the parallel branch, so the cmpi/
  // scf.if cascade below and the resulting fold/merge are byte-identical either way -- only the
  // dispatch mechanism differs, never the fold.
  emitCpuMlirParallelFor(
      *builder, module, loc, dispatchName, rawPointersForCtx, zeroIdx, chunksIdx, static_cast<int64_t>(chunks),
      parallelRuntimeAvailable,
      [&](mlir::OpBuilder& bodyBuilder, mlir::Location bodyLoc, mlir::Value iv, mlir::Value /*threadIdArg*/,
          const std::vector<mlir::Value>& innerPointers) {
        std::vector<mlir::Value> innerCaptured;
        innerCaptured.reserve(capturedTypes.size());
        for (size_t i = 0; i < capturedTypes.size(); i++)
          innerCaptured.push_back(fromRawSlot(innerPointers[i], capturedTypes[i]));

        // iv (not threadIdArg) is the chunk index: scf.for's semantics guarantee it visits every
        // integer in [0, chunks) exactly once in total, even when fewer OS threads run than
        // chunks requested (a thread then processes more than one iv sequentially).
        mlir::Operation* outermostIf = nullptr;
        for (LongType t = 0; t < chunks; ++t) {
          mlir::Value tConst = bodyBuilder.create<mlir::arith::ConstantIndexOp>(bodyLoc, t);
          mlir::Value cmp =
              bodyBuilder.create<mlir::arith::CmpIOp>(bodyLoc, mlir::arith::CmpIPredicate::eq, iv, tConst);
          auto ifOp = bodyBuilder.create<mlir::scf::IfOp>(bodyLoc, cmp, /*withElse=*/(t + 1 < chunks));
          if (outermostIf == nullptr) outermostIf = ifOp.getOperation();
          bodyBuilder.setInsertionPointToStart(&ifOp.getThenRegion().front());
          std::vector<mlir::Value> chunkArgs;
          for (size_t index : chunkCaptureIndices[static_cast<size_t>(t)])
            chunkArgs.push_back(innerCaptured[index]);
          bodyBuilder.create<mlir::func::CallOp>(bodyLoc, chunkFns[static_cast<size_t>(t)],
                                                 mlir::ValueRange(chunkArgs));
          if (t + 1 < chunks) bodyBuilder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        }
        if (outermostIf != nullptr) bodyBuilder.setInsertionPointAfter(outermostIf);
      });

  std::vector<std::vector<mlir::Value>> perChunk(static_cast<size_t>(chunks));
  for (LongType t = 0; t < chunks; ++t) {
    perChunk[static_cast<size_t>(t)].resize(static_cast<size_t>(width));
    for (int i = 0; i < width; i++) {
      mlir::Value slotIdx = builder->create<mlir::arith::ConstantIndexOp>(loc, static_cast<int64_t>(t) * width + i);
      perChunk[static_cast<size_t>(t)][static_cast<size_t>(i)] =
          cpuMlirRawLoad(*builder, loc, resultsBufPtr, slotIdx, resultElement);
    }
  }
  return perChunk;
}

void emitCpuDispatchRange(const CpuDispatchEmission& emission, const std::vector<kernelspec::RowDispatch>& members,
                          const std::vector<LongType>& segmentOutputs) {
  if (emission.builder == nullptr || emission.entry == nullptr || !emission.module) {
    THROW_EXCEPTION("emitCpuDispatchRange: no fused_kernel to emit into");
  }
  CpuExprLane lane;
  lane.builder = emission.builder;
  lane.loc = emission.loc;
  lane.module = emission.module;
  lane.arguments = &emission.arguments;
  lane.entry = emission.entry;
  lane.runtimeAvailable = emission.parallelRuntimeAvailable;
  lane.hostScratchPointers = &emission.hostScratchPointers;
  kernelspec::emitDispatchRange(lane, cpuKernelLane(), members, segmentOutputs);
  lane.releaseScratch();
}

std::string cpuCompilerAdmissionDrift(const std::vector<kernelspec::RowDispatch>& members,
                                      const std::vector<LongType>& segmentOutputs,
                                      const std::string& metadataVerdict) {
  CpuExprLane admission;
  const std::string compiler =
      (members.size() == 1 ? kernelspec::admitDispatch(admission, cpuKernelLane(), members.front())
                           : kernelspec::admitDispatchRange(admission, cpuKernelLane(), members, segmentOutputs))
          .text();
  if (compiler.empty() == metadataVerdict.empty()) return "";
  return std::string("CPU-MLIR admission drift: the metadata tables ") +
         (metadataVerdict.empty() ? std::string("admit") : "decline (" + metadataVerdict + ")") +
         " but the compiler tables " +
         (compiler.empty() ? std::string("admit") : "decline (" + compiler + ")") + " the same range";
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
