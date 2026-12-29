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
// The Triton lane: the ExprOp / TensorOp statements of the one KernelLane
// Triton registers with the central dispatcher (kernelspec/RowDispatch.h),
// and the section-5 interface the dispatcher drives to emit one TTIR module
// per stage. Nothing here chooses what a row emits.
//
// The lane is raw-bit equal to native CUDA. Transcendentals call the libdevice
// entry points nvcc links for the libm calls of the native kernels; native
// kernels are built --fmad=false, so a sum with a product operand is mul.rn
// then add.rn (only an explicit ExprOp::FMA is fma.rn); division and sqrt are
// the correctly rounded div.rn / sqrt.rn nvcc emits by default. libdevice is NVIDIA-only, so on AMD
// and Intel devices every statement that needs it is rejected.
//

#include <config.h>

#if HAVE_TRITON

#include <execution/KernelStatusRecord.h>
#include <graph/gpu/TritonCompileScope.h>
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/gpu/TritonIRBuilder.h>
#include <graph/gpu/TritonIRBuilder_internal.h>
#include <graph/gpu/TritonReproducibleArithmetic.h>
#include <math/LogarithmCompositions.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonTargetTraits.h>
#if __has_include(<graph/kernelspec/KernelTuningRegistry.h>)
#include <graph/kernelspec/KernelTuningRegistry.h>
#define SD_HAS_KERNEL_TUNING_REGISTRY 1
#endif
#ifdef SD_CUDA
#include <graph/gpu/JitGraphBackendCommon.h>
#include <graph/gpu/PtxLibmModule.h>
#endif
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LaneDtypeDomain.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MlirValueHolding.h>
#include <graph/kernelspec/ProgramIdioms.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/StageSchedule.h>
#include <system/common.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Verifier.h>
#include <triton/Dialect/Triton/IR/Dialect.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

using namespace ir_builder_internal;

namespace {

// Pool of reusable single-threaded mlir::MLIRContext instances for Triton stage emission.
// Creating a fresh MLIRContext and loading 7-10 dialects (Triton, GPU, LLVM, Vector, Func,
// Arith, Math, SCF, CF, UB) costs ~2-2.5 ms per range; a 30-layer decoder emits 89+ ranges
// during warmup (~200 ms of pure context churn). Each pooled context is capped at 256 reuses
// to bound MLIRContext arena growth and lives on the immortal heap so __cxa_finalize never
// tears down contexts after LLVM static registries.
struct PooledTritonMlirContext_ {
  mlir::MLIRContext* ctx;
  int reuses;
};

struct TritonMlirContextPool_ {
  std::mutex mtx;
  std::vector<PooledTritonMlirContext_> idle;
  std::unordered_map<mlir::MLIRContext*, int> checkedOut;
};

TritonMlirContextPool_& tritonMlirContextPool_() {
  static auto* pool = new TritonMlirContextPool_();
  return *pool;
}

mlir::MLIRContext* acquireTritonMlirContext_() {
  auto& pool = tritonMlirContextPool_();
  {
    std::lock_guard<std::mutex> lock(pool.mtx);
    if (!pool.idle.empty()) {
      PooledTritonMlirContext_ entry = pool.idle.back();
      pool.idle.pop_back();
      pool.checkedOut[entry.ctx] = entry.reuses;
      return entry.ctx;
    }
  }
  mlir::MLIRContext* fresh = TritonIRBuilder::createMlirContext();
  {
    std::lock_guard<std::mutex> lock(pool.mtx);
    pool.checkedOut[fresh] = 0;
  }
  return fresh;
}

void releaseTritonMlirContext_(mlir::MLIRContext* ctx) {
  if (ctx == nullptr) return;
  auto& pool = tritonMlirContextPool_();
  bool recycle = false;
  {
    std::lock_guard<std::mutex> lock(pool.mtx);
    auto it = pool.checkedOut.find(ctx);
    if (it != pool.checkedOut.end()) {
      const int reuses = it->second;
      pool.checkedOut.erase(it);
      if (reuses < 256 && pool.idle.size() < 16) {
        pool.idle.push_back({ctx, reuses + 1});
        recycle = true;
      }
    }
  }
  if (!recycle) {
    delete ctx;
  }
}

using kernelspec::ExprNode;
using kernelspec::ExprOp;

// The Triton lane: the ExprOp / TensorOp statements of tritonKernelLane plus
// the section-5 interface of kernelspec/RowDispatch.h. It never sees a row's
// category, a template, a stage choice or a fusion: the central dispatcher
// drives it (admitDispatch / emitDispatchStage / emitDispatchRangeStage).
//
// One emitted stage is one TTIR module holding one tt.func whose arguments
// are (argTable : !tt.ptr<i64>, n_elements : i32 | i64): the runtime's
// indirect argument table, holding every argument pointer in section 5's
// order -- the kernel's inputs, then its outputs, then the stage's scratch.
// The program geometry is the shared kernelspec::StageGeometry (ADR-0162,
// StageSchedule.h's stageGeometry) built against tritonDeviceScheduleLimits(): a
// stage with lanes > 0 runs one program per row (row() is the program id)
// holding its fold lanes; a stage with lanes == 0 runs one program per
// presented positions tile (row() is the tensor of the program's positions,
// masked to the stage's row count). When geometry.gridStrides(), beginKernel
// wraps the whole kernel body in a program-uniform scf.for grid-stride loop
// over row groups -- the same schedule Vulkan's SIMT lane builds its own
// grid-stride loop from (SpirvSimtLane.h); see ADR-0141.

// tt.dot's smallest block axis, M, N and K alike: a narrower K is lowered by
// replicating the operands into the mma instruction's K (m16n8k16).
constexpr int64_t kTritonMinDotAxis = 16;
// The bytes of K one mma instruction folds: k16 for a 16-bit operand, k32 for
// an 8-bit one (m16n8k32). A K tile narrower than that replicates the same
// way, so the lane's K tile covers at least this many operand bytes.
constexpr int64_t kTritonMinDotKBytes = 32;

// Triton's declared physical facts (ADR 0161 §4) -- the only geometry input
// this lane contributes: a launched grid up to INT32_MAX programs, a
// positions program covering 1024 positions over 128 invocations (4 warps),
// and at most 256 invocations (8 warps) per program. The positions tile is
// the device's own DeviceProfile::positionsPerProgram when its profile
// builder sets one (the host CPU target), the same way
// spirvDeviceScheduleLimits reads its device's facts.
constexpr int64_t kTritonPositionsPerProgram = 1024;

inline kernelspec::ScheduleLimits tritonDeviceScheduleLimits(const kernelspec::DeviceProfile& device) {
  kernelspec::ScheduleLimits limits;
  limits.maxGroupCountX = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  limits.positionsPerProgram =
      device.positionsPerProgram > 0 ? static_cast<int64_t>(device.positionsPerProgram) : kTritonPositionsPerProgram;
  limits.preferredWorkgroupSize = 128;
  limits.maxWorkgroupSize = 256;
  // tt.dot's smallest block axis: a stage declaring a tiled space presents
  // one [outer, inner] tile per program (kernelspec::stageTileOf).
  limits.minTileAxis = kTritonMinDotAxis;
#ifdef SD_HAS_KERNEL_TUNING_REGISTRY
  if (kernelspec::hasActiveKernelTunings()) {
    kernelspec::KernelTuningQuery tq;
    tq.backend = "triton";
    tq.deviceName = !device.acceleratorName.empty() ? device.acceleratorName : device.deviceId;
    const kernelspec::ResolvedKernelTuning tr = kernelspec::resolveKernelTuning(tq);
    if (tr.matched) {
      const auto& cfg = tr.config;
      if (cfg.positionsPerProgram > 0) limits.positionsPerProgram = cfg.positionsPerProgram;
      if (cfg.maxWorkgroupSize > 0) {
        limits.maxWorkgroupSize = std::min<int64_t>(limits.maxWorkgroupSize, cfg.maxWorkgroupSize);
      }
      if (cfg.numWarps > 0) {
        const int64_t warpThreads = static_cast<int64_t>(cfg.numWarps) * 32;
        limits.preferredWorkgroupSize = std::min(warpThreads, limits.maxWorkgroupSize);
      } else if (cfg.preferredWorkgroupSize > 0) {
        limits.preferredWorkgroupSize = std::min(cfg.preferredWorkgroupSize, limits.maxWorkgroupSize);
      }
      if (cfg.minTileAxis > 0) limits.minTileAxis = std::max<int64_t>(kTritonMinDotAxis, cfg.minTileAxis);
    }
  }
#endif
  return limits;
}

// The invocations of one Triton warp: TritonTargetDispatch lowers numWarps
// of these per program (blockX = numWarps * kTritonWarpInvocations).
constexpr int64_t kTritonWarpInvocations = 32;

struct TritonExprLane {
  using Value = mlir::Value;
  using Index = mlir::Value;

  // KernelTemplates.h's LaneFoldsChunksInProgram: a stage with lanes > 0 runs
  // one program per row (row() is the program id, see this struct's own doc
  // comment above), so order.lanes == 1 (nativeNormParamOrder's chunked
  // case) already gets every bit of contiguousChunkedPass's cross-output
  // parallelism from the program grid over rows -- folding the chunks
  // sequentially inside that one program is a plain in-program loop, not a
  // grid-serializing change.
  static constexpr bool kFoldsChunksInProgram = true;

  // Null until a driver emits: admission builds no IR, so it needs neither.
  mlir::OpBuilder* builder = nullptr;
  mlir::LocationAttr loc;
  mlir::RankedTensorType compute;    // a lane tensor of the compute type
  mlir::RankedTensorType predicate;  // a lane tensor of i1
  mlir::Type storage;                // the output's storage element type (float or integer)
  // The output's storage DataType: an FP8 storage is held as its i8 code
  // (storageElementType), which only this names.
  DataType storageType = DataType::UNKNOWN;
  // Whether STORAGE_ROUND is the identity (`storage` is the compute type).
  // bindTypes states it, so admission decides it without any mlir type.
  bool storageIsCompute = false;
  // The device's target links libdevice (NVIDIA) or resolves the bare libm
  // name through the CPU host runtime symbol table (CPU): native libm
  // semantics either way, see emitLibdeviceMath/TritonTargetTraits::
  // externMathPrefix. False on AMD/Intel (unsupported today).
  bool libdevice = false;
  // The device's target provides separately rounded add / mul / fma
  // (TritonTargetDispatch::supportsSeparatelyRoundedArithmetic).
  bool separatelyRounded = false;
  // The resolved target (tritonTargetOf), kept on the lane so emitters that
  // need it past bindTypes (emitLibdeviceMath's prefix, leader()'s barrier
  // gate) never re-derive it from the DeviceProfile.
  TritonGpuTarget target = TritonGpuTarget::UNKNOWN;
  // Whether kexprSum may fold a MUL feeding a SUM into one 3-operand fma
  // (only where the lane's NativeFmaPolicy contracts; under SEPARATE, which
  // every lane declares, the walk never fuses). A walk whose node is marked
  // noContraction (a matmul epilogue's alpha*acc + beta term, which native
  // rounds separately) turns it off for that node only.
  bool fuseMultiplyAdd = true;
  // INTEGRAL compute: `compute`'s element type is the integer type the body
  // runs in. `computeSigned` decides DIV / SHR / MIN / MAX / compare's
  // signed-vs-unsigned semantics. `boundType` is the compute type bindTypes
  // bound (LaneTypes::compute).
  bool integral = false;
  bool computeSigned = true;
  DataType boundType = DataType::UNKNOWN;
  mutable const kernelspec::ExprGraph* graph = nullptr;
  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* next) const {
    const auto* previous = graph;
    graph = next;
    return previous;
  }
  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<mlir::Value> inputs;
  // The integer width of every position / coordinate the kernel computes:
  // 64 when any argument or the stage's work exceeds the i32 range.
  unsigned positionBits = 32;
  // The position READ / OFFSET / POSITIONS / POSITION_WORD address from: the
  // `at` of the innermost enclosing positions body, otherwise row().
  mlir::Value index;
  // The lanes the current region may load and store (the in-extent lanes of
  // a positions body, a lanes == 0 program's in-range positions); null when
  // every lane is live.
  mlir::Value mask;
  // ExprOp::REDUCE_POSITION (KernelExpr.h): bound by KernelTemplates.h's foldStep for the duration of one
  // REDUCE pass's step .map() call, to the SAME position Value e.positions() already builds for the
  // index-pair fold's own position slot (this lane's own loop index, in KernelExpr.h's wording). A
  // std::optional, not a raw mlir::Value like `mask` above, because foldStep's shared template code
  // calls .reset() on it, uniformly across every lane type that declares it.
  std::optional<mlir::Value> reduceFoldPosition;
  // KernelTemplates.h's emittedPass also instantiates over this lane: a plain REDUCE row
  // reduces through foldStep/reduceFoldPosition above, but emitConvolutionGemmSchedule's
  // GEMM-scheduled CONVOLUTION/MATMUL rows reduce their accumulation through
  // emitStreamedContract, which reaches emittedPass the same way the whole-space lanes'
  // (Acl/Nnapi/OpenVino/Mlx/reference) REDUCE emit does. Needed only so
  // emittedPass<TritonExprLane> type-checks for that path; this lane's own REDUCE_POSITION
  // rows never populate it, since indexreduce always folds position-wise here.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // Open PER_LANE WHEN regions: `mask` then also carries the WHEN predicate,
  // every load/store must take it, and no row collective may be emitted.
  kernelspec::PredicateRegions predicateRegions;
  // (h) the bound stream loaders: READ / TAKE / CHUNK of stream i load only
  // through streams[i].
  std::vector<std::function<mlir::Value(mlir::Value, char)>> streams;

  // (e)-(k) the open kernel. `kernelPrefix` is set by the module driver so
  // every emitted symbol is unique within its segment.
  std::string kernelPrefix;
  std::string kernelName;
  mlir::ModuleOp module;
  mlir::Value argumentTable;
  kernelspec::DispatchKernel kernel;
  kernelspec::KernelStage stage;
  std::vector<kernelspec::KernelScratch> stageScratch;  // stage.scratch, resolved
  std::vector<mlir::Value> arguments;                    // inputs, outputs, stage scratch
  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent): the open kernel's
  // SHAPE_TABLE records by flat kernel argument, read once by bindSlot (the
  // argument pointers exist only from there) with none held. Empty for a
  // kernel without a table (DispatchKernel::shapeTableInput < 0).
  kernelspec::KernelShapeTable<Index> shapeTable;
  mlir::Value rowIndex;
  mlir::Value rowMask;
  // A tiled stage (geometry.tiled()): per tiled axis, the program's tile
  // coordinates (past the space clamped to 0) times the axis' flat stride --
  // the outer axis' offsets including its block's base -- and, for a blocked
  // space, a third [1] entry holding that block base alone.
  std::vector<mlir::Value> tileAxisOffsets;
  // The stage's shared geometry (kernelspec::stageGeometry over
  // tritonDeviceScheduleLimits()); numWarps is its invocations in warps.
  kernelspec::StageGeometry geometry;
  int numWarps = 4;
  bool wideIndex = false;
  // geometry.gridStrides(): beginKernel opened a program-uniform scf.for
  // grid-stride loop over row groups, and endKernel must restore the
  // insertion point saved in afterGridStrideLoop before emitting the
  // kernel's ReturnOp, so the return sits outside the loop region.
  bool insideGridStrideLoop = false;
  mlir::OpBuilder::InsertPoint afterGridStrideLoop;
  // ADR-0194 section 5: the open stage names rowExtents, so its row count is a
  // value of the call that exists only once bindSlot has read the SHAPE_TABLE.
  // beginKernel leaves the row walk to bindSlot, which opens it from
  // `programId`; endKernel rejects a kernel whose walk was never opened.
  bool deferredRowBound = false;
  mlir::Value programId;

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // A plain int, not read off `compute`: admission has no builder and so no
  // mlir type, but checkExprLane's composedBody still calls integerWidth().
  int ambientWidth = 32;
  int storageBits = 32;
  int integerWidth() const { return integral ? ambientWidth : 0; }
  int computeWidth() const { return compute ? compute.getElementType().getIntOrFloatBitWidth() : ambientWidth; }
  bool f64() const { return computeWidth() == 64 && !integral; }
  // The float type the lane's ambient width names: what an unannotated node's
  // compute scope resolves to (the contraction walk compares it against a
  // node's own computeType).
  DataType ambientType() const { return ambientWidth == 64 ? DataType::DOUBLE : DataType::FLOAT32; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, and a SCALAR_PARAM's bound value.
  DataType boundCompute() const { return boundType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  // The lane concept the emitter's post-emission cross-check and the node policy read (KernelExprEmitter.h's
  // LaneHeldValueTypes): the DataType `value` holds as its MLIR element type tells it (MlirValueHolding.h), which
  // exprValueHoldsType compares with the plan's type. A 16-bit float is f16 / bf16 -- NARROW, TAKE, a gather and a
  // CONVERT hold the storage form, WIDEN the compute type -- so a value in another float type is a statement that
  // returned a type other than the plan's.
  DataType exprValueType(const mlir::Value& value) const { return kernelspec::kspecValueType(value); }
  // TensorLaneTable::coversMonoid / LaneAccumulator (KernelTemplates.h,
  // ADR-0154): an INTEGRAL lane accumulates in its bound compute type (no
  // scope rescopes an integral lane); a float lane in its live width
  // (computeWidth() prefers the live mlir::Type, falling back to ambientWidth
  // during the admission-only dry run, same as f64() above).
  DataType accumulatorType() const {
    if (integral) return boundType;
    return computeWidth() == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  }
  bool positional() const { return static_cast<bool>(index); }

  // The kernel templates' binding (KernelTemplates.h): the walk's lane
  // tensors take the shape of the widest bound input; a one-element input
  // (a row value beside a positions tile) is broadcast to it. Admission
  // binds null values.
  void bind(const kernelspec::ExprGraph& g, std::vector<mlir::Value> values);

  // (d) the type binding.
  std::string bindTypes(const kernelspec::LaneTypes& types);
  // (e) one module per stage.
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch);
  void endKernel();
  // (f) the argument table -> argument pointers.
  void bindSlot(const kernelspec::DispatchKernel& kernel);
  // The program's row positions (rowIndex / rowMask / tileAxisOffsets) at row
  // group `group`; a non-tiled positions stage masks them below `liveRows`
  // (ADR-0194 section 5) or, when null, below the plan-time stage.rows.
  void openRowPositions(mlir::Value group, mlir::Value liveRows);
  // (g) the one load and the one store.
  mlir::Value loadTensor(int input, const std::vector<Index>& coords);
  void storeTensor(int output, const std::vector<Index>& coords, const mlir::Value& value);
  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const mlir::Value& ordinal,
                        const mlir::Value& value);
  void storeInputTensor(int input, const std::vector<Index>& coords, const mlir::Value& value);
  mlir::Value loadOutputTensor(int output, const std::vector<Index>& coords);
  // (l) LaneKernelStatus (KernelLaneTables.h): claims the device's kernel
  // status record, bound at kernel.statusRecordInput, for every live lane
  // whose `refuse` holds (execution/KernelStatusRecord.h first-claim protocol).
  void recordKernelStatus(const mlir::Value& refuse, int32_t code, const mlir::Value& position,
                          const mlir::Value& limit);
  // ADR-0194 (RowDispatch.h section 5a: HasArgumentExtent, HasArgumentStride,
  // HasRuntimeStrides). An argument the kernel's SHAPE_TABLE holds is bounded
  // by, and addressed through, its run-time extents and strides; any other
  // argument keeps its plan literals (argumentStride returns constant(stride)
  // and runtimeStrides is false, so the shared stridedElementOffset still
  // skips its zero strides and the text is the pre-table text). `argument` is
  // the flat kernel-argument ordinal (kernel.inputs then kernel.outputs).
  Index argumentExtent(int argument, int axis);
  bool runtimeExtents(int argument) const;
  Index argumentStride(int argument, int axis);
  bool runtimeStrides(int argument) const;
  // (h)
  void bindStream(int stream, std::function<mlir::Value(Index, char)> load);
  // (i)
  Index row();
  // const: the lane concept the shared templates (OnlineSoftmaxTemplates.h,
  // AttentionTemplates.h) call through a const Lane&; IR goes out through
  // the builder pointer, so emitting never mutates the lane itself.
  Index constant(LongType value) const;
  Index add(Index a, Index b) const;
  Index subtract(Index a, Index b) const;
  Index multiply(Index a, Index b) const;
  Index divide(Index a, Index b) const;
  Index remainder(Index a, Index b) const;
  Index less(Index a, Index b) const;
  Index lessEqual(Index a, Index b) const;
  Index logicalAnd(Index a, Index b) const;
  Index logicalOr(Index a, Index b) const;
  Index select(Index condition, Index a, Index b) const;
  Index negativeInfinity() const;
  // (j)
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  // kernelspec::LaneTileOffsets (ADR 0162): the limits beginKernel plans a
  // stage against, and a tiled stage's per-axis tile offsets.
  // Admission and emission both run under the dispatcher's
  // AdmissionDeviceScope, so both plan against the same device's limits.
  static kernelspec::ScheduleLimits scheduleLimits() {
    const kernelspec::DeviceProfile* device = kernelspec::activeAdmissionDevice();
    return tritonDeviceScheduleLimits(device != nullptr ? *device : kernelspec::DeviceProfile{});
  }
  Index tileOffsets(size_t axis);
  // (k)
  mlir::Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const mlir::Value& value);
  // ADR-0141 storage views across scratch (HasScratchRetype): `value` reinterpreted at `to`, a type of its width.
  mlir::Value retypeScratch(const mlir::Value& value, DataType to);
};

using TritonExprArgs = kernelspec::ExprStatementArgs<mlir::Value>;

mlir::Value kexprInput(TritonExprLane& lane, const TritonExprArgs& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}

// A literal the walk resolved (ExprLiteral) as a scalar: an integer's exact
// bits in the signless integer Triton holds its type in (BOOL's 1-bit truth,
// IntegralHolding oneBitTruth=true), a float in the current compute element.
mlir::Value literalScalar(TritonExprLane& lane, const kernelspec::ExprLiteral& literal) {
  if (literal.integral)
    return kernelspec::kspecIntegerConstant(
        *lane.builder, lane.loc, lane.builder->getIntegerType(kernelspec::integralHoldingOf(literal.type, true).bits),
        static_cast<int64_t>(literal.bits));
  const mlir::Type element = lane.compute.getElementType();
  return lane.builder->create<mlir::arith::ConstantOp>(lane.loc, element,
                                                        lane.builder->getFloatAttr(element, literal.value));
}

mlir::Value kexprConstant(TritonExprLane& lane, const TritonExprArgs& args) {
  const mlir::Value scalar = literalScalar(lane, args.resolvedLiteral());
  return lane.builder->create<mlir::triton::SplatOp>(
      lane.loc, mlir::RankedTensorType::get(lane.compute.getShape(), scalar.getType(), lane.compute.getEncoding()),
      scalar);
}

// A tensor statement's operand. A scalar here is an emission bug the
// admitted range reports (fail-closed), never an LLVM assertion abort.
mlir::RankedTensorType tensorOf(mlir::Value value) {
  const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!tensor) {
    std::string type;
    llvm::raw_string_ostream os(type);
    value.getType().print(os);
    const std::string message = "TritonKernelExprLane: a tensor statement received the scalar " + os.str();
    THROW_EXCEPTION(message.c_str());
  }
  return tensor;
}

mlir::RankedTensorType tokenTensor(const std::vector<int64_t>& shape, mlir::Type element) {
  return mlir::RankedTensorType::get(shape, element);
}

// `value` over `shape`: leading size-1 axes (a one-element value of a higher
// rank is first reshaped to the target rank), then tt.broadcast of the size-1
// axes.
mlir::Value broadcastToShape(const TritonExprLane& lane, mlir::Value value, llvm::ArrayRef<int64_t> shape) {
  const auto type = tensorOf(value);
  if (type.getShape() == shape) return value;
  const std::vector<int64_t> target(shape.begin(), shape.end());
  const size_t rank = static_cast<size_t>(type.getRank());
  if (rank > target.size() && type.getNumElements() != 1) {
    THROW_EXCEPTION("TritonKernelExprLane: BROADCAST to a lower rank");
    return {};
  }
  if (rank != target.size()) {
    std::vector<int64_t> lifted(target.size(), 1);
    if (rank < target.size())
      std::copy(type.getShape().begin(), type.getShape().end(), lifted.begin() + (target.size() - rank));
    value = lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor(lifted, type.getElementType()), value,
                                                          /*allowReorder=*/false);
  }
  return lane.builder->create<mlir::triton::BroadcastOp>(lane.loc, tokenTensor(target, type.getElementType()), value);
}

// "[d0,d1,..]" for a ranked tensor operand, "scalar" otherwise: names the
// operand shapes in this lane's shape-mismatch throws.
std::string operandShapeText(mlir::Value value) {
  const auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!type) return "scalar";
  std::string text = "[";
  for (size_t i = 0; i < type.getShape().size(); ++i) {
    if (i) text += ",";
    text += std::to_string(type.getShape()[i]);
  }
  return text + "]";
}

// The element type of `value`, printed: names the operand types in this lane's type-mismatch throws.
std::string operandElementText(mlir::Value value) {
  std::string text;
  llvm::raw_string_ostream os(text);
  getElementType(value).print(os);
  return os.str();
}

// The numpy broadcast result shape of `a` and `b`, aligned from the
// trailing axis (each aligned extent pair must be equal or one of them must
// be 1). Returns false, leaving `target` unspecified, when no such
// alignment exists -- a genuine shape conflict, not a rank/extent-1
// mismatch a GEMM-style index build (e.g. a [BLOCK_M,1] row index combined
// with a [1,BLOCK_N] column index) legitimately produces.
bool broadcastableShapes(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b, std::vector<int64_t>& target) {
  const size_t rank = std::max(a.size(), b.size());
  target.assign(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) return false;
    target[rank - 1 - i] = std::max(da, db);
  }
  return true;
}

// a and b in one shape: a scalar beside a tensor is splatted over it, a
// one-element tensor broadcast to the other's shape, and two differently
// shaped tensors broadcast to their shared numpy-broadcast result shape
// (broadcastableShapes) -- the same rule admission uses to decide these
// templates are legal, so emission must widen to match it rather than
// reject only the narrower same-shape-or-scalar case.
std::pair<mlir::Value, mlir::Value> unifyShapes(const TritonExprLane& lane, mlir::Value a, mlir::Value b) {
  const auto ta = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
  const auto tb = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
  if (!ta && !tb) return {a, b};
  auto splatOver = [&](mlir::Value scalar, mlir::RankedTensorType like) -> mlir::Value {
    return lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, mlir::RankedTensorType::get(like.getShape(), scalar.getType(), like.getEncoding()), scalar);
  };
  if (ta && !tb) return {a, splatOver(b, ta)};
  if (!ta && tb) return {splatOver(a, tb), b};
  if (ta.getShape() == tb.getShape()) return {a, b};
  std::vector<int64_t> target;
  if (!broadcastableShapes(ta.getShape(), tb.getShape(), target)) {
    const std::string message = "TritonKernelExprLane: index operands of incompatible shapes: " +
                                operandShapeText(a) + " vs " + operandShapeText(b);
    THROW_EXCEPTION(message.c_str());
  }
  return {broadcastToShape(lane, a, target), broadcastToShape(lane, b, target)};
}

// truthy() (KernelSpecOpTable.cpp) now emits ExprOp::TRUTH directly
// (ADR-0154), and KernelSpec::validate's validateSignature enforces that a
// raw (unwidened) predicate operand is consumed ONLY by ExprOp::TRUTH -- so a
// CMP_NE/CMP_EQ node here never sees one, and a/b always share the
// invocation's one compute type. The former type-mismatch special case
// (kexprTruthCompare + splatConstant/splatInTypeOf, comparing a raw storage
// value against a re-typed splat constant) is therefore unreachable and
// removed; see kexprTruth below for the raw-aware statement TRUTH maps to
// instead.

// Ordered IEEE comparisons: false on NaN except NE, -0 == +0. An integer
// ordering (the walk's ExprStatementArgs::compare: an INTEGRAL row, or a
// position operand at INT64 under any compute) takes kspecIntegerCompare in
// that ordering's signedness.
mlir::Value kexprCompare(TritonExprLane& lane, const TritonExprArgs& args) {
  const kernelspec::ExprCompareOrder& order = args.compareOrder();
  if (!order.isFloat())
    return kernelspec::kspecIntegerCompare(*lane.builder, lane.loc, args.node.op, *args.a, *args.b, order.isSigned());
  using P = mlir::arith::CmpFPredicate;
  P predicate;
  switch (args.node.op) {
    case ExprOp::CMP_LT: predicate = P::OLT; break;
    case ExprOp::CMP_LE: predicate = P::OLE; break;
    case ExprOp::CMP_GT: predicate = P::OGT; break;
    case ExprOp::CMP_GE: predicate = P::OGE; break;
    case ExprOp::CMP_EQ: predicate = P::OEQ; break;
    case ExprOp::CMP_NE: predicate = P::UNE; break;
    default: llvm_unreachable("KernelExpr op is not a Triton comparison");
  }
  return lane.builder->create<mlir::arith::CmpFOp>(lane.loc, predicate, *args.a, *args.b);
}

// truthy() (KernelSpecOpTable.cpp) now emits ExprOp::TRUTH directly
// (ADR-0154) instead of CMP_NE against a re-typed zero: native truthiness of
// the operand, read in whatever type it is actually held in. This statement
// is mapped (below) before emitNodePolicy wraps the table, so by the time it
// runs, args.a is already either a raw predicate left in its own storage
// type (ExprStatementArgs::rawTruthinessOf, emitNodePolicy's convert()) or
// widened to the node's scoped compute type like any other operand.
// ConversionCompositions.h's composeTruth is the one definition (NaN true,
// +-0 false, every subnormal true -- the C++ bool conversion, which no
// comparison-based test can reproduce if the lane's compares ever flushed);
// used unconditionally here rather than composing the plain CMP_NE-vs-0 so
// this statement stays exact regardless of float environment.
mlir::Value kexprTruth(TritonExprLane& lane, const TritonExprArgs& args) {
  // A raw BOOL predicate keeps BOOL's one storage byte (i8), not BOOL's 1-bit
  // canonical type (kspecRawTruthDataType); any other operand is tested in the
  // type its own mlir value holds (kspecOperandDataType), never the compute
  // type by assumption -- an unmarked comparison result is i1.
  const DataType type = kernelspec::kspecOperandDataType(
      *args.a, kernelspec::kspecRawTruthDataType(*args.a, args.rawTruthinessOf(args.node.a)), lane.computeSigned);
  kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.a->getType(), tritonBitcast};
  return kernelspec::composeTruth<kernelspec::MlirConversionLane, mlir::Value>(conv, *args.a, type);
}

mlir::Value kexprLogical(TritonExprLane& lane, const TritonExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::NOT: {
      // True in the operand's own predicate type. lane.predicate is the VALUE space's shape (bind(): the widest
      // bound input, tensor<1xi1> for an input-less graph), while a predicate derived from OUTPUT_COORD /
      // INPUT_GATHER lives in the POSITION space (lane.index's block); the lane holds both and reconciles operands
      // (reconcileOperands, kexprBoundedLoop), so a statement types what it builds from its operand, never the lane.
      const mlir::Value ones = kernelspec::kspecIntegerConstant(*lane.builder, lane.loc, args.a->getType(), 1);
      return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, ones);
    }
    case ExprOp::AND: return lane.builder->create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::OR: return lane.builder->create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    default: llvm_unreachable("KernelExpr op is not a Triton logical op");
  }
}

// ADR-0154: matchPositionProgram's map select(cond, sentinel, REDUCE_POSITION) (or the reverse arm
// order) pairs the position carrier's own always-INT64 value beside its sentinel; both arms
// already arrive at that same INT64 width (kexprConstant renders the sentinel's
// positionCarrierConst-tagged node directly at INT64), so this statement needs no width-mismatch
// special case of its own.
mlir::Value kexprSelect(TritonExprLane& lane, const TritonExprArgs& args) {
  mlir::Value b = *args.b;
  mlir::Value c = *args.c;
  if (kernelspec::selectArmAuditTypesDiffer(args.a, &b, &c)) kernelspec::diagnoseSelectArmAudit(args.a, b, c);
  return lane.builder->create<mlir::arith::SelectOp>(lane.loc, *args.a, b, c);
}

// Exact on every target: sign and magnitude, floor / ceil, and the correctly
// rounded sqrt (precise_sqrt is FP32-only; FP64 sqrt is already .rn).
mlir::Value kexprExact(TritonExprLane& lane, const TritonExprArgs& args) {
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location l = lane.loc;
  const mlir::Value x = *args.a;
  // Under INTEGRAL compute (KernelExpr.h's integral contract): NEG/ABS wrap
  // (two's complement), FLOOR/CEIL are the identity on an already-integer
  // value. Mirrors CpuKernelExprLane.cpp's kexprAbs / the shared
  // kspecIntegerNeg/kspecIntegerAbs helpers.
  if (lane.integral) {
    switch (args.node.op) {
      case ExprOp::NEG: return kernelspec::kspecIntegerNeg(b, l, x);
      case ExprOp::ABS: return kernelspec::kspecIntegerAbs(b, l, x, lane.computeSigned);
      case ExprOp::FLOOR:
      case ExprOp::CEIL: return x;
      default: llvm_unreachable("KernelExpr op is not an exact integral Triton statement");
    }
  }
  switch (args.node.op) {
    case ExprOp::NEG: return b.create<mlir::arith::NegFOp>(l, x);
    case ExprOp::ABS: return b.create<mlir::math::AbsFOp>(l, x);
    case ExprOp::FLOOR: return b.create<mlir::math::FloorOp>(l, x);
    case ExprOp::CEIL: return b.create<mlir::math::CeilOp>(l, x);
    case ExprOp::SQRT:
      if (lane.f64()) return b.create<mlir::math::SqrtOp>(l, x);
      return b.create<mlir::triton::PreciseSqrtOp>(l, x);
    default: llvm_unreachable("KernelExpr op is not an exact Triton statement");
  }
}

// An elementwise call's result type: the compute element in the shape of its (reconciled) operand. lane.compute's
// shape is the value space's (bind()), which a position-space operand (OUTPUT_COORD / INPUT_GATHER-derived, at
// lane.index's block) need not share; tt.extern_elementwise requires its result shaped like its operands.
mlir::Type elementwiseResultType(const TritonExprLane& lane, mlir::Value operand) {
  return kernelspec::kspecWithElementType(operand.getType(), lane.compute.getElementType());
}

// The libm call of the native kernel through the libdevice entry point nvcc
// links for it (emitLibdeviceMath: the shared table's C math function). A
// binary call's operands are already one shape (reconcileOperands).
mlir::Value kexprLibdevice(TritonExprLane& lane, const TritonExprArgs& args) {
  const mlir::Type result = elementwiseResultType(lane, *args.a);
  if (args.b == nullptr)
    return emitLibdeviceMath(*lane.builder, lane.loc, args.node.op, result, mlir::ValueRange{*args.a}, lane.target);
  return emitLibdeviceMath(*lane.builder, lane.loc, args.node.op, result, mlir::ValueRange{*args.a, *args.b},
                           lane.target);
}

// A lone product as mul.rn: the explicit rounding keeps LLVM and ptxas from
// fusing it into a neighbouring sum. An INTEGRAL row has no libdevice
// rounding concern or FMA contraction to guard against -- arith.muli, wrapping
// on overflow same as native two's complement.
mlir::Value kexprProduct(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.integral) return lane.builder->create<mlir::arith::MulIOp>(lane.loc, *args.a, *args.b);
  return TritonReproducibleArithmetic::rnMul(*lane.builder, lane.loc, *args.a, *args.b);
}

// Forward declaration: the registration below (same anonymous namespace,
// further down this file) is where the lane's traits -- including the
// registered FMA policy tritonFmaPolicy reads -- actually get declared.
const kernelspec::KernelLane<TritonExprLane>& tritonKernelLane();

// A product operand of a sum, seen through the exact NEG and an identity
// STORAGE_ROUND: the walk itself is lane-neutral (kernelspec::
// walkFmaSumProduct, FmaSumContraction.h, shared with NvrtcKernelExprLane.h's
// nvSumProduct, PtxKernelExprLane.h's ptxSumProduct and VulkanOpLowerings.cpp's
// new kexprSum); this lane supplies only its own in-scope/transparency
// checks. mul is -1 when the operand is not a product.
kernelspec::FmaSumWalkPolicy tritonFmaPolicy(const TritonExprLane& lane) {
  // The product's operands are cast to the compute type before the fma, so no
  // operand-width check (null operand graph). Read the registered policy
  // instead of a second local CONTRACT_ONE_PRODUCT literal that could
  // silently drift from it: inside erased admission, the traits of the engine
  // being admitted (activeAdmissionLaneTraits(), a re-registration's
  // override included -- ADR-0141 "Registered traits reach admission");
  // otherwise this lane's own tables (tritonKernelLane().traits, declared
  // alongside the tables below). `fuseMultiplyAdd` is this lane INSTANCE's
  // own dynamic (per-target) choice of whether to fuse at all, which the
  // static per-engine trait table cannot express, so SEPARATE remains the
  // explicit non-fused branch rather than a registered value.
  const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits();
  const kernelspec::NativeFmaPolicy registeredPolicy =
      registered != nullptr ? registered->fmaPolicy : tritonKernelLane().traits.fmaPolicy;
  return kernelspec::contractionWalkPolicy(
      lane.fuseMultiplyAdd ? registeredPolicy : kernelspec::NativeFmaPolicy::SEPARATE,
      lane.ambientType(), [&lane]() { return lane.ambientType(); },
      [&lane]() { return lane.storageIsCompute; }, nullptr);
}

// A sum is add.rn, and a difference add.rn of the negated subtrahend: x - y
// and x + -y are the same IEEE operation, signed zeros included. Native is
// built --fmad=false (NativeFmaPolicy::SEPARATE), so a product feeding a sum
// is not contracted and the pairing below declines. Where a policy does
// contract a product feeding a sum (whether or not the product has other
// uses), the sum with one product operand is fma.rn of the product's operands
// and the other operand, the product negated when a NEG or the subtraction
// negates it. The product's own node is still emitted (mul.rn) for any other
// use.
mlir::Value kexprSum(TritonExprLane& lane, const TritonExprArgs& args) {
  // An INTEGRAL row has no FMA contraction to analyze (the sumProduct walk
  // below is purely about which native rounding nvcc's float FMA picks): a
  // wrapping arith.addi/subi, matching native two's complement.
  if (lane.integral) {
    if (args.node.op == ExprOp::SUB) return lane.builder->create<mlir::arith::SubIOp>(lane.loc, *args.a, *args.b);
    return lane.builder->create<mlir::arith::AddIOp>(lane.loc, *args.a, *args.b);
  }
  const bool difference = args.node.op == ExprOp::SUB;
  // lane.fuseMultiplyAdd == false (a MatmulProgram epilogue walk) skips this
  // lookahead entirely, so the sum always takes the plain-add branch below
  // over the already separately-rounded operand values -- reproducing
  // native's own un-contracted multiply-then-add (the same separately
  // rounded order every lane now uses).
  const kernelspec::FmaPairing pairing =
      kernelspec::decideFmaPairing(*lane.graph, args.node, tritonFmaPolicy(lane));
  if (!pairing.fma) {
    mlir::Value y = *args.b;
    if (difference) y = lane.builder->create<mlir::arith::NegFOp>(lane.loc, y);
    return TritonReproducibleArithmetic::rnAdd(*lane.builder, lane.loc, *args.a, y);
  }
  mlir::Value x = castTo(*lane.builder, lane.loc, args.values[static_cast<size_t>(pairing.multiplicand)],
      lane.compute.getElementType(), TritonCastSignedness::none());
  const mlir::Value y = castTo(*lane.builder, lane.loc, args.values[static_cast<size_t>(pairing.multiplier)],
      lane.compute.getElementType(), TritonCastSignedness::none());
  if (pairing.negateMultiplicand) x = lane.builder->create<mlir::arith::NegFOp>(lane.loc, x);
  mlir::Value addend = pairing.productIsLeft ? *args.b : *args.a;
  if (pairing.negateAddend) addend = lane.builder->create<mlir::arith::NegFOp>(lane.loc, addend);
  return TritonReproducibleArithmetic::rnFma(*lane.builder, lane.loc, x, y, addend);
}

// ExprOp::FMA: an explicit single-rounding a*b+c node (contractFmaSumGraph's
// SERIAL_FMA K-step). Unlike kexprSum above, this is never gated by
// tritonFmaPolicy()/NativeFmaPolicy -- that policy governs whether the
// SEPARATE two-rounding ADD(MUL) *pattern* gets contracted, which on this
// lane's CPU target is SEPARATE (tritonNativeFmaPolicy()) and is exactly the
// bug this explicit primitive exists to bypass. ExprOp::FMA has no
// exprComposition, so it always reaches this statement directly; args.a/b/c
// are already the lane's ambient compute type (unifyShapes/
// widenIntegerOperands in reconcileOperands), the same way kexprSum's
// operands are, so no extra cast is needed here. FMA has no integral
// meaning (KernelExpr.h), so KernelSpec.cpp's central integral-row check
// rejects an integral graph containing this node before it ever reaches this
// lane.
mlir::Value kexprFma(TritonExprLane& lane, const TritonExprArgs& args) {
  return TritonReproducibleArithmetic::rnFma(*lane.builder, lane.loc, *args.a, *args.b, *args.c);
}

mlir::Value kexprDivide(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.integral) return kernelspec::kspecIntegerDiv(*lane.builder, lane.loc, *args.a, *args.b, lane.computeSigned);
  // IEEE-rounded division, as native CUDA's `/` compiles: precise_divf is
  // FP32-only; FP64 arith.divf already rounds per IEEE.
  if (getElementType(*args.a).isF32())
    return lane.builder->create<mlir::triton::PreciseDivFOp>(lane.loc, *args.a, *args.b);
  return lane.builder->create<mlir::arith::DivFOp>(lane.loc, *args.a, *args.b);
}

// AND/OR/XOR directly; NOT as XOR against an all-ones tensor (no native
// arith negate-bits op). kspecIntegerConstant(..., -1) is the all-ones bit
// pattern at any width, signed or unsigned, same as native ~x.
mlir::Value kexprBitwise(TritonExprLane& lane, const TritonExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::BIT_AND: return lane.builder->create<mlir::arith::AndIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_OR: return lane.builder->create<mlir::arith::OrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_XOR: return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, *args.b);
    case ExprOp::BIT_NOT: {
      // All ones in the operand's own type (see kexprLogical's NOT: the operand may be position-space).
      const mlir::Value ones = kernelspec::kspecIntegerConstant(*lane.builder, lane.loc, args.a->getType(), -1);
      return lane.builder->create<mlir::arith::XOrIOp>(lane.loc, *args.a, ones);
    }
    default: llvm_unreachable("KernelExpr op is not a Triton bitwise statement");
  }
}

// kspecIntegerShift fixes the two points C leaves to arith's poison (a shift
// count of bits(T) or more) and matches arith's signed/unsigned SHR split.
mlir::Value kexprShift(TritonExprLane& lane, const TritonExprArgs& args) {
  return kernelspec::kspecIntegerShift(*lane.builder, lane.loc, *args.a, *args.b, lane.computeSigned,
                                       args.node.op == ExprOp::SHL);
}

// The high half of an unsigned widening multiply, directly: tt.mulhiui, the op
// tl.umulhi lowers to on every Triton target (mul.hi on NVIDIA, the vendor
// umulhi elsewhere). It is the same value CpuKernelExprLane.cpp's and
// VulkanOpLowerings.cpp's kexprMulHi take from arith.mului_extended, but
// Triton's TTIR->TTGIR conversion marks arith.mului_extended illegal, so the
// arith form never reaches a kernel here. Still a map(), not
// MlxKernelExprLane.cpp's BIT_AND/SHR/MUL/ADD compose().
mlir::Value kexprMulHi(TritonExprLane& lane, const TritonExprArgs& args) {
  return lane.builder->create<mlir::triton::MulhiUIOp>(lane.loc, args.a->getType(), *args.a, *args.b);
}

// ExprOp::POSITION_WORD: the destination element's own flat linear output
// index. `lane.index` (ADR-0141 M1 READ -- see TritonExprLane's `index`
// field comment) is already exactly that value, held as an i32 or i64 lane
// tensor -- this leaf needs no new per-element computation, only the shared
// Philox counter split (KernelExprMlirEmitter.h's kspecPositionWord, the one
// definition CPU-MLIR and Vulkan call too; ADR-0141 RNG contract, ADR-0126),
// which zero-extends an i32 position to i64 first. node.index selects low (0)
// or high (1); ExprGraph::validate() rejects any other value.
//
// 2^32+-element domains: beginKernel widens every position to i64
// (positionBits 64) whenever any argument or the stage's work exceeds
// INT32_MAX elements, so `lane.index` carries the true 64-bit flat index
// losslessly for every domain large enough for word 1 to be nonzero. Word 0 /
// word 1 are then an exact split of that same i64 value, not an
// approximation. A row-scoped index (a scalar) is splatted over the lanes.
// ExprOp::OUTPUT_COORD's handler is defined after foldPosition below (this file's token-level helpers
// section), since it reuses that shared position-decomposition; forward-declared here so the EXPR-op
// registration function (lane.map(ExprOp::OUTPUT_COORD, ...) below) can reference it.
mlir::Value kexprOutputCoord(TritonExprLane& lane, const TritonExprArgs& args);
mlir::Value kexprOutputExtent(TritonExprLane& lane, const TritonExprArgs& args);
mlir::Value kexprScalarIntegral(TritonExprLane& lane, const TritonExprArgs& args);
mlir::Value kexprReduceOrdinal(TritonExprLane& lane, const TritonExprArgs& args);
mlir::Value kexprInputGather(TritonExprLane& lane, const TritonExprArgs& args);

mlir::Value kexprPositionWord(TritonExprLane& lane, const TritonExprArgs& args) {
  mlir::Value index = lane.index;
  if (!mlir::isa<mlir::RankedTensorType>(index.getType()))
    index = lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, mlir::RankedTensorType::get(lane.compute.getShape(), index.getType(), lane.compute.getEncoding()),
        index);
  return kernelspec::kspecPositionWord(*lane.builder, lane.loc, index, args.node.index, lane.compute);
}

// STORAGE_ROUND (KernelExpr.h: round to the op's storage dtype, then return to
// compute dtype): the operand rounded from the type it is held in and returned
// in lane.compute's element type, the type the typed plan holds the node in
// (ADR-0161; typeExprWalk's STORAGE_ROUND rule): the walk's compute type, or the
// node's own scope. A computeType scope can make the operand wider than the
// node's compute type -- affine_grid's DOUBLE-scoped coordinate leaves its scope
// through this barrier (SpatialTransformStageHooks.h, affineGridNormalizeExpr)
// -- so the storage is rounded to from that type, once, and the rounded value
// widens back exactly: every storage value is representable in the compute type.
mlir::Value kexprStorageRound(TritonExprLane& lane, const TritonExprArgs& args) {
  const mlir::Type computeElement = lane.compute.getElementType();
  const mlir::Type heldElement = mlir::getElementTypeOrSelf(args.a->getType());
  // The operand already is the node's compute type and storage is that type:
  // there is nothing to round.
  if (lane.storageIsCompute && heldElement == computeElement) return *args.a;
  const DataType compute = kernelspec::kspecFloatDataType(computeElement);
  const DataType held = kernelspec::kspecFloatDataType(heldElement);
  if (lane.storageType == DataType::FLOAT8 || lane.storageType == DataType::FLOAT8_E5M2) {
    // An FP8 storage is a byte, not a float type: round through the central
    // FP8 composition (encode, then the exact decode).
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.a->getType(), tritonBitcast};
    return kernelspec::composeStorageRoundFrom(conv, *args.a, held, lane.storageType, compute);
  }
  // An integer / BOOL T intermediate under float compute (a random program
  // over an integer or BOOL output): the shared composeStorageRound's
  // conversion into T and back, the reference lane's round trip, with T's own
  // signedness.
  const kernelspec::ElementTypeInfo& storage = kernelspec::elementTypeInfo(lane.storageType);
  if (storage.isInteger() || storage.isBool()) {
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.a->getType(), tritonBitcast};
    return kernelspec::composeStorageRoundFrom(conv, *args.a, held, lane.storageType, compute);
  }
  // A float storage: HALF/BFLOAT16 intermediate rounding (round once to the
  // narrow storage format, promote back), exactly as native and the CPU/Vulkan
  // lanes do. castTo's float rule is the central one (composeNarrowFloat
  // narrows a DOUBLE into a 16-bit storage through round-to-odd, so the value
  // rounds once), and the second cast returns the rounded value in the node's
  // compute type.
  return castTo(*lane.builder, lane.loc,
                castTo(*lane.builder, lane.loc, *args.a, lane.storage, TritonCastSignedness::none()), computeElement,
                TritonCastSignedness::none());
}

kernelspec::RouteVerdict admitLibdevice(const TritonExprLane& lane, const ExprNode&) {
  if (lane.libdevice) return kernelspec::RouteVerdict();
  return "its native libm semantics come from libdevice (NVIDIA) or the host runtime symbol table (CPU), "
         "neither of which this target links";
}

// FAST_EXP_APPROX (KernelExpr.h): libdevice's __nv_fast_expf at 32-bit compute
// on NVIDIA (this pipeline sets no nvvm-reflect-ftz, so ex2.approx.f32 like
// native). A 64-bit compute, or a CPU target (no fast-exp host symbol), gets the
// lane's exact EXP. admitLibdevice gates it exactly like EXP.
mlir::Value kexprFastExpApprox(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.integral) {
    THROW_EXCEPTION("TritonExprLane: FAST_EXP_APPROX has no INTEGRAL-compute mapping");
    return {};
  }
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location l = lane.loc;
  const mlir::Type result = elementwiseResultType(lane, *args.a);
  if (!lane.f64() && lane.target == TritonGpuTarget::NVIDIA) {
    return b.create<mlir::triton::ExternElementwiseOp>(l, result, mlir::ValueRange{*args.a}, /*libname=*/"",
                                                        /*libpath=*/"", "__nv_fast_expf", /*pure=*/true)
        .getResult();
  }
  return emitLibdeviceMath(b, l, ExprOp::EXP, result, mlir::ValueRange{*args.a}, lane.target);
}

// A SUM/PRODUCT's rounding (TritonReproducibleArithmetic.h's rnAdd/rnMul/
// rnFma) is a narrower, separately-tracked capability than admitLibdevice's
// general "does this target link a libm library" gate above: a target could
// gain one without the other (TritonTargetDispatch::
// supportsSeparatelyRoundedArithmetic's own doc comment). admitSum/
// admitProduct consult this, never admitLibdevice/lane.libdevice, which stay
// reserved for the transcendental/ROUND family that genuinely needs a linked
// libm. Both flags are the device profile's, bound by bindTypes; admission
// never reads a device.
kernelspec::RouteVerdict admitSeparatelyRoundedArithmetic(const TritonExprLane& lane, const ExprNode&) {
  if (lane.separatelyRounded) return kernelspec::RouteVerdict();
  return "its separately-rounded (non-contracting) add/mul/fma comes from an opaque library call (NVIDIA) or a "
         "Strict-FP-fusion-pinned plain op (CPU), neither of which this target currently provides "
         "(TritonTargetDispatch::supportsSeparatelyRoundedArithmetic)";
}

// ROUND/RINT/TRUNC are the identity under INTEGRAL compute (KernelExpr.h's
// integral contract, and exprOpHasIntegralMeaning() -- unlike SQRT and the
// transcendental functions, KernelSpec::validate does admit these three into
// an INTEGRAL body). Under FLOAT compute they are unchanged: the exact same
// kexprLibdevice/admitLibdevice path every other libm-routed op already
// uses. This only adds the integral intercept ahead of that, so it carries
// no float-side behavior change.
mlir::Value kexprRoundIdentity(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.integral) return *args.a;
  return kexprLibdevice(lane, args);
}

kernelspec::RouteVerdict admitRoundIdentity(const TritonExprLane& lane, const ExprNode& node) {
  if (lane.integral) return kernelspec::RouteVerdict();
  return admitLibdevice(lane, node);
}

// The bitwise/shift/MUL_HI family, and an INTEGRAL ADD/SUB/MUL: plain arith
// ops, needing neither libdevice nor an NVIDIA target.
kernelspec::RouteVerdict admitIntegral(const TritonExprLane& lane, const ExprNode&) {
  if (lane.integral) return kernelspec::RouteVerdict();
  return "integer-only, and the lane has no integral compute";
}

// With a product on both sides, NVPTX contracts the product with fewer uses
// (DAGCombiner's aggressive FMA fusion), so the native rounding depends on use
// counts in the compiled kernel rather than on the body. An INTEGRAL row has
// no FMA contraction (kexprSum's wrapping arith.addi/subi) and needs no
// separately-rounded primitive.
kernelspec::RouteVerdict admitSum(const TritonExprLane& lane, const ExprNode& node) {
  if (lane.integral) return kernelspec::RouteVerdict();
  kernelspec::RouteVerdict reason = admitSeparatelyRoundedArithmetic(lane, node);
  if (!reason.empty()) return reason;
  if (!lane.fuseMultiplyAdd) return kernelspec::RouteVerdict();
  return kernelspec::admitFmaSum(*lane.graph, node, tritonFmaPolicy(lane));
}

// ExprOp::FMA's own admission: kexprFma's rnFma call needs the same
// separately-rounded-arithmetic capability admitSum gates (ADR-0141
// "admission == build"), but never admitSum's fuseMultiplyAdd/admitFmaSum
// pattern-detection walk -- there is no ADD(MUL) pattern to find or decline
// here, only this lane's own always-fused primitive for an explicit node.
kernelspec::RouteVerdict admitFma(const TritonExprLane& lane, const ExprNode& node) {
  return admitSeparatelyRoundedArithmetic(lane, node);
}

// An INTEGRAL MUL (arith.muli) needs no separately-rounded primitive either.
kernelspec::RouteVerdict admitProduct(const TritonExprLane& lane, const ExprNode& node) {
  if (lane.integral) return kernelspec::RouteVerdict();
  return admitSeparatelyRoundedArithmetic(lane, node);
}

using TritonExprTable = kernelspec::ExprLaneTable<TritonExprLane>;

// The compute scopes this lane runs a node in (UNKNOWN is the lane's ambient
// scope): FLOAT32 and DOUBLE, and every integer type -- an INTEGRAL scope
// inside a float walk, e.g. composeFloatBitwiseOperands' INT32 BIT_AND / OR /
// XOR over float storage (KernelExprMath.cpp; native's bitwiseOperand), which
// MlxComputeScope (computeScopeDtype) admits the same way.
bool tritonIntegralScope(DataType type) { return kernelspec::elementTypeInfo(type).isInteger(); }
bool tritonScopeSupported(DataType type) {
  return type == DataType::FLOAT32 || type == DataType::DOUBLE || tritonIntegralScope(type);
}

// A supported scope's width, read off the element table.
int tritonScopeWidth(DataType type) { return static_cast<int>(kernelspec::elementTypeInfo(type).valueBits); }

// The scoped lane is a copy of `lane` with at most the integral / computeSigned / boundType /
// ambientWidth / storageIsCompute / fuseMultiplyAdd fields changed. A copy duplicates the whole
// lane (the bound DispatchKernel and KernelStage, the scratch, argument, input and stream vectors)
// once per node, which measured 14.5% of the coverage census' Triton emission probes. When the
// node's scope changes none of those fields, the admission runs on `lane` itself: an Admission
// reads its lane through a const reference, and the one mutable member it can reach (`graph`,
// via bindExprGraph) is bound and restored by KernelExprEmitter.h's ExprGraphScope before the
// admission returns, so `lane` and a field-identical copy answer every admission identically.
// emitNodePolicy keeps its copies: a Statement takes the lane by non-const reference and may
// bind inputs, streams and position masks on it, writes a copy discards.
kernelspec::RouteVerdict admitNodePolicy(const TritonExprLane& lane, const ExprNode& node, TritonExprTable::Admission original) {
  // A node's computeType is a floating precision scope, and it is meaningful
  // inside an INTEGRAL walk too (MlxKernelExprLane.cpp's MlxComputeScope, the
  // ScopedComputeNodePolicy contract every other lane follows): native's
  // generic platformmath.h p_pow<T>/p_atan2<T>/p_exp<T>/... computes
  // POW/ATAN2/EXP/LOG/... in float32/64 regardless of T
  // (exprIntegralComposition, KernelExprMath.cpp), so a scoped node under an
  // integral lane admits as a floating one here -- never rejected -- and
  // emitNodePolicy below rescopes identically (ADR-0141 "admission ==
  // build"). This lane computes a scope in FLOAT32, DOUBLE or an integer type
  // (an INTEGRAL scope: the node runs integral at that type's width and
  // signedness, whatever the outer walk computes in); any other scope type is
  // declined.
  if (node.computeType != DataType::UNKNOWN && !tritonScopeSupported(node.computeType))
    return "Triton scopes compute in FLOAT32, DOUBLE or an integer type, not " +
           DataTypeUtils::asString(node.computeType);
  if (node.computeType != DataType::UNKNOWN && tritonIntegralScope(node.computeType)) {
    const bool computeSigned = !kernelspec::elementTypeInfo(node.computeType).comparesUnsigned();
    const int ambientWidth = tritonScopeWidth(node.computeType);
    const bool storageIsCompute = lane.storageType == node.computeType;
    if (lane.integral && lane.computeSigned == computeSigned && lane.boundType == node.computeType &&
        lane.ambientWidth == ambientWidth && lane.storageIsCompute == storageIsCompute)
      return original ? original(lane, node) : kernelspec::RouteVerdict();
    TritonExprLane scoped = lane;
    scoped.integral = true;
    scoped.computeSigned = computeSigned;
    scoped.boundType = node.computeType;
    scoped.ambientWidth = ambientWidth;
    scoped.storageIsCompute = storageIsCompute;
    return original ? original(scoped, node) : kernelspec::RouteVerdict();
  }
  // A floating scope under an INTEGRAL lane runs floating; an unscoped node keeps the lane's own.
  const bool integral = lane.integral && node.computeType == DataType::UNKNOWN;
  // An unannotated node (computeType UNKNOWN) resumes the lane's AMBIENT
  // compute width. That ambient width is lane.compute's own element type
  // whenever live IR exists (real admission/emission share this lane) --
  // lane.ambientWidth is a separate shadow field a driver must remember to
  // keep in sync with lane.compute, and a scope that builds a TritonExprLane
  // for a DOUBLE accumulator (the central reduce/norm/loss stages' f64
  // accumulation) can set lane.compute to f64 without touching
  // lane.ambientWidth, which then stays at its struct default of 32. Reading
  // the shadow directly here silently reran every ordinary node at FLOAT32
  // under a DOUBLE invocation, which then disagreed in type with the f64
  // FILL/BELOW/SELECT padding tokens (KernelTemplates.h's foldKeep) that
  // scope also builds, producing an ill-typed arith.select and no GPU
  // binary. lane.computeWidth() already exists exactly for this: it prefers
  // compute's real width when compute is live, and only falls back to
  // ambientWidth during the admission-only dry run (tritonAdmissionLane),
  // which has no mlir type and sets ambientWidth itself. Use it instead of
  // the raw field so every lane -- however it was built -- reports its true
  // ambient width here.
  const int bits = node.computeType != DataType::UNKNOWN ? tritonScopeWidth(node.computeType) : lane.computeWidth();
  const int storageBits = lane.storage ? static_cast<int>(lane.storage.getIntOrFloatBitWidth()) : lane.storageBits;
  const bool storageIsCompute = storageBits == bits;
  const bool fuseMultiplyAdd = lane.fuseMultiplyAdd && !node.noContraction;
  if (lane.integral == integral && lane.ambientWidth == bits && lane.storageIsCompute == storageIsCompute &&
      lane.fuseMultiplyAdd == fuseMultiplyAdd)
    return original ? original(lane, node) : kernelspec::RouteVerdict();
  TritonExprLane scoped = lane;
  scoped.integral = integral;
  scoped.ambientWidth = bits;
  scoped.storageIsCompute = storageIsCompute;
  scoped.fuseMultiplyAdd = fuseMultiplyAdd;
  return original ? original(scoped, node) : kernelspec::RouteVerdict();
}

// An elementwise statement's operands in one shape and, for integers, one width. The shared
// program may pair a value-space operand (a one-element read, tensor<1xT>) with a position-space
// one (the lane's index block, tensor<Nx..>), and a position-width integer (i<positionBits>) with
// an INT64 index or carrier. CUDA C's usual arithmetic conversions do both implicitly on the
// NVRTC lane; MLIR's arith ops require them explicit, so this wrapper -- the one every statement
// of this lane runs through -- performs them: numpy broadcast to the common shape (unifyShapes),
// and zero/sign extension of every narrower integer to the widest one. Widening only; a predicate
// (i1) is never re-typed, and SELECT's condition keeps its own type.
// The width half of the rule below, over every integer operand of one statement or token (a
// predicate, i1, is never one): each narrower integer is extended to the widest's width.
void widenIntegerOperands(TritonExprLane& lane, const std::vector<mlir::Value*>& operands) {
  std::vector<mlir::Value*> values;
  for (mlir::Value* v : operands) {
    if (!*v) continue;
    const auto integer = mlir::dyn_cast<mlir::IntegerType>(getElementType(*v));
    if (integer && integer.getWidth() > 1) values.push_back(v);
  }
  unsigned widest = 0;
  for (mlir::Value* v : values) widest = std::max(widest, getElementType(*v).getIntOrFloatBitWidth());
  for (mlir::Value* v : values) {
    if (getElementType(*v).getIntOrFloatBitWidth() == widest) continue;
    const mlir::Type wide = lane.builder->getIntegerType(widest);
    const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(v->getType());
    const mlir::Type type =
        tensor ? mlir::Type(mlir::RankedTensorType::get(tensor.getShape(), wide, tensor.getEncoding())) : wide;
    *v = lane.computeSigned ? mlir::Value(lane.builder->create<mlir::arith::ExtSIOp>(lane.loc, type, *v))
                            : mlir::Value(lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, type, *v));
  }
}

TritonExprArgs reconcileOperands(TritonExprLane& lane, const TritonExprArgs& args, mlir::Value& a, mlir::Value& b,
                                 mlir::Value& c) {
  a = args.a ? *args.a : mlir::Value();
  b = args.b ? *args.b : mlir::Value();
  c = args.c ? *args.c : mlir::Value();
  std::vector<mlir::Value*> present;
  for (mlir::Value* v : {&a, &b, &c})
    if (*v && mlir::isa<mlir::RankedTensorType>(v->getType())) present.push_back(v);
  for (size_t i = 1; i < present.size(); ++i) {
    for (size_t j = 0; j < i; ++j) std::tie(*present[j], *present[i]) = unifyShapes(lane, *present[j], *present[i]);
  }
  if (args.node.op == ExprOp::SELECT)
    widenIntegerOperands(lane, {&b, &c});
  else
    widenIntegerOperands(lane, {&a, &b, &c});
  TritonExprArgs typed = args;
  typed.a = args.a ? &a : nullptr;
  typed.b = args.b ? &b : nullptr;
  typed.c = args.c ? &c : nullptr;
  return typed;
}

// ExprOp::CONVERT (ADR-0165 step 2, generalized step 3 S7a): defined below,
// after tokenNarrow, since it dispatches to it (and to composeTruth for a
// BOOL target); forward-declared here so buildExprTable's `.map(...)` call
// (further down this file) can reference it before that point.
mlir::Value tritonConvertStatement(TritonExprLane& lane, const TritonExprArgs& args);

mlir::Value emitNodePolicy(TritonExprLane& lane, const TritonExprArgs& args, TritonExprTable::Statement original) {
  // A node's computeType is a floating precision scope, and it is meaningful
  // inside an INTEGRAL walk too (admitNodePolicy above,
  // MlxKernelExprLane.cpp's MlxComputeScope): exprIntegralComposition
  // (KernelExprMath.cpp) emits POW/ATAN2/EXP/LOG/... at a non-float storage as
  // the float32/64 primitive scoped to that type, mirroring native's generic
  // p_pow<T>/p_atan2<T>/... fallback. Such a node promotes its integer
  // operands into the scoped float type below, runs floating, then truncates
  // the result back to the outer lane's integral compute type; every other
  // INTEGRAL node (no scope) keeps running unscoped, with no FP contraction
  // concern.
  if (args.node.computeType != DataType::UNKNOWN && !tritonScopeSupported(args.node.computeType))
    THROW_EXCEPTION(("TritonKernelExprLane: a node scoped to " + DataTypeUtils::asString(args.node.computeType) +
                     " reached emission, but this lane computes a scope in FLOAT32, DOUBLE or an integer type")
                        .c_str());
  // An INTEGRAL scope (admitNodePolicy above): the node runs integral at the
  // scope type's width and signedness. Its operands are already that integer
  // (the composition that set the scope converts them in-graph, e.g.
  // composeFloatBitwiseOperands' CONVERT(INT32)); reconcileOperands only
  // unifies their shapes and widths, and the result is the scope's integer,
  // which the composition's own CONVERT node carries back out.
  if (args.node.computeType != DataType::UNKNOWN && tritonIntegralScope(args.node.computeType)) {
    TritonExprLane scoped = lane;
    scoped.integral = true;
    scoped.computeSigned = !kernelspec::elementTypeInfo(args.node.computeType).comparesUnsigned();
    scoped.boundType = args.node.computeType;
    const int bits = tritonScopeWidth(args.node.computeType);
    scoped.ambientWidth = bits;
    const mlir::Type compute = lane.builder->getIntegerType(static_cast<unsigned>(bits));
    scoped.compute = mlir::RankedTensorType::get(lane.compute.getShape(), compute, lane.compute.getEncoding());
    scoped.storageIsCompute = scoped.storage == compute;
    // Mirror CpuComputeScope::operand (KernelExprTyping.cpp): an integer-scoped node promotes its numeric operands
    // into the integer type the typed plan reads them in (for example a float-walk OUTPUT_EXTENT / OUTPUT_COORD read
    // by an INT64-scoped ADD in kv_cache_dequantize's int4CodeValue).
    auto convert = [&](const mlir::Value* value, int slot, int32_t child) -> mlir::Value {
      if (!value || !*value) return {};
      if (args.rawTruthinessOf(child) != DataType::UNKNOWN) return *value;
      const DataType to = args.operandTypeOf(slot);
      const kernelspec::ElementTypeInfo& toInfo = kernelspec::elementTypeInfo(to);
      if (!toInfo.isInteger()) return *value;
      const DataType from = args.heldTypeOf(child);
      const mlir::Type target = lane.builder->getIntegerType(static_cast<unsigned>(toInfo.valueBits));
      if (getElementType(*value) == target || from == DataType::UNKNOWN) return *value;
      return castTo(*lane.builder, lane.loc, *value, target, TritonCastSignedness::of(from, to));
    };
    const mlir::Value ca = convert(args.a, 0, args.node.a), cb = convert(args.b, 1, args.node.b),
                      cc = convert(args.c, 2, args.node.c);
    TritonExprArgs promoted = args;
    promoted.a = args.a ? &ca : nullptr;
    promoted.b = args.b ? &cb : nullptr;
    promoted.c = args.c ? &cc : nullptr;
    mlir::Value a, b, c;
    return original(scoped, reconcileOperands(scoped, promoted, a, b, c));
  }
  const bool promoteToFloatScope = lane.integral && args.node.computeType != DataType::UNKNOWN;
  if (lane.integral && !promoteToFloatScope) {
    mlir::Value a, b, c;
    return original(lane, reconcileOperands(lane, args, a, b, c));
  }
  TritonExprLane scoped = lane;
  if (promoteToFloatScope) scoped.integral = false;
  // Same ambient-width fix as admitNodePolicy above: resume lane.computeWidth()
  // (compute's real element width when compute is live) rather than the
  // possibly-stale lane.ambientWidth shadow field, so an unannotated node under
  // a DOUBLE lane that forgot to set ambientWidth still computes -- and casts
  // its operands/result -- in f64, not f32.
  const int bits = args.node.computeType != DataType::UNKNOWN ? tritonScopeWidth(args.node.computeType)
                                                              : lane.computeWidth();
  scoped.ambientWidth = bits;
  const mlir::Type compute = bits == 64 ? mlir::Type(lane.builder->getF64Type())
                                         : mlir::Type(lane.builder->getF32Type());
  scoped.compute = mlir::RankedTensorType::get(lane.compute.getShape(), compute, lane.compute.getEncoding());
  scoped.storageIsCompute = scoped.storage == compute;
  if (args.node.noContraction) scoped.fuseMultiplyAdd = false;
  // Operand `slot` (child node `child`) in the type the typed plan reads it in
  // (ADR-0161; ExprStatementArgs::operandTypeOf): converted exactly where the
  // child holds another type (heldTypeOf), into the plan's float type -- the
  // scope under a scoped node, the operands' common type otherwise -- never
  // into a width of this lane's own. A raw predicate (rawTruthinessOf, ADR-0154)
  // keeps its storage type (kexprTruth is the only statement that ever receives
  // one, per validateSignature): a DOUBLE condition below f32's range would
  // narrow to 0 and read as false. An operand the plan reads as a condition, a
  // position or an integer is not converted here: reconcileOperands unifies its
  // shape and width. The source's real signedness is the child's held type's
  // (Triton's integers are signless, so no mlir type answers it), never
  // TritonCastSignedness::none(), which only provably float <-> float casts may use.
  auto convert = [&](const mlir::Value* value, int slot, int32_t child) -> mlir::Value {
    if (!value || !*value) return {};
    if (args.rawTruthinessOf(child) != DataType::UNKNOWN) return *value;
    const DataType to = args.operandTypeOf(slot);
    const mlir::FloatType target = kernelspec::kspecFloatElementType(*lane.builder, to);
    const DataType from = args.heldTypeOf(child);
    if (!target || from == DataType::UNKNOWN || from == to) return *value;
    return castTo(*lane.builder, lane.loc, *value, target, TritonCastSignedness::of(from, to));
  };
  mlir::Value ra, rb, rc;
  const TritonExprArgs reconciled = reconcileOperands(lane, args, ra, rb, rc);
  const mlir::Value a = convert(reconciled.a, 0, args.node.a), b = convert(reconciled.b, 1, args.node.b),
                    c = convert(reconciled.c, 2, args.node.c);
  // Copy the args whole and replace only a/b/c: a brace rebuild would drop
  // the raw-truthiness and loop fields the wrapped statement reads.
  TritonExprArgs typed = args;
  typed.a = args.a ? &a : nullptr;
  typed.b = args.b ? &b : nullptr;
  typed.c = args.c ? &c : nullptr;
  // The result is the statement's own: it returns the type the plan holds the
  // node in (a scoped node its scope, a CONVERT its target, a gather the type
  // its source holds) and the walk's cross-check verifies that for every node
  // the plan decides (KernelExprEmitter.h's requireHeldValueType, through
  // exprValueType). Nothing converts it here, so a statement that returns
  // another type is reported with the node, the op and both types.
  // The function-boundary family's float-scoped node feeds an explicit
  // CONVERT(storage) node the walk built in-graph (composeIntegralFloatReturn,
  // KernelExprMath.cpp), which tritonConvertStatement narrows through castTo's
  // saturating float->integer rule -- truncating here too would narrow the
  // same value twice, with the wrong rule the second time.
  return original(scoped, typed);
}

void tritonThrowCarriedType(const char* who, mlir::Type out, mlir::Type carried) {
  std::string outName, carriedName;
  llvm::raw_string_ostream outText(outName), carriedText(carriedName);
  out.print(outText);
  carried.print(carriedText);
  THROW_EXCEPTION((std::string(who) + ": the body changed a carried value's type (out as " + outText.str() +
                   ", carried as " + carriedText.str() + ")")
                      .c_str());
}

// This lane's carry presentation (TensorLaneTable::declareCarryPresentation):
// a LOOP/WHEN round's `result` in the mlir type of the `slot` it returns into.
// The central carry-type rule (KernelTemplates.h's carryTypedBody) calls it for
// every round result, after requiring the slot's element DataType, so an
// element type that differs here is a template bug (the carry was declared too
// narrow), never a widen to authorize. kexprBoundedLoop applies the same
// presentation to every BOUNDED_LOOP round result.
// What the element type does not say is how this lane presents one value. A
// scalar or a one-element tensor is one value every lane of a positions block
// holds alike: the rule bind, unifyShapes and tokenBroadcast already apply. A
// body that returns such a value into a slot seeded over the block (an affine
// fold carrying a single-element upstream gradient, read at one address, beside
// the data it reads at the block's positions) therefore has it spread over the
// slot's lanes. A multi-element value in another shape, or a block returned
// into a one-lane slot, has no such reading and throws, naming both mlir types.
mlir::Value tritonPresentCarried(TritonExprLane& lane, const mlir::Value& result, const mlir::Value& slotValue) {
  const mlir::Type declared = slotValue.getType();
  if (result.getType() == declared) return result;
  const auto slot = mlir::dyn_cast<mlir::RankedTensorType>(declared);
  const auto held = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  const mlir::Type element = held ? held.getElementType() : result.getType();
  mlir::Value presented;
  if (slot && slot.getElementType() == element) {
    if (!held)
      presented = lane.builder->create<mlir::triton::SplatOp>(lane.loc, slot, result);
    else if (held.getNumElements() == 1 && slot.getNumElements() == 1)
      presented = lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, slot, result, /*allowReorder=*/false);
    else if (held.getNumElements() == 1)
      presented = broadcastToShape(lane, result, slot.getShape());
  }
  if (!presented || presented.getType() != declared) {
    tritonThrowCarriedType("TritonKernelExprLane: a LOOP / WHEN body", result.getType(), declared);
    return result;
  }
  return presented;
}

// A ROW_UNIFORM WHEN's condition: one boolean the program holds the same in
// every lane, whose physical presentation may have singleton axes or already
// be scalar. Every tensor axis is reduced so scf.if always receives i1, not
// (for example) tensor<1xi1> after a single reduction of tensor<1x1xi1>. Only
// a row-uniform condition is reduced this way; a PER_LANE one never is.
// kexprBoundedLoop reduces its continue flag ("any lane still open") the same way.
mlir::Value rowUniformCondition(TritonExprLane& lane, mlir::Value holds) {
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location loc = lane.loc;
  if (auto type = mlir::dyn_cast<mlir::RankedTensorType>(holds.getType()); type && type.getRank() == 0)
    holds = b.create<mlir::triton::ReshapeOp>(loc, tokenTensor({1}, type.getElementType()), holds,
                                            /*allowReorder=*/false);
  while (auto type = mlir::dyn_cast<mlir::RankedTensorType>(holds.getType())) {
    auto any = b.create<mlir::triton::ReduceOp>(loc, mlir::ValueRange{holds}, type.getRank() - 1);
    auto* combine = b.createBlock(&any.getCombineOp(), {}, {b.getI1Type(), b.getI1Type()}, {loc, loc});
    b.setInsertionPointToStart(combine);
    b.create<mlir::triton::ReduceReturnOp>(
        loc, mlir::ValueRange{b.create<mlir::arith::OrIOp>(loc, combine->getArgument(0), combine->getArgument(1))});
    b.setInsertionPointAfter(any);
    holds = any->getResult(0);
  }
  return holds;
}

// ExprOp::BOUNDED_LOOP: the shared bounded/data-dependent
// loop construct IGAMMA/IGAMMAC compose into (KernelExpr.h's ExprOp::
// BOUNDED_LOOP doc comment; KernelExprMath.cpp's composeIgammaSeries/
// composeIgammaContinuedFraction). This lane's Value is a Triton block
// tensor, not a scalar (see the "tensor tokens" section below), so unlike
// the scalar CPU-MLIR/Vulkan BOUNDED_LOOP Statements, the per-lane stillOpen
// flag the loop body yields is itself a tensor<Nxi1> -- one bool per SIMD
// lane in this block -- and must be block-wide OR-reduced to the single
// scalar i1 the WhileOp's own condition needs, exactly the "any(active)"
// reduction RandomGenerationScheduleLane<mlir::Value>::repeat builds
// (mlir::triton::ReduceOp + an OrIOp combine region). Unlike that repeat(), there is no RNG-consumption reason to AND
// the initial state against the boundary mask: IGAMMA/IGAMMAC are pure
// per-element functions with no cross-lane side effect, so an out-of-bounds
// lane simply loops to its own natural convergence or the cap like any
// other lane, the same way every other composed op here runs unmasked and
// leaves boundary masking to the MAP template's load/store wrapping.
// args.loopStep is called once per before-region pass (the one place the
// loop body's math -- authored once in composeIgamma/composeIgammac --
// runs). `within` depends only on the shared iteration counter, never on
// per-lane data, so it is a genuine block-wide scalar; arith.select's
// scalar-condition form then selects the whole next[i] tensor against the
// whole carried[i] tensor uniformly -- the outer select(within, next,
// current) that guards against taking a (loopCap+1)-th update when the cap
// is hit on a non-converged lane, matching native's `for (i = 0; i < cap;
// i++)` bound exactly instead of off-by-one (composeIgammaSeries/
// composeIgammaContinuedFraction only freeze against their own stillOpen,
// never against the cap).
mlir::Value kexprBoundedLoop(TritonExprLane& lane, const TritonExprArgs& args) {
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location loc = lane.loc;
  const std::vector<mlir::Value>& initial = *args.loopInitial;
  const size_t k = initial.size();
  auto ci64 = [&](int64_t v) { return b.create<mlir::arith::ConstantOp>(loc, b.getI64IntegerAttr(v)); };

  // A carried slot keeps one type across iterations, so every slot is seeded over the lane space
  // the body runs in. This lane holds value-space operands (kexprConstant, bind()'s compute shape:
  // tensor<1xT>) beside position-space ones (kexprOutputCoord: lane.index's block), and every
  // statement reconciles them (reconcileOperands); emitNode hands BOUNDED_LOOP to this statement
  // past that wrapper, so the loop boundary reconciles here: the space is the numpy broadcast of
  // every seed and the block's positions.
  std::vector<int64_t> space{1};
  const auto joinSpace = [&](const mlir::Value& value) {
    if (!value) return;
    const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (!tensor) return;
    std::vector<int64_t> joined;
    if (!broadcastableShapes(space, tensor.getShape(), joined)) {
      const std::string message = "TritonKernelExprLane: a BOUNDED_LOOP lane space " + operandShapeText(value) +
                                  " does not broadcast with the loop's other lanes";
      THROW_EXCEPTION(message.c_str());
    }
    space = joined;
  };
  for (const mlir::Value& value : initial) joinSpace(value);
  joinSpace(lane.index);
  std::vector<mlir::Value> init{ci64(0)};
  for (const mlir::Value& value : initial) {
    if (mlir::isa<mlir::RankedTensorType>(value.getType()))
      init.push_back(broadcastToShape(lane, value, space));
    else
      init.push_back(b.create<mlir::triton::SplatOp>(loc, tokenTensor(space, value.getType()), value));
  }
  std::vector<mlir::Type> types;
  types.reserve(init.size());
  for (mlir::Value v : init) types.push_back(v.getType());
  std::vector<mlir::Location> locs(init.size(), loc);

  auto loop = b.create<mlir::scf::WhileOp>(loc, types, init);
  auto* before = b.createBlock(&loop.getBefore(), {}, types, locs);
  b.setInsertionPointToStart(before);
  mlir::Value counter = before->getArgument(0);
  std::vector<mlir::Value> carried(before->getArguments().begin() + 1, before->getArguments().end());
  mlir::Value within =
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, counter, ci64(args.loopCap));
  // BOUNDED_LOOP's own node carries args.node.computeType (set by
  // composeIgammaSeries/composeIgammaContinuedFraction via setNodePolicy) to
  // force the whole loop body's precision to f64; it is the TRUE lane (not a
  // scoped copy -- see KernelExprEmitter.h's emitNode bypass for
  // BOUNDED_LOOP) that args.loopStep's recursive body walk reads back
  // through emitNodePolicy above, so most inner nodes (computeType UNKNOWN,
  // "inherit ambient") would otherwise silently keep whatever precision was
  // active before this loop was entered. Force the ambient fields it
  // inherits from, run the body exactly once, then restore.
  const int savedAmbientWidth = lane.ambientWidth;
  const bool savedIntegral = lane.integral;
  const bool savedComputeSigned = lane.computeSigned;
  const DataType savedBoundType = lane.boundType;
  const mlir::RankedTensorType savedCompute = lane.compute;
  if (args.node.computeType != DataType::UNKNOWN) {
    if (!tritonScopeSupported(args.node.computeType))
      THROW_EXCEPTION(("TritonKernelExprLane: a BOUNDED_LOOP scoped to " + DataTypeUtils::asString(args.node.computeType) +
                       " reached emission, but this lane computes a scope in FLOAT32, DOUBLE or an integer type")
                          .c_str());
    const bool integralScope = tritonIntegralScope(args.node.computeType);
    lane.integral = integralScope;
    lane.ambientWidth = tritonScopeWidth(args.node.computeType);
    // emitNodePolicy/admitNodePolicy resume an unannotated inner node's
    // ambient width from lane.computeWidth(), which prefers lane.compute's
    // live element type over this ambientWidth override whenever compute is
    // non-null (true for every real emission lane). Force compute's element
    // type to match the override too, or the inner body would silently keep
    // computing at the loop's ambient width instead of the f64 this node
    // demands. An integer scope runs the body integral at that type's width
    // and signedness, exactly as emitNodePolicy scopes one node.
    if (integralScope) {
      lane.computeSigned = !kernelspec::elementTypeInfo(args.node.computeType).comparesUnsigned();
      lane.boundType = args.node.computeType;
    }
    const mlir::Type forced = integralScope ? mlir::Type(b.getIntegerType(static_cast<unsigned>(lane.ambientWidth)))
                              : args.node.computeType == DataType::DOUBLE ? mlir::Type(b.getF64Type())
                                                                          : mlir::Type(b.getF32Type());
    lane.compute = mlir::RankedTensorType::get(lane.compute.getShape(), forced, lane.compute.getEncoding());
  }
  std::vector<mlir::Value> next = args.loopStep(carried);  // K next-carried tensors + trailing continue-flag tensor
  lane.ambientWidth = savedAmbientWidth;
  lane.integral = savedIntegral;
  lane.computeSigned = savedComputeSigned;
  lane.boundType = savedBoundType;
  lane.compute = savedCompute;
  if (next.size() != k + 1 || !next.back())
    THROW_EXCEPTION("TritonKernelExprLane: BOUNDED_LOOP must return its carried values and one continue flag");
  // Each round result in its slot's type: a one-element value is spread over the slot's lanes,
  // anything else that differs throws naming both types (tritonPresentCarried).
  for (size_t i = 0; i < k; ++i) next[i] = tritonPresentCarried(lane, next[i], carried[i]);
  // "Any lane still open", reduced over every axis so the condition is one i1 for any stage rank.
  mlir::Value more = b.create<mlir::arith::AndIOp>(loc, within, rowUniformCondition(lane, next.back()));
  std::vector<mlir::Value> forwarded{counter};
  for (size_t i = 0; i < k; ++i)
    forwarded.push_back(b.create<mlir::arith::SelectOp>(loc, within, next[i], carried[i]));
  b.create<mlir::scf::ConditionOp>(loc, more, forwarded);

  auto* after = b.createBlock(&loop.getAfter(), {}, types, locs);
  b.setInsertionPointToStart(after);
  mlir::Value nextCounter = b.create<mlir::arith::AddIOp>(loc, after->getArgument(0), ci64(1));
  std::vector<mlir::Value> yields{nextCounter};
  for (size_t i = 1; i < after->getArguments().size(); ++i) yields.push_back(after->getArgument(i));
  b.create<mlir::scf::YieldOp>(loc, yields);

  b.setInsertionPointAfter(loop);
  args.loopOutputs->assign(loop.getResults().begin() + 1, loop.getResults().end());
  return mlir::Value{};
}

// ExprOp::BITCAST: the operand's bits as the same-width value of the other
// representation (tt.bitcast), a float's integer pattern or an integer's
// float. The integral node policy hands the operand over unconverted.
mlir::Value kexprBitcast(TritonExprLane& lane, const TritonExprArgs& args) {
  const mlir::RankedTensorType from = tensorOf(*args.a);
  const mlir::Type to = kernelspec::kspecBitcastElement(*lane.builder, from.getElementType());
  if (!to) {
    THROW_EXCEPTION("TritonKernelExprLane: BITCAST of an integer with no same-width float");
    return {};
  }
  return tritonBitcast(*lane.builder, lane.loc, *args.a,
                       mlir::RankedTensorType::get(from.getShape(), to, from.getEncoding()));
}

// ADR-0196: math/LogarithmCompositions.h's lane primitives in TTIR, for composeLogarithmInBase<Width> on a GPU
// target. A Value is a float tensor of the compute type or an integer tensor of the same width and shape; bits /
// fromBits are tt.bitcast between the two (the identity when the value already has the requested kind), exactly
// the reading ScalarCompositionLane gives its one word. No primitive can be contracted: add and mul are
// TritonReproducibleArithmetic's rnAdd / rnMul (NVIDIA: the opaque __nv_fadd_rn / __nv_fmul_rn externs, never a
// visible fmul + fadd pair; and the lowering pins AllowFPOpFusion=Strict under this lane's SEPARATE policy,
// TritonLowering.cpp), sub is rnAdd of the exact negation (kexprSum's form), div is kexprDivide's IEEE division, and
// the leaf states no fma at all. Constants are rounded on the host exactly as ScalarCompositionLane::c rounds them
// and emitted as their bit patterns.
struct TritonLogarithmLane {
  using Value = mlir::Value;
  mlir::OpBuilder& b;
  mlir::Location loc;
  mlir::RankedTensorType floatType;
  mlir::RankedTensorType wordType;
  int width;

  TritonLogarithmLane(TritonExprLane& lane, int bits)
      : b(*lane.builder),
        loc(lane.loc),
        floatType(mlir::RankedTensorType::get(lane.compute.getShape(),
                                              bits == 64 ? mlir::Type(b.getF64Type()) : mlir::Type(b.getF32Type()),
                                              lane.compute.getEncoding())),
        wordType(mlir::RankedTensorType::get(lane.compute.getShape(),
                                             b.getIntegerType(static_cast<unsigned>(bits)),
                                             lane.compute.getEncoding())),
        width(bits) {}

  // A scalar constant splat to the lane tensor (kexprConstant's form).
  Value splat(mlir::RankedTensorType tensor, mlir::TypedAttr scalar) const {
    const mlir::Value value = b.create<mlir::arith::ConstantOp>(loc, tensor.getElementType(), scalar);
    return b.create<mlir::triton::SplatOp>(loc, tensor, value);
  }
  Value word(uint64_t bits) const {
    return splat(wordType, b.getIntegerAttr(wordType.getElementType(), llvm::APInt(width, bits)));
  }
  Value c(double value) const {
    const uint64_t bits = width == 64 ? math::kernel::bitsOfDouble(value)
                                      : math::kernel::bitsOfFloat(static_cast<float>(value));
    const llvm::APFloat literal(width == 64 ? llvm::APFloat::IEEEdouble() : llvm::APFloat::IEEEsingle(),
                                llvm::APInt(width, bits));
    return splat(floatType, b.getFloatAttr(floatType.getElementType(), literal));
  }
  Value cu(unsigned long long bits) const { return word(width == 64 ? bits : (bits & 0xFFFFFFFFull)); }
  Value ci(long long value) const {
    return word(width == 64 ? static_cast<uint64_t>(value) : static_cast<uint64_t>(static_cast<uint32_t>(value)));
  }

  static bool isFloat(Value v) { return mlir::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(v.getType())); }
  Value bits(Value x) const { return isFloat(x) ? tritonBitcast(b, loc, x, wordType) : x; }
  Value fromBits(Value x) const { return isFloat(x) ? x : tritonBitcast(b, loc, x, floatType); }

  Value iand(Value x, Value y) const { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  Value ior(Value x, Value y) const { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  Value iadd(Value x, Value y) const { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  Value isub(Value x, Value y) const { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  Value ishl(Value x, Value count) const { return b.create<mlir::arith::ShLIOp>(loc, x, count); }
  Value ishru(Value x, Value count) const { return b.create<mlir::arith::ShRUIOp>(loc, x, count); }
  Value ishr(Value x, Value count) const { return b.create<mlir::arith::ShRSIOp>(loc, x, count); }
  Value iult(Value x, Value y) const { return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, x, y); }
  Value islt(Value x, Value y) const { return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, x, y); }
  Value ieq(Value x, Value y) const { return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, x, y); }
  Value both(Value p, Value q) const { return b.create<mlir::arith::AndIOp>(loc, p, q); }
  Value either(Value p, Value q) const { return b.create<mlir::arith::OrIOp>(loc, p, q); }
  Value select(Value p, Value x, Value y) const { return b.create<mlir::arith::SelectOp>(loc, p, x, y); }

  Value add(Value x, Value y) const { return TritonReproducibleArithmetic::rnAdd(b, loc, x, y); }
  Value sub(Value x, Value y) const { return TritonReproducibleArithmetic::rnAdd(b, loc, x, neg(y)); }
  Value mul(Value x, Value y) const { return TritonReproducibleArithmetic::rnMul(b, loc, x, y); }
  Value div(Value x, Value y) const {
    if (width == 32) return b.create<mlir::triton::PreciseDivFOp>(loc, x, y);
    return b.create<mlir::arith::DivFOp>(loc, x, y);
  }
  Value neg(Value x) const { return b.create<mlir::arith::NegFOp>(loc, x); }
  Value toFloat(Value x) const { return b.create<mlir::arith::SIToFPOp>(loc, floatType, x); }
  Value toUnsignedFloat(Value x) const { return b.create<mlir::arith::UIToFPOp>(loc, floatType, x); }
};

// LOG10 / LOG2 (ADR-0196): the project's one log10 / log2. A GPU target composes composeLogarithmInBase<W> in TTIR
// (TritonLogarithmLane); the CPU target calls the host runtime symbol ExprMathFunction names, which is the native CPU
// leaf itself (MlirParallelRuntime.cpp's shim).
mlir::Value kexprLogarithmInBase(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.target == TritonGpuTarget::CPU) return kexprLibdevice(lane, args);
  const math::kernel::LogarithmBase base =
      args.node.op == ExprOp::LOG10 ? math::kernel::LogarithmBase::TEN : math::kernel::LogarithmBase::TWO;
  if (lane.f64()) {
    TritonLogarithmLane m(lane, 64);
    return math::kernel::composeLogarithmInBase<64>(m, *args.a, base);
  }
  TritonLogarithmLane m(lane, 32);
  return math::kernel::composeLogarithmInBase<32>(m, *args.a, base);
}

kernelspec::RouteVerdict admitLogarithmInBase(const TritonExprLane& lane, const ExprNode& node) {
  if (lane.target == TritonGpuTarget::CPU) return admitLibdevice(lane, node);
  return admitSeparatelyRoundedArithmetic(lane, node);
}

// EXP / TANH at binary32 (ADR-0196): composed in TTIR on GPU via composeExpF32 / composeTanhF32,
// called through host runtime shims (sd_expf / sd_tanhf) on CPU. Binary64 keeps libdevice / libm.
mlir::Value kexprExpTanh(TritonExprLane& lane, const TritonExprArgs& args) {
  if (lane.f64() || lane.target == TritonGpuTarget::CPU) return kexprLibdevice(lane, args);
  TritonLogarithmLane m(lane, 32);
  if (args.node.op == ExprOp::EXP) return math::kernel::composeExpF32(m, *args.a);
  return math::kernel::composeTanhF32(m, *args.a);
}

kernelspec::RouteVerdict admitExpTanh(const TritonExprLane& lane, const ExprNode& node) {
  if (lane.f64() || lane.target == TritonGpuTarget::CPU) return admitLibdevice(lane, node);
  return admitSeparatelyRoundedArithmetic(lane, node);
}

const kernelspec::ExprLaneTable<TritonExprLane>& tritonExprTable() {
  static const kernelspec::ExprLaneTable<TritonExprLane> table = [] {
    kernelspec::ExprLaneTable<TritonExprLane> lane;
    lane.map(ExprOp::INPUT, kexprInput)
        .map(ExprOp::SCALAR_PARAM, kexprConstant)
        .map(ExprOp::CONST_F, kexprConstant)
        .map(ExprOp::SELECT, kexprSelect)
        .map(ExprOp::FMA, kexprFma, admitFma)
        .map(ExprOp::STORAGE_ROUND, kexprStorageRound)
        // MIN/MAX are native's sd_min/sd_max ternaries (composeMinTernary/
        // composeMaxTernary) over kexprCompare and kexprSelect.
        .compose(ExprOp::MIN)
        .compose(ExprOp::MAX)
        .map(ExprOp::DIV, kexprDivide)
        .map(ExprOp::ADD, kexprSum, admitSum)
        .map(ExprOp::SUB, kexprSum, admitSum);
    // FLOOR and CEIL are libm-backed, but math.floor / math.ceil are already
    // exact on every target, so they need no libdevice.
    constexpr ExprOp exact[] = {ExprOp::NEG, ExprOp::ABS, ExprOp::SQRT, ExprOp::FLOOR, ExprOp::CEIL};
    for (ExprOp op : exact) lane.map(op, kexprExact);
    // ROUND/RINT/TRUNC keep their float-side libdevice call (kexprLibdevice)
    // but need the INTEGRAL identity intercepted first -- see
    // kexprRoundIdentity above. Excluded from the generic loop below the
    // same way `exact` is.
    constexpr ExprOp integralIdentityMath[] = {ExprOp::ROUND, ExprOp::RINT, ExprOp::TRUNC};
    for (ExprOp op : integralIdentityMath) lane.map(op, kexprRoundIdentity, admitRoundIdentity);
    // LOG10 / LOG2 and binary32 EXP / TANH are project leaves (ADR-0196): composed on GPU, host shim on CPU.
    constexpr ExprOp projectLeaf[] = {ExprOp::LOG10, ExprOp::LOG2};
    for (ExprOp op : projectLeaf) lane.map(op, kexprLogarithmInBase, admitLogarithmInBase);
    constexpr ExprOp projectF32Leaf[] = {ExprOp::EXP, ExprOp::TANH};
    for (ExprOp op : projectF32Leaf) lane.map(op, kexprExpTanh, admitExpTanh);
    for (int ordinal = 0; ordinal < kernelspec::kExprOpCount; ++ordinal) {
      const auto op = static_cast<ExprOp>(ordinal);
      if (!kernelspec::exprMathFunction(op) || std::find(std::begin(exact), std::end(exact), op) != std::end(exact) ||
          std::find(std::begin(integralIdentityMath), std::end(integralIdentityMath), op) !=
              std::end(integralIdentityMath) ||
          std::find(std::begin(projectLeaf), std::end(projectLeaf), op) != std::end(projectLeaf) ||
          std::find(std::begin(projectF32Leaf), std::end(projectF32Leaf), op) != std::end(projectF32Leaf))
        continue;
      lane.map(op, kexprLibdevice, admitLibdevice);
    }
    lane.map(ExprOp::MUL, kexprProduct, admitProduct);
    for (ExprOp op : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ,
                      ExprOp::CMP_NE})
      lane.map(op, kexprCompare);
    lane.map(ExprOp::TRUTH, kexprTruth);
    lane.map(ExprOp::CONVERT, tritonConvertStatement);
    for (ExprOp op : {ExprOp::NOT, ExprOp::AND, ExprOp::OR}) lane.map(op, kexprLogical);
    for (ExprOp op : {ExprOp::BIT_AND, ExprOp::BIT_OR, ExprOp::BIT_XOR, ExprOp::BIT_NOT})
      lane.map(op, kexprBitwise, admitIntegral);
    for (ExprOp op : {ExprOp::SHL, ExprOp::SHR}) lane.map(op, kexprShift, admitIntegral);
    lane.map(ExprOp::MUL_HI, kexprMulHi, admitIntegral);
    lane.map(ExprOp::POSITION_WORD, kexprPositionWord, admitIntegral);
    lane.map(ExprOp::OUTPUT_COORD, kexprOutputCoord);
    lane.map(ExprOp::OUTPUT_EXTENT, kexprOutputExtent);
    lane.map(ExprOp::SCALAR_INTEGRAL, kexprScalarIntegral);
    lane.map(ExprOp::REDUCE_POSITION, kexprReduceOrdinal);
    lane.map(ExprOp::INPUT_GATHER, kexprInputGather);
    // An unannotated parent resumes the invocation's compute width even if
    // an annotated child produced f64. Normalize every incoming numeric edge.
    lane.nodePolicy(emitNodePolicy, admitNodePolicy, true);
    // LGAMMA/DIGAMMA/POLYGAMMA: Triton's language has no gamma-family
    // builtin, and native deliberately doesn't call libm's lgamma either
    // (see KernelExprMath.cpp's composeLgamma doc), so these three compose
    // from composeLgamma/composeDigamma/composePolygamma -- the shared
    // templatemath.h/gammaMathFunc.h port every composing lane uses.
    lane.compose(ExprOp::LGAMMA).compose(ExprOp::DIGAMMA).compose(ExprOp::POLYGAMMA);
    // BOUNDED_LOOP/IGAMMA/IGAMMAC: this lane's MLIR
    // builder already opens a real mlir::scf::WhileOp (the same construct
    // RandomGenerationScheduleLane<mlir::Value>::repeat uses), so the
    // data-dependent series/
    // continued-fraction loop opens for real -- see kexprBoundedLoop above.
    lane.map(ExprOp::BOUNDED_LOOP, kexprBoundedLoop);
    lane.compose(ExprOp::IGAMMA).compose(ExprOp::IGAMMAC);
    lane.map(ExprOp::BITCAST, kexprBitcast);
    // EXP_SCALED: composeExpScaled (KernelExprMath.cpp) expands through
    // expCore, which reaches RINT (mapped above via the integralIdentityMath
    // loop), FLOOR (the `exact` loop), SELECT, CMP_LT and ADD/SUB/MUL/DIV/NEG
    // -- every one mapped directly, never supplied, so this composes the
    // same way MIN/MAX/LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC already do.
    lane.compose(ExprOp::EXP_SCALED);
    // FAST_EXP composes its width split centrally; only the __expf primitive
    // is mapped.
    lane.compose(ExprOp::FAST_EXP);
    lane.map(ExprOp::FAST_EXP_APPROX, kexprFastExpApprox, admitLibdevice);
    // FMA (primitive-dtype-domains.md step 1): kexprFma above always calls
    // TritonReproducibleArithmetic::rnFma, a floating-point fused
    // multiply-add with no integer or i1 form (its own doc comment: "FMA has
    // no integral meaning"). No INTEGER/BOOL dtype-domain reject is declared
    // for it: ExprOp::FMA's own integral composition (exprIntegralComposition,
    // KernelExprMath.cpp) expands an integral-context FMA into its mul+add
    // primitives before any walk reaches a statement call, independent of
    // this lane's float-only kexprFma mapping, so this lane keeps its native
    // map and still composes correctly for integer/bool.
    // The dtype domain this table admits (LaneDtypeDomain.h): float and integer arithmetic NATIVE, an integer-only
    // op no float node, and HALF / BFLOAT16 and the FP8 byte codes carried as storage only (bindTypes).
    kernelspec::LaneDtypeDomainReasons domain;
    domain.integerOnlyAtFloat =
        "an integer-only op has no float form: a float walk reads its operands in an integer scope "
        "(composeFloatBitwiseOperands) and runs the node there as integer arithmetic";
    domain.narrowFloatCarried =
        "Triton loads, selects and stores HALF / BFLOAT16 as the f16 / bf16 element and never computes in it: "
        "arithmetic over it is widened to FLOAT32 centrally";
    domain.fp8Carried =
        "Triton loads, selects and stores FLOAT8 / FLOAT8_E5M2 as the i8 byte code and never computes in it: "
        "arithmetic over it is widened to FLOAT32 centrally";
    kernelspec::declareCarriedStorageDtypeDomain(lane, domain);
    lane.seal(kernelspec::kEngineTriton);
    return lane;
  }();
  return table;
}

// Triton's integer MLIR types are signless (TritonIRBuilder_internal.h's
// TritonCastSignedness doc comment), so every signedness decision reads the
// real sd::DataType instead: the one ElementTypeTable fact
// (ElementTypeInfo::comparesUnsigned, ADR-0154) a BOOL/unsigned-integer type
// compares and converts as unsigned -- the same set this predicate named
// locally (BOOL, UINT8/16/32/64).
bool unsignedStorage(DataType type) { return kernelspec::elementTypeInfo(type).comparesUnsigned(); }

// ExprOp::CONVERT's source type is the walk's (kernelspec::exprConvertSource, KernelExprEmitter.h).
// mlir::Value carries its real element type, so castTo (TritonIRBuilder_internal.h) needs no source
// type to pick float-vs-integer, but it does need the source's real signedness when the source is
// integer (Triton integers are signless), which the value's own mlir::Type cannot answer.
DataType tritonConvertSourceType(const TritonExprLane& lane, const TritonExprArgs& args) {
  return kernelspec::exprConvertSource(*lane.graph, args, lane.boundCompute());
}

// tritonConvertStatement's own definition (ADR-0165 step 3, S7a) sits below,
// after tokenNarrow and toFloat, since it dispatches to both -- see there.

// static_cast<F>(value) for a lane of `source` storage: unsigned storage
// converts unsigned, and float16 / bfloat16 are constructed from an integer
// through float (types/float16.h, types/bfloat16.h), bfloat16 from 32 or more
// bits through the float rounded to odd (types/round_to_odd.h).
mlir::Value toFloat(mlir::OpBuilder& b, mlir::Location l, mlir::Value value, DataType source, mlir::Type target) {
  // An FP8 source is held as its i8 code: decode it through the central FP8
  // composition (types/float8.h, bit for bit), never as an integer.
  if ((source == DataType::FLOAT8 || source == DataType::FLOAT8_E5M2) && getElementType(value).isInteger(8)) {
    mlir::Type targetElem = target;
    if (auto t = mlir::dyn_cast<mlir::RankedTensorType>(targetElem)) targetElem = t.getElementType();
    kernelspec::MlirConversionLane lane{b, l, value.getType(), tritonBitcast};
    return kernelspec::composeFromFp8Bits(lane, value, source,
                                          tritonFloatElementDataType(mlir::cast<mlir::FloatType>(targetElem)));
  }
  // `target` is always a float compute/storage type in every branch below;
  // the already-float branch and the two detours are provably float <-> float.
  // The real int/bool -> float signedness decision is unsignedStorage(source),
  // consulted below via the hand-rolled UIToFPOp/SIToFPOp choice, not castTo.
  if (mlir::isa<mlir::FloatType>(getElementType(value))) return castTo(b, l, value, target, TritonCastSignedness::none());
  if (kernelspec::kspecNarrowsThroughOddFloat(getElementType(value), mlir::dyn_cast<mlir::FloatType>(target)))
    return castTo(b, l, kernelspec::kspecIntegerToF32RoundedToOdd(b, l, value, unsignedStorage(source), tritonBitcast),
                  target, TritonCastSignedness::none());
  if (getFloatBitWidth(target) < 32)
    return castTo(b, l, toFloat(b, l, value, source, b.getF32Type()), target, TritonCastSignedness::none());
  // The remaining case is plain INTEGER_TO_FLOAT (ConversionCompositions.h;
  // the round-to-odd pair above already handled the only non-plain one) --
  // call through MlirConversionLane instead of a second hand-rolled
  // UIToFPOp/SIToFPOp choice (ADR-0154). FROM_BOOL (source == BOOL) is a
  // different rule composeIntegerToFloat does not accept, but a BOOL value
  // is only ever 0 or 1, which both ops convert identically, so the plain op
  // choice below stays exact for it without going through the composition.
  mlir::Type targetElem = target;
  if (auto t = mlir::dyn_cast<mlir::RankedTensorType>(targetElem)) targetElem = t.getElementType();
  const DataType to = tritonFloatElementDataType(mlir::cast<mlir::FloatType>(targetElem));
  if (kernelspec::conversionRuleOf(source, to) == kernelspec::ConversionRule::INTEGER_TO_FLOAT) {
    kernelspec::MlirConversionLane lane{b, l, value.getType()};
    return kernelspec::composeIntegerToFloat(lane, value, source, to);
  }
  // A row-scoped (scalar) integer converts as a scalar.
  const auto lanes = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  const mlir::Type type =
      lanes ? mlir::Type(mlir::RankedTensorType::get(lanes.getShape(), target, lanes.getEncoding())) : target;
  if (unsignedStorage(source)) return b.create<mlir::arith::UIToFPOp>(l, type, value);
  return b.create<mlir::arith::SIToFPOp>(l, type, value);
}

// ── tensor tokens (KernelTemplates.h) ───────────────────────────────────────
// Tensors are Triton block values. The lane expands REDUCE in the native CUDA
// block's order, so the template builds every fold and merge from the tokens
// below and the ExprOp statements above.

using TritonTokenArgs = kernelspec::TensorTokenArgs<mlir::Value>;

std::vector<int64_t> tokenShape(const std::vector<LongType>& shape) {
  return std::vector<int64_t>(shape.begin(), shape.end());
}

bool shapeIs(mlir::Value value, const std::vector<int64_t>& shape) {
  return tensorOf(value).getShape() == llvm::ArrayRef<int64_t>(shape);
}

std::vector<mlir::Value> tokenWiden(TritonExprLane& lane, const TritonTokenArgs& args) {
  // KernelExpr.h's integral contract: under INTEGRAL compute, a row's inputs
  // already hold the exact compute type, so WIDEN is the identity -- there is
  // no narrower integer storage to widen from (that is tokenNarrow's concern,
  // not a mid-expression round-trip). A BOOL accumulator is the one integral
  // compute whose width (i1) is narrower than its own physical load (BOOL's
  // one-byte storage, i8): reduceProgramOf's contract overload resolves a
  // BOOL accumulator's SUM/PROD to the equivalent MAX/MIN monoid
  // (ReduceContract.cpp), which folds via sdMax/sdMin's ordering compare
  // (select(a>b,a,b)) -- an unwidened i8 operand next to the i1 accumulator
  // would reach kexprCompare's ordering branch element-type-mismatched (and,
  // per validateSignature, an operand this is not ExprOp::TRUTH may never be
  // raw at all). Truthify exactly like tokenNarrow's own BOOL branch instead
  // of passing the raw byte through unchanged.
  if (lane.integral) {
    const mlir::Type element = lane.compute.getElementType();
    const mlir::Type held = tensorOf(args.operands[0]).getElementType();
    // An FP8 code (its i8 byte) widened into an integral or BOOL compute type must decode
    // via composeFromFp8Bits (never ExtSIOp/ExtUIOp or raw-byte != 0 on the FP8 bit pattern).
    if (args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2) {
      kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.operands[0].getType(), tritonBitcast};
      if (element.isInteger(1)) {
        mlir::Value decoded = kernelspec::composeFromFp8Bits(conv, args.operands[0], args.type, DataType::FLOAT32);
        return {castTo(*lane.builder, lane.loc, decoded, lane.builder->getI1Type(),
                       TritonCastSignedness{false, true})};
      }
      const DataType computeDt =
          kernelspec::integerDataType(static_cast<int>(element.getIntOrFloatBitWidth()), lane.computeSigned);
      return {kernelspec::composeFromFp8Bits(conv, args.operands[0], args.type, computeDt)};
    }
    if (element.isInteger(1) && !held.isInteger(1))
      return {castTo(*lane.builder, lane.loc, args.operands[0], lane.builder->getI1Type(),
                     TritonCastSignedness{!lane.computeSigned, true})};
    // An index read's ids (MapTemplates.h) are TAKEn in their own storage,
    // which may be narrower than the address's compute type: they extend by
    // their storage's signedness.
    if (held != element && args.type != DataType::UNKNOWN)
      return {castTo(*lane.builder, lane.loc, args.operands[0], element,
                     TritonCastSignedness{unsignedStorage(args.type), !lane.computeSigned})};
    return {args.operands[0]};
  }
  return {toFloat(*lane.builder,lane.loc, args.operands[0], args.type, lane.compute.getElementType())};
}

// Rounded once to the storage format and held in it: a 16-bit result is the
// f16 / bf16 value, the form a TAKE, a CHUNK, a READ and a gather of that
// storage hold, so a SELECT between a narrowed value and a loaded one has two
// arms of one type. WIDEN is what brings it back to the compute type. A
// position converts to its integer storage, signless as every Triton integer
// buffer is. An integer value of storage `from` takes the value static_cast to
// the float storage holds.
std::vector<mlir::Value> tokenNarrow(TritonExprLane& lane, const TritonTokenArgs& args) {
  const bool integer = mlir::isa<mlir::IntegerType>(tensorOf(args.operands[0]).getElementType());
  if (args.type == DataType::BOOL) {
    // static_cast<bool>(x) for every source storage: x != 0, NaN true (castTo's
    // cmpi ne / cmpf une into i1), held in BOOL's one unsigned byte
    // (TritonIRBuilder::getMLIRType). A truncation to i8 turned an integer 256
    // into false, and float storage has no BOOL type to narrow into. The
    // ADR-0141 BOOL value route (select/where's BOOL-value row, x/y/z all BOOL)
    // already holds 0/1, which this keeps.
    mlir::Value truth = castTo(*lane.builder, lane.loc, args.operands[0], lane.builder->getI1Type(),
                               TritonCastSignedness{!lane.computeSigned, true});
    return {castTo(*lane.builder, lane.loc, truth, lane.builder->getIntegerType(8),
                   TritonCastSignedness{true, true})};
  }
  const kernelspec::ElementTypeInfo target = kernelspec::elementTypeInfo(args.type);
  // An FP8 code (its i8 byte) narrowed into an integer storage: SATURATING_FLOAT_TO_INT through the code's exact
  // FLOAT32 decode (composeFromFp8Bits), never an integer conversion of the byte.
  if (integer && target.isInteger() && (args.from == DataType::FLOAT8 || args.from == DataType::FLOAT8_E5M2)) {
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.operands[0].getType(), tritonBitcast};
    return {kernelspec::composeFromFp8Bits(conv, args.operands[0], args.from, args.type)};
  }
  if (integer && target.isInteger()) {
    // Integer value -> integer storage of a different width. Only the
    // SOURCE's signedness picks ExtSIOp vs. ExtUIOp when widening: the
    // NARROW's `from` when it states the held storage, else the lane's compute
    // dtype (tracked by lane.computeSigned since Triton integers are signless).
    // Destination signedness is passed through too since it costs nothing.
    // unsignedStorage (not DataTypeUtils::isU) decides both.
    const bool sourceUnsigned = args.from != DataType::UNKNOWN ? unsignedStorage(args.from) : !lane.computeSigned;
    return {castTo(*lane.builder, lane.loc, args.operands[0], lane.builder->getIntegerType(target.valueBits),
                    TritonCastSignedness{sourceUnsigned, unsignedStorage(args.type)})};
  }
  if (!integer && target.isInteger()) {
    // A float-compute value narrowing to an integer storage format (e.g.
    // a FLOAT32/DOUBLE compute row writing an INT8..INT64/UINT8..UINT64
    // output). castTo()'s float -> integer branch implements the saturating
    // rule from types/saturating_cast.h (NaN -> 0, truncate toward zero,
    // clamp to the destination range, +-inf saturate) -- this call only
    // routes the value there; the numeric rule itself lives in castTo(). The
    // source is float so sourceUnsigned is irrelevant here.
    return {castTo(*lane.builder, lane.loc, args.operands[0], lane.builder->getIntegerType(target.valueBits),
                    TritonCastSignedness{false, unsignedStorage(args.type)})};
  }
  if (args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2) {
    // A value already held as this format's code (a NARROW over an equal pair: a carried FP8 value
    // stored back into its own storage) is its own code, never converted.
    if (args.from == args.type) return {args.operands[0]};
    // FP8 storage is its i8 code, produced by the central FP8 composition
    // (types/float8.h's constructors, bit for bit): a float value from its
    // compute type, an integer from its own storage (a BOOL's 0 / 1 as an
    // unsigned byte), an FP8 code of the other format through its decode.
    mlir::Value value = args.operands[0];
    DataType from = DataType::UNKNOWN;
    if (!integer) {
      from = kernelspec::kspecFloatDataType(tensorOf(value).getElementType());
    } else {
      from = args.from != DataType::UNKNOWN ? args.from : DataType::UNKNOWN;
      if (from == DataType::UNKNOWN) {
        THROW_EXCEPTION("TritonKernelExprLane: NARROW of an integer value to FP8 with no source storage");
        return {};
      }
      if (from == DataType::BOOL) {
        value = castTo(*lane.builder, lane.loc, value, lane.builder->getIntegerType(8), TritonCastSignedness{true, true});
        from = DataType::UINT8;
      }
    }
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, value.getType(), tritonBitcast};
    return {kernelspec::composeToFp8Bits(conv, value, from, args.type)};
  }
  mlir::FloatType storage = kernelspec::kspecFloatElementType(*lane.builder, args.type);
  if (!storage) {
    const std::string message = "TritonKernelExprLane: NARROW to non-float storage " + DataTypeUtils::asString(args.type);
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  if (integer && args.from == DataType::UNKNOWN) {
    THROW_EXCEPTION("TritonKernelExprLane: NARROW of an integer value with no source storage");
    return {};
  }
  // The !integer branch means args.operands[0] is already float compute
  // (the integer branch above routes through toFloat, which owns the real
  // int/bool -> float signedness decision); `storage` is confirmed FloatType
  // above. Both castTo calls below are provably float <-> float.
  return {integer ? toFloat(*lane.builder, lane.loc, args.operands[0], args.from, storage)
                  : castTo(*lane.builder, lane.loc, args.operands[0], storage, TritonCastSignedness::none())};
}

// ExprOp::CONVERT (ADR-0165 step 3, S7a): general for every (from, to) pair
// conversionRuleOf defines, not only the integer target step 2 left this
// dispatching to. Never a second hand-rolled BOOL/FP8/float branch:
// - `to == BOOL` routes through composeTruth (ConversionCompositions.h),
//   the identical composition kexprTruth already dispatches ExprOp::TRUTH
//   through above. Its generic float branch masks off the sign bit before
//   comparing to zero, which is exactly composeFp8Truth's own rule for an
//   8-bit storage width (storageBits == 8), so this is correct for an FP8
//   `from` too -- unlike a plain nonzero compare of the raw stored byte,
//   which would read FP8 -0 (sign bit set, zero magnitude) as truthy.
// - every other target (integer, FP8, or float storage, including a
//   HALF/BFLOAT16 value held as f16 / bf16 and the >=32-bit-int->BFLOAT16
//   round-to-odd pivot) resolves through tokenNarrow's own general (`args.type`,
//   `args.from`) dispatch -- the identical one this lane's NARROW token
//   already uses for every (from, to) class, reused verbatim through a
//   minimal TritonTokenArgs rather than rebuilt here.
// This mirrors how ptxConvertStatement/nvConvertStatement (PtxKernelExprLane.h,
// NvrtcKernelExprLane.h) delegate straight to ptxCastStorage/nvCastStorage.
mlir::Value tritonConvertStatement(TritonExprLane& lane, const TritonExprArgs& args) {
  const DataType from = tritonConvertSourceType(lane, args);
  const DataType to = kernelspec::exprConvertTarget(args.node);
  if (from == to) return *args.a;
  if (to == DataType::BOOL) {
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, args.a->getType(), tritonBitcast};
    mlir::Value truth = kernelspec::composeTruth<kernelspec::MlirConversionLane, mlir::Value>(conv, *args.a, from);
    return castTo(*lane.builder, lane.loc, truth, lane.builder->getIntegerType(8), TritonCastSignedness{true, true});
  }
  TritonTokenArgs token;
  token.operands = {*args.a};
  token.type = to;
  token.from = from;
  return tokenNarrow(lane, token)[0];
}

// The shape a token takes (ADR 0162). The dispatcher resolved whether it is
// held one value per presented position (TensorTokenArgs::perPosition); such
// a token is held at the current index's lanes -- one lane for a row-scoped
// index -- and every other token is a tile of its declared shape.
std::vector<int64_t> presentedShape(const TritonExprLane& lane, const TritonTokenArgs& args) {
  if (!args.perPosition) return tokenShape(args.shape);
  mlir::RankedTensorType lanes;
  if (lane.index) lanes = mlir::dyn_cast<mlir::RankedTensorType>(lane.index.getType());
  if (lanes) return std::vector<int64_t>(lanes.getShape().begin(), lanes.getShape().end());
  return {1};
}

// Whether `value` is already held at `args`' presented positions.
bool heldAtPresentation(const TritonExprLane& lane, mlir::Value value, const TritonTokenArgs& args) {
  return args.perPosition && shapeIs(value, presentedShape(lane, args));
}

// `value` -- one value every lane holds alike, or a one-element tensor -- at
// `args`' presented shape.
mlir::Value atPresentedShape(TritonExprLane& lane, mlir::Value value, const TritonTokenArgs& args) {
  const std::vector<int64_t> shape = presentedShape(lane, args);
  if (!mlir::isa<mlir::RankedTensorType>(value.getType()))
    return lane.builder->create<mlir::triton::SplatOp>(lane.loc, tokenTensor(shape, value.getType()), value);
  if (shapeIs(value, shape)) return value;
  return broadcastToShape(lane, value, shape);
}

std::vector<mlir::Value> tokenFill(TritonExprLane& lane, const TritonTokenArgs& args) {
  // The template resolved the constant (TensorTokenArgs::literal): REDUCE's
  // -inf / +inf padding identities arrive as the type's own min / max bits.
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  // A literal FILL bound as a storage-only carry of an FP8 format (bindTypes; positionFillCarried: a pad's
  // constant at an FP8 output, whose compute is its own storage) is that format's byte code, an i8 no float
  // constant is: the literal is built in f32 and encoded by the central FP8 composition the arithmetic
  // route's NARROW applies (tokenNarrow), so the code it stores is the code that route stores.
  if ((lane.boundType == DataType::FLOAT8 || lane.boundType == DataType::FLOAT8_E5M2) && !literal.integral) {
    const mlir::Type f32 = lane.builder->getF32Type();
    const mlir::Value scalar = lane.builder->create<mlir::arith::ConstantOp>(
        lane.loc, f32, lane.builder->getFloatAttr(f32, literal.value));
    const mlir::Value constant = atPresentedShape(lane, scalar, args);
    kernelspec::MlirConversionLane conv{*lane.builder, lane.loc, constant.getType(), tritonBitcast};
    return {kernelspec::composeToFp8Bits(conv, constant, DataType::FLOAT32, lane.boundType)};
  }
  return {atPresentedShape(lane, literalScalar(lane, literal), args)};
}

// Leading size-1 axes, then tt.broadcast of the size-1 axes. A token held per
// presented position already has every position's value where READ took the
// element the broadcast places there.
std::vector<mlir::Value> tokenBroadcast(TritonExprLane& lane, const TritonTokenArgs& args) {
  mlir::Value value = args.operands[0];
  // A scalar operand is one value every lane holds alike: a LOOP's round
  // (tokenLoop hands the body scf.for's induction variable, at the kernel's
  // position width). Like a FILL it splats over the lanes; an integral
  // region's round is a non-negative position, so it enters the region's
  // compute type the way OFFSET's positions do (the templates bind the round
  // beside OFFSET's position in one index graph: OrderTemplates.h,
  // CompactionTemplates.h, ConvolutionTemplates.h).
  if (!mlir::isa<mlir::RankedTensorType>(value.getType())) {
    if (lane.integral && value.getType() != lane.compute.getElementType())
      value = castTo(*lane.builder, lane.loc, value, lane.compute.getElementType(), TritonCastSignedness{true, true});
    return {atPresentedShape(lane, value, args)};
  }
  // A Triton program is one block: the row's one value is already every
  // cooperating lane's (TensorTokenArgs::publish).
  if (args.publish && tensorOf(value).getNumElements() == 1) return {value};
  // A value already held at each presented position stays there; only a
  // one-element value spreads over the positions.
  if (args.perPosition && tensorOf(value).getNumElements() != 1) return {value};
  return {atPresentedShape(lane, value, args)};
}

std::vector<mlir::Value> tokenReshape(TritonExprLane& lane, const TritonTokenArgs& args) {
  mlir::Value value = args.operands[0];
  const std::vector<int64_t> target = tokenShape(args.shape);
  if (shapeIs(value, target) || heldAtPresentation(lane, value, args)) return {value};
  // A one-element value this lane holds for a whole presented row -- tokenBroadcast's publish (the row's one value is
  // already every cooperating lane's) and tritonPresentCarried's rule (one value every lane holds alike) -- is that
  // value at every position of the row's shape. A reshape keeps its element count, so a one-element operand asked
  // for more elements is only ever that presentation: it is the value at every target position. A fold over no
  // element reaches its lane tree with exactly that start (foldStart, no foldStep to widen it).
  int64_t targetElements = 1;
  for (const int64_t extent : target) targetElements *= extent;
  if (tensorOf(value).getNumElements() == 1 && targetElements > 1) return {broadcastToShape(lane, value, target)};
  return {lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor(target, tensorOf(value).getElementType()),
                                                 value, /*allowReorder=*/false)};
}

// [.., n, ..] -> [.., 2, n/2, ..] in C order, so index 0 of the new axis is
// the lower half; tt.split splits the last axis, so that axis moves there.
std::vector<mlir::Value> tokenHalves(TritonExprLane& lane, const TritonTokenArgs& args) {
  // A fold pairs lanes the PER_LANE predicate may have turned off: it is a row
  // collective, never part of a masked side-effect region.
  lane.predicateRegions.requireRowUniform("Triton", "HALVES (a row fold)");
  const mlir::Value value = args.operands[0];
  const auto type = tensorOf(value);
  const int axis = args.axes[0];
  const int rank = static_cast<int>(type.getRank());
  const llvm::ArrayRef<int64_t> shape = type.getShape();
  if (axis < 0 || axis >= rank || shape[static_cast<size_t>(axis)] % 2 != 0) {
    THROW_EXCEPTION("TritonKernelExprLane: HALVES of an odd or absent axis");
    return {};
  }
  std::vector<int64_t> paired(shape.begin(), shape.begin() + axis);
  paired.push_back(2);
  paired.push_back(shape[static_cast<size_t>(axis)] / 2);
  paired.insert(paired.end(), shape.begin() + axis + 1, shape.end());
  mlir::Value split = lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor(paired, type.getElementType()),
                                                             value, /*allowReorder=*/false);
  std::vector<int32_t> order;
  for (int d = 0; d <= rank; ++d)
    if (d != axis) order.push_back(d);
  order.push_back(axis);
  split = lane.builder->create<mlir::triton::TransOp>(lane.loc, split, lane.builder->getDenseI32ArrayAttr(order));
  auto halves = lane.builder->create<mlir::triton::SplitOp>(lane.loc, split);
  return {halves.getResult(0), halves.getResult(1)};
}

// A [W] vector laid along the last axis of `target`.
mlir::Value alongLastAxis(TritonExprLane& lane, mlir::Value vector, const std::vector<int64_t>& target) {
  const mlir::Type element = tensorOf(vector).getElementType();
  std::vector<int64_t> along(target.size(), 1);
  along.back() = target.back();
  if (along.size() > 1)
    vector = lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor(along, element), vector,
                                                    /*allowReorder=*/false);
  if (along != target) vector = lane.builder->create<mlir::triton::BroadcastOp>(lane.loc, tokenTensor(target, element), vector);
  return vector;
}

mlir::Value constantI32(TritonExprLane& lane, LongType value) {
  return lane.builder->create<mlir::arith::ConstantIntOp>(lane.loc, value, 32);
}

mlir::Value constantPosition(TritonExprLane& lane, LongType value) {
  return lane.builder->create<mlir::arith::ConstantIntOp>(lane.loc, value, lane.positionBits);
}

mlir::Value positionWidth(const TritonExprLane& lane, mlir::Value value);

// The token's point, bound + Σ scales[i] · operands[i], in the position
// domain selected from the contract's full count, independently of storage.
mlir::Value affinePoint(TritonExprLane& lane, const TritonTokenArgs& args) {
  if (args.scales.size() != args.operands.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: a point's rounds and scales differ in count");
    return {};
  }
  mlir::Value point;
  if (args.bound != 0 || args.operands.empty()) point = constantPosition(lane, args.bound);
  for (size_t i = 0; i < args.operands.size(); ++i) {
    // Position operands may be scalars or tiles. Reuse the same signed
    // width conversion and scalar/tensor binding as the coordinate hooks;
    // raw arith ops cannot multiply a tile by a scalar, and zero extension
    // corrupts a negative offset when the stage needs 64-bit addressing.
    mlir::Value term = positionWidth(lane, args.operands[i]);
    if (args.scales[i] != 1) term = lane.multiply(term, lane.constant(args.scales[i]));
    point = point ? lane.add(point, term) : term;
  }
  return point;
}

// The i32 positions a .. a + W - 1, [W], a the token's point.
mlir::Value chunkPositions(TritonExprLane& lane, const TritonTokenArgs& args, int64_t width) {
  const auto type = tokenTensor({width}, lane.builder->getIntegerType(lane.positionBits));
  const auto rangeType = tokenTensor({width}, lane.builder->getI32Type());
  mlir::Value range = lane.builder->create<mlir::triton::MakeRangeOp>(lane.loc, rangeType, 0, static_cast<int32_t>(width));
  if (lane.positionBits == 64) range = lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, type, range);
  return lane.add(range, affinePoint(lane, args));
}

// The element of `args.shape` each presented position holds, for a token held
// per position: element 0 of a one-element token, else the position itself
// (the token is the presented space).
mlir::Value presentedElement(TritonExprLane& lane, const TritonTokenArgs& args) {
  LongType elements = 1;
  for (LongType extent : args.shape) elements *= extent;
  return elements <= 1 ? constantPosition(lane, 0) : lane.index;
}

std::vector<mlir::Value> tokenBelow(TritonExprLane& lane, const TritonTokenArgs& args) {
  const std::vector<int64_t> target = tokenShape(args.shape);
  if (args.perPosition) {
    LongType elements = 1;
    for (LongType extent : args.shape) elements *= extent;
    // A constant point clamps into [0, elements], where the comparison means the same.
    const mlir::Value bound =
        args.operands.empty() ? constantPosition(lane, std::max<LongType>(0, std::min<LongType>(args.bound, elements)))
                              : affinePoint(lane, args);
    return {atPresentedShape(lane, lane.less(presentedElement(lane, args), bound), args)};
  }
  const int64_t width = target.back();
  const auto positionsType = tokenTensor({width}, lane.builder->getIntegerType(lane.positionBits));
  const auto rangeType = tokenTensor({width}, lane.builder->getI32Type());
  mlir::Value positions = lane.builder->create<mlir::triton::MakeRangeOp>(lane.loc, rangeType, 0, static_cast<int32_t>(width));
  if (lane.positionBits == 64) positions = lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, positionsType, positions);
  // A constant point clamps into [0, W], where the comparison means the same.
  const mlir::Value bound =
      args.operands.empty() ? constantPosition(lane, std::max<LongType>(0, std::min<LongType>(args.bound, width)))
                            : affinePoint(lane, args);
  mlir::Value below = lane.less(positions, bound);
  return {alongLastAxis(lane, below, target)};
}

// SELECT over one lane space: every operand holds either the widest
// operand's exact shape or a single element, which is broadcast to it. A
// splat of one scalar (a FILL's constant over its presented shape) holds the
// same value in every lane, so it has no lane space of its
// own: it is re-splatted to the real operands' shape rather than setting it.
std::vector<mlir::Value> tokenSelect(TritonExprLane& lane, const TritonTokenArgs& args) {
  std::vector<mlir::Value> operands{args.operands[0], args.operands[1], args.operands[2]};
  const auto splatSource = [](mlir::Value value) -> mlir::Value {
    if (auto splat = value.getDefiningOp<mlir::triton::SplatOp>()) return splat.getSrc();
    return {};
  };
  std::vector<int64_t> widest;
  int64_t widestElements = 0;
  for (const bool includeSplats : {false, true}) {
    for (const mlir::Value& value : operands) {
      const auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
      if (type && (includeSplats || !splatSource(value)) && type.getNumElements() > widestElements) {
        widestElements = type.getNumElements();
        widest.assign(type.getShape().begin(), type.getShape().end());
      }
    }
    if (widestElements > 0) break;
  }
  if (widestElements > 0) {
    for (mlir::Value& value : operands) {
      const auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
      if (!type) {
        value = lane.builder->create<mlir::triton::SplatOp>(lane.loc, tokenTensor(widest, value.getType()), value);
      } else if (type.getShape() != llvm::ArrayRef<int64_t>(widest)) {
        if (const mlir::Value scalar = splatSource(value)) {
          value = lane.builder->create<mlir::triton::SplatOp>(lane.loc, tokenTensor(widest, scalar.getType()), scalar);
          continue;
        }
        if (type.getNumElements() != 1) {
          const std::string message = "TritonKernelExprLane: SELECT operands span different lane spaces: mask " +
                                      operandShapeText(args.operands[0]) + ", true " +
                                      operandShapeText(args.operands[1]) + ", false " +
                                      operandShapeText(args.operands[2]);
          THROW_EXCEPTION(message.c_str());
        }
        value = broadcastToShape(lane, value, widest);
      }
    }
  }
  // The arms are held in ONE form (Emitter::select): the lane selects between
  // them and converts neither. Two integer arms of different widths are one
  // plan type -- a position is INT64, held in this lane's index width
  // (positionBits) -- so they widen to the wider, the rule every statement of
  // this lane applies (widenIntegerOperands). Any other pair of arms is a
  // program that built them in different forms, named here with both types and
  // the form the program states (TensorTokenArgs::type) for them.
  widenIntegerOperands(lane, {&operands[1], &operands[2]});
  const mlir::Type trueArm = getElementType(operands[1]);
  const mlir::Type falseArm = getElementType(operands[2]);
  const bool stated = args.type != DataType::UNKNOWN;
  if (trueArm != falseArm ||
      (stated && !kernelspec::exprValueHoldsType(kernelspec::kspecValueType(operands[1]), args.type))) {
    const std::string message = "TritonKernelExprLane: SELECT arms hold " + operandElementText(operands[1]) + " and " +
                                operandElementText(operands[2]) +
                                (stated ? ", but the program states them as " + DataTypeUtils::asString(args.type)
                                        : "; a SELECT's arms are one form");
    THROW_EXCEPTION(message.c_str());
  }
  return {lane.builder->create<mlir::arith::SelectOp>(lane.loc, operands[0], operands[1], operands[2])};
}


std::vector<mlir::Value> tokenPositions(TritonExprLane& lane, const TritonTokenArgs& args) {
  const std::vector<int64_t> target = tokenShape(args.shape);
  // Held per position: the point plus the element that position holds.
  if (args.perPosition)
    return {atPresentedShape(lane, lane.add(affinePoint(lane, args), presentedElement(lane, args)), args)};
  return {alongLastAxis(lane, chunkPositions(lane, args, target.back()), target)};
}

// The sd::DataType `value`'s own (signless) mlir::Type holds: the
// TensorLaneTable::declareValueType registration, the LOOP/WHEN carry-type
// rule's (KernelTemplates.h's TensorLaneTable::apply/carryTypedBody) one
// lane-generic read of a carried slot's declared or produced type. Every
// carried index/count this family's templates build (round counters,
// accumulators) is declared signed, so the integer case always resolves
// through the signed element DataType (kspecIntegralDataType's `isSigned`
// convention), matching Vulkan's analogous vulkanTensorValueType.
DataType tritonTensorValueType(const TritonExprLane&, const mlir::Value& value) {
  const DataType asFloat = kernelspec::kspecFloatDataType(value.getType());
  if (asFloat != DataType::UNKNOWN) return asFloat;
  return kernelspec::kspecIntegralDataType(value, /*isSigned=*/true);
}

// scf.for / scf.if result types are committed from the carried operands, and
// scf.yield must match them exactly or MLIR's own verifier fails with no
// diagnosable reason. The central carry-type rule has already put each round
// result at its slot's presentation (tritonPresentCarried), so a type that
// still differs here is a defect in that step, reported with both types.
void tritonRequireCarriedType(const mlir::Value& value, mlir::Type declared, const char* who) {
  if (value.getType() != declared) tritonThrowCarriedType(who, value.getType(), declared);
}

// The one scalar every lane of `value` holds, when the value is uniform by
// construction -- the proof the SIMT lanes carry as SimtValue::uniform
// (SimtTokens.h), read here from how the Triton value was built: a scalar; a
// tt.splat of one; a splat dense constant; a tt.broadcast / tt.expand_dims /
// tt.reshape of such a value; or an integer cast of one (the ExtSI / ExtUI /
// TruncI castTo, positionIn and positionWidth emit), re-applied to the scalar
// (folded, so a constant stays a constant). Null for every other value: nothing
// is inferred from a value's contents.
mlir::Value tritonUniformScalar(TritonExprLane& lane, mlir::Value value) {
  if (!mlir::isa<mlir::RankedTensorType>(value.getType())) return value;
  mlir::Operation* producer = value.getDefiningOp();
  if (producer == nullptr) return {};
  if (auto splat = mlir::dyn_cast<mlir::triton::SplatOp>(producer)) return splat.getSrc();
  if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(producer)) {
    const auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue());
    if (!dense || !dense.isSplat()) return {};
    return lane.builder->create<mlir::arith::ConstantOp>(lane.loc, dense.getSplatValue<mlir::TypedAttr>());
  }
  if (auto broadcast = mlir::dyn_cast<mlir::triton::BroadcastOp>(producer))
    return tritonUniformScalar(lane, broadcast.getSrc());
  if (auto expand = mlir::dyn_cast<mlir::triton::ExpandDimsOp>(producer))
    return tritonUniformScalar(lane, expand.getSrc());
  if (auto reshape = mlir::dyn_cast<mlir::triton::ReshapeOp>(producer))
    return tritonUniformScalar(lane, reshape.getSrc());
  if (mlir::isa<mlir::arith::ExtSIOp, mlir::arith::ExtUIOp, mlir::arith::TruncIOp>(producer)) {
    const mlir::Value source = tritonUniformScalar(lane, producer->getOperand(0));
    if (!source) return {};
    const mlir::Type element = getElementType(value);
    if (mlir::isa<mlir::arith::ExtSIOp>(producer))
      return lane.builder->createOrFold<mlir::arith::ExtSIOp>(lane.loc, element, source);
    if (mlir::isa<mlir::arith::ExtUIOp>(producer))
      return lane.builder->createOrFold<mlir::arith::ExtUIOp>(lane.loc, element, source);
    return lane.builder->createOrFold<mlir::arith::TruncIOp>(lane.loc, element, source);
  }
  return {};
}

// ADR-0194: a LOOP's run-time trip count as the scalar upper bound of its
// scf.for, at the kernel's position width. The count is one value every
// program holds -- a scalar, or a tensor of exactly one element (every axis
// extent 1), whose axes are reduced away; reducing one element is exact. A
// count held per presented position (ADR-0162 holds a one-element token at the
// index's lanes) is one value too when every lane provably holds the same
// scalar (tritonUniformScalar: a SHAPE_TABLE word read at its constant
// position, tritonTableWord, and the integer casts NARROW applies to it). Any
// other wider value is not one uniform trip count: the body may exchange
// across the program, which a per-lane count would put in divergent control
// flow.
mlir::Value runtimeTripCount(TritonExprLane& lane, mlir::Value rounds) {
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location loc = lane.loc;
  if (!getElementType(rounds).isInteger() || getElementType(rounds).getIntOrFloatBitWidth() == 1)
    THROW_EXCEPTION("TritonKernelExprLane: a run-time LOOP trip count must be an integer value");
  if (auto type = mlir::dyn_cast<mlir::RankedTensorType>(rounds.getType())) {
    if (type.getNumElements() != 1) {
      const mlir::Value uniform = tritonUniformScalar(lane, rounds);
      if (!uniform)
        THROW_EXCEPTION("TritonKernelExprLane: a run-time LOOP trip count must be one uniform value, not a tile");
      return positionWidth(lane, uniform);
    }
    if (type.getRank() == 0)
      rounds = b.create<mlir::triton::ReshapeOp>(loc, tokenTensor({1}, type.getElementType()), rounds,
                                                 /*allowReorder=*/false);
    while (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(rounds.getType())) {
      const mlir::Type element = tensor.getElementType();
      auto only = b.create<mlir::triton::ReduceOp>(loc, mlir::ValueRange{rounds}, tensor.getRank() - 1);
      auto* combine = b.createBlock(&only.getCombineOp(), {}, {element, element}, {loc, loc});
      b.setInsertionPointToStart(combine);
      b.create<mlir::triton::ReduceReturnOp>(
          loc, mlir::ValueRange{b.create<mlir::arith::MaxSIOp>(loc, combine->getArgument(0), combine->getArgument(1))});
      b.setInsertionPointAfter(only);
      rounds = only->getResult(0);
    }
  }
  return positionWidth(lane, rounds);
}

// An scf.for over the position-width rounds carrying the operands: `bound`
// rounds, or (ADR-0194) the run-time count args.rounds carries. With nothing
// carried the loop's body already ends in its own scf.yield.
std::vector<mlir::Value> tokenLoop(TritonExprLane& lane, const TritonTokenArgs& args) {
  if (args.rounds.size() > 1) THROW_EXCEPTION("TritonKernelExprLane: a LOOP takes at most one run-time trip count");
  const mlir::Value upper =
      args.rounds.empty() ? constantPosition(lane, args.bound) : runtimeTripCount(lane, args.rounds.front());
  auto loop = lane.builder->create<mlir::scf::ForOp>(lane.loc, constantPosition(lane, 0), upper,
                                              constantPosition(lane, 1), mlir::ValueRange(args.operands));
  // ADR 0122 (Pipelined K loop for narrow projections): identical mechanism
  // to TritonIRBuilder_kernels.cpp's emitNativeOrderedPv -- the TTGIR
  // pipeline only schedules asynchronous copies for a loop that requests
  // stages (module default is 1, unpipelined). A caller leaves
  // pipelineStages at its default (0) for every LOOP this template builds
  // outside a CONTRACT program's K-loop, so this is a no-op for them.
  int effectiveStages = args.pipelineStages;
#ifdef SD_HAS_KERNEL_TUNING_REGISTRY
  if (effectiveStages >= 2 && kernelspec::hasActiveKernelTunings()) {
    kernelspec::KernelTuningQuery tq;
    tq.backend = "triton";
    const kernelspec::DeviceProfile* activeDev = kernelspec::activeAdmissionDevice();
    if (activeDev != nullptr) {
      tq.deviceName = !activeDev->acceleratorName.empty() ? activeDev->acceleratorName : activeDev->deviceId;
    }
    const kernelspec::ResolvedKernelTuning tr = kernelspec::resolveKernelTuning(tq);
    if (tr.matched && tr.config.numStages >= 1) {
      effectiveStages = tr.config.numStages;
    }
  }
#endif
  if (effectiveStages >= 2) loop->setAttr("tt.num_stages", lane.builder->getI32IntegerAttr(effectiveStages));
  if (args.operands.empty())
    lane.builder->setInsertionPoint(loop.getBody()->getTerminator());
  else
    lane.builder->setInsertionPointToStart(loop.getBody());
  const auto iterArgs = loop.getRegionIterArgs();
  const std::vector<mlir::Value> carriedIn(iterArgs.begin(), iterArgs.end());
  std::vector<mlir::Value> next = args.body(carriedIn, loop.getInductionVar());
  if (!args.operands.empty()) {
    // The iter_args' types were committed from args.operands when the
    // scf.for was built, above; scf.yield must match them exactly or MLIR's
    // own verifier fails with no diagnosable reason (ADR-0141 carry-type
    // rule). The central rule already required each slot's element type and
    // put each result at its slot's presentation (tritonPresentCarried).
    if (next.size() == carriedIn.size())
      for (size_t i = 0; i < next.size(); ++i)
        tritonRequireCarriedType(next[i], carriedIn[i].getType(), "TritonKernelExprLane: a LOOP body");
    lane.builder->create<mlir::scf::YieldOp>(lane.loc, next);
  } else if (!next.empty())
    THROW_EXCEPTION("TritonKernelExprLane: a LOOP with nothing carried yielded values");
  lane.builder->setInsertionPointAfter(loop);
  return std::vector<mlir::Value>(loop.getResults().begin(), loop.getResults().end());
}

// A PER_LANE WHEN's condition: an i1 lane tensor, each lane its own predicate
// (a scalar or rank-0 boolean is the one-lane tensor [1]).
mlir::Value perLaneCondition(TritonExprLane& lane, mlir::Value holds) {
  mlir::OpBuilder& b = *lane.builder;
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(holds.getType());
  const mlir::Type element = type ? type.getElementType() : holds.getType();
  if (!element.isInteger(1))
    THROW_EXCEPTION("TritonKernelExprLane: a PER_LANE WHEN condition is not a boolean lane tensor");
  if (!type) return b.create<mlir::triton::SplatOp>(lane.loc, tokenTensor({1}, element), holds);
  if (type.getRank() == 0)
    return b.create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor({1}, element), holds, /*allowReorder=*/false);
  return holds;
}

// `predicate` over `like`'s lanes: the same lanes, or a one-lane predicate
// broadcast to them. Any other pairing has no per-lane meaning.
mlir::Value predicateOver(TritonExprLane& lane, mlir::Value predicate, mlir::RankedTensorType like) {
  const auto type = tensorOf(predicate);
  if (type.getShape() == like.getShape()) return predicate;
  if (type.getNumElements() != 1)
    THROW_EXCEPTION("TritonKernelExprLane: a PER_LANE WHEN predicate spans other lanes than the values it guards");
  return broadcastToShape(lane, predicate, like.getShape());
}

// PER_LANE: no branch at all. Every lane runs the body; the predicate joins
// the region mask every tritonAccess load/store takes (masked tl.load /
// tl.store), and each carried value is tl.where(predicate, body, carried).
std::vector<mlir::Value> perLaneRegion(TritonExprLane& lane, mlir::Value predicate,
                                       const std::vector<mlir::Value>& carried, const TritonTokenArgs::Body& body) {
  mlir::OpBuilder& b = *lane.builder;
  const mlir::Location loc = lane.loc;
  struct MaskScope {
    TritonExprLane& lane;
    mlir::Value saved;
    ~MaskScope() { lane.mask = saved; }
  } scope{lane, lane.mask};
  if (!scope.saved) {
    lane.mask = predicate;
  } else {
    // The enclosing region's live lanes and the predicate, over the wider of
    // the two lane spaces (a one-lane side broadcasts; predicateOver rejects
    // any other pairing).
    const auto region = tensorOf(scope.saved);
    const auto own = tensorOf(predicate);
    mlir::Value left = scope.saved;
    mlir::Value right = predicate;
    if (region.getNumElements() == 1 && own.getNumElements() != 1)
      left = predicateOver(lane, scope.saved, own);
    else
      right = predicateOver(lane, predicate, region);
    lane.mask = b.create<mlir::arith::AndIOp>(loc, left, right);
  }
  std::vector<mlir::Value> next = body(carried, predicate);
  if (next.size() != carried.size())
    THROW_EXCEPTION("TritonKernelExprLane: a PER_LANE WHEN body carried another count of values");
  std::vector<mlir::Value> result;
  for (size_t i = 0; i < next.size(); ++i) {
    tritonRequireCarriedType(next[i], carried[i].getType(), "TritonKernelExprLane: a PER_LANE WHEN body");
    mlir::Value guard;
    if (const auto values = mlir::dyn_cast<mlir::RankedTensorType>(carried[i].getType())) {
      guard = predicateOver(lane, predicate, values);
    } else if (tensorOf(predicate).getNumElements() == 1) {
      // A scalar carried value is one lane: its one-lane predicate's i1.
      guard = rowUniformCondition(lane, predicate);
    } else {
      THROW_EXCEPTION("TritonKernelExprLane: a PER_LANE WHEN carries a scalar across a multi-lane predicate");
    }
    result.push_back(b.create<mlir::arith::SelectOp>(loc, guard, next[i], carried[i]));
  }
  return result;
}

// WHEN: the shared lowering (kernelspec::lowerWhen). ROW_UNIFORM: an scf.if
// over the condition reduced to its scalar; the body's values when it holds,
// the carried operands otherwise. PER_LANE: perLaneRegion above.
std::vector<mlir::Value> tokenWhen(TritonExprLane& lane, const TritonTokenArgs& args) {
  kernelspec::WhenPrimitives<mlir::Value> when;
  when.rowUniform = [&](const mlir::Value& c) { return rowUniformCondition(lane, c); };
  when.perLane = [&](const mlir::Value& c) { return perLaneCondition(lane, c); };
  when.branch = [&](const mlir::Value& holds, const std::vector<mlir::Value>& carried,
                    const TritonTokenArgs::Body& body, kernelspec::PredicateScope scope) -> std::vector<mlir::Value> {
    if (scope == kernelspec::PredicateScope::PER_LANE) return perLaneRegion(lane, holds, carried, body);
    mlir::OpBuilder& b = *lane.builder;
    const mlir::Location loc = lane.loc;
    if (carried.empty()) {
      // The result-less form ends each region in its own scf.yield.
      auto branch = b.create<mlir::scf::IfOp>(loc, holds, /*withElseRegion=*/false);
      b.setInsertionPoint(branch.thenBlock()->getTerminator());
      if (!body(carried, args.operands[0]).empty()) {
        THROW_EXCEPTION("TritonKernelExprLane: a WHEN body with nothing carried yielded values");
        return {};
      }
      b.setInsertionPointAfter(branch);
      return {};
    }
    std::vector<mlir::Type> types;
    for (const mlir::Value& value : carried) types.push_back(value.getType());
    auto branch = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange(types), holds, /*withElseRegion=*/true);
    b.setInsertionPointToStart(&branch.getThenRegion().front());
    std::vector<mlir::Value> next = body(carried, args.operands[0]);
    // The then-region's result types were committed from `carried` above;
    // scf.yield must match them exactly or MLIR's own verifier fails with no
    // diagnosable reason (ADR-0141 carry-type rule). The central rule already
    // required each slot's element type and put each result at its slot's
    // presentation (tritonPresentCarried).
    if (next.size() == types.size())
      for (size_t i = 0; i < next.size(); ++i)
        tritonRequireCarriedType(next[i], types[i], "TritonKernelExprLane: a ROW_UNIFORM WHEN body");
    b.create<mlir::scf::YieldOp>(loc, next);
    b.setInsertionPointToStart(&branch.getElseRegion().front());
    b.create<mlir::scf::YieldOp>(loc, carried);
    b.setInsertionPointAfter(branch);
    return std::vector<mlir::Value>(branch.getResults().begin(), branch.getResults().end());
  };
  return kernelspec::lowerWhen(args, lane.predicateRegions, when);
}

// PRECEDES: operands[0] < operands[1], both position tensors (POSITIONS).
std::vector<mlir::Value> tokenPrecedes(TritonExprLane& lane, const TritonTokenArgs& args) {
  return {lane.builder->create<mlir::arith::CmpIOp>(lane.loc, mlir::arith::CmpIPredicate::slt, args.operands[0],
                                                     args.operands[1])};
}

// An integer constant shaped like the index `like`: a scalar for a scalar
// index, a splat over its tensor otherwise.
mlir::Value indexConstantLike(TritonExprLane& lane, mlir::Value like, LongType constant) {
  const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(like.getType());
  const unsigned bits = (tensor ? tensor.getElementType() : like.getType()).getIntOrFloatBitWidth();
  mlir::Value scalar = lane.builder->create<mlir::arith::ConstantIntOp>(lane.loc, constant, bits);
  if (!tensor) return scalar;
  return lane.builder->create<mlir::triton::SplatOp>(lane.loc, tensor, scalar);
}

// The shared position decomposition (kernelspec::KernelExprPosition) of the
// integer index `value` (scalar or tensor), in its own integer type: the
// value itself when at the index, otherwise sum ((value / divisor) % extent)
// * scale.
mlir::Value foldPosition(TritonExprLane& lane, mlir::Value value, const kernelspec::KernelExprPosition& position) {
  if (position.atIndex) return value;
  mlir::Value folded = indexConstantLike(lane, value, 0);
  for (const kernelspec::KernelExprPositionTerm& term : position.terms) {
    mlir::Value coord = value;
    if (term.divisor != 1)
      coord = lane.builder->create<mlir::arith::DivUIOp>(lane.loc, coord, indexConstantLike(lane, value, term.divisor));
    coord = lane.builder->create<mlir::arith::RemUIOp>(lane.loc, coord, indexConstantLike(lane, value, term.extent));
    if (term.scale != 1)
      coord = lane.builder->create<mlir::arith::MulIOp>(lane.loc, coord, indexConstantLike(lane, value, term.scale));
    folded = lane.builder->create<mlir::arith::AddIOp>(lane.loc, folded, coord);
  }
  return folded;
}

// A position-space integer (an OUTPUT_COORD fold, or an OUTPUT_EXTENT constant splatted like one) in the type the typed
// plan holds the node in (`held`, the statement's args.held). It keeps its own (position-space) shape; only its element
// type changes. lane.compute's shape is the value space's, which a positional lane's index need not share. Under an
// integral row the plan holds a position at INT64 (typeExprWalk's position pass), so the coordinate is the integer of
// that width -- zero-extended from foldPosition's `index` type, positions are never negative -- never truncated into a
// narrower compute first (an INT8 row's coordinate 300 is 300, as native's INT64 is); an integer held type the plan
// does not state falls back to the compute element. UIToFP into the compute type under float compute.
mlir::Value coordinateAsCompute(TritonExprLane& lane, mlir::Value coord, DataType held) {
  const auto coordType = mlir::cast<mlir::RankedTensorType>(coord.getType());
  if (lane.integral) {
    const bool heldInteger = held != DataType::UNKNOWN && kernelspec::elementTypeInfo(held).isInteger();
    const mlir::Type element =
        heldInteger ? mlir::Type(lane.builder->getIntegerType(kernelspec::elementTypeInfo(held).valueBits))
                    : lane.compute.getElementType();
    const auto result = mlir::RankedTensorType::get(coordType.getShape(), element, coordType.getEncoding());
    if (coord.getType() == result) return coord;
    const unsigned coordBits = mlir::getElementTypeOrSelf(coord.getType()).getIntOrFloatBitWidth();
    const unsigned resultBits = element.getIntOrFloatBitWidth();
    if (coordBits < resultBits) return lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, result, coord);
    if (coordBits > resultBits) return lane.builder->create<mlir::arith::TruncIOp>(lane.loc, result, coord);
    return coord;
  }
  const auto result = mlir::RankedTensorType::get(coordType.getShape(), lane.compute.getElementType(),
                                                  coordType.getEncoding());
  return lane.builder->create<mlir::arith::UIToFPOp>(lane.loc, result, coord);
}

// ExprOp::OUTPUT_COORD: the destination element's own coordinate along output axis `args.node.index`,
// built as a one-term KernelExprPosition (divisor = product of lane.kernel.outputs[0].shape's extents
// after the axis, extent = that axis's own size, scale = 1 -- so foldPosition's sum has exactly one
// unscaled term) over foldPosition, the same shared decomposition tokenRead/tokenOffset below already
// use for a positional READ (ADR-0134). `lane.index` is widened to a tensor exactly as kexprPositionWord
// does above. Converted to the compute type: UIToFP under float compute, a plain int cast under an
// integral row (both already the row's own compute element type's width after foldPosition, which
// operates in `index`'s own integer type -- an explicit width cast only when that differs).
// A negative `index` counts from the end (kernelspec::exprOutputCoordAxis, against this stage's own
// output shape), so outputCoord(-1) reads the last axis at any rank.
mlir::Value kexprOutputCoord(TritonExprLane& lane, const TritonExprArgs& args) {
  const std::vector<LongType>& outputShape = kernelspec::stageOutputShape(lane.kernel, lane.stage);
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, outputShape.size());
  if (axis < 0) THROW_EXCEPTION("TritonKernelExprLane: OUTPUT_COORD axis is out of the output's own rank");
  kernelspec::KernelExprPosition position;
  LongType divisor = 1;
  for (size_t d = static_cast<size_t>(axis) + 1; d < outputShape.size(); ++d) divisor *= outputShape[d];
  position.terms.push_back({divisor, outputShape[static_cast<size_t>(axis)], 1});

  mlir::Value index = lane.index;
  if (!mlir::isa<mlir::RankedTensorType>(index.getType()))
    index = lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, mlir::RankedTensorType::get(lane.compute.getShape(), index.getType(), lane.compute.getEncoding()),
        index);
  return coordinateAsCompute(lane, foldPosition(lane, index, position), args.held);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` under the same stage output shape
// kexprOutputCoord unravels `lane.index` against (kernelspec::kspecOutputAxisExtent, which resolves a negative
// index from the end through exprOutputCoordAxis and throws on one outside the shape). The shape is frozen
// when the kernel is built, so the value is one integer constant splatted to the same position-space shape a
// coordinate has (indexConstantLike over the index widened exactly as kexprOutputCoord widens it), then taken
// into the compute type by the one conversion OUTPUT_COORD uses.
mlir::Value kexprOutputExtent(TritonExprLane& lane, const TritonExprArgs& args) {
  const std::vector<LongType>& outputShape = kernelspec::stageOutputShape(lane.kernel, lane.stage);
  const LongType extent = kernelspec::kspecOutputAxisExtent(outputShape, static_cast<int>(args.node.index));
  mlir::Value index = lane.index;
  if (!mlir::isa<mlir::RankedTensorType>(index.getType()))
    index = lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, mlir::RankedTensorType::get(lane.compute.getShape(), index.getType(), lane.compute.getEncoding()),
        index);
  return coordinateAsCompute(lane, indexConstantLike(lane, index, extent), args.held);
}

// ExprOp::SCALAR_INTEGRAL: runtime integral scalar `args.node.index` of the call (KernelExpr.h), read from the open
// kernel's SHAPE_TABLE argument words (ADR-0194, ruling 4551550c: read once by bindSlot via readKernelShapeTable into
// shapeTable.arguments; R2: memberArguments[activeRangeMember()]). Sign-extended when the table stores INT32 (values
// such as tri's k may be negative), never zero-extended through coordinateAsCompute, and held as exact INT64 (args.held)
// under every walk; consumers convert it via emitNodePolicy.
mlir::Value kexprScalarIntegral(TritonExprLane& lane, const TritonExprArgs& args) {
  const int member = kernelspec::activeRangeMember();
  const auto& spans = lane.shapeTable.memberArguments;
  if (member < 0 || static_cast<size_t>(member) >= spans.size() || args.node.index < 0)
    THROW_EXCEPTION("TritonKernelExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const auto& span = spans[static_cast<size_t>(member)];
  const size_t word = kernelspec::integralScalarArgumentWord(span, args.node.index);
  if (word >= span.end || word >= lane.shapeTable.arguments.size())
    THROW_EXCEPTION("TritonKernelExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  mlir::Value scalar = lane.shapeTable.arguments[word];
  const unsigned dstBits =
      args.held != DataType::UNKNOWN && kernelspec::elementTypeInfo(args.held).isInteger()
          ? static_cast<unsigned>(kernelspec::elementTypeInfo(args.held).valueBits)
          : 64u;
  const mlir::Type element = lane.builder->getIntegerType(dstBits);
  const unsigned srcBits = mlir::getElementTypeOrSelf(scalar.getType()).getIntOrFloatBitWidth();
  if (srcBits < dstBits)
    scalar = lane.builder->create<mlir::arith::ExtSIOp>(lane.loc, element, scalar);
  else if (srcBits > dstBits)
    scalar = lane.builder->create<mlir::arith::TruncIOp>(lane.loc, element, scalar);
  return lane.builder->create<mlir::triton::SplatOp>(
      lane.loc, mlir::RankedTensorType::get(lane.compute.getShape(), element, lane.compute.getEncoding()), scalar);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's foldStep binds
// lane.reduceFoldPosition for the duration of this pass's step .map() call, to the same e.positions()
// Value indexKeep's own index-pair fold already consumes for ARGMAX/ARGMIN on this lane. That Value is
// i<positionBits> (32 unless the kernel needs 64-bit indexing), while the position carrier is always
// INT64 (ADR-0154; kexprConstant renders its tagged sentinel/threshold at i64), so a narrower position
// widens here -- zero-extended, positions are never negative, as chunkPositions widens them.
mlir::Value kexprReduceOrdinal(TritonExprLane& lane, const TritonExprArgs&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("TritonKernelExprLane: REDUCE_POSITION reached outside a REDUCE pass's own step");
  const mlir::Value position = *lane.reduceFoldPosition;
  if (mlir::getElementTypeOrSelf(position.getType()).getIntOrFloatBitWidth() == 64) return position;
  const mlir::Type wide = lane.builder->getIntegerType(64);
  const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(position.getType());
  const mlir::Type type =
      tensor ? mlir::Type(mlir::RankedTensorType::get(tensor.getShape(), wide, tensor.getEncoding())) : wide;
  return lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, type, position);
}

// ExprOp::INPUT_GATHER: reads input `args.gatherInput` at the coordinates `args.gatherCoords` already
// gives (one already-emitted value per axis of that input, in that input's own real axis order --
// ExprGraph::gatherInfo's contract). Delegates directly to this lane's own loadTensor (section (g)'s
// computed-coordinate load, already shared with the tensor-level WIDEN/NARROW/... statements). Index and
// Value share mlir::Value here, but a coordinate is computed in the row's compute type (OUTPUT_COORD is
// UIToFP under float compute): a floating coordinate converts to the position integer first, the same
// truncation NVRTC's C conversion and the CPU lane's asIndex give, since address arithmetic is integral.
// Returns the element in its stored type: the walk converts it (KernelExprEmitter.h's ExprGatherSources).
mlir::Value kexprInputGather(TritonExprLane& lane, const TritonExprArgs& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("TritonKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  std::vector<mlir::Value> coords;
  coords.reserve(args.gatherCoords->size());
  for (mlir::Value coord : *args.gatherCoords) {
    if (mlir::isa<mlir::FloatType>(getElementType(coord))) {
      const mlir::Type position = lane.builder->getIntegerType(lane.positionBits);
      const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(coord.getType());
      const mlir::Type type = tensor ? mlir::Type(mlir::RankedTensorType::get(tensor.getShape(), position,
                                                                             tensor.getEncoding()))
                                     : position;
      coord = lane.builder->create<mlir::arith::FPToSIOp>(lane.loc, type, coord);
    }
    coords.push_back(coord);
  }
  return lane.loadTensor(args.gatherInput, coords);
}

// The bound loader of `stream` (RowDispatch.h section 5 (h)); every READ /
// TAKE / CHUNK reaches its operand only through it.
const std::function<mlir::Value(mlir::Value, char)>& streamLoader(const TritonExprLane& lane, int stream,
                                                                   const char* statement) {
  const size_t at = static_cast<size_t>(stream);
  if (stream < 0 || at >= lane.streams.size() || !lane.streams[at]) {
    const std::string message = std::string("TritonKernelExprLane: ") + statement + " of stream " +
                                std::to_string(stream) + " with no bound stream loader";
    THROW_EXCEPTION(message.c_str());
  }
  return lane.streams[at];
}

// READ: stream i's element, in its storage, at the flat position (in the
// stream's `order` linearization) the plan's scales give the current index.
std::vector<mlir::Value> tokenRead(TritonExprLane& lane, const TritonTokenArgs& args) {
  if (!lane.positional()) {
    const std::string message =
        "TritonKernelExprLane: READ of stream " + std::to_string(args.stream) + " outside any position";
    THROW_EXCEPTION(message.c_str());
  }
  const auto& load = streamLoader(lane, args.stream, "READ");
  return {load(foldPosition(lane, lane.index, kernelspec::kernelExprPosition(args.shape, args.scales)), args.order)};
}

// The representation of a row index and a run index in a Triton tile is a
// launch primitive. Their composition into a MAP CHUNK is simtReadChunk's,
// not a Triton addressing program. READ remains the same strided primitive
// a positional MAP uses, with no held-at-another-index SSA substitution.
struct TritonMapChunkPrimitives {
  using Idx = mlir::Value;
  using Reg = mlir::Value;
  TritonExprLane& lane;
  std::vector<int64_t> target;

  Idx tile(Idx value, bool row = false) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (!type) return lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, tokenTensor(target, value.getType()), value);
    if (shapeIs(value, target)) return value;
    if (row && static_cast<size_t>(type.getRank()) < target.size()) {
      std::vector<int64_t> lifted(type.getShape().begin(), type.getShape().end());
      lifted.resize(target.size(), 1);
      value = lane.builder->create<mlir::triton::ReshapeOp>(
          lane.loc, tokenTensor(lifted, type.getElementType()), value, false);
    }
    return lane.builder->create<mlir::triton::BroadcastOp>(
        lane.loc, tokenTensor(target, type.getElementType()), value);
  }
  unsigned indexBits() const { return lane.positionBits; }
  Idx indexTile(Idx value, bool row = false) {
    value = tile(value, row);
    const auto type = tokenTensor(target, lane.builder->getIntegerType(indexBits()));
    if (value.getType() == type) return value;
    return castTo(*lane.builder, lane.loc, value, type.getElementType(), TritonCastSignedness{true, true});
  }
  Idx constantIdx(int64_t value) {
    return indexTile(lane.builder->create<mlir::arith::ConstantIntOp>(lane.loc, value, indexBits()));
  }
  Idx addIdx(Idx a, Idx b) {
    return lane.builder->create<mlir::arith::AddIOp>(lane.loc, indexTile(a), indexTile(b));
  }
  Idx mulIdx(Idx a, int64_t b) {
    return lane.builder->create<mlir::arith::MulIOp>(lane.loc, indexTile(a), constantIdx(b));
  }
  Idx laneId() {
    const auto type = tokenTensor({target.back()}, lane.builder->getI32Type());
    const Idx range = lane.builder->create<mlir::triton::MakeRangeOp>(
        lane.loc, type, 0, static_cast<int32_t>(target.back()));
    return indexTile(alongLastAxis(lane, range, target));
  }
  Idx sliceIdx() {
    if (!lane.index) {
      THROW_EXCEPTION("TritonKernelExprLane: MAP CHUNK has no bound slice index");
      return {};
    }
    return indexTile(lane.index, true);
  }
  Reg readAt(int stream, Idx index, const std::vector<int64_t>& space,
             const std::vector<int64_t>& scales, char order) {
    TritonExprLane at = lane;
    at.index = index;
    if (lane.mask) at.mask = tile(lane.mask, true);
    TritonTokenArgs read;
    read.stream = stream;
    read.shape = space;
    read.scales = scales;
    read.order = order;
    return tokenRead(at, read).front();
  }
};

std::vector<mlir::Value> tokenChunk(TritonExprLane& lane, const TritonTokenArgs& args) {
  const std::vector<int64_t> target = tokenShape(args.shape);
  if (args.read.present()) {
    TritonMapChunkPrimitives p{lane, target};
    return {kernelspec::simtReadChunk(p, args.operands, args.scales, args.bound, target.back(), args.stream,
                                      args.read)};
  }
  // The fold's positions along the stream ('c'), through its bound loader.
  const auto& load = streamLoader(lane, args.stream, "CHUNK");
  mlir::Value chunk = load(chunkPositions(lane, args, target.back()), 'c');
  // A chunk held per presented position (a SERIAL_FMA K round) loads one
  // element per lane, at the index's lanes.
  if (shapeIs(chunk, target) || heldAtPresentation(lane, chunk, args)) return {chunk};
  const auto loaded = tensorOf(chunk);
  // A one-element operand addresses no axis: every clamped position of the
  // chunk is its one element.
  if (loaded.getNumElements() == 1) return {broadcastToShape(lane, chunk, target)};
  int64_t elements = 1;
  for (int64_t extent : target) elements *= extent;
  if (loaded.getNumElements() != elements) {
    THROW_EXCEPTION("TritonKernelExprLane: CHUNK loaded another number of elements than its tile");
    return {};
  }
  return {lane.builder->create<mlir::triton::ReshapeOp>(lane.loc, tokenTensor(target, loaded.getElementType()), chunk,
                                                        /*allowReorder=*/false)};
}

// `position`, non-negative positions (a scalar or a tensor), in the integer
// type `like`.
mlir::Value positionIn(TritonExprLane& lane, mlir::Value position, mlir::Type like) {
  if (getElementType(position) == like) return position;
  return castTo(*lane.builder, lane.loc, position, like, TritonCastSignedness{true, true});
}

// OFFSET: the position the scales give each lane's index, plus the bound, in
// the integral compute type.
std::vector<mlir::Value> tokenOffset(TritonExprLane& lane, const TritonTokenArgs& args) {
  if (!lane.positional() || !lane.integral) {
    THROW_EXCEPTION("TritonKernelExprLane: OFFSET outside a positional integral lane");
    return {};
  }
  mlir::Value position = foldPosition(lane, lane.index, kernelspec::kernelExprPosition(args.shape, args.scales));
  if (args.bound != 0)
    position = lane.builder->create<mlir::arith::AddIOp>(lane.loc, position, indexConstantLike(lane, position, args.bound));
  return {positionIn(lane, position, lane.compute.getElementType())};
}

// TAKE: stream i's element at the C-order position operands[0] (in range, as
// the program guarantees), through the stream's bound loader, in the stream's
// storage type -- a 16-bit float is the f16 / bf16 value, the form NARROW, a
// CHUNK, a READ and a gather of that storage hold.
std::vector<mlir::Value> tokenTake(TritonExprLane& lane, const TritonTokenArgs& args) {
  const auto& load = streamLoader(lane, args.stream, "TAKE");
  mlir::Value position = args.operands[0];
  const auto positions = mlir::dyn_cast<mlir::RankedTensorType>(position.getType());
  const mlir::Type held = positions ? positions.getElementType() : position.getType();
  if (held.getIntOrFloatBitWidth() != lane.positionBits)
    position = positionIn(lane, position, lane.builder->getIntegerType(lane.positionBits));
  return {load(position, 'c')};
}

// [M, K] x [K, N] -- or [N, K], K last, when the right axis is -1 -- through
// tt.dot into a zero f32 accumulator. tt.dot multiplies in one operand type, so
// the reading the admitted tuple declares (args.contract.inputPrecision, set by
// RowDispatch's permittedContractReading) decides the tiles' type: one 16-bit storage both
// operands hold is read in it exactly; a RIGHT_STORAGE tuple rounds the left
// tile to the right's 16-bit storage; every other tuple reads both tiles in
// f32, IEEE (exact) or TF32 where the tuple declares TF32. Nothing is read
// more coarsely than the tuple says, and no environment is consulted here.
std::vector<mlir::Value> tokenContract(TritonExprLane& lane, const TritonTokenArgs& args) {
  // A dot pairs every K lane of a tile: it is a row collective, never part of
  // a PER_LANE masked region whose off lanes hold no loaded value.
  lane.predicateRegions.requireRowUniform("Triton", "CONTRACT (tt.dot)");
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -1 && args.axes[1] != -2)) {
    THROW_EXCEPTION("TritonKernelExprLane: CONTRACT over axes other than the left's last and the right's last two");
    return {};
  }
  mlir::Value left = args.operands[0];
  mlir::Value right = args.operands[1];
  if (tensorOf(left).getRank() != 2 || tensorOf(right).getRank() != 2) {
    THROW_EXCEPTION("TritonKernelExprLane: CONTRACT of operands other than two tiles");
    return {};
  }
  if (args.axes[1] == -1)
    right = lane.builder->create<mlir::triton::TransOp>(lane.loc, right, lane.builder->getDenseI32ArrayAttr({1, 0}));
  const std::vector<int64_t> target = tokenShape(args.shape);
  const llvm::ArrayRef<int64_t> l = tensorOf(left).getShape();
  const llvm::ArrayRef<int64_t> r = tensorOf(right).getShape();
  if (target.size() != 2 || l[0] != target[0] || r[1] != target[1] || l[1] != r[0]) {
    THROW_EXCEPTION("TritonKernelExprLane: CONTRACT of tiles whose shapes do not compose to the result");
    return {};
  }
  const mlir::Type f32 = lane.builder->getF32Type();
  const kernelspec::ContractSignature& tuple = args.contract;
  if (args.type != DataType::UNKNOWN && args.type != tuple.right) {
    THROW_EXCEPTION("TritonKernelExprLane: CONTRACT right storage disagrees with its admitted tuple");
    return {};
  }
  // An INT32-accumulator tuple (INT8 x INT8, the only integer tuple listed):
  // both tiles arrive held in the i32 lane, every value an exact INT8 (the
  // operands' own i8 storage, or a u8 input after its zero-point shift), so
  // truncating them to i8 is exact; tt.dot then accumulates the i8 x i8
  // products into a zero i32 accumulator, which is exact for any K the i32
  // range holds.
  if (tuple.accumulator == DataType::INT32) {
    if (tuple.left != DataType::INT8 || tuple.right != DataType::INT8 ||
        tuple.inputPrecision != kernelspec::ContractInputPrecision::EXACT) {
      THROW_EXCEPTION("TritonKernelExprLane: CONTRACT of an INT32-accumulator tuple other than an exact INT8 x INT8 dot");
      return {};
    }
    const mlir::Type i32 = lane.builder->getI32Type();
    const auto heldInI32 = [&](mlir::Value tile) { return tensorOf(tile).getElementType() == i32; };
    if (!heldInI32(left) || !heldInI32(right)) {
      THROW_EXCEPTION("TritonKernelExprLane: CONTRACT of an INT32-accumulator tuple's tiles not held in the i32 lane");
      return {};
    }
    const auto toI8 = [&](mlir::Value tile) -> mlir::Value {
      return lane.builder->create<mlir::arith::TruncIOp>(
          lane.loc, tokenTensor(tensorOf(tile).getShape().vec(), lane.builder->getI8Type()), tile);
    };
    const auto resultType = tokenTensor(target, i32);
    auto zero = lane.builder->create<mlir::arith::ConstantOp>(lane.loc, i32, lane.builder->getIntegerAttr(i32, 0));
    auto accumulator = lane.builder->create<mlir::triton::SplatOp>(lane.loc, resultType, zero);
    return {lane.builder->create<mlir::triton::DotOp>(lane.loc, resultType, toI8(left), toI8(right), accumulator,
                                                      mlir::triton::InputPrecision::IEEE,
                                                      /*maxNumImpreciseAcc=*/0)};
  }
  // A DOUBLE-accumulator tuple holds both tiles in the f64 lane (every listed
  // storage widens to f64 exactly) and dots them IEEE into a zero f64
  // accumulator; every other tuple holds them in the f32 lane.
  const bool f64Tiles = tuple.accumulator == DataType::DOUBLE;
  const auto heldInLane = [&](mlir::Value tile) {
    const mlir::Type element = tensorOf(tile).getElementType();
    return f64Tiles ? element.isF64() : element.isF32();
  };
  if (!heldInLane(left) || !heldInLane(right)) {
    THROW_EXCEPTION(f64Tiles ? "TritonKernelExprLane: CONTRACT of a DOUBLE-accumulator tuple's tiles not held in the f64 lane"
                             : "TritonKernelExprLane: CONTRACT of tiles not held in the f32 lane");
    return {};
  }
  // The tile type and dot precision the admitted tuple's reading declares.
  // `args.type` (checked against the tuple above) is the right operand's
  // storage as its stream holds it, UNKNOWN when the invocation streams no
  // typed right operand.
  if (f64Tiles) {
    if (tuple.inputPrecision != kernelspec::ContractInputPrecision::EXACT) {
      THROW_EXCEPTION("TritonKernelExprLane: CONTRACT of a DOUBLE-accumulator tuple read other than exactly");
      return {};
    }
    const mlir::Type f64 = lane.builder->getF64Type();
    const auto resultType = tokenTensor(target, f64);
    auto zero = lane.builder->create<mlir::arith::ConstantOp>(lane.loc, f64, lane.builder->getFloatAttr(f64, 0.0));
    auto accumulator = lane.builder->create<mlir::triton::SplatOp>(lane.loc, resultType, zero);
    return {lane.builder->create<mlir::triton::DotOp>(lane.loc, resultType, left, right, accumulator,
                                                      mlir::triton::InputPrecision::IEEE,
                                                      /*maxNumImpreciseAcc=*/0)};
  }
  const bool rightHalf = tuple.right == DataType::HALF || tuple.right == DataType::BFLOAT16;
  DataType tileType = DataType::FLOAT32;
  auto precision = mlir::triton::InputPrecision::IEEE;
  switch (tuple.inputPrecision) {
    case kernelspec::ContractInputPrecision::EXACT:
      // Both operands hold one 16-bit storage, streamed as that storage:
      // narrowing the f32-held tiles back to it is exact.
      if (rightHalf && args.type == tuple.right && tuple.left == tuple.right &&
          tuple.leftQuant == kernelspec::QuantFormat::NONE && tuple.rightQuant == kernelspec::QuantFormat::NONE)
        tileType = tuple.right;
      break;
    case kernelspec::ContractInputPrecision::TF32:
      precision = mlir::triton::InputPrecision::TF32;
      break;
    case kernelspec::ContractInputPrecision::RIGHT_STORAGE:
      // contractSignatureDefect guarantees a 16-bit right storage.
      tileType = tuple.right;
      break;
  }
  if (tileType != DataType::FLOAT32) {
    // left/right were confirmed f32 above (THROW otherwise). Float <-> float.
    const mlir::FloatType product = kernelspec::kspecFloatElementType(*lane.builder, tileType);
    left = castTo(*lane.builder, lane.loc, left, product, TritonCastSignedness::none());
    right = castTo(*lane.builder, lane.loc, right, product, TritonCastSignedness::none());
  }
  const auto resultType = tokenTensor(target, f32);
  auto zero = lane.builder->create<mlir::arith::ConstantOp>(lane.loc, f32, lane.builder->getFloatAttr(f32, 0.0));
  auto accumulator = lane.builder->create<mlir::triton::SplatOp>(lane.loc, resultType, zero);
  return {lane.builder->create<mlir::triton::DotOp>(lane.loc, resultType, left, right, accumulator, precision,
                                                    /*maxNumImpreciseAcc=*/0)};
}

// ── The section-5 lane interface (kernelspec/RowDispatch.h) ────────────────
// Everything below is driven by the central dispatcher. The lane translates
// coordinates, loads, stores and schedule regions into TTIR; it never
// chooses what to emit.

// A compute type the lane holds in an integer register: BOOL and every
// integer of the central element table.
bool integralComputeType(DataType type) {
  const kernelspec::ElementTypeInfo info = kernelspec::elementTypeInfo(type);
  return info.isBool() || info.isInteger();
}

// The target a device profile names (its deviceId's prefix, as
// registerTritonDeviceProfiles writes it, or TritonCpuGraphBackend's own
// registration for "cpu:"). The unrestricted profile withholds nothing, so
// it is the target with every primitive.
TritonGpuTarget tritonTargetOf(const kernelspec::DeviceProfile& device) {
  if (device.unrestricted()) return TritonGpuTarget::NVIDIA;
  const std::string& id = device.deviceId;
  if (id.rfind("cuda:", 0) == 0) return TritonGpuTarget::NVIDIA;
  if (id.rfind("hip:", 0) == 0) return TritonGpuTarget::AMD;
  if (id.rfind("xpu:", 0) == 0) return TritonGpuTarget::INTEL;
  if (id.rfind("cpu:", 0) == 0) return TritonGpuTarget::CPU;
  return TritonGpuTarget::UNKNOWN;
}

std::string TritonExprLane::bindTypes(const kernelspec::LaneTypes& types) {
  const kernelspec::DeviceProfile& device = types.device;
  const bool integralTypes = integralComputeType(types.compute);
  // A storage-only binding (LaneTypes::storageOnly) carries typed values
  // unchanged: no arithmetic and no conversion runs in the region, so `compute`
  // only names the carried value type. The central dispatch binds a body-less
  // movement's rest state this way (dispatchLaneTypes: concat, pad, reshape,
  // ...) and exempts it from the narrow-compute rule (bindLaneTypes), which is
  // about arithmetic. HALF / BFLOAT16 are held here as their own f16 / bf16
  // element and FLOAT8 / FLOAT8_E5M2 as their i8 byte code (the storage elements
  // Triton already loads and stores: kspecElementType asStorage), so the
  // binding is taken instead of refused by the arithmetic rule below. The
  // carried type is never computed in: any arithmetic over it was widened to
  // FLOAT32 by the central binding before it reached this lane.
  const bool carriedNarrowFloat = types.storageOnly && !integralTypes &&
                                  kernelspec::elementTypeInfo(types.compute).isNarrowFloat();
  if (!integralTypes && !carriedNarrowFloat && types.compute != DataType::FLOAT32 &&
      types.compute != DataType::DOUBLE)
    return "Triton computes in FLOAT32, DOUBLE or an integer type, not " + DataTypeUtils::asString(types.compute);
  const DataType stored = types.storage == DataType::UNKNOWN ? types.compute : types.storage;
  if (!kernelspec::elementTypeInfo(stored).known()) return "Triton holds no " + DataTypeUtils::asString(stored) + " storage";
  // FP64/INT64/STORAGE16 capability for compute and storage and the device's
  // float environment are asked by the central binding every lane passes
  // (RowDispatch.h's bindLaneTypes -> laneTypesRejection, ADR-0154) before
  // this bindTypes runs.

  integral = integralTypes;
  computeSigned = !unsignedStorage(types.compute);
  // BOOL's compute width is its 1-bit truth value, not its 8-bit storage byte
  // (ElementTypeTable.h's IntegralHolding, ADR-0154) -- the integral branch
  // reads that one rule instead of special-casing BOOL locally; the float
  // branch (FLOAT32/DOUBLE) keeps the element's own storage width, which
  // IntegralHolding does not describe (bits == 0 for a non-integer, non-BOOL
  // type).
  boundType = types.compute;
  ambientWidth = integral ? types.integralHolding(/*oneBitTruth=*/true).bits
                          : static_cast<int>(types.computeInfo().storageBits);
  storageBits = static_cast<int>(kernelspec::elementTypeInfo(stored).storageBits);
  storageType = stored;
  storageIsCompute = stored == types.compute;
  scalars = types.scalars;
  target = tritonTargetOf(device);
  libdevice = target == TritonGpuTarget::NVIDIA || target == TritonGpuTarget::CPU;
  separatelyRounded = TritonTargetDispatch::supportsSeparatelyRoundedArithmetic(target);
  if (builder == nullptr) return "";

  mlir::Type element;
  if (types.compute == DataType::BOOL)
    element = builder->getI1Type();
  else if (integral)
    element = builder->getIntegerType(static_cast<unsigned>(ambientWidth));
  else if (carriedNarrowFloat)
    element = kernelspec::kspecElementType(*builder, types.compute, /*asStorage=*/true);
  else
    element = types.compute == DataType::DOUBLE ? mlir::Type(builder->getF64Type()) : mlir::Type(builder->getF32Type());
  const std::vector<int64_t> lanes =
      compute ? std::vector<int64_t>(compute.getShape().begin(), compute.getShape().end()) : std::vector<int64_t>{1};
  compute = mlir::RankedTensorType::get(lanes, element);
  predicate = mlir::RankedTensorType::get(lanes, builder->getI1Type());
  storage = kernelspec::kspecElementType(*builder, stored, /*asStorage=*/true);
  return "";
}

void TritonExprLane::bind(const kernelspec::ExprGraph& g, std::vector<mlir::Value> values) {
  graph = &g;
  inputTotal = static_cast<int>(values.size());
  inputs = std::move(values);
  if (builder == nullptr || inputs.empty() || !inputs[0]) return;
  mlir::RankedTensorType widest;
  for (const mlir::Value& value : inputs) {
    if (!value) continue;
    const auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (type && (!widest || type.getNumElements() > widest.getNumElements())) widest = type;
  }
  // Every value a graph walk produces is a tensor shaped like `compute`
  // (kexprConstant splats into it). All-scalar inputs -- row-uniform indices
  // bridged in by LaneIndexBridge -- are one lane, never a stale prior shape.
  if (!widest) widest = mlir::RankedTensorType::get({1}, inputs[0].getType());
  for (mlir::Value& value : inputs) {
    if (!value) continue;
    const auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (!type) {
      value = builder->create<mlir::triton::SplatOp>(
          loc, mlir::RankedTensorType::get(widest.getShape(), value.getType(), widest.getEncoding()), value);
    } else if (type.getShape() != widest.getShape() && type.getNumElements() == 1) {
      value = broadcastToShape(*this, value, widest.getShape());
    }
  }
  compute = mlir::RankedTensorType::get(widest.getShape(), compute.getElementType(), widest.getEncoding());
  predicate = mlir::RankedTensorType::get(widest.getShape(), builder->getI1Type(), widest.getEncoding());
}

// `value`, an integer scalar or tensor, at the kernel's position width.
mlir::Value positionWidth(const TritonExprLane& lane, mlir::Value value) {
  const unsigned bits = getElementType(value).getIntOrFloatBitWidth();
  if (bits == lane.positionBits) return value;
  const mlir::Type wide = lane.builder->getIntegerType(lane.positionBits);
  const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  const mlir::Type type =
      tensor ? mlir::Type(mlir::RankedTensorType::get(tensor.getShape(), wide, tensor.getEncoding())) : wide;
  if (bits == 1) return lane.builder->create<mlir::arith::ExtUIOp>(lane.loc, type, value);
  if (bits < lane.positionBits) return lane.builder->create<mlir::arith::ExtSIOp>(lane.loc, type, value);
  return lane.builder->create<mlir::arith::TruncIOp>(lane.loc, type, value);
}

std::pair<mlir::Value, mlir::Value> unifyIndices(const TritonExprLane& lane, mlir::Value a, mlir::Value b) {
  return unifyShapes(lane, positionWidth(lane, a), positionWidth(lane, b));
}

TritonExprLane::Index TritonExprLane::row() { return rowIndex; }

TritonExprLane::Index TritonExprLane::tileOffsets(size_t axis) {
  if (axis >= tileAxisOffsets.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: tile offsets read outside a tiled stage's axes (axis 2 exists only for a "
                    "blocked space)");
  }
  return tileAxisOffsets[axis];
}

TritonExprLane::Index TritonExprLane::constant(LongType value) const {
  return builder->create<mlir::arith::ConstantIntOp>(loc, value, positionBits);
}

TritonExprLane::Index TritonExprLane::add(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::AddIOp>(loc, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::subtract(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::SubIOp>(loc, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::multiply(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::MulIOp>(loc, operands.first, operands.second);
}

// Coordinates are LongType arithmetic natively: signed division and
// remainder, so an offset below zero rounds the way native does.
TritonExprLane::Index TritonExprLane::divide(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::DivSIOp>(loc, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::remainder(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::RemSIOp>(loc, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::less(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::lessEqual(Index a, Index b) const {
  const auto operands = unifyIndices(*this, a, b);
  return builder->create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sle, operands.first, operands.second);
}

// AND/OR of two predicates (always i1, scalar or tensor, e.g. less()/
// lessEqual()'s own results): shape-only unification (unifyShapes), never
// unifyIndices' position-width extension -- widening an i1 away from i1
// would make its result unusable as a later select()'s condition, which
// MLIR's arith.select requires to stay i1.
TritonExprLane::Index TritonExprLane::logicalAnd(Index a, Index b) const {
  const auto operands = unifyShapes(*this, a, b);
  return builder->create<mlir::arith::AndIOp>(loc, operands.first, operands.second);
}

TritonExprLane::Index TritonExprLane::logicalOr(Index a, Index b) const {
  const auto operands = unifyShapes(*this, a, b);
  return builder->create<mlir::arith::OrIOp>(loc, operands.first, operands.second);
}

// The row program's masked-score sentinel (OnlineSoftmaxTemplates.h
// softmaxMaskedScore): a splatted -inf of the lane's CURRENT compute
// element type, the same ConstantOp + SplatOp pair kexprConstant above uses
// for an ordinary float literal, just without a caller-supplied value.
TritonExprLane::Index TritonExprLane::negativeInfinity() const {
  const mlir::Type element = compute.getElementType();
  auto scalar = builder->create<mlir::arith::ConstantOp>(
      loc, element, builder->getFloatAttr(element, -std::numeric_limits<double>::infinity()));
  return builder->create<mlir::triton::SplatOp>(loc, compute, scalar);
}

TritonExprLane::Index TritonExprLane::select(Index condition, Index a, Index b) const {
  // arith.select's condition must be genuine i1 (scalar or tensor-of-i1) --
  // `condition` here is routinely a multiply-of-less 0/1 INTEGER chain
  // (coordinatesInside's pattern; PagedKvAppendTemplates.h's hasPageEntry),
  // never real i1 unless the caller already compared it. Coerce a non-i1
  // condition with an explicit != 0 compare first, reusing unifyIndices to
  // match its width/shape to a zero -- the same contract CpuKernelExprLane::
  // select and SpirvSimtLane::select keep for exactly this reason.
  if (!mlir::getElementTypeOrSelf(condition.getType()).isInteger(1)) {
    const auto zeroed = unifyIndices(*this, condition, constant(0));
    condition = builder->create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, zeroed.first, zeroed.second);
  }
  auto operands = unifyIndices(*this, a, b);
  if (mlir::isa<mlir::RankedTensorType>(condition.getType())) {
    const auto lanes = unifyShapes(*this, condition, operands.first);
    condition = lanes.first;
    operands.first = lanes.second;
    operands.second = unifyShapes(*this, condition, operands.second).second;
  }
  return builder->create<mlir::arith::SelectOp>(loc, condition, operands.first, operands.second);
}

// Where `coords` lands in an argument: the element offset through its own
// strides (kernelspec::stridedElementOffset, RowDispatch.h section 5a -- the
// lane's argumentStride answers a SHAPE_TABLE-held argument from the table
// and any other from its compile-time operand.strides, whose zero axes the
// central function still skips because runtimeStrides is false for them;
// it throws on a coords/shape/strides rank mismatch instead of silently
// falling back to dense strides), and the per-axis in-range Index
// (kernelspec::coordinatesInside's operand form: the table's extents for a
// held argument, operand.shape otherwise) every load/store guards with
// instead of comparing a flat C-order index against a logical element
// count: a [2, 4] output would accept the out-of-range coordinate (0, 5)
// that way because its flat index 5 is still < 8.
struct TritonAddress {
  mlir::Value offset;
  mlir::Value inside;
};

TritonAddress tritonAddress(TritonExprLane& lane, const kernelspec::SlotOperand& operand, int argument,
                            const std::vector<mlir::Value>& coords) {
  const mlir::Value offset = kernelspec::stridedElementOffset(lane, operand, argument, coords);
  const mlir::Value inside = kernelspec::coordinatesInside(lane, operand, argument, coords);
  const auto lanes = unifyShapes(lane, offset, inside);
  return {lanes.first, lanes.second};
}

// The pointers and the live mask of one access at `address` through the
// argument pointer `base`: one lane for a row-scoped address, the address's
// own lanes otherwise; inside the operand's own shape, and inside the
// current region's live lanes when the region spans the same lanes.
struct TritonAccess {
  mlir::Value pointers;
  mlir::Value mask;
};

TritonAccess tritonAccess(TritonExprLane& lane, mlir::Value base, TritonAddress address) {
  if (!mlir::isa<mlir::RankedTensorType>(address.offset.getType())) {
    const auto one = tokenTensor({1}, address.offset.getType());
    address.offset = lane.builder->create<mlir::triton::SplatOp>(lane.loc, one, address.offset);
    address.inside = lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, tokenTensor({1}, address.inside.getType()), address.inside);
  }
  auto lanes = tensorOf(address.offset);
  // address.inside is coordinatesInside's Index (0 or 1, widened past i1 by
  // positionWidth inside lane.less's own unifyIndices): 0 < inside recovers
  // the i1 AndIOp below needs, through the lane's own Index arithmetic
  // rather than a second comparison path.
  mlir::Value live = lane.less(lane.constant(0), address.inside);
  // The region mask is beginKernel's rowMask (the presented lanes) unless a
  // PER_LANE WHEN predicate is open; the shared presentation says whether the
  // presented lanes bound this access (kernelspec::presentedLanesMaskAccesses).
  const bool regionApplies =
      lane.predicateRegions.open() || kernelspec::presentedLanesMaskAccesses(kernelspec::activeProgramPresentation());
  if (lane.mask && regionApplies) {
    const auto region = mlir::dyn_cast<mlir::RankedTensorType>(lane.mask.getType());
    if (region && region.getShape() == lanes.getShape()) {
      live = lane.builder->create<mlir::arith::AndIOp>(lane.loc, live, lane.mask);
    } else if (lane.predicateRegions.open()) {
      // Inside a PER_LANE WHEN every access takes the predicate: a one-lane
      // predicate covers every lane of the access, and a one-lane published
      // address (tokenBroadcast's publish keeps a row-uniform [1] address
      // unexpanded) pairs with every lane of the predicate; any other lane
      // space has no defined pairing with the predicate's lanes, so it is
      // rejected rather than dropped.
      if (region && region.getNumElements() == 1) {
        live = lane.builder->create<mlir::arith::AndIOp>(lane.loc, live,
                                                         broadcastToShape(lane, lane.mask, lanes.getShape()));
      } else if (region && lanes.getNumElements() == 1) {
        address.offset = broadcastToShape(lane, address.offset, region.getShape());
        live = lane.builder->create<mlir::arith::AndIOp>(lane.loc,
                                                         broadcastToShape(lane, live, region.getShape()), lane.mask);
        lanes = tensorOf(address.offset);
      } else {
        THROW_EXCEPTION("TritonKernelExprLane: a PER_LANE WHEN access spans other lanes than its predicate");
      }
    }
  }
  const auto pointerTensor = mlir::RankedTensorType::get(lanes.getShape(), base.getType(), lanes.getEncoding());
  mlir::Value pointers = lane.builder->create<mlir::triton::SplatOp>(lane.loc, pointerTensor, base);
  pointers = lane.builder->create<mlir::triton::AddPtrOp>(lane.loc, pointerTensor, pointers, address.offset);
  return {pointers, live};
}

mlir::Value tritonLoad(TritonExprLane& lane, mlir::Value base, const TritonAddress& address) {
  const TritonAccess access = tritonAccess(lane, base, address);
  return lane.builder->create<mlir::triton::LoadOp>(lane.loc, access.pointers, access.mask, mlir::Value(),
                                                    mlir::triton::CacheModifier::NONE,
                                                    mlir::triton::EvictionPolicy::NORMAL, /*isVolatile=*/false);
}

// ADR-0194: one word of the kernel's SHAPE_TABLE (DispatchKernel::
// shapeTableInput). readKernelShapeTable reads it at compile-time word
// positions inside the table's static length, so a word is one
// program-uniform scalar: a scalar tt.load with no lane mask. The extents and
// strides it yields stay scalar Index values -- the same kind as the
// compile-time constants they replace, which tritonAccess / tritonStore key
// their row-scoped (scalar-offset) handling on; a [1]-tensor word would turn a
// held operand's every offset into a tensor. A word position that is not a
// constant inside the table is rejected, never loaded unmasked.
//
// A program that TAKEs a word as a token (a [1] position tensor: ScatterIndex-
// Templates' segment row program reads its slice, segment count and row count
// this way, Emitter::loopRuntime's trip count) gets the token's own shape back.
// Held per presented position (ADR-0162), that token is a tile at the index's
// lanes whose every lane holds the same constant word position: it is the same
// one program-uniform word, read on the scalar path below and splatted to the
// coordinate's lanes, so every lane -- a masked-off one too -- holds the word
// (the masked gather left masked-off lanes undefined, and a LOOP trip count
// built from them could not be proven uniform, runtimeTripCount). A tensor
// coordinate not provably one constant takes the table's ordinary masked
// gather, its lanes guarded by coordinatesInside against the table's static
// length exactly like any other operand read.
mlir::Value tritonTableWord(TritonExprLane& lane, mlir::Value base, const kernelspec::SlotOperand& operand,
                            int argument, const std::vector<mlir::Value>& coords) {
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION("TritonKernelExprLane: a shape-table word read at coordinates of another rank than the table's");
  std::vector<mlir::Value> words = coords;
  mlir::RankedTensorType lanes;
  for (size_t d = 0; d < coords.size(); ++d) {
    const auto tile = mlir::dyn_cast<mlir::RankedTensorType>(coords[d].getType());
    if (!tile) continue;
    const mlir::Value uniform = tritonUniformScalar(lane, coords[d]);
    if (!uniform || !mlir::getConstantIntValue(uniform).has_value())
      return tritonLoad(lane, base, tritonAddress(lane, operand, argument, coords));
    words[d] = uniform;
    lanes = tile;
  }
  for (size_t d = 0; d < words.size(); ++d) {
    const std::optional<int64_t> word = mlir::getConstantIntValue(words[d]);
    if (!word.has_value() || mlir::isa<mlir::RankedTensorType>(words[d].getType()))
      THROW_EXCEPTION("TritonKernelExprLane: a shape-table word read at a position that is not a compile-time scalar");
    if (*word < 0 || *word >= operand.shape[d])
      THROW_EXCEPTION("TritonKernelExprLane: a shape-table word read past the table's static length");
  }
  const mlir::Value offset = kernelspec::stridedElementOffset(lane, operand, argument, words);
  const mlir::Value pointer = lane.builder->create<mlir::triton::AddPtrOp>(lane.loc, base.getType(), base, offset);
  const mlir::Value loaded = lane.builder->create<mlir::triton::LoadOp>(
      lane.loc, pointer, mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL, /*isVolatile=*/false);
  if (!lanes) return loaded;
  return lane.builder->create<mlir::triton::SplatOp>(
      lane.loc, mlir::RankedTensorType::get(lanes.getShape(), loaded.getType(), lanes.getEncoding()), loaded);
}

// The value, already in the argument's storage, stored at `address`. A
// 16-bit float is held as the f16 / bf16 it was narrowed to, which is the
// pointee; a computed BOOL is i1, which converts exactly to the pointee here.
void tritonStore(TritonExprLane& lane, mlir::Value base, TritonAddress address,
                 mlir::Value value) {
  // A one-element output's address drops every (size-1) axis, while a
  // positions stage holds the value at its index's lanes: every lane addresses
  // that element, and the region mask keeps only the in-range position.
  if (!mlir::isa<mlir::RankedTensorType>(address.offset.getType()) && lane.positional()) {
    const auto lanes = mlir::dyn_cast<mlir::RankedTensorType>(lane.index.getType());
    const auto held = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (lanes && held && held.getShape() == lanes.getShape()) {
      const auto spread = [&](mlir::Value scalar) -> mlir::Value {
        return lane.builder->create<mlir::triton::SplatOp>(
            lane.loc, mlir::RankedTensorType::get(lanes.getShape(), scalar.getType(), lanes.getEncoding()), scalar);
      };
      address.offset = spread(address.offset);
      address.inside = spread(address.inside);
    }
  }
  const TritonAccess access = tritonAccess(lane, base, address);
  const auto lanes = tensorOf(access.pointers);
  if (!mlir::isa<mlir::RankedTensorType>(value.getType())) {
    value = lane.builder->create<mlir::triton::SplatOp>(
        lane.loc, mlir::RankedTensorType::get(lanes.getShape(), value.getType(), lanes.getEncoding()), value);
  } else if (tensorOf(value).getShape() != lanes.getShape()) {
    if (tensorOf(value).getNumElements() != 1) {
      THROW_EXCEPTION("TritonKernelExprLane: a stored value spans other lanes than its address");
    }
    value = broadcastToShape(lane, value, lanes.getShape());
  }
  const mlir::Type pointee = mlir::cast<mlir::triton::PointerType>(base.getType()).getPointeeType();
  if (getElementType(value) != pointee)
    value = castTo(*lane.builder, lane.loc, value, pointee, TritonCastSignedness{true, true});
  lane.builder->create<mlir::triton::StoreOp>(lane.loc, access.pointers, value, access.mask,
                                              mlir::triton::CacheModifier::NONE, mlir::triton::EvictionPolicy::NORMAL);
}

// The kernel symbol: the driver's prefix and the member row names, reduced
// to an identifier.
std::string tritonKernelSymbol(const std::string& prefix, const std::string& name) {
  std::string symbol = prefix.empty() ? std::string("dsp_triton") : prefix;
  symbol += '_';
  symbol += name;
  for (char& c : symbol)
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') c = '_';
  return symbol;
}

std::string TritonExprLane::beginKernel(const kernelspec::DispatchKernel& opened, const kernelspec::KernelStage& opening,
                                        const std::vector<kernelspec::KernelScratch>& scratch) {
  if (builder == nullptr) return "the Triton admission lane opens no kernel";
  auto unheld = [&](DataType type) -> std::string {
    if (kernelspec::kspecElementType(*builder, type, /*asStorage=*/true)) return "";
    return "Triton holds no " + DataTypeUtils::asString(type) + " argument";
  };
  for (const kernelspec::SlotOperand& operand : opened.inputs)
    if (std::string reason = unheld(operand.type); !reason.empty()) return reason;
  for (const kernelspec::SlotOperand& operand : opened.outputs)
    if (std::string reason = unheld(operand.type); !reason.empty()) return reason;
  stageScratch.clear();
  for (int at : opening.scratch) {
    if (at < 0 || static_cast<size_t>(at) >= scratch.size()) return "the stage binds a scratch the program does not have";
    if (std::string reason = unheld(scratch[static_cast<size_t>(at)].type); !reason.empty()) return reason;
    stageScratch.push_back(scratch[static_cast<size_t>(at)]);
  }

  kernel = opened;
  stage = opening;
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  // The shared geometry (ADR-0162): the presented tile, the row groups, the
  // launched grid and the invocations per program are all StageGeometry
  // facts; this lane only converts the invocations to warps.
  geometry = kernelspec::stageGeometry(stage.rows, stage.lanes, scheduleLimits(), stage.tiledSpace);
  if (geometry.presentedShape.size() != (geometry.tiled() ? 2u : 1u))
    return "the Triton lane presents a rank-" + std::to_string(geometry.presentedShape.size()) +
           " program tile outside a tiled stage";
  // ADR-0194 section 5: a tiled stage's positions are its tiled space's, which
  // KernelStage::rowExtents does not describe.
  if (!opening.rowExtents.empty() && geometry.tiled())
    return "a tiled stage counts its positions from its tiled space, which SHAPE_TABLE rowExtents do not describe";
  numWarps = static_cast<int>(std::max<int64_t>(1, geometry.invocations / kTritonWarpInvocations));
  // The one index-width rule (kernelspec/IndexWidth.h): the maximum lane index
  // the launched grid forms (launchedPositions - 1) and the live row count
  // compared against it (stage.rows), every operand's exact strided reach from
  // its view-adjusted pointer (negative strides included), and every bound scratch.
  const LongType maxIndexOrCount =
      std::max<LongType>(stage.rows, geometry.launchedPositions() > 0 ? geometry.launchedPositions() - 1 : 0);
  std::string unaddressable;
  wideIndex = kernelspec::dispatchKernelNeeds64BitIndex(kernel, maxIndexOrCount, stageScratch, unaddressable);
  if (!unaddressable.empty()) return unaddressable;
  positionBits = wideIndex ? 64 : 32;

  kernelName = tritonKernelSymbol(kernelPrefix, kernel.name);
  module = mlir::ModuleOp::create(loc);
  builder->setInsertionPointToEnd(module.getBody());
  const mlir::Type tableType = mlir::triton::PointerType::get(builder->getI64Type(), 1);
  const mlir::Type countType = builder->getIntegerType(positionBits);
  auto function = builder->create<mlir::triton::FuncOp>(loc, kernelName, builder->getFunctionType({tableType, countType}, {}));
  function.setPublic();
  mlir::Block* entry = function.addEntryBlock();
  builder->setInsertionPointToStart(entry);
  argumentTable = entry->getArgument(0);

  mlir::Value program =
      builder->create<mlir::triton::GetProgramIdOp>(loc, builder->getI32Type(), mlir::triton::ProgramIDDim::X);
  if (positionBits == 64) program = builder->create<mlir::arith::ExtUIOp>(loc, builder->getI64Type(), program);

  mlir::Value group = program;
  deferredRowBound = !stage.rowExtents.empty();
  programId = program;
  insideGridStrideLoop = !deferredRowBound && geometry.gridStrides();
  if (insideGridStrideLoop) {
    // Program-uniform walk over the row groups past the portable grid,
    // mirroring Vulkan's VulkanSimtLane workgroup-uniform loop
    // (VulkanOpLowerings.cpp, ctx_.schedule.gridStrides()): both lanes
    // grid-stride a too-wide stage from the same kernelspec::StageSchedule
    // instead of rejecting it outright (ADR-0141). endKernel() restores
    // afterGridStrideLoop before emitting the kernel's ReturnOp, so the
    // return sits outside this loop's region.
    auto loop = builder->create<mlir::scf::ForOp>(loc, program, constant(geometry.rowGroups), constant(geometry.gridX));
    afterGridStrideLoop = builder->saveInsertionPoint();
    builder->setInsertionPoint(loop.getBody()->getTerminator());
    group = loop.getInductionVar();
  }

  if (deferredRowBound) {
    tileAxisOffsets.clear();
    rowIndex = mlir::Value();
    rowMask = mlir::Value();
  } else {
    openRowPositions(group, mlir::Value());
  }
  index = rowIndex;
  mask = rowMask;
  predicateRegions.reset();
  streams.clear();
  arguments.clear();
  return "";
}

void TritonExprLane::openRowPositions(mlir::Value group, mlir::Value liveRows) {
  tileAxisOffsets.clear();
  if (stage.lanes > 0) {
    rowIndex = group;
    rowMask = mlir::Value();
  } else if (geometry.tiled()) {
    // The program's [outer, inner] tile of the stage's tiled space
    // (StageGeometry::tileOrigin / tileStride): each axis' coordinates are
    // its origin plus an arange, a position's flat index is outer * inner
    // extent + inner, and a lane past either extent holds no position.
    // A blocked space ([blocks, outer, inner]) walks its blocks slowest: the
    // program's block contributes block * blockStride() to every position,
    // folded into the outer axis' offsets, and is read on its own as axis 2
    // (a [1] vector) by a body whose operand changes per block.
    const mlir::Type positionElement = builder->getIntegerType(positionBits);
    const std::vector<int64_t> tile = tokenShape(geometry.presentedShape);
    const bool blocked = geometry.tiledSpace.size() == 3;
    mlir::Value within = group;
    mlir::Value blockBase;
    if (blocked) {
      const mlir::Value perBlock = constant(geometry.tilesPerBlock());
      within = builder->create<mlir::arith::RemUIOp>(loc, group, perBlock);
      blockBase = builder->create<mlir::arith::MulIOp>(loc, builder->create<mlir::arith::DivUIOp>(loc, group, perBlock),
                                                       constant(geometry.blockStride()));
    }
    const mlir::Value tilesInner = constant(geometry.tiles.at(1));
    const mlir::Value tileIndex[2] = {builder->create<mlir::arith::DivUIOp>(loc, within, tilesInner),
                                      builder->create<mlir::arith::RemUIOp>(loc, within, tilesInner)};
    mlir::Value coords[2];
    mlir::Value inside[2];
    for (size_t a = 0; a < 2; ++a) {
      const auto axisType = tokenTensor({tile[a]}, positionElement);
      mlir::Value range = builder->create<mlir::triton::MakeRangeOp>(loc, tokenTensor({tile[a]}, builder->getI32Type()),
                                                                     0, static_cast<int32_t>(tile[a]));
      if (positionBits == 64) range = builder->create<mlir::arith::ExtUIOp>(loc, axisType, range);
      const mlir::Value origin = builder->create<mlir::arith::MulIOp>(loc, tileIndex[a], constant(tile[a]));
      coords[a] = builder->create<mlir::arith::AddIOp>(loc, range, builder->create<mlir::triton::SplatOp>(loc, axisType, origin));
      inside[a] = builder->create<mlir::arith::CmpIOp>(
          loc, mlir::arith::CmpIPredicate::slt, coords[a],
          builder->create<mlir::triton::SplatOp>(loc, axisType, constant(geometry.tileAxisExtent(a))));
      const mlir::Value zero = builder->create<mlir::triton::SplatOp>(loc, axisType, constant(0));
      const mlir::Value clamped = builder->create<mlir::arith::SelectOp>(loc, inside[a], coords[a], zero);
      mlir::Value offsets = builder->create<mlir::arith::MulIOp>(
          loc, clamped, builder->create<mlir::triton::SplatOp>(loc, axisType, constant(geometry.tileStride(a))));
      if (blocked && a == 0)
        offsets = builder->create<mlir::arith::AddIOp>(loc, offsets,
                                                       builder->create<mlir::triton::SplatOp>(loc, axisType, blockBase));
      tileAxisOffsets.push_back(offsets);
    }
    if (blocked)
      tileAxisOffsets.push_back(builder->create<mlir::triton::SplatOp>(loc, tokenTensor({1}, positionElement), blockBase));
    // Each axis laid along its own dimension of the [outer, inner] tile.
    const auto spread = [&](mlir::Value vector, size_t axis) {
      const mlir::Type element = tensorOf(vector).getElementType();
      std::vector<int64_t> lifted{1, 1};
      lifted[axis] = tile[axis];
      vector = builder->create<mlir::triton::ReshapeOp>(loc, tokenTensor(lifted, element), vector,
                                                        /*allowReorder=*/false);
      return builder->create<mlir::triton::BroadcastOp>(loc, tokenTensor(tile, element), vector).getResult();
    };
    const auto positionType = tokenTensor(tile, positionElement);
    const mlir::Value outer = builder->create<mlir::arith::MulIOp>(
        loc, spread(coords[0], 0),
        builder->create<mlir::triton::SplatOp>(loc, positionType, constant(geometry.tileStride(0))));
    rowIndex = builder->create<mlir::arith::AddIOp>(loc, outer, spread(coords[1], 1));
    if (blocked)
      rowIndex = builder->create<mlir::arith::AddIOp>(loc, rowIndex,
                                                      builder->create<mlir::triton::SplatOp>(loc, positionType, blockBase));
    rowMask = builder->create<mlir::arith::AndIOp>(loc, spread(inside[0], 0), spread(inside[1], 1));
  } else {
    // The program's presented positions from its geometry origin
    // (StageGeometry::origin: group * presentedElements()).
    const LongType presented = geometry.presentedElements();
    const std::vector<int64_t> presentedShape = tokenShape(geometry.presentedShape);
    const auto positionType = tokenTensor(presentedShape, builder->getIntegerType(positionBits));
    mlir::Value range = builder->create<mlir::triton::MakeRangeOp>(
        loc, tokenTensor(presentedShape, builder->getI32Type()), 0, static_cast<int32_t>(presented));
    if (positionBits == 64) range = builder->create<mlir::arith::ExtUIOp>(loc, positionType, range);
    const mlir::Value first = builder->create<mlir::arith::MulIOp>(loc, group, constant(presented));
    rowIndex = builder->create<mlir::arith::AddIOp>(loc, range, builder->create<mlir::triton::SplatOp>(loc, positionType, first));
    rowMask = builder->create<mlir::arith::CmpIOp>(
        loc, mlir::arith::CmpIPredicate::slt, rowIndex,
        builder->create<mlir::triton::SplatOp>(loc, positionType, liveRows ? liveRows : constant(stage.rows)));
  }
}

void TritonExprLane::bindSlot(const kernelspec::DispatchKernel& bound) {
  kernel = bound;
  arguments.clear();
  const size_t count = kernel.inputs.size() + kernel.outputs.size() + stageScratch.size();
  auto typeOf = [&](size_t at) -> DataType {
    if (at < kernel.inputs.size()) return kernel.inputs[at].type;
    at -= kernel.inputs.size();
    if (at < kernel.outputs.size()) return kernel.outputs[at].type;
    return stageScratch[at - kernel.outputs.size()].type;
  };
  for (size_t at = 0; at < count; ++at) {
    const mlir::Value slot = builder->create<mlir::arith::ConstantIntOp>(loc, static_cast<int64_t>(at), 64);
    const mlir::Value entry = builder->create<mlir::triton::AddPtrOp>(loc, argumentTable.getType(), argumentTable, slot);
    const mlir::Value raw = builder->create<mlir::triton::LoadOp>(loc, entry, mlir::triton::CacheModifier::NONE,
                                                                  mlir::triton::EvictionPolicy::NORMAL,
                                                                  /*isVolatile=*/false);
    const mlir::Type pointer = mlir::triton::PointerType::get(kernelspec::kspecElementType(*builder, typeOf(at), /*asStorage=*/true), 1);
    arguments.push_back(builder->create<mlir::triton::IntToPtrOp>(loc, pointer, raw));
  }
  // ADR-0194: the SHAPE_TABLE's records, read with none held (so the table's
  // own words address through its static shape) once the argument pointers
  // exist. The shared emitters call bindSlot once per kernel, straight after
  // beginKernel and before any token (RowDispatchTemplates.h), so every later
  // use of the records is downstream of these loads.
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  kernelspec::KernelShapeTable<Index> table = kernelspec::readKernelShapeTable(*this, kernel);
  shapeTable = std::move(table);
  if (!deferredRowBound) return;
  // ADR-0194 section 5: the stage counts its rows as a value of the call
  // (stageRowCount over the records just read), so its row-group count is a
  // value too: always the program-uniform walk, from this program over
  // ceil(rows / rowsPerGroup) groups by the launched grid's own width
  // (tt.get_num_programs), as SpirvSimtLane walks its workgroups.
  // rowsPerGroup depends on the stage's lanes and the lane's limits only
  // (StageSchedule.h), never on its rows; dispatchStages proved the live
  // product equals stage.rows, which sized the launch and the index width.
  deferredRowBound = false;
  const mlir::Value liveRows = positionWidth(*this, kernelspec::stageRowCount(*this, stage));
  const mlir::Value rowGroups = builder->create<mlir::arith::DivUIOp>(
      loc, builder->create<mlir::arith::AddIOp>(loc, liveRows, constant(geometry.rowsPerGroup - 1)),
      constant(geometry.rowsPerGroup));
  mlir::Value programs =
      builder->create<mlir::triton::GetNumProgramsOp>(loc, builder->getI32Type(), mlir::triton::ProgramIDDim::X);
  if (positionBits == 64) programs = builder->create<mlir::arith::ExtUIOp>(loc, builder->getI64Type(), programs);
  auto loop = builder->create<mlir::scf::ForOp>(loc, programId, rowGroups, programs);
  afterGridStrideLoop = builder->saveInsertionPoint();
  builder->setInsertionPoint(loop.getBody()->getTerminator());
  insideGridStrideLoop = true;
  openRowPositions(loop.getInductionVar(), liveRows);
  index = rowIndex;
  mask = rowMask;
}

mlir::Value TritonExprLane::loadTensor(int input, const std::vector<Index>& coords) {
  if (input < 0 || static_cast<size_t>(input) >= kernel.inputs.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: loadTensor of an input the kernel does not take");
  }
  const kernelspec::SlotOperand& operand = kernel.inputs[static_cast<size_t>(input)];
  if (input == kernel.shapeTableInput)
    return tritonTableWord(*this, arguments.at(static_cast<size_t>(input)), operand, input, coords);
  return tritonLoad(*this, arguments.at(static_cast<size_t>(input)),
                    tritonAddress(*this, operand, input, coords));
}

bool TritonExprLane::runtimeExtents(int argument) const { return shapeTable.holds(argument); }

bool TritonExprLane::runtimeStrides(int argument) const { return shapeTable.holds(argument); }

TritonExprLane::Index TritonExprLane::argumentExtent(int argument, int axis) {
  if (!shapeTable.holds(argument))
    THROW_EXCEPTION("TritonKernelExprLane: argumentExtent of an argument the kernel's shape table does not hold");
  const auto& extents = shapeTable.extents.at(static_cast<size_t>(argument));
  if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
    THROW_EXCEPTION("TritonKernelExprLane: argumentExtent axis out of range");
  return extents[static_cast<size_t>(axis)];
}

TritonExprLane::Index TritonExprLane::argumentStride(int argument, int axis) {
  if (shapeTable.holds(argument)) {
    const auto& strides = shapeTable.strides.at(static_cast<size_t>(argument));
    if (axis < 0 || static_cast<size_t>(axis) >= strides.size())
      THROW_EXCEPTION("TritonKernelExprLane: argumentStride axis out of range");
    return strides[static_cast<size_t>(axis)];
  }
  const size_t inputs = kernel.inputs.size();
  if (argument < 0 || static_cast<size_t>(argument) >= inputs + kernel.outputs.size())
    THROW_EXCEPTION("TritonKernelExprLane: argumentStride of an argument the kernel does not have");
  const kernelspec::SlotOperand& operand = static_cast<size_t>(argument) < inputs
      ? kernel.inputs[static_cast<size_t>(argument)]
      : kernel.outputs[static_cast<size_t>(argument) - inputs];
  if (axis < 0 || static_cast<size_t>(axis) >= operand.strides.size())
    THROW_EXCEPTION("TritonKernelExprLane: argumentStride axis out of range");
  return constant(operand.strides[static_cast<size_t>(axis)]);
}

void TritonExprLane::storeTensor(int output, const std::vector<Index>& coords, const mlir::Value& value) {
  if (output < 0 || static_cast<size_t>(output) >= kernel.outputs.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: storeTensor to an output the kernel does not publish");
  }
  const kernelspec::SlotOperand& operand = kernel.outputs[static_cast<size_t>(output)];
  const int argument = static_cast<int>(kernel.inputs.size()) + output;
  tritonStore(*this, arguments.at(kernel.inputs.size() + static_cast<size_t>(output)),
              tritonAddress(*this, operand, argument, coords), value);
}

void TritonExprLane::storeTensorSlice(int output, const std::vector<Index>& coords, int axis,
                                      const mlir::Value& ordinal, const mlir::Value& value) {
  if (output < 0 || static_cast<size_t>(output) >= kernel.outputs.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: storeTensorSlice to an output the kernel does not publish");
  }
  if (!ordinal) {
    THROW_EXCEPTION("TritonKernelExprLane: storeTensorSlice ordinal has no value");
  }
  const mlir::Type ordinalElem = getElementType(ordinal);
  if (!mlir::isa<mlir::IntegerType>(ordinalElem) || ordinalElem.isInteger(1)) {
    THROW_EXCEPTION("TritonKernelExprLane: storeTensorSlice ordinal must be an integer");
  }
  const mlir::Value sliceIndex = positionWidth(*this, ordinal);
  const std::vector<Index> fullCoords = kernelspec::spliceSliceCoordinate(
      coords, kernel.outputs[static_cast<size_t>(output)].shape.size(), axis, sliceIndex, "TritonKernelExprLane");
  storeTensor(output, fullCoords, value);
}

void TritonExprLane::storeInputTensor(int input, const std::vector<Index>& coords, const mlir::Value& value) {
  const auto& operand = kernel.inputs.at(static_cast<size_t>(input));
  tritonStore(*this, arguments.at(static_cast<size_t>(input)),
              tritonAddress(*this, operand, input, coords), value);
}

// RowDispatch.h's lane ABI (l), LaneKernelStatus (KernelLaneTables.h): the
// first-claim protocol of execution/KernelStatusRecord.h (CAS word 0 from OK
// to CLAIMED, store words 1..4, fence, exchange the code) emitted as Triton IR
// over the record bound at kernel.statusRecordInput.
//
// Every lane addresses word 0 of that record and no other element, and
// tritonAccess supplies the live mask (the presented lanes, an open PER_LANE
// WHEN), so a lane outside the region never claims. tt.atomic_cas takes no
// mask: a lane that must not claim compares word 0 against
// KERNEL_STATUS_UNCLAIMABLE, which word 0 never holds (it holds OK, CLAIMED or
// a positive code; KernelStatusRecord.h static_asserts all three), so that
// CAS fails and writes nothing. The one winner (a claiming lane whose CAS saw
// OK) stores the position and the limit as the lo/hi words of their
// sign-extended 64-bit values. It then publishes the code by a release
// exchange, which orders those stores before it as the device protocol's
// __threadfence does.
//
// The atomics run only in a program where some lane claims: the claim is
// OR-reduced to one boolean (rowUniformCondition) that opens an scf.if, so a
// call whose indices are all in range runs one reduction and no atomic.
void TritonExprLane::recordKernelStatus(const mlir::Value& refuse, int32_t code, const mlir::Value& position,
                                        const mlir::Value& limit) {
  if (code <= 0) THROW_EXCEPTION("TritonKernelExprLane: recordKernelStatus records a positive status code only");
  if (!refuse || !position || !limit)
    THROW_EXCEPTION("TritonKernelExprLane: recordKernelStatus received no refusal, position or limit");
  if (kernel.statusRecordInput < 0 || static_cast<size_t>(kernel.statusRecordInput) >= kernel.inputs.size())
    THROW_EXCEPTION("TritonKernelExprLane: recordKernelStatus in a kernel that binds no status record");
  const kernelspec::SlotOperand& record = kernel.inputs[static_cast<size_t>(kernel.statusRecordInput)];
  if (record.role != kernelspec::OperandRole::STATUS_RECORD || record.type != DataType::INT32 ||
      record.shape != std::vector<LongType>{static_cast<LongType>(KERNEL_STATUS_WORDS)})
    THROW_EXCEPTION("TritonKernelExprLane: the status record input is not an INT32 [KERNEL_STATUS_WORDS] STATUS_RECORD");
  mlir::OpBuilder& b = *builder;
  // `refuse` as i1, the way select() coerces a 0/1 integer condition.
  mlir::Value truth = refuse;
  if (!mlir::getElementTypeOrSelf(truth.getType()).isInteger(1)) {
    const auto zeroed = unifyIndices(*this, truth, constant(0));
    truth = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, zeroed.first, zeroed.second);
  }
  // Word 0 at every lane of the refusal's own lane space.
  const TritonAccess access =
      tritonAccess(*this, arguments.at(static_cast<size_t>(kernel.statusRecordInput)),
                   TritonAddress{unifyShapes(*this, constant(0), truth).first,
                                 unifyShapes(*this, constant(1), truth).first});
  const mlir::RankedTensorType lanes = tensorOf(access.pointers);
  const std::vector<int64_t> shape(lanes.getShape().begin(), lanes.getShape().end());
  auto spread = [&](mlir::Value value) -> mlir::Value {
    if (!mlir::isa<mlir::RankedTensorType>(value.getType()))
      return b.create<mlir::triton::SplatOp>(
          loc, mlir::RankedTensorType::get(shape, value.getType(), lanes.getEncoding()), value);
    return broadcastToShape(*this, value, shape);
  };
  const mlir::Value claim = b.create<mlir::arith::AndIOp>(loc, access.mask, spread(truth));
  auto branch = b.create<mlir::scf::IfOp>(loc, rowUniformCondition(*this, claim), /*withElseRegion=*/false);
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(branch.thenBlock()->getTerminator());
  const auto words = mlir::RankedTensorType::get(shape, b.getI32Type(), lanes.getEncoding());
  const auto wideWords = mlir::RankedTensorType::get(shape, b.getI64Type(), lanes.getEncoding());
  auto word = [&](int32_t value) -> mlir::Value {
    return b.create<mlir::triton::SplatOp>(loc, words, b.create<mlir::arith::ConstantIntOp>(loc, value, 32));
  };
  const mlir::Value compare =
      b.create<mlir::arith::SelectOp>(loc, claim, word(KERNEL_STATUS_OK), word(KERNEL_STATUS_UNCLAIMABLE));
  const mlir::Value previous = b.create<mlir::triton::AtomicCASOp>(
      loc, words, access.pointers, compare, word(KERNEL_STATUS_CLAIMED), mlir::triton::MemSemantic::ACQUIRE_RELEASE,
      mlir::triton::MemSyncScope::GPU);
  const mlir::Value won = b.create<mlir::arith::AndIOp>(
      loc, claim, b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, previous, word(KERNEL_STATUS_OK)));
  auto storeWord = [&](int32_t at, mlir::Value value) {
    const mlir::Value pointer = b.create<mlir::triton::AddPtrOp>(loc, lanes, access.pointers, word(at));
    b.create<mlir::triton::StoreOp>(loc, pointer, value, won, mlir::triton::CacheModifier::NONE,
                                    mlir::triton::EvictionPolicy::NORMAL);
  };
  // A position or limit as its signed 64-bit value: lo word at `at`, hi word at `at + 1`.
  auto storeWide = [&](int32_t at, mlir::Value value) {
    value = spread(value);
    const mlir::Type element = mlir::getElementTypeOrSelf(value.getType());
    if (!mlir::isa<mlir::IntegerType>(element) || element.getIntOrFloatBitWidth() > 64)
      THROW_EXCEPTION("TritonKernelExprLane: a recorded position or limit is not an integer of at most 64 bits");
    if (element.getIntOrFloatBitWidth() < 64) value = b.create<mlir::arith::ExtSIOp>(loc, wideWords, value);
    const mlir::Value high = b.create<mlir::arith::ShRSIOp>(
        loc, value, b.create<mlir::triton::SplatOp>(loc, wideWords, b.create<mlir::arith::ConstantIntOp>(loc, 32, 64)));
    storeWord(at, b.create<mlir::arith::TruncIOp>(loc, words, value));
    storeWord(at + 1, b.create<mlir::arith::TruncIOp>(loc, words, high));
  };
  storeWide(1, position);
  storeWide(3, limit);
  b.create<mlir::triton::AtomicRMWOp>(loc, words, mlir::triton::RMWOp::XCHG, access.pointers, word(code), won,
                                      mlir::triton::MemSemantic::RELEASE, mlir::triton::MemSyncScope::GPU);
}

mlir::Value TritonExprLane::loadOutputTensor(int output, const std::vector<Index>& coords) {
  const auto& operand = kernel.outputs.at(static_cast<size_t>(output));
  const int ordinal = static_cast<int>(kernel.inputs.size()) + output;
  return tritonLoad(*this, arguments.at(static_cast<size_t>(ordinal)),
                    tritonAddress(*this, operand, ordinal, coords));
}

void TritonExprLane::bindStream(int stream, std::function<mlir::Value(Index, char)> load) {
  if (stream < 0) {
    THROW_EXCEPTION("TritonKernelExprLane: a stream loader bound to a negative stream");
  }
  if (streams.size() <= static_cast<size_t>(stream)) streams.resize(static_cast<size_t>(stream) + 1);
  streams[static_cast<size_t>(stream)] = std::move(load);
}

void TritonExprLane::positions(LongType extent, const std::function<void(Index)>& body) {
  // A positions body replaces the region mask with its own extent mask; it
  // cannot carry a PER_LANE WHEN predicate over another lane space.
  predicateRegions.requireRowUniform("Triton", "a positions sweep");
  const mlir::Value savedIndex = index;
  const mlir::Value savedMask = mask;
  if (stage.lanes == 0) {
    index = rowIndex;
    mask = rowMask;
    body(rowIndex);
    index = savedIndex;
    mask = savedMask;
    return;
  }
  // A row's positions spread over its fold lanes (StageGeometry::
  // preferredFoldWidth), one round per fold width.
  const int64_t fold = geometry.preferredFoldWidth;
  const auto positionType = tokenTensor({fold}, builder->getIntegerType(positionBits));
  auto spread = [&](mlir::Value base) {
    mlir::Value range =
        builder->create<mlir::triton::MakeRangeOp>(loc, tokenTensor({fold}, builder->getI32Type()), 0, static_cast<int32_t>(fold));
    if (positionBits == 64) range = builder->create<mlir::arith::ExtUIOp>(loc, positionType, range);
    const mlir::Value at =
        builder->create<mlir::arith::AddIOp>(loc, range, builder->create<mlir::triton::SplatOp>(loc, positionType, base));
    index = at;
    mask = builder->create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, at,
                                                builder->create<mlir::triton::SplatOp>(loc, positionType, constant(extent)));
    body(at);
  };
  if (extent <= fold) {
    spread(constant(0));
  } else {
    auto loop = builder->create<mlir::scf::ForOp>(loc, constant(0), constant(extent), constant(fold));
    builder->setInsertionPoint(loop.getBody()->getTerminator());
    spread(loop.getInductionVar());
    builder->setInsertionPointAfter(loop);
  }
  index = savedIndex;
  mask = savedMask;
}

// A Triton program is one block: a row-scoped region's stores are made once
// per element by the compiler's own redundancy masking, so the region runs
// as straight-line code; the barrier publishes its stores to the row's lanes.
void TritonExprLane::leader(const std::function<void()>& body) {
  if (stage.lanes > 1) predicateRegions.requireRowUniform("Triton", "a leader-only region and its barrier");
  body();
  if (stage.lanes > 1 && TritonTargetTraits::needsGridBarrier(target)) builder->create<mlir::gpu::BarrierOp>(loc);
}

mlir::Value TritonExprLane::loadScratch(int scratch, Index element) {
  if (scratch < 0 || static_cast<size_t>(scratch) >= stageScratch.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: loadScratch of a scratch the stage does not bind");
  }
  const kernelspec::KernelScratch& bound = stageScratch[static_cast<size_t>(scratch)];
  const mlir::Value at = positionWidth(*this, element);
  // Scratch is flat (one axis, bound.elements wide): its own position-in-
  // range check IS a sound flat bound, unlike a shaped tensor argument's --
  // there is no second axis a flat check could miss. less() already yields
  // the 0/1 Index tritonAccess's address.inside expects.
  return tritonLoad(*this, arguments.at(kernel.inputs.size() + kernel.outputs.size() + static_cast<size_t>(scratch)),
                    TritonAddress{at, logicalAnd(lessEqual(constant(0), at), less(at, constant(bound.elements)))});
}

void TritonExprLane::storeScratch(int scratch, Index element, const mlir::Value& value) {
  if (scratch < 0 || static_cast<size_t>(scratch) >= stageScratch.size()) {
    THROW_EXCEPTION("TritonKernelExprLane: storeScratch to a scratch the stage does not bind");
  }
  const kernelspec::KernelScratch& bound = stageScratch[static_cast<size_t>(scratch)];
  const mlir::Value at = positionWidth(*this, element);
  // Scratch is flat: see loadScratch's comment above.
  tritonStore(*this, arguments.at(kernel.inputs.size() + kernel.outputs.size() + static_cast<size_t>(scratch)),
              TritonAddress{at, logicalAnd(lessEqual(constant(0), at), less(at, constant(bound.elements)))}, value);
}

// ADR-0141 storage views across scratch (DispatchIO::retypeScratchEdge): a scratch value is held at its argument's
// storage element (bindSlot: kspecElementType asStorage, so an FP8 code is its i8 byte and FP8 <-> INT8 is the
// identity), reinterpreted at the storage element of `to`, lane by lane. A 1-bit truth is zero-extended to its storage
// byte first. Two elements of one width bitcast; a width change is never a retype.
mlir::Value TritonExprLane::retypeScratch(const mlir::Value& value, DataType to) {
  const mlir::Type element = kernelspec::kspecElementType(*builder, to, /*asStorage=*/true);
  if (!element || !element.isIntOrFloat())
    THROW_EXCEPTION("TritonKernelExprLane: a scratch storage retype names a type with no storage element");
  const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  const auto shaped = [&](mlir::Type of) -> mlir::Type {
    return tensor ? mlir::Type(mlir::RankedTensorType::get(tensor.getShape(), of, tensor.getEncoding())) : of;
  };
  mlir::Value held = value;
  if (mlir::getElementTypeOrSelf(held.getType()).isInteger(1))
    held = builder->create<mlir::arith::ExtUIOp>(loc, shaped(builder->getIntegerType(8)), held);
  const mlir::Type heldElement = mlir::getElementTypeOrSelf(held.getType());
  if (heldElement == element) return held;
  if (!heldElement.isIntOrFloat() || heldElement.getIntOrFloatBitWidth() != element.getIntOrFloatBitWidth())
    THROW_EXCEPTION("TritonKernelExprLane: a scratch storage retype changes the element width");
  return builder->create<mlir::triton::BitcastOp>(loc, shaped(element), held);
}

void TritonExprLane::endKernel() {
  if (deferredRowBound)
    THROW_EXCEPTION("TritonKernelExprLane: a stage counting its rows from the SHAPE_TABLE closed before bindSlot "
                    "opened its row walk (ADR-0194)");
  programId = mlir::Value();
  if (insideGridStrideLoop) {
    // Close out of the grid-stride loop body opened in beginKernel so the
    // ReturnOp below sits in the function's entry block, after the loop,
    // not nested inside its region.
    builder->restoreInsertionPoint(afterGridStrideLoop);
    insideGridStrideLoop = false;
  }
  builder->create<mlir::triton::ReturnOp>(loc);
  index = mlir::Value();
  mask = mlir::Value();
  rowIndex = mlir::Value();
  rowMask = mlir::Value();
  tileAxisOffsets.clear();
  argumentTable = mlir::Value();
  streams.clear();
  arguments.clear();
}

// ── The tables (the lane's whole translation) ──────────────────────────────
// ONE tensor table. CONTRACT EMITs one tt.dot per K tile for the operand
// types tokenContract takes (covers) on a device with a matrix unit
// (require); the dispatcher EXPANDs it from this lane's own MUL / ADD for a
// SERIAL_FMA row and for any type outside covers. A covered type the matrix
// unit does not take still EMITs (contractingOutsideMatrixUnit): tt.dot reads
// it at the admitted precision -- IEEE f32 unless the row permits TF32 -- and
// Triton lowers that product to an FMA dot off the matrix unit. REDUCE
// is always EXPANDed in the native CUDA block's order (DEVICE_BLOCK).
const kernelspec::TensorLaneTable<TritonExprLane>& tritonTensorTable() {
  static const kernelspec::TensorLaneTable<TritonExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<TritonExprLane> lane;
    lane.emit(TensorOp::READ, tokenRead)
        .emit(TensorOp::WIDEN, tokenWiden)
        .emit(TensorOp::NARROW, tokenNarrow)
        .emit(TensorOp::FILL, tokenFill)
        .emit(TensorOp::BROADCAST, tokenBroadcast)
        .emit(TensorOp::RESHAPE, tokenReshape)
        .emit(TensorOp::HALVES, tokenHalves)
        .emit(TensorOp::BELOW, tokenBelow)
        .emit(TensorOp::SELECT, tokenSelect)
        .expand(TensorOp::REDUCE)
        .emit(TensorOp::CHUNK, tokenChunk)
        .emit(TensorOp::POSITIONS, tokenPositions)
        .emit(TensorOp::LOOP, tokenLoop)
        .emit(TensorOp::PRECEDES, tokenPrecedes)
        .emit(TensorOp::CONTRACT, tokenContract)
        .covers(TensorOp::CONTRACT,
                {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE, DataType::INT8})
        // tokenContract's tt.dot accumulates into and returns f32, f64 for a
        // DOUBLE-accumulator tuple (both tiles held in f64, read IEEE), or
        // i32 for the INT8 x INT8 tuple (both tiles i8, exact). It
        // reads every tuple exactly (a shared 16-bit storage in 16-bit tiles,
        // anything else in f32/f64 IEEE), and additionally performs the two
        // declared rounded readings over the f32 accumulator: TF32 for a tuple
        // holding FLOAT32, and RIGHT_STORAGE (the left tile rounded to a 16-bit
        // right storage, the matrix unit's 16-bit-weight GEMM). A request
        // selects a rounded reading only where its row permits it
        // (dispatchContractSignature). No DOUBLE operand is ever accumulated
        // in f32.
        .contracts(kernelspec::denseContractSignatures({DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
                                                       {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
                                                       {DataType::FLOAT32}))
        .contracts(kernelspec::denseContractSignatures(
            {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE},
            {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE}, {DataType::DOUBLE}))
        .contracts({kernelspec::denseContractSignature(DataType::INT8, DataType::INT8, DataType::INT32)})
        .contracts(kernelspec::roundedContractSignatures(
            {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
            {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16}, {DataType::FLOAT32},
            {kernelspec::ContractInputPrecision::TF32, kernelspec::ContractInputPrecision::RIGHT_STORAGE}))
        .require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT)
        .emit(TensorOp::OFFSET, tokenOffset)
        .emit(TensorOp::TAKE, tokenTake)
        .emit(TensorOp::WHEN, tokenWhen)
        // tokenWhen's PER_LANE region: masked loads/stores + tl.where.
        .predicates({kernelspec::PredicateScope::PER_LANE});
    // coversMonoid(MOMENTS, ...) is admission documentation, not an
    // admission gate: REDUCE is .expand(TensorOp::REDUCE) above, and
    // TensorLaneTable::monoidTypeRejection (KernelTemplates.h) answers ""
    // unconditionally unless mode(REDUCE) == EMIT, so this declaration
    // changes no admitted reduce's meaning -- VARIANCE/STANDARD_DEVIATION's
    // MOMENTS pass (ReduceContract.h) already admits on this lane purely
    // through admitPasses's EXPAND branch. FIRST_MATCH/LAST_MATCH need no
    // entry of their own: reduceProgramOf gives their pass plain MIN/MAX
    // (ReduceContract.cpp's matchPositionProgram), never the
    // ReduceMonoid::FIRST_MATCH/LAST_MATCH literal, so a coversMonoid keyed
    // on those two ordinals would itself be unreachable dead declaration.
    lane.coversMonoid(kernelspec::ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});
    // READ / OFFSET / BELOW are this lane's own positional statements
    // (pointer arithmetic over each tile's positions), never expanded
    // (shared builder, KernelTemplates.h, ADR-0154).
    kernelspec::rejectWholeTensorPositionalOps(lane, "strided tile load", "tl.arange arithmetic");
    lane.declareValueType(tritonTensorValueType);
    lane.declareCarryPresentation(tritonPresentCarried);
    // LOOP's run-time trip count (ADR-0194): tokenLoop's scf.for upper bound.
    lane.runtimeLoopRounds();
    lane.seal(kernelspec::kEngineTriton);
    return lane;
  }();
  return table;
}

// The NATIVE arithmetic this artifact's Triton lane must reproduce for a
// product-fed sum a*b+c. It is the native artifact's, not Triton's, and every
// artifact's native arithmetic is SEPARATE: the CPU artifact's host code is
// built with -ffp-contract=off, the CUDA artifact's kernels with nvcc
// --fmad=false (CompilerOptimizations.cmake, CudaConfiguration.cmake). So the
// lane emits rnMul then rnAdd (__nv_fmul_rn/__nv_fadd_rn on NVIDIA, which
// neither LLVM nor ptxas fuses; plain arith on the Strict CPU JIT), and fuses
// only an explicit ExprOp::FMA. Declaring CONTRACT_ONE_PRODUCT anywhere made the
// lane emit rnFma where native rounds the product first, so a*b+c differed from
// native in the last bit whenever the product was inexact.
// TritonCpuLaneCorrectnessTest pins this against native.
constexpr kernelspec::NativeFmaPolicy tritonNativeFmaPolicy() { return kernelspec::NativeFmaPolicy::SEPARATE; }

#if SD_HAS_TRITON_COMPILE_SCOPE
// The lane's own "should compile" policy (ADR-0136 C.7, TritonCompileScope.h): why a KernelSpec row, taken in
// the abstract, stays on its native op when nothing was asked for (tritonDefaultScopePolicy(): compileAll off,
// no include types), "" when it is in scope. It is the predicate the production planner asks per slot
// (TritonSegmentPlanner.cpp), so a row's answer never differs between the plan and the coverage census.
std::string tritonDefaultCompileScope(const kernelspec::KernelSpec* row) {
  return tritonCompileScopeRejection(row, tritonDefaultScopePolicy());
}
#endif

// The policy this artifact's Triton lane declares in its registered traits: tritonDefaultCompileScope where
// TritonCompileScope.cpp is linked (SD_HAS_TRITON_COMPILE_SCOPE mirrors its source admission exactly), none
// where it is not -- a lane that declares none has every row it admits in scope.
kernelspec::DefaultCompileScope tritonDeclaredCompileScope() {
#if SD_HAS_TRITON_COMPILE_SCOPE
  return &tritonDefaultCompileScope;
#else
  return nullptr;
#endif
}

const kernelspec::KernelLane<TritonExprLane>& tritonKernelLane() {
  // TritonGraphBackend's planning policy sizes data-dependent extents
  // (supportsDataDependentExtents: grow, launch, shrink).
  static const kernelspec::KernelLane<TritonExprLane> lane{tritonExprTable(), tritonTensorTable(),
                                                           kernelspec::LaneTableTraits{}
                                                               .declared(kernelspec::LaneKind::LOWERING)
                                                               // ADR-0202 CWU-4.2 / ADR-0201 D2: admission
                                                               // is compositional; TritonExprLane has no
                                                               // probeEmission. These are the traits of the
                                                               // one kEngineTriton registration below, which
                                                               // every Triton executor admits on (NVIDIA/AMD
                                                               // TritonGraphBackend, Intel Level Zero, and
                                                               // TritonCpuGraphBackend).
                                                               .retiringEmissionProbe()
                                                               // The same artifact decision as
                                                               // tritonNativeFmaPolicy(): on the CPU
                                                               // artifact Triton targets the host and
                                                               // must fold in native CPU's association,
                                                               // not CUDA's block tree.
                                                               .withFoldOrder(kernelspec::nativeArtifactFoldOrder())
                                                               .sizingDataDependentExtents()
                                                               .withMinContractTile(kTritonMinDotAxis)
                                                               // tt.dot's K: 16 for 16-bit, 32 for 8-bit.
                                                               .withMinContractTileBytes(kTritonMinDotKBytes)
                                                               // tritonTensorTable's CONTRACT note.
                                                               .contractingOutsideMatrixUnit()
                                                                // tritonFmaPolicy() reads this; see
                                                                // tritonNativeFmaPolicy().
                                                                .withFmaPolicy(tritonNativeFmaPolicy())
                                                                // The coverage census reads the lane's
                                                                // "should compile" policy from these
                                                                // registered traits, never from its name.
                                                                .withDefaultCompileScope(tritonDeclaredCompileScope())
                                                                // On the NVIDIA target the lane's
                                                                // transcendentals evaluate through the
                                                                // linked libdevice (TritonTargetDispatch's
                                                                // "__nv_sqrtf, __nv_expf, etc." phase), the
                                                                // same device functions native CUDA's
                                                                // expf/logf/powf compile to; the
                                                                // separately-rounded add/mul/fma primitives
                                                                // (TritonReproducibleArithmetic) are the
                                                                // explicit __nv_*_rn libdevice calls, and the
                                                                // pipeline sets no ftz/prec flag native does
                                                                // not (TritonKernelExprLane.cpp's
                                                                // nvvm-reflect-ftz note). The census reports
                                                                // this through ENGINE_TRANSCENDENTAL_EVALUATOR.
#ifdef SD_CUDA
                                                                .withTranscendentalEvaluator(
                                                                    kernelspec::TranscendentalEvaluator::CUDA_LIBDEVICE)
#else
                                                                // On CPU builds TritonKernelExprLane calls the exact
                                                                // host libm shims (sd_expf/sd_logf), never CUDA libdevice.
                                                                .withTranscendentalEvaluator(
                                                                    kernelspec::TranscendentalEvaluator::EXACT)
#endif
                                                                // Both Triton executors (TritonGraphBackend's
                                                                // GPU segment assembly and TritonCpuGraphBackend)
                                                                // launch the stage kernels in
                                                                // TritonStagedDispatch::launchOrder.
                                                                .runningStageLoops()
                                                                // ADR-0194 section 5: a stage naming
                                                                // rowExtents bounds its walk and row
                                                                // mask by stageRowCount (bindSlot).
                                                                .readingStageRowsFromShapeTable()
                                                                // ADR-0194 R1: Triton GPU, CPU, and Level Zero
                                                                // executors stage the unified range SHAPE_TABLE
                                                                // (kRangeShapeTable, rangeShapeTableBytes), and
                                                                // bindSlot reads memberArguments per member.
                                                                .bindingRangeShapeTable()};
  return lane;
}

// The one registration (RowDispatch.h section 6): admission, emission and
// coverage of kEngineTriton all read these tables.
const bool kTritonLaneTablesRegistered = kernelspec::registerLaneTables(kernelspec::kEngineTriton, tritonKernelLane);

// The TritonKernelArg of every argument `kernel` takes in `stage`, in the
// indirect table's order: inputs (a DATA operand names its plan array by
// SlotOperand::id; a RUNTIME_STATE operand its (member, state) through
// kernel.runtimeStateSources and that member's plan slot memberSlots[member];
// a STATUS_RECORD operand the launching device's kernel status record, no plan
// array), outputs, then the stage's scratch. emitTritonStages validated the
// sources.
std::vector<TritonKernelArg> tritonStageArguments(const kernelspec::DispatchKernel& kernel,
                                                  const kernelspec::KernelStage& stage,
                                                  const std::vector<kernelspec::KernelScratch>& scratch,
                                                  const std::vector<int>& memberSlots) {
  std::vector<TritonKernelArg> arguments;
  auto tensorArgument = [](const kernelspec::SlotOperand& operand, bool output) {
    TritonKernelArg argument;
    argument.kind = TritonKernelArg::Kind::TENSOR;
    argument.slotIndex = static_cast<int>(operand.id);
    argument.isOutput = output;
    argument.dtype = operand.type;
    argument.liveType = operand.liveType;
    argument.shapeKnown = true;
    argument.shape = operand.shape;
    argument.strides = operand.strides;
    return argument;
  };
  size_t runtimeArgument = 0;
  for (const kernelspec::SlotOperand& operand : kernel.inputs) {
    TritonKernelArg argument = tensorArgument(operand, false);
    if (operand.role == kernelspec::OperandRole::RUNTIME_STATE) {
      const kernelspec::DispatchKernel::RuntimeStateSource& source = kernel.runtimeStateSources[runtimeArgument++];
      argument.kind = TritonKernelArg::Kind::RUNTIME_STATE;
      if (source.rangeShapeTable()) {
        argument.slotIndex = TritonKernelArg::kNoPlanArray;
        argument.randomSlotIndex = -1;
        argument.runtimeMember = -1;
        argument.runtimeStateIndex = -1;
        argument.rangeShapeTable = true;
      } else {
        const int stateSlot = memberSlots[static_cast<size_t>(source.member)];
        argument.slotIndex = stateSlot;
        argument.randomSlotIndex = stateSlot;
        argument.runtimeMember = source.member;
        argument.runtimeStateIndex = source.state;
      }
    }
    if (operand.role == kernelspec::OperandRole::STATUS_RECORD) {
      argument.kind = TritonKernelArg::Kind::STATUS_RECORD;
      argument.slotIndex = TritonKernelArg::kNoPlanArray;
    }
    arguments.push_back(argument);
  }
  for (const kernelspec::SlotOperand& operand : kernel.outputs) arguments.push_back(tensorArgument(operand, true));
  for (int at : stage.scratch) {
    TritonKernelArg argument;
    argument.kind = TritonKernelArg::Kind::SCRATCH;
    argument.scratchIndex = at;
    argument.dtype = scratch.at(static_cast<size_t>(at)).type;
    argument.shapeKnown = true;
    argument.shape = {scratch.at(static_cast<size_t>(at)).elements};
    arguments.push_back(argument);
  }
  return arguments;
}

const char* cudaSerialMatmulPtxIsa(int smVersion) {
  const int smMajor = smVersion / 10;
  const int smMinor = smVersion % 10;
  switch (smMajor) {
    case 12:
      return (smMinor >= 1) ? "8.8" : "8.7";
    case 11:
      return "9.0";
    case 10:
      return (smMinor >= 3) ? "8.8" : "8.6";
    case 9:
      return "7.8";
    case 8:
      if (smMinor >= 9) return "7.8";
      if (smMinor == 8) return "9.0";
      if (smMinor >= 7) return "7.4";
      if (smMinor >= 6) return "7.1";
      return "7.0";
    case 7:
      if (smMinor >= 5) return "6.3";
      if (smMinor >= 2) return "6.1";
      return "6.0";
    default:
      return nullptr;
  }
}

int parseCudaSmVersion(const std::string& arch) {
  if (arch.size() < 5 || arch.compare(0, 3, "sm_") != 0) return 0;
  int sm = 0;
  for (size_t i = 3; i < arch.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(arch[i]))) return 0;
    sm = sm * 10 + (arch[i] - '0');
  }
  return sm;
}

int cudaSerialMatmulElemBytes(DataType dt) {
  return dt == DataType::FLOAT32 ? 4 : 2;
}

void emitPtxLoadSharedToF32(std::ostringstream& os, DataType dt,
                            const char* dstF, const char* sAddr32, int immOff) {
  if (dt == DataType::HALF) {
    os << "  ld.shared.b16 %h_tmp, [" << sAddr32 << " + " << immOff << "];\n"
       << "  cvt.f32.f16 " << dstF << ", %h_tmp;\n";
  } else if (dt == DataType::BFLOAT16) {
    os << "  ld.shared.b16 %h_tmp, [" << sAddr32 << " + " << immOff << "];\n"
       << "  cvt.u32.u16 %r_bf, %h_tmp;\n"
       << "  shl.b32 %r_bf, %r_bf, 16;\n"
       << "  mov.b32 " << dstF << ", %r_bf;\n";
  } else {
    os << "  ld.shared.f32 " << dstF << ", [" << sAddr32 << " + " << immOff << "];\n";
  }
}

void emitPtxStoreGlobalFromF32(std::ostringstream& os, DataType dt,
                               const char* gAddr64, const char* srcF) {
  if (dt == DataType::HALF) {
    os << "  cvt.rn.f16.f32 %h_out, " << srcF << ";\n"
       << "  st.global.b16 [" << gAddr64 << "], %h_out;\n";
  } else if (dt == DataType::BFLOAT16) {
    os << "  cvt.rn.bf16.f32 %h_out, " << srcF << ";\n"
       << "  st.global.b16 [" << gAddr64 << "], %h_out;\n";
  } else {
    os << "  st.global.f32 [" << gAddr64 << "], " << srcF << ";\n";
  }
}

void emitPtxCastAndStoreGlobalFromF32(std::ostringstream& os, DataType matmulOutType,
                                      DataType storeOutType, const char* gAddr64, const char* srcF) {
  if (matmulOutType == DataType::FLOAT32 || matmulOutType == storeOutType) {
    emitPtxStoreGlobalFromF32(os, storeOutType, gAddr64, srcF);
    return;
  }
  // Preserve bit-exact intermediate matmul output rounding before the fused cast.
  if (matmulOutType == DataType::HALF) {
    os << "  cvt.rn.f16.f32 %h_out, " << srcF << ";\n"
       << "  cvt.f32.f16 %fa, %h_out;\n";
    emitPtxStoreGlobalFromF32(os, storeOutType, gAddr64, "%fa");
    return;
  }
  // matmulOutType == DataType::BFLOAT16
  os << "  cvt.rn.bf16.f32 %h_out, " << srcF << ";\n"
     << "  cvt.u32.u16 %r_bf, %h_out;\n"
     << "  shl.b32 %r_bf, %r_bf, 16;\n";
  if (storeOutType == DataType::FLOAT32) {
    os << "  st.global.b32 [" << gAddr64 << "], %r_bf;\n";
  } else {
    os << "  mov.b32 %fa, %r_bf;\n";
    emitPtxStoreGlobalFromF32(os, storeOutType, gAddr64, "%fa");
  }
}

void emitPtxUnpack2ToF32(std::ostringstream& os, DataType dt,
                         const char* srcU32, const char* dstLoF, const char* dstHiF) {
  if (dt == DataType::HALF) {
    os << "  mov.b32 {%h_lo, %h_hi}, " << srcU32 << ";\n"
       << "  cvt.f32.f16 " << dstLoF << ", %h_lo;\n"
       << "  cvt.f32.f16 " << dstHiF << ", %h_hi;\n";
  } else {
    // BFLOAT16: low 16 bits << 16 -> dstLoF; high 16 bits masked -> dstHiF.
    os << "  shl.b32 %r_bf, " << srcU32 << ", 16;\n"
       << "  mov.b32 " << dstLoF << ", %r_bf;\n"
       << "  and.b32 %r_bf, " << srcU32 << ", 0xffff0000;\n"
       << "  mov.b32 " << dstHiF << ", %r_bf;\n";
  }
}

void emitPtxLoadShared4ToF32(std::ostringstream& os, DataType dt,
                             const char* dstPrefix, const char* sAddr32, int immOff) {
  if (dt == DataType::FLOAT32) {
    os << "  ld.shared.v4.f32 {" << dstPrefix << "0, " << dstPrefix << "1, "
       << dstPrefix << "2, " << dstPrefix << "3}, [" << sAddr32 << " + " << immOff << "];\n";
  } else {
    os << "  ld.shared.v2.u32 {%v0, %v1}, [" << sAddr32 << " + " << immOff << "];\n";
    emitPtxUnpack2ToF32(os, dt, "%v0", (std::string(dstPrefix) + "0").c_str(),
                        (std::string(dstPrefix) + "1").c_str());
    emitPtxUnpack2ToF32(os, dt, "%v1", (std::string(dstPrefix) + "2").c_str(),
                        (std::string(dstPrefix) + "3").c_str());
  }
}

void emitPtxFmaPacked8Pair(std::ostringstream& os, DataType leftType, DataType rightType,
                           const char* vaReg, const char* vbReg, const std::string& accReg) {
  emitPtxUnpack2ToF32(os, rightType, vbReg, "%fb0", "%fb1");
  emitPtxUnpack2ToF32(os, leftType, vaReg, "%fa0", "%fa1");
  os << "  fma.rn.f32 " << accReg << ", %fa0, %fb0, " << accReg << ";\n"
     << "  fma.rn.f32 " << accReg << ", %fa1, %fb1, " << accReg << ";\n";
}

void emitPtxWarpLoadRow(std::ostringstream& os, DataType dt, int tileK,
                        const char* kBaseReg,
                        const char* gRowPtr64, const char* sRowBase32,
                        const char* pVecAligned, const std::string& tag,
                        bool useCpAsync, bool streamingCg) {
  const int eB = cudaSerialMatmulElemBytes(dt);
  const int chunkElems = tileK / 32;
  const int vecBytes = chunkElems * eB;
  os << "  mul.lo.u32 %r_kOff, %r_lane, " << chunkElems << ";\n"
     << "  add.u32 %r_kAbs, " << kBaseReg << ", %r_kOff;\n"
     << "  add.u32 %r_kEnd, %r_kAbs, " << chunkElems << ";\n"
     << "  setp.le.u32 %p_fullChunk, %r_kEnd, %r_K;\n";
  if (vecBytes == 16 || vecBytes == 8 || vecBytes == 4) {
    os << "  and.pred %p_doVec, " << pVecAligned << ", %p_fullChunk;\n"
       << "  @!%p_doVec bra " << tag << "_scalar;\n"
       << "  mul.wide.u32 %rd_off, %r_kAbs, " << eB << ";\n"
       << "  add.u64 %rd_g, " << gRowPtr64 << ", %rd_off;\n"
       << "  mad.lo.u32 %r_s, %r_kOff, " << eB << ", " << sRowBase32 << ";\n";
    if (useCpAsync) {
      if (streamingCg && vecBytes == 16) {
        os << "  cp.async.cg.shared.global [%r_s], [%rd_g], 16;\n";
      } else {
        os << "  cp.async.ca.shared.global [%r_s], [%rd_g], " << vecBytes << ";\n";
      }
    } else if (vecBytes == 16) {
      os << "  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd_g];\n"
         << "  st.shared.v4.u32 [%r_s], {%v0, %v1, %v2, %v3};\n";
    } else if (vecBytes == 8) {
      os << "  ld.global.nc.v2.u32 {%v0, %v1}, [%rd_g];\n"
         << "  st.shared.v2.u32 [%r_s], {%v0, %v1};\n";
    } else {
      os << "  ld.global.nc.b32 %v0, [%rd_g];\n"
         << "  st.shared.b32 [%r_s], %v0;\n";
    }
    os << "  bra " << tag << "_done;\n";
  }
  os << tag << "_scalar:\n"
     << "  mov.u32 %r_j, 0;\n"
     << tag << "_sloop:\n"
     << "  add.u32 %r_kj, %r_kAbs, %r_j;\n"
     << "  setp.ge.u32 %p_oob, %r_kj, %r_K;\n"
     << "  @%p_oob bra " << tag << "_done;\n"
     << "  mul.wide.u32 %rd_off, %r_kj, " << eB << ";\n"
     << "  add.u64 %rd_g, " << gRowPtr64 << ", %rd_off;\n"
     << "  add.u32 %r_sj, %r_kOff, %r_j;\n"
     << "  mad.lo.u32 %r_s, %r_sj, " << eB << ", " << sRowBase32 << ";\n";
  if (eB == 2) {
    os << "  ld.global.nc.b16 %h_tmp, [%rd_g];\n"
       << "  st.shared.b16 [%r_s], %h_tmp;\n";
  } else {
    os << "  ld.global.nc.b32 %v0, [%rd_g];\n"
       << "  st.shared.b32 [%r_s], %v0;\n";
  }
  os << "  add.u32 %r_j, %r_j, 1;\n"
     << "  setp.lt.u32 %p_more, %r_j, " << chunkElems << ";\n"
     << "  @%p_more bra " << tag << "_sloop;\n"
     << tag << "_done:\n";
}

struct CudaSerialMatmulSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  int leftArgIdx = -1;
  int rightArgIdx = -1;
  int outArgIdx = -1;
  DataType leftType = DataType::UNKNOWN;
  DataType rightType = DataType::UNKNOWN;
  DataType matmulOutType = DataType::UNKNOWN;
  DataType storeOutType = DataType::UNKNOWN;
  LongType batch = 0;
  LongType m = 0;
  LongType n = 0;
  LongType k = 0;
  LongType aStrideM = 0;
  LongType aStrideBatch = 0;
  LongType bStrideN = 0;
  LongType bStrideBatch = 0;
  LongType cStrideM = 0;
  LongType cStrideBatch = 0;
  int tileK = 128;
  int shStrideA = 132;
  int shStrideB = 132;
  int warps = 1;
  int cols = 4;
  int rowsM = 1;
  bool mParallel = false;
  bool tile2d = false;
  int regM = 1;
  int regN = 1;
  int64_t nGroups = 0;
  int64_t mGroups = 0;
  int64_t totalBlocks = 0;
  bool useWideIndex = false;
};

bool planCudaSerialMatmulCore(const kernelspec::RowDispatch& d,
                              const kernelspec::SlotOperand& storeOutOp,
                              const kernelspec::DispatchKernel& kernel,
                              const kernelspec::KernelStages& stages,
                              int leftArgIdx,
                              int rightArgIdx,
                              CudaSerialMatmulSpec& spec) {
  spec = CudaSerialMatmulSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  if (smVersion < 70) return false;
  const char* ptxIsa = cudaSerialMatmulPtxIsa(smVersion);
  if (ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::MATMUL ||
      d.matmul.kind != kernelspec::MatmulProgramKind::SERIAL_FMA ||
      d.slot.opName != "matmul" || !d.matmulParts.empty() || !d.runtimeState.empty()) {
    return false;
  }
  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported() || !d.matmulProgram.passes.empty() || d.matmulProgram.hasLeftPrologue() ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || a.outputScratch >= 0) {
    return false;
  }
  if (d.matmul.alpha != 1.0 || d.matmul.beta != 0.0 || d.matmulProgram.epilogue.nodes().size() > 1) {
    return false;
  }
  if (d.compute != DataType::FLOAT32) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      stages.stages[0].lanes != 0 || !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (a.batch < 1 || a.m < 1 || a.k < 32 || a.n < 1 ||
      a.batch > 2147483647LL || a.m > 2147483647LL || a.k > 2147483647LL || a.n > 2147483647LL) {
    return false;
  }

  const size_t numInputs = d.slot.inputs.size();
  const size_t numOutputs = d.slot.outputs.size();
  if (numOutputs < 1 || a.leftInput < 0 || static_cast<size_t>(a.leftInput) >= numInputs ||
      a.rightInputs[0] < 0 || static_cast<size_t>(a.rightInputs[0]) >= numInputs ||
      leftArgIdx < 0 || static_cast<size_t>(leftArgIdx) >= kernel.inputs.size() ||
      rightArgIdx < 0 || static_cast<size_t>(rightArgIdx) >= kernel.inputs.size() ||
      kernel.outputs.size() < 1) {
    return false;
  }

  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& mmOutOp = d.slot.outputs[0];
  if (kernel.inputs[static_cast<size_t>(leftArgIdx)].id != leftOp.id ||
      kernel.inputs[static_cast<size_t>(rightArgIdx)].id != rightOp.id ||
      kernel.outputs[0].id != storeOutOp.id) {
    return false;
  }
  if (leftOp.liveType != DataType::UNKNOWN || rightOp.liveType != DataType::UNKNOWN ||
      mmOutOp.liveType != DataType::UNKNOWN || storeOutOp.liveType != DataType::UNKNOWN) {
    return false;
  }

  auto supportedStorage = [&](DataType dt) {
    if (dt == DataType::HALF || dt == DataType::FLOAT32) return true;
    if (dt == DataType::BFLOAT16) return smVersion >= 80;
    return false;
  };
  if (!supportedStorage(leftOp.type) || !supportedStorage(rightOp.type) ||
      !supportedStorage(mmOutOp.type) || !supportedStorage(storeOutOp.type)) {
    return false;
  }
  if (leftOp.strides.size() != a.left.size() || rightOp.strides.size() != a.rights[0].size() ||
      storeOutOp.strides.size() != a.output.size()) {
    return false;
  }
  for (LongType st : leftOp.strides) if (st < 0) return false;
  for (LongType st : rightOp.strides) if (st < 0) return false;
  for (LongType st : storeOutOp.strides) if (st < 0) return false;

  // Validate A: K-contiguous (stride(K)==1), simple M and optional BATCH.
  int aKCount = 0, aMCount = 0, aBCount = 0;
  LongType aStrideK = -1, aStrideM = 0, aStrideBatch = 0;
  for (size_t i = 0; i < a.left.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.left[i];
    if (dim.component == kernelspec::MatmulDim::N) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      aStrideK = leftOp.strides[i];
      ++aKCount;
    } else if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) return false;
      aStrideM = leftOp.strides[i];
      ++aMCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      aStrideBatch = leftOp.strides[i];
      ++aBCount;
    }
  }
  if (aKCount != 1 || aStrideK != 1 || aMCount > 1 || aBCount > 1) return false;
  if (a.m > 1 && aMCount != 1) return false;

  // Validate B: K-contiguous (stride(K)==1, stride(N)>1), simple N and optional BATCH.
  int bKCount = 0, bNCount = 0, bBCount = 0;
  LongType bStrideK = -1, bStrideN = -1, bStrideBatch = 0;
  for (size_t i = 0; i < a.rights[0].size(); ++i) {
    const kernelspec::MatmulDim& dim = a.rights[0][i];
    if (dim.component == kernelspec::MatmulDim::M) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      bStrideK = rightOp.strides[i];
      ++bKCount;
    } else if (dim.component == kernelspec::MatmulDim::N) {
      if (dim.divisor != 1 || dim.extent != a.n) return false;
      bStrideN = rightOp.strides[i];
      ++bNCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      bStrideBatch = rightOp.strides[i];
      ++bBCount;
    }
  }
  if (bKCount != 1 || bNCount != 1 || bStrideK != 1 || (a.n > 1 && bStrideN <= 1) || bBCount > 1) return false;

  // Validate C (storeOutOp): N-contiguous (stride(N)==1 when N>1), simple M and optional BATCH.
  int cMCount = 0, cNCount = 0, cBCount = 0;
  LongType cStrideM = 0, cStrideN = 1, cStrideBatch = 0;
  for (size_t i = 0; i < a.output.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.output[i];
    if (dim.component == kernelspec::MatmulDim::K) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) return false;
      cStrideM = storeOutOp.strides[i];
      ++cMCount;
    } else if (dim.component == kernelspec::MatmulDim::N) {
      if (dim.divisor != 1 || dim.extent != a.n) return false;
      cStrideN = storeOutOp.strides[i];
      ++cNCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      cStrideBatch = storeOutOp.strides[i];
      ++cBCount;
    }
  }
  if (cMCount > 1 || cNCount > 1 || cBCount > 1) return false;
  if (a.m > 1 && cMCount != 1) return false;
  if (a.n > 1 && (cNCount != 1 || cStrideN != 1)) return false;

  const int aB = cudaSerialMatmulElemBytes(leftOp.type);
  const int bB = cudaSerialMatmulElemBytes(rightOp.type);
  const bool both2B = (aB == 2 && bB == 2);
  int tileK = both2B ? 256 : 128;

  int warps = 1;
  int cols = 4;
  int rowsM = 1;
  bool mParallel = false;
  bool tile2d = false;
  int regM = 1;
  int regN = 1;
  if (a.m == 1) {
    rowsM = 1;
    warps = 1;
    // Scale active output lanes per warp with N while preserving enough blocks to saturate
    // 48-SM (GB10) and 128-SM (RTX 4090) GPUs. With sm_80+ cp.async double-buffering hiding
    // HBM latency, cols=4 at N=256..512 (64..128 blocks) and cols=8..16 at N=2048..8192 cut
    // serial-K wave count and A-row reloads by 4x while keeping exact SERIAL_FMA K-order.
    if (a.n <= 64) cols = 1;
    else if (a.n <= 128) cols = 2;
    else if (a.n <= 512) cols = 4;
    else if (a.n <= 2048) cols = 8;
    else cols = 16;
  } else if (a.m >= 16) {
    if (a.n >= 64) {
      // 2D register-tiled prefill: 64x64 (or 32x64 / 16x64) output tile with 4x4 (or 2x4)
      // register blocking per thread and double-buffered sm_80+ cp.async K-slabs (<= 36.9 KB
      // shared memory <= 48 KB). Cuts HBM re-reads of A (by 8x vs cols=8) and B (by 4x vs
      // rowsM=16) while interleaving 16 independent FP32 FMA chains in strictly ascending K.
      tile2d = true;
      mParallel = false;
      cols = 64;
      regN = 4;
      if (a.m >= 64) {
        rowsM = 64;
        regM = 4;
        warps = 8;
      } else if (a.m >= 32) {
        rowsM = 32;
        regM = 4;
        warps = 4;
      } else {
        rowsM = 16;
        regM = 2;
        warps = 4;
      }
      tileK = both2B ? 64 : 32;
    } else if (a.m >= 256 && a.n >= 32) {
      // Large-M small-N GDN alpha/beta projections (e.g. M=2048, N=48): 16x8 output tile
      // across 4 warps (128/128 active threads).
      rowsM = 16;
      cols = 8;
      warps = 4;
      mParallel = true;
    } else {
      // Small-N prefill projections (e.g. N=16 alpha/beta): keep 32/32 threads active
      // without under-subscribing SMs.
      rowsM = 8;
      warps = 1;
      cols = std::max(1, std::min<int>(4, static_cast<int>(a.n)));
      mParallel = true;
    }
  } else {
    rowsM = static_cast<int>(a.m <= 8 ? a.m : 8);
    if (a.n > 16384) {
      // Large-N (e.g. LM head): 100% active threads across 2 warps, each thread
      // reuses loaded B weights across all rowsM rows in registers. Requiring N > 16384
      // guarantees g > 256 (>= 2 waves on 128-SM GPUs) instead of landing N = 8224
      // (fused GDN QKV+Z/A/B) on g = 129 (128 + 1 tail block, 2 warps/SM).
      warps = 2;
      cols = 64;
      tileK = both2B ? 128 : 64;
      mParallel = false;
    } else if (a.m >= 8 && a.n >= 256) {
      // Mid-batch (8 <= M < 16): 8x8 tile across 2 warps (64/64 = 100% active threads).
      warps = 2;
      cols = 8;
      mParallel = true;
    } else if (a.n > 4096) {
      // Medium-large N (e.g. QKV 6144, 5120): split (col, row) across 2 warps (~80-94% active).
      // When N is not divisible by maxCols (e.g. N=5120, rowsM=5 -> maxCols=12 gives g=427 = 3*128+43),
      // prefer a nearby divisor that lands on an exact 128-SM wave multiple (cols=10 -> g=512 = 4*128).
      warps = 2;
      const int maxCols = std::max(1, std::min<int>(64 / rowsM, static_cast<int>(a.n)));
      cols = maxCols;
      if ((a.n % cols) != 0) {
        for (int c = maxCols - 1; c >= std::max(1, maxCols - 4); --c) {
          if ((a.n % c) == 0 && ((a.n / c) % 128) == 0) {
            cols = c;
            break;
          }
        }
      }
      mParallel = true;
    } else if (a.n > 2048) {
      // Medium N (e.g. 3584, 2080): default cols=4 lands N=3584 on g=896 (exact 7.0 waves).
      // When cols=4 leaves a partial-wave tail (e.g. N=2080 -> g=520 = 4*128+8), prefer a
      // larger exact divisor up to 32/rowsM (e.g. cols=5 -> g=416, 25/32 active lanes,
      // -20% A-row reloads and one fewer wave).
      warps = 1;
      const int maxCols = std::max(1, std::min<int>(32 / rowsM, static_cast<int>(a.n)));
      cols = std::min(4, maxCols);
      const int64_t baseGroups = (a.n + cols - 1) / cols;
      if ((baseGroups % 128) != 0) {
        for (int c = maxCols; c > cols; --c) {
          if ((a.n % c) == 0 && (a.n / c) >= 256) {
            cols = c;
            break;
          }
        }
      }
      mParallel = true;
    } else if (a.n > 512) {
      // With sm_80+ cp.async double-buffering hiding HBM weight latency inside
      // each block, cols=2 (g=512 = 4 blocks/SM = 1 warp/SMSP at N=1024) doubles
      // active lanes and halves A-row reloads + warp FMA issue pressure.
      warps = 1;
      cols = std::max(1, std::min<int>({2, 32 / rowsM, static_cast<int>(a.n)}));
      mParallel = true;
    } else {
      // Small N (<= 512, e.g. 96 alpha/beta, 512 K/V): cols=1, mParallel=true maximizes SM count
      // (2 blocks/SM on 48-SM GB10; verified 2.67x faster than cols=2 mParallel=false in Round 91 nsys).
      warps = 1;
      cols = 1;
      mParallel = true;
    }
  }
#ifdef SD_HAS_KERNEL_TUNING_REGISTRY
  if (kernelspec::hasActiveKernelTunings()) {
    kernelspec::KernelTuningQuery tq;
    tq.backend = "triton";
    tq.deviceName = d.slot.device.acceleratorName;
    tq.deviceId = d.slot.device.deviceId;
    tq.subgroupSize = d.slot.device.subgroupSize;
    tq.opName = d.slot.opName;
    tq.category = "MATMUL";
    tq.dtype = DataTypeUtils::asString(leftOp.type);
    tq.rows = a.m;
    tq.cols = a.n;
    tq.numel = a.batch * a.m * a.n;
    const kernelspec::ResolvedKernelTuning tuned = kernelspec::resolveKernelTuning(tq);
    if (tuned.matched) {
      const auto& tcfg = tuned.config;
      if (tcfg.tileK >= 32 && tcfg.tileK <= 256) {
        const int maxSafeK = tile2d ? (both2B ? 64 : 32) : (both2B ? 256 : 128);
        const int candidateK = std::min(tcfg.tileK, maxSafeK);
        if ((candidateK % 32) == 0) {
          tileK = candidateK;
        }
      }
      if (!tile2d && a.m == 1 && tcfg.tileN >= 1 && tcfg.tileN <= 16) {
        cols = std::min<int>(tcfg.tileN, static_cast<int>(a.n));
      }
    }
  }
#endif
  const int shStrideA = tileK + (aB == 2 ? 8 : 4);
  const int shStrideB = tileK + (bB == 2 ? 8 : 4);
  if (!tile2d) {
    while (cols > 1 && (cols * shStrideB * bB + rowsM * shStrideA * aB) > 32768) {
      cols = std::max(1, cols / 2);
    }
  }

  const int64_t nGroups = (a.n + cols - 1) / cols;
  const int64_t mGroups = (a.m + rowsM - 1) / rowsM;
  const int64_t totalBlocks = a.batch * mGroups * nGroups;
  if (totalBlocks < 1 || totalBlocks > 2147483647LL) return false;

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.leftArgIdx = leftArgIdx;
  spec.rightArgIdx = rightArgIdx;
  spec.outArgIdx = static_cast<int>(kernel.inputs.size());
  spec.leftType = leftOp.type;
  spec.rightType = rightOp.type;
  spec.matmulOutType = mmOutOp.type;
  spec.storeOutType = storeOutOp.type;
  spec.batch = a.batch;
  spec.m = a.m;
  spec.n = a.n;
  spec.k = a.k;
  spec.aStrideM = aStrideM;
  spec.aStrideBatch = aStrideBatch;
  spec.bStrideN = bStrideN;
  spec.bStrideBatch = bStrideBatch;
  spec.cStrideM = cStrideM;
  spec.cStrideBatch = cStrideBatch;
  spec.tileK = tileK;
  spec.shStrideA = shStrideA;
  spec.shStrideB = shStrideB;
  spec.warps = warps;
  spec.cols = cols;
  spec.rowsM = rowsM;
  spec.mParallel = mParallel;
  spec.tile2d = tile2d;
  spec.regM = regM;
  spec.regN = regN;
  spec.nGroups = nGroups;
  spec.mGroups = mGroups;
  spec.totalBlocks = totalBlocks;
  spec.useWideIndex = (a.batch * a.m * a.n) > 2147483647LL;
  return true;
}

bool planCudaSerialMatmulSingle(const kernelspec::RowDispatch& d,
                                const kernelspec::DispatchKernel& kernel,
                                const kernelspec::KernelStages& stages,
                                CudaSerialMatmulSpec& spec) {
  if (d.slot.outputs.size() < 1 || d.matmulAddressing.rightInputs.size() != 1) return false;
  return planCudaSerialMatmulCore(d, d.slot.outputs[0], kernel, stages,
                                  d.matmulAddressing.leftInput, d.matmulAddressing.rightInputs[0], spec);
}

bool planCudaSerialMatmulRange(const std::vector<kernelspec::RowDispatch>& members,
                               const kernelspec::DispatchRangePlan& rangePlan,
                               const kernelspec::KernelStages& stages,
                               CudaSerialMatmulSpec& spec) {
  if (members.size() != 2 || !rangePlan.ok()) return false;
  const kernelspec::RowDispatch& mm = members[0];
  const kernelspec::RowDispatch& ep = members[1];
  if (mm.kind != kernelspec::RowProgramKind::MATMUL || mm.slot.opName != "matmul" ||
      ep.slot.opName != "cast" ||
      (ep.kind != kernelspec::RowProgramKind::CAST && ep.kind != kernelspec::RowProgramKind::MAP)) {
    return false;
  }
  if (ep.kind == kernelspec::RowProgramKind::CAST &&
      (ep.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
       ep.castPairs.size() != 1 || ep.castPairs[0].source != 0)) {
    return false;
  }
  if (mm.slot.outputs.size() != 1 || ep.slot.inputs.size() != 1 || ep.slot.outputs.size() != 1) {
    return false;
  }
  if (rangePlan.kernel.outputs.size() != 1 || rangePlan.kernel.inputs.size() != mm.slot.inputs.size() ||
      !rangePlan.kernel.runtimeStateSources.empty() || !mm.runtimeState.empty() || !ep.runtimeState.empty()) {
    return false;
  }
  if (rangePlan.inputs.size() != 2 || rangePlan.outputs.size() != 2 ||
      rangePlan.outputs[0].size() != 1 || rangePlan.outputs[0][0] != -1 ||
      rangePlan.outputs[1].size() != 1 || rangePlan.outputs[1][0] != 0 ||
      rangePlan.inputs[1].size() != 1 || rangePlan.inputs[1][0].argument >= 0 ||
      rangePlan.inputs[1][0].member != 0 || rangePlan.inputs[1][0].output != 0) {
    return false;
  }
  const kernelspec::SlotOperand& mmOut = mm.slot.outputs[0];
  const kernelspec::SlotOperand& epOut = ep.slot.outputs[0];
  if (epOut.shape != mmOut.shape || epOut.strides.size() != mmOut.strides.size()) {
    return false;
  }
  const kernelspec::MatmulAddressing& a = mm.matmulAddressing;
  if (a.rightInputs.size() != 1 || a.leftInput < 0 || a.rightInputs[0] < 0 ||
      static_cast<size_t>(a.leftInput) >= rangePlan.inputs[0].size() ||
      static_cast<size_t>(a.rightInputs[0]) >= rangePlan.inputs[0].size()) {
    return false;
  }
  const int leftArgIdx = rangePlan.inputs[0][static_cast<size_t>(a.leftInput)].argument;
  const int rightArgIdx = rangePlan.inputs[0][static_cast<size_t>(a.rightInputs[0])].argument;
  return planCudaSerialMatmulCore(mm, epOut, rangePlan.kernel, stages, leftArgIdx, rightArgIdx, spec);
}

// Emit 2D register-tiled PTX for prefill SERIAL_FMA (M >= 16, N >= 64).
// Each thread accumulates a regM x regN (4x4 or 2x4) FP32 tile in strictly ascending
// k = 0..K-1 fma.rn.f32 order while staging K-slabs into double-buffered shared memory
// via 8-lane-per-row 16-byte/8-byte cp.async loads (<= 36.9 KB shared memory).
TritonIRModule emitCudaSerialMatmul2DPtx(const CudaSerialMatmulSpec& spec,
                                         const kernelspec::DispatchKernel& kernel,
                                         const kernelspec::KernelStages& stages,
                                         const std::vector<int>& memberSlots,
                                         const std::string& kernelPrefix,
                                         bool fusedCast) {
  const int aB = cudaSerialMatmulElemBytes(spec.leftType);
  const int bB = cudaSerialMatmulElemBytes(spec.rightType);
  const int cB = cudaSerialMatmulElemBytes(spec.storeOutType);
  const int blockX = spec.warps * 32;
  const int regM = spec.regM;
  const int regN = spec.regN;
  const int numAcc = regM * regN;
  const bool both2B = (aB == 2 && bB == 2);
  const bool kExactTile = (spec.k % spec.tileK) == 0;
  const bool mExactRows = (spec.m % spec.rowsM) == 0;
  const bool nExactCols = (spec.n % spec.cols) == 0;
  const int sABytes = spec.rowsM * spec.shStrideA * aB;
  const int sBBytes = spec.cols * spec.shStrideB * bB;
  const bool useCpAsync = (spec.smVersion >= 80);
  const bool useDoubleBuf = useCpAsync && (spec.k > spec.tileK) && (2 * (sABytes + sBBytes) <= 49152);
  const int numStages = useDoubleBuf ? 2 : 1;
  const int subVecBytesA = (spec.tileK / 8) * aB;
  const int subVecBytesB = (spec.tileK / 8) * bB;
  const bool strideAAligned = (subVecBytesA >= 4) && ((spec.aStrideM * aB) % subVecBytesA == 0) &&
                              ((spec.aStrideBatch * aB) % subVecBytesA == 0);
  const bool strideBAligned = (subVecBytesB >= 4) && ((spec.bStrideN * bB) % subVecBytesB == 0) &&
                              ((spec.bStrideBatch * bB) % subVecBytesB == 0);
  const bool vecFastA = kExactTile && strideAAligned && (subVecBytesA == 16 || subVecBytesA == 8);
  const bool vecFastB = kExactTile && strideBAligned && (subVecBytesB == 16 || subVecBytesB == 8);
  const int rowsPerPass = spec.warps * 4;
  const int aPasses = spec.rowsM / rowsPerPass;
  const int bPasses = spec.cols / rowsPerPass;
  const std::string kName = kernelPrefix + (fusedCast ? "_s0_matmul_cast" : "_s0_matmul");

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ") {\n"
     << "  .shared .align 16 .b8 sA[" << (sABytes * numStages) << "];\n"
     << "  .shared .align 16 .b8 sB[" << (sBBytes * numStages) << "];\n"
     << "  .reg .pred %p_vecA, %p_vecB, %p_fullChunk, %p_doVec, %p_oob, %p_more;\n"
     << "  .reg .pred %p_inM, %p_inN, %p_kLoop, %p_fullTile, %p_k4, %p_k1, %p_hasNext;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .b32 %r_tid, %r_warp, %r_lane, %r_bid, %r_tmp, %r_bf;\n"
     << "  .reg .b32 %r_subRow, %r_subLane, %r_wRow, %r_subBytesA, %r_subBytesB;\n"
     << "  .reg .b32 %r_batch, %r_mGroup, %r_nGroup, %r_mBase, %r_nBase, %r_ty, %r_tx, %r_mThreadBase, %r_nThreadBase;\n"
     << "  .reg .b32 %r_sArow, %r_sBcol, %r_K, %r_kBase, %r_kNext, %r_activeK, %r_k, %r_kOff, %r_kAbs, %r_kEnd, %r_j, %r_kj, %r_sj;\n"
     << "  .reg .b32 %r_c, %r_colIdx, %r_rowIdx, %r_sA, %r_sB, %r_sRow, %r_s, %r_sAcur, %r_sBcur;\n"
     << "  .reg .b32 %r_sAcomp, %r_sBcomp, %r_sAload, %r_sBload;\n"
     << "  .reg .b32 %v0, %v1, %v2, %v3;\n";
  if (both2B) {
    os << "  .reg .b32 %va<" << (regM * 2) << ">, %vb<" << (regN * 2) << ">;\n"
       << "  .reg .f32 %fa_lo<" << regM << ">, %fa_hi<" << regM << ">, %fb_lo<" << regN << ">, %fb_hi<" << regN << ">;\n";
  } else {
    for (int rm = 0; rm < regM; ++rm) {
      os << "  .reg .f32 %fa" << rm << "_<4>;\n";
    }
    for (int rn = 0; rn < regN; ++rn) {
      os << "  .reg .f32 %fb" << rn << "_<4>;\n";
    }
    os << "  .reg .f32 %fa_lo<" << regM << ">, %fb_lo<" << regN << ">;\n";
  }
  os << "  .reg .f32 %fa, %acc<" << numAcc << ">;\n"
     << "  .reg .u64 %rd_tbl, %rd_A, %rd_B, %rd_C, %rd_aB, %rd_bB, %rd_cB, %rd_aBase, %rd_bBase, %rd_cRow, %rd_kOff, %rd_gRow, %rd_off, %rd_g, %rd_tmp;\n\n"
     << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_A, [%rd_tbl + " << (spec.leftArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_B, [%rd_tbl + " << (spec.rightArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_C, [%rd_tbl + " << (spec.outArgIdx * 8) << "];\n";

  if (strideAAligned) {
    os << "  and.b64 %rd_tmp, %rd_A, " << (subVecBytesA - 1) << ";\n"
       << "  setp.eq.u64 %p_vecA, %rd_tmp, 0;\n";
  } else {
    os << "  setp.eq.u32 %p_vecA, 0, 1;\n";
  }
  if (strideBAligned) {
    os << "  and.b64 %rd_tmp, %rd_B, " << (subVecBytesB - 1) << ";\n"
       << "  setp.eq.u64 %p_vecB, %rd_tmp, 0;\n";
  } else {
    os << "  setp.eq.u32 %p_vecB, 0, 1;\n";
  }

  os << "  mov.u32 %r_tid, %tid.x;\n"
     << "  shr.u32 %r_warp, %r_tid, 5;\n"
     << "  and.b32 %r_lane, %r_tid, 31;\n"
     << "  shr.u32 %r_subRow, %r_lane, 3;\n"
     << "  and.b32 %r_subLane, %r_lane, 7;\n"
     << "  shl.b32 %r_tmp, %r_warp, 2;\n"
     << "  add.u32 %r_wRow, %r_tmp, %r_subRow;\n"
     << "  mul.lo.u32 %r_subBytesA, %r_subLane, " << subVecBytesA << ";\n"
     << "  mul.lo.u32 %r_subBytesB, %r_subLane, " << subVecBytesB << ";\n"
     << "  mov.u32 %r_bid, %ctaid.x;\n"
     << "  mov.u32 %r_sA, sA;\n"
     << "  mov.u32 %r_sB, sB;\n"
     << "  mov.u32 %r_K, " << spec.k << ";\n";

  if (spec.batch == 1) {
    os << "  mov.u32 %r_batch, 0;\n";
    if (spec.mGroups == 1) {
      os << "  mov.u32 %r_mGroup, 0;\n"
         << "  mov.u32 %r_nGroup, %r_bid;\n";
    } else {
      os << "  div.u32 %r_mGroup, %r_bid, " << spec.nGroups << ";\n"
         << "  rem.u32 %r_nGroup, %r_bid, " << spec.nGroups << ";\n";
    }
  } else {
    const int64_t mnGroups = spec.mGroups * spec.nGroups;
    os << "  div.u32 %r_batch, %r_bid, " << mnGroups << ";\n"
       << "  rem.u32 %r_tmp, %r_bid, " << mnGroups << ";\n"
       << "  div.u32 %r_mGroup, %r_tmp, " << spec.nGroups << ";\n"
       << "  rem.u32 %r_nGroup, %r_tmp, " << spec.nGroups << ";\n";
  }
  os << "  mul.lo.u32 %r_mBase, %r_mGroup, " << spec.rowsM << ";\n"
     << "  mul.lo.u32 %r_nBase, %r_nGroup, " << spec.cols << ";\n";

  if (spec.batch == 1) {
    os << "  mov.u64 %rd_aB, %rd_A;\n"
       << "  mov.u64 %rd_bB, %rd_B;\n"
       << "  mov.u64 %rd_cB, %rd_C;\n";
  } else {
    os << "  cvt.u64.u32 %rd_tmp, %r_batch;\n"
       << "  mad.lo.u64 %rd_aB, %rd_tmp, " << (spec.aStrideBatch * aB) << ", %rd_A;\n"
       << "  mad.lo.u64 %rd_bB, %rd_tmp, " << (spec.bStrideBatch * bB) << ", %rd_B;\n"
       << "  mad.lo.u64 %rd_cB, %rd_tmp, " << (spec.cStrideBatch * cB) << ", %rd_C;\n";
  }
  if (spec.mGroups == 1) {
    os << "  mov.u64 %rd_aBase, %rd_aB;\n";
  } else {
    os << "  cvt.u64.u32 %rd_tmp, %r_mBase;\n"
       << "  mad.lo.u64 %rd_aBase, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_aB;\n";
  }
  os << "  cvt.u64.u32 %rd_tmp, %r_nBase;\n"
     << "  mad.lo.u64 %rd_bBase, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_bB;\n";

  os << "  shr.u32 %r_ty, %r_tid, 4;\n"
     << "  and.b32 %r_tx, %r_tid, 15;\n"
     << "  mad.lo.u32 %r_mThreadBase, %r_ty, " << regM << ", %r_mBase;\n"
     << "  add.u32 %r_nThreadBase, %r_nBase, %r_tx;\n";
  if (useDoubleBuf) {
    os << "  mul.lo.u32 %r_sArow, %r_ty, " << (regM * spec.shStrideA * aB) << ";\n"
       << "  mul.lo.u32 %r_sBcol, %r_tx, " << (spec.shStrideB * bB) << ";\n";
  } else {
    os << "  mad.lo.u32 %r_sArow, %r_ty, " << (regM * spec.shStrideA * aB) << ", %r_sA;\n"
       << "  mad.lo.u32 %r_sBcol, %r_tx, " << (spec.shStrideB * bB) << ", %r_sB;\n";
  }

  for (int i = 0; i < numAcc; ++i) {
    os << "  mov.f32 %acc" << i << ", 0f00000000;\n";
  }

  auto emitCpOrVecStore = [&](int vecBytes, bool streamingCg) {
    if (useCpAsync) {
      if (streamingCg && vecBytes == 16) {
        os << "  cp.async.cg.shared.global [%r_s], [%rd_g], 16;\n";
      } else {
        os << "  cp.async.ca.shared.global [%r_s], [%rd_g], " << vecBytes << ";\n";
      }
    } else if (vecBytes == 16) {
      os << "  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd_g];\n"
         << "  st.shared.v4.u32 [%r_s], {%v0, %v1, %v2, %v3};\n";
    } else {
      os << "  ld.global.nc.v2.u32 {%v0, %v1}, [%rd_g];\n"
         << "  st.shared.v2.u32 [%r_s], {%v0, %v1};\n";
    }
  };

  auto emitLoad2D = [&](const char* kBaseReg, const char* sABaseReg, const char* sBBaseReg,
                        const std::string& pfx) {
    // Load A: [rowsM, tileK]
    if (vecFastA) {
      os << "  @!%p_vecA bra " << pfx << "_LA_GEN;\n"
         << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << aB << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_subBytesA;\n"
         << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
         << "  add.u64 %rd_gRow, %rd_aBase, %rd_kOff;\n"
         << "  cvt.u64.u32 %rd_tmp, %r_wRow;\n"
         << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_gRow;\n"
         << "  add.u32 %r_sRow, " << sABaseReg << ", %r_subBytesA;\n"
         << "  mad.lo.u32 %r_sRow, %r_wRow, " << (spec.shStrideA * aB) << ", %r_sRow;\n";
      for (int p = 0; p < aPasses; ++p) {
        const int rowOff = p * rowsPerPass;
        if (!mExactRows) {
          os << "  add.u32 %r_rowIdx, %r_mBase, %r_wRow;\n";
          if (rowOff > 0) {
            os << "  add.u32 %r_rowIdx, %r_rowIdx, " << rowOff << ";\n";
          }
          os << "  setp.ge.u32 %p_oob, %r_rowIdx, " << spec.m << ";\n"
             << "  @%p_oob bra " << pfx << "_LA_F" << p << "_SKIP;\n";
        }
        if (rowOff == 0) {
          os << "  mov.u64 %rd_g, %rd_gRow;\n"
             << "  mov.u32 %r_s, %r_sRow;\n";
        } else {
          os << "  add.u64 %rd_g, %rd_gRow, " << (static_cast<int64_t>(rowOff) * spec.aStrideM * aB) << ";\n"
             << "  add.u32 %r_s, %r_sRow, " << (rowOff * spec.shStrideA * aB) << ";\n";
        }
        emitCpOrVecStore(subVecBytesA, false);
        if (!mExactRows) {
          os << pfx << "_LA_F" << p << "_SKIP:\n";
        }
      }
      os << "  bra " << pfx << "_LA_DONE;\n"
         << pfx << "_LA_GEN:\n";
    }
    os << "  mov.u32 %r_c, %r_warp;\n"
       << pfx << "_LA_LOOP:\n"
       << "  setp.ge.u32 %p_inM, %r_c, " << spec.rowsM << ";\n"
       << "  @%p_inM bra " << pfx << "_LA_DONE;\n"
       << "  add.u32 %r_rowIdx, %r_mBase, %r_c;\n"
       << "  setp.ge.u32 %p_oob, %r_rowIdx, " << spec.m << ";\n"
       << "  @%p_oob bra " << pfx << "_LA_NEXT;\n"
       << "  cvt.u64.u32 %rd_tmp, %r_rowIdx;\n"
       << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_aB;\n"
       << "  mad.lo.u32 %r_sRow, %r_c, " << (spec.shStrideA * aB) << ", " << sABaseReg << ";\n";
    emitPtxWarpLoadRow(os, spec.leftType, spec.tileK, kBaseReg, "%rd_gRow", "%r_sRow", "%p_vecA",
                       pfx + "_LA", useCpAsync, false);
    os << pfx << "_LA_NEXT:\n"
       << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
       << "  bra " << pfx << "_LA_LOOP;\n"
       << pfx << "_LA_DONE:\n";

    // Load B: [cols, tileK]
    if (vecFastB) {
      os << "  @!%p_vecB bra " << pfx << "_LB_GEN;\n"
         << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << bB << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_subBytesB;\n"
         << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
         << "  add.u64 %rd_gRow, %rd_bBase, %rd_kOff;\n"
         << "  cvt.u64.u32 %rd_tmp, %r_wRow;\n"
         << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_gRow;\n"
         << "  add.u32 %r_sRow, " << sBBaseReg << ", %r_subBytesB;\n"
         << "  mad.lo.u32 %r_sRow, %r_wRow, " << (spec.shStrideB * bB) << ", %r_sRow;\n";
      for (int p = 0; p < bPasses; ++p) {
        const int colOff = p * rowsPerPass;
        if (!nExactCols) {
          os << "  add.u32 %r_colIdx, %r_nBase, %r_wRow;\n";
          if (colOff > 0) {
            os << "  add.u32 %r_colIdx, %r_colIdx, " << colOff << ";\n";
          }
          os << "  setp.ge.u32 %p_oob, %r_colIdx, " << spec.n << ";\n"
             << "  @%p_oob bra " << pfx << "_LB_F" << p << "_SKIP;\n";
        }
        if (colOff == 0) {
          os << "  mov.u64 %rd_g, %rd_gRow;\n"
             << "  mov.u32 %r_s, %r_sRow;\n";
        } else {
          os << "  add.u64 %rd_g, %rd_gRow, " << (static_cast<int64_t>(colOff) * spec.bStrideN * bB) << ";\n"
             << "  add.u32 %r_s, %r_sRow, " << (colOff * spec.shStrideB * bB) << ";\n";
        }
        emitCpOrVecStore(subVecBytesB, true);
        if (!nExactCols) {
          os << pfx << "_LB_F" << p << "_SKIP:\n";
        }
      }
      os << "  bra " << pfx << "_LB_DONE;\n"
         << pfx << "_LB_GEN:\n";
    }
    os << "  mov.u32 %r_c, %r_warp;\n"
       << pfx << "_LB_LOOP:\n"
       << "  setp.ge.u32 %p_inN, %r_c, " << spec.cols << ";\n"
       << "  @%p_inN bra " << pfx << "_LB_DONE;\n"
       << "  add.u32 %r_colIdx, %r_nBase, %r_c;\n"
       << "  setp.ge.u32 %p_oob, %r_colIdx, " << spec.n << ";\n"
       << "  @%p_oob bra " << pfx << "_LB_NEXT;\n"
       << "  cvt.u64.u32 %rd_tmp, %r_colIdx;\n"
       << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_bB;\n"
       << "  mad.lo.u32 %r_sRow, %r_c, " << (spec.shStrideB * bB) << ", " << sBBaseReg << ";\n";
    emitPtxWarpLoadRow(os, spec.rightType, spec.tileK, kBaseReg, "%rd_gRow", "%r_sRow", "%p_vecB",
                       pfx + "_LB", useCpAsync, true);
    os << pfx << "_LB_NEXT:\n"
       << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
       << "  bra " << pfx << "_LB_LOOP;\n"
       << pfx << "_LB_DONE:\n";
    if (useCpAsync) {
      os << "  cp.async.commit_group;\n";
    }
  };

  os << "  mov.u32 %r_kBase, 0;\n";
  if (useDoubleBuf) {
    os << "  mov.u32 %r_sAcomp, %r_sA;\n"
       << "  mov.u32 %r_sBcomp, %r_sB;\n"
       << "  add.u32 %r_sAload, %r_sA, " << sABytes << ";\n"
       << "  add.u32 %r_sBload, %r_sB, " << sBBytes << ";\n";
    emitLoad2D("%r_kBase", "%r_sAcomp", "%r_sBcomp", "PRO");
    os << "K_LOOP:\n"
       << "  add.u32 %r_kNext, %r_kBase, " << spec.tileK << ";\n"
       << "  setp.lt.u32 %p_hasNext, %r_kNext, %r_K;\n"
       << "  @!%p_hasNext bra WAIT_LAST;\n";
    emitLoad2D("%r_kNext", "%r_sAload", "%r_sBload", "PF");
    os << "  cp.async.wait_group 1;\n"
       << "  bra SYNC_COMP;\n"
       << "WAIT_LAST:\n"
       << "  cp.async.wait_group 0;\n"
       << "SYNC_COMP:\n";
  } else {
    os << "K_LOOP:\n"
       << "  setp.ge.u32 %p_kLoop, %r_kBase, %r_K;\n"
       << "  @%p_kLoop bra K_DONE;\n";
    emitLoad2D("%r_kBase", "%r_sA", "%r_sB", "S0");
    if (useCpAsync) {
      os << "  cp.async.wait_group 0;\n";
    }
  }
  os << "  bar.sync 0;\n"
     << "  mov.u32 %r_k, 0;\n";
  if (useDoubleBuf) {
    os << "  add.u32 %r_sAcur, %r_sAcomp, %r_sArow;\n"
       << "  add.u32 %r_sBcur, %r_sBcomp, %r_sBcol;\n";
  } else {
    os << "  mov.u32 %r_sAcur, %r_sArow;\n"
       << "  mov.u32 %r_sBcur, %r_sBcol;\n";
  }
  if (!kExactTile) {
    os << "  sub.u32 %r_activeK, %r_K, %r_kBase;\n"
       << "  min.u32 %r_activeK, %r_activeK, " << spec.tileK << ";\n"
       << "  setp.eq.u32 %p_fullTile, %r_activeK, " << spec.tileK << ";\n"
       << "  @!%p_fullTile bra ACC_TAIL;\n";
  }

  os << "ACC_UNROLL:\n";
  if (both2B) {
    for (int rm = 0; rm < regM; ++rm) {
      os << "  ld.shared.v2.u32 {%va" << (rm * 2) << ", %va" << (rm * 2 + 1)
         << "}, [%r_sAcur + " << (rm * spec.shStrideA * aB) << "];\n";
    }
    for (int rn = 0; rn < regN; ++rn) {
      os << "  ld.shared.v2.u32 {%vb" << (rn * 2) << ", %vb" << (rn * 2 + 1)
         << "}, [%r_sBcur + " << (rn * 16 * spec.shStrideB * bB) << "];\n";
    }
    for (int u = 0; u < 2; ++u) {
      for (int rm = 0; rm < regM; ++rm) {
        const std::string vaReg = "%va" + std::to_string(rm * 2 + u);
        const std::string loReg = "%fa_lo" + std::to_string(rm);
        const std::string hiReg = "%fa_hi" + std::to_string(rm);
        emitPtxUnpack2ToF32(os, spec.leftType, vaReg.c_str(), loReg.c_str(), hiReg.c_str());
      }
      for (int rn = 0; rn < regN; ++rn) {
        const std::string vbReg = "%vb" + std::to_string(rn * 2 + u);
        const std::string loReg = "%fb_lo" + std::to_string(rn);
        const std::string hiReg = "%fb_hi" + std::to_string(rn);
        emitPtxUnpack2ToF32(os, spec.rightType, vbReg.c_str(), loReg.c_str(), hiReg.c_str());
      }
      for (int rm = 0; rm < regM; ++rm) {
        for (int rn = 0; rn < regN; ++rn) {
          os << "  fma.rn.f32 %acc" << (rm * regN + rn) << ", %fa_lo" << rm << ", %fb_lo" << rn
             << ", %acc" << (rm * regN + rn) << ";\n";
        }
      }
      for (int rm = 0; rm < regM; ++rm) {
        for (int rn = 0; rn < regN; ++rn) {
          os << "  fma.rn.f32 %acc" << (rm * regN + rn) << ", %fa_hi" << rm << ", %fb_hi" << rn
             << ", %acc" << (rm * regN + rn) << ";\n";
        }
      }
    }
  } else {
    for (int rm = 0; rm < regM; ++rm) {
      const std::string pfxA = "%fa" + std::to_string(rm) + "_";
      emitPtxLoadShared4ToF32(os, spec.leftType, pfxA.c_str(), "%r_sAcur", rm * spec.shStrideA * aB);
    }
    for (int rn = 0; rn < regN; ++rn) {
      const std::string pfxB = "%fb" + std::to_string(rn) + "_";
      emitPtxLoadShared4ToF32(os, spec.rightType, pfxB.c_str(), "%r_sBcur", rn * 16 * spec.shStrideB * bB);
    }
    for (int u = 0; u < 4; ++u) {
      for (int rm = 0; rm < regM; ++rm) {
        for (int rn = 0; rn < regN; ++rn) {
          os << "  fma.rn.f32 %acc" << (rm * regN + rn) << ", %fa" << rm << "_" << u
             << ", %fb" << rn << "_" << u << ", %acc" << (rm * regN + rn) << ";\n";
        }
      }
    }
  }
  os << "  add.u32 %r_sAcur, %r_sAcur, " << (4 * aB) << ";\n"
     << "  add.u32 %r_sBcur, %r_sBcur, " << (4 * bB) << ";\n"
     << "  add.u32 %r_k, %r_k, 4;\n"
     << "  setp.lt.u32 %p_k4, %r_k, " << spec.tileK << ";\n"
     << "  @%p_k4 bra ACC_UNROLL;\n";

  if (!kExactTile) {
    os << "  bra ACC_DONE;\n"
       << "ACC_TAIL:\n"
       << "  setp.ge.u32 %p_k1, %r_k, %r_activeK;\n"
       << "  @%p_k1 bra ACC_DONE;\n";
    for (int rm = 0; rm < regM; ++rm) {
      const std::string dst = "%fa_lo" + std::to_string(rm);
      emitPtxLoadSharedToF32(os, spec.leftType, dst.c_str(), "%r_sAcur", rm * spec.shStrideA * aB);
    }
    for (int rn = 0; rn < regN; ++rn) {
      const std::string dst = "%fb_lo" + std::to_string(rn);
      emitPtxLoadSharedToF32(os, spec.rightType, dst.c_str(), "%r_sBcur", rn * 16 * spec.shStrideB * bB);
    }
    for (int rm = 0; rm < regM; ++rm) {
      for (int rn = 0; rn < regN; ++rn) {
        os << "  fma.rn.f32 %acc" << (rm * regN + rn) << ", %fa_lo" << rm << ", %fb_lo" << rn
           << ", %acc" << (rm * regN + rn) << ";\n";
      }
    }
    os << "  add.u32 %r_sAcur, %r_sAcur, " << aB << ";\n"
       << "  add.u32 %r_sBcur, %r_sBcur, " << bB << ";\n"
       << "  add.u32 %r_k, %r_k, 1;\n"
       << "  bra ACC_TAIL;\n";
  }
  os << "ACC_DONE:\n";

  if (useDoubleBuf) {
    os << "  @!%p_hasNext bra K_DONE;\n"
       << "  bar.sync 0;\n"
       << "  mov.u32 %r_tmp, %r_sAcomp;\n"
       << "  mov.u32 %r_sAcomp, %r_sAload;\n"
       << "  mov.u32 %r_sAload, %r_tmp;\n"
       << "  mov.u32 %r_tmp, %r_sBcomp;\n"
       << "  mov.u32 %r_sBcomp, %r_sBload;\n"
       << "  mov.u32 %r_sBload, %r_tmp;\n"
       << "  mov.u32 %r_kBase, %r_kNext;\n"
       << "  bra K_LOOP;\n";
  } else {
    os << "  bar.sync 0;\n"
       << "  add.u32 %r_kBase, %r_kBase, " << spec.tileK << ";\n"
       << "  bra K_LOOP;\n";
  }

  os << "K_DONE:\n";
  for (int rm = 0; rm < regM; ++rm) {
    os << "  add.u32 %r_rowIdx, %r_mThreadBase, " << rm << ";\n"
       << "  setp.ge.u32 %p_inM, %r_rowIdx, " << spec.m << ";\n"
       << "  @%p_inM bra ST_R" << rm << "_DONE;\n"
       << "  cvt.u64.u32 %rd_tmp, %r_rowIdx;\n"
       << "  mad.lo.u64 %rd_cRow, %rd_tmp, " << (spec.cStrideM * cB) << ", %rd_cB;\n";
    for (int rn = 0; rn < regN; ++rn) {
      os << "  add.u32 %r_colIdx, %r_nThreadBase, " << (rn * 16) << ";\n"
         << "  setp.ge.u32 %p_inN, %r_colIdx, " << spec.n << ";\n"
         << "  @%p_inN bra ST_R" << rm << "_C" << rn << "_SKIP;\n"
         << "  mul.wide.u32 %rd_off, %r_colIdx, " << cB << ";\n"
         << "  add.u64 %rd_g, %rd_cRow, %rd_off;\n";
      const std::string accName = "%acc" + std::to_string(rm * regN + rn);
      emitPtxCastAndStoreGlobalFromF32(os, spec.matmulOutType, spec.storeOutType, "%rd_g", accName.c_str());
      os << "ST_R" << rm << "_C" << rn << "_SKIP:\n";
    }
    os << "ST_R" << rm << "_DONE:\n";
  }
  os << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.warps;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.totalBlocks);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

// Coalesced shared-memory K-slab PTX emitter for CUDA SERIAL_FMA matmuls (and
// fused [matmul, cast] ranges) when B is stored K-contiguous (stride(K) == 1,
// stride(N) > 1), matching Vulkan's VulkanCoalescedMatmulToSpirv and native
// MmulHelper::matmulSerial bit-for-bit. Preserves strictly ascending k = 0..K-1
// IEEE-754 single-rounding fma.rn.f32 accumulation while loading K-slabs with
// 16-byte coalesced ld.global.nc.v4.u32.
TritonIRModule emitCudaSerialMatmulPtx(const CudaSerialMatmulSpec& spec,
                                       const kernelspec::DispatchKernel& kernel,
                                       const kernelspec::KernelStages& stages,
                                       const std::vector<int>& memberSlots,
                                       const std::string& kernelPrefix,
                                       bool fusedCast) {
  if (spec.tile2d) {
    return emitCudaSerialMatmul2DPtx(spec, kernel, stages, memberSlots, kernelPrefix, fusedCast);
  }
  const int aB = cudaSerialMatmulElemBytes(spec.leftType);
  const int bB = cudaSerialMatmulElemBytes(spec.rightType);
  const int cB = cudaSerialMatmulElemBytes(spec.storeOutType);
  const int blockX = spec.warps * 32;
  const int accRows = spec.mParallel ? 1 : spec.rowsM;
  const bool unroll8 = (aB == 2 && bB == 2);
  const int unrollStep = unroll8 ? 8 : 4;
  const bool pipe16 = unroll8 && (accRows == 1) && ((spec.tileK % 16) == 0);
  const bool interleaveAcc = unroll8 && (accRows >= 2) && (accRows <= 8);
  const bool kExactTile = (spec.k % spec.tileK) == 0;
  const bool mExactRows = (spec.m % spec.rowsM) == 0;
  const bool nExactCols = (spec.n % spec.cols) == 0;
  const int sABytes = spec.rowsM * spec.shStrideA * aB;
  const int sBBytes = spec.cols * spec.shStrideB * bB;
  const bool useCpAsync = (spec.smVersion >= 80);
  const bool useDoubleBuf = useCpAsync && (spec.k > spec.tileK) && (2 * (sABytes + sBBytes) <= 32768);
  const int numStages = useDoubleBuf ? 2 : 1;
  const int vecBytesA = (spec.tileK / 32) * aB;
  const int vecBytesB = (spec.tileK / 32) * bB;
  const bool vecFastA = kExactTile && (vecBytesA == 16 || vecBytesA == 8 || vecBytesA == 4);
  const bool vecFastB = kExactTile && (vecBytesB == 16 || vecBytesB == 8 || vecBytesB == 4);
  const bool strideAAligned = (vecBytesA >= 4) &&
                              (spec.m == 1 || (spec.aStrideM * aB) % vecBytesA == 0) &&
                              (spec.batch == 1 || (spec.aStrideBatch * aB) % vecBytesA == 0);
  const bool strideBAligned = (vecBytesB >= 4) &&
                              (spec.n == 1 || (spec.bStrideN * bB) % vecBytesB == 0) &&
                              (spec.batch == 1 || (spec.bStrideBatch * bB) % vecBytesB == 0);
  const std::string kName = kernelPrefix + (fusedCast ? "_s0_matmul_cast" : "_s0_matmul");

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ") {\n"
     << "  .shared .align 16 .b8 sA[" << (sABytes * numStages) << "];\n"
     << "  .shared .align 16 .b8 sB[" << (sBBytes * numStages) << "];\n"
     << "  .reg .pred %p_vecA, %p_vecB, %p_fullChunk, %p_doVec, %p_oob, %p_more;\n"
     << "  .reg .pred %p_inM, %p_inN, %p_active, %p_warp0, %p_kLoop, %p_fullTile, %p_k4, %p_k1, %p_hasNext;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .b32 %r_tid, %r_warp, %r_lane, %r_bid, %r_tmp, %r_bf;\n"
     << "  .reg .b32 %r_batch, %r_mGroup, %r_nGroup, %r_mBase, %r_nBase, %r_myCol, %r_myRow;\n"
     << "  .reg .b32 %r_colLocal, %r_rowLocal, %r_sArow, %r_laneBytesA, %r_laneBytesB;\n"
     << "  .reg .b32 %r_K, %r_kBase, %r_kNext, %r_activeK, %r_k, %r_kOff, %r_kAbs, %r_kEnd, %r_j, %r_kj, %r_sj;\n"
     << "  .reg .b32 %r_c, %r_colIdx, %r_rowIdx, %r_sA, %r_sB, %r_sRow, %r_s, %r_sBcol, %r_sAcur, %r_sBcur;\n"
     << "  .reg .b32 %r_sAcomp, %r_sBcomp, %r_sAload, %r_sBload;\n"
     << "  .reg .b32 %v0, %v1, %v2, %v3, %vb0, %vb1, %vb2, %vb3;\n";
  if (pipe16) {
    os << "  .reg .b32 %na0, %na1, %na2, %na3, %nb0, %nb1, %nb2, %nb3;\n";
  }
  if (interleaveAcc) {
    os << "  .reg .b32 %va<" << (accRows * 4) << ">;\n"
       << "  .reg .f32 %fa_hi<" << accRows << ">;\n";
  }
  os << "  .reg .u64 %rd_tbl, %rd_A, %rd_B, %rd_C, %rd_aB, %rd_bB, %rd_cB, %rd_aBase, %rd_bBase, %rd_kOff, %rd_gRow, %rd_off, %rd_g, %rd_tmp;\n"
     << "  .reg .f32 %fa, %fb, %fa<4>, %fb<8>, %acc<" << accRows << ">;\n\n"
     << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_A, [%rd_tbl + " << (spec.leftArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_B, [%rd_tbl + " << (spec.rightArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_C, [%rd_tbl + " << (spec.outArgIdx * 8) << "];\n";

  if (strideAAligned) {
    os << "  and.b64 %rd_tmp, %rd_A, " << (vecBytesA - 1) << ";\n"
       << "  setp.eq.u64 %p_vecA, %rd_tmp, 0;\n";
  } else {
    os << "  setp.eq.u32 %p_vecA, 0, 1;\n";
  }
  if (strideBAligned) {
    os << "  and.b64 %rd_tmp, %rd_B, " << (vecBytesB - 1) << ";\n"
       << "  setp.eq.u64 %p_vecB, %rd_tmp, 0;\n";
  } else {
    os << "  setp.eq.u32 %p_vecB, 0, 1;\n";
  }

  os << "  mov.u32 %r_tid, %tid.x;\n"
     << "  shr.u32 %r_warp, %r_tid, 5;\n"
     << "  and.b32 %r_lane, %r_tid, 31;\n"
     << "  mov.u32 %r_bid, %ctaid.x;\n"
     << "  mov.u32 %r_sA, sA;\n"
     << "  mov.u32 %r_sB, sB;\n"
     << "  mov.u32 %r_K, " << spec.k << ";\n"
     << "  mul.lo.u32 %r_laneBytesA, %r_lane, " << vecBytesA << ";\n"
     << "  mul.lo.u32 %r_laneBytesB, %r_lane, " << vecBytesB << ";\n";

  if (spec.batch == 1) {
    os << "  mov.u32 %r_batch, 0;\n";
    if (spec.mGroups == 1) {
      os << "  mov.u32 %r_mGroup, 0;\n"
         << "  mov.u32 %r_nGroup, %r_bid;\n";
    } else {
      os << "  div.u32 %r_mGroup, %r_bid, " << spec.nGroups << ";\n"
         << "  rem.u32 %r_nGroup, %r_bid, " << spec.nGroups << ";\n";
    }
  } else {
    const int64_t mnGroups = spec.mGroups * spec.nGroups;
    os << "  div.u32 %r_batch, %r_bid, " << mnGroups << ";\n"
       << "  rem.u32 %r_tmp, %r_bid, " << mnGroups << ";\n"
       << "  div.u32 %r_mGroup, %r_tmp, " << spec.nGroups << ";\n"
       << "  rem.u32 %r_nGroup, %r_tmp, " << spec.nGroups << ";\n";
  }
  os << "  mul.lo.u32 %r_mBase, %r_mGroup, " << spec.rowsM << ";\n"
     << "  mul.lo.u32 %r_nBase, %r_nGroup, " << spec.cols << ";\n";

  if (spec.batch == 1) {
    os << "  mov.u64 %rd_aB, %rd_A;\n"
       << "  mov.u64 %rd_bB, %rd_B;\n"
       << "  mov.u64 %rd_cB, %rd_C;\n";
  } else {
    os << "  cvt.u64.u32 %rd_tmp, %r_batch;\n"
       << "  mad.lo.u64 %rd_aB, %rd_tmp, " << (spec.aStrideBatch * aB) << ", %rd_A;\n"
       << "  mad.lo.u64 %rd_bB, %rd_tmp, " << (spec.bStrideBatch * bB) << ", %rd_B;\n"
       << "  mad.lo.u64 %rd_cB, %rd_tmp, " << (spec.cStrideBatch * cB) << ", %rd_C;\n";
  }
  if (spec.mGroups == 1) {
    os << "  mov.u64 %rd_aBase, %rd_aB;\n";
  } else {
    os << "  cvt.u64.u32 %rd_tmp, %r_mBase;\n"
       << "  mad.lo.u64 %rd_aBase, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_aB;\n";
  }
  os << "  cvt.u64.u32 %rd_tmp, %r_nBase;\n"
     << "  mad.lo.u64 %rd_bBase, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_bB;\n";

  for (int r = 0; r < accRows; ++r) {
    os << "  mov.f32 %acc" << r << ", 0f00000000;\n";
  }

  if (spec.mParallel) {
    if (spec.cols == 1) {
      os << "  mov.u32 %r_rowLocal, %r_tid;\n"
         << "  mov.u32 %r_colLocal, 0;\n";
    } else if ((spec.cols & (spec.cols - 1)) == 0) {
      int colShift = 0;
      for (int t = spec.cols; t > 1; t >>= 1) ++colShift;
      os << "  shr.u32 %r_rowLocal, %r_tid, " << colShift << ";\n"
         << "  and.b32 %r_colLocal, %r_tid, " << (spec.cols - 1) << ";\n";
    } else {
      os << "  div.u32 %r_rowLocal, %r_tid, " << spec.cols << ";\n"
         << "  rem.u32 %r_colLocal, %r_tid, " << spec.cols << ";\n";
    }
    os << "  add.u32 %r_myCol, %r_nBase, %r_colLocal;\n"
       << "  add.u32 %r_myRow, %r_mBase, %r_rowLocal;\n"
       << "  setp.lt.u32 %p_inN, %r_tid, " << (spec.cols * spec.rowsM) << ";\n"
       << "  setp.lt.u32 %p_active, %r_myCol, " << spec.n << ";\n"
       << "  setp.lt.u32 %p_inM, %r_myRow, " << spec.m << ";\n"
       << "  and.pred %p_active, %p_inN, %p_active;\n"
       << "  and.pred %p_active, %p_active, %p_inM;\n";
    if (useDoubleBuf) {
      os << "  mul.lo.u32 %r_sBcol, %r_colLocal, " << (spec.shStrideB * bB) << ";\n"
         << "  mul.lo.u32 %r_sArow, %r_rowLocal, " << (spec.shStrideA * aB) << ";\n";
    } else {
      os << "  mad.lo.u32 %r_sBcol, %r_colLocal, " << (spec.shStrideB * bB) << ", %r_sB;\n"
         << "  mad.lo.u32 %r_sArow, %r_rowLocal, " << (spec.shStrideA * aB) << ", %r_sA;\n";
    }
  } else {
    os << "  add.u32 %r_myCol, %r_nBase, %r_tid;\n"
       << "  setp.lt.u32 %p_inN, %r_tid, " << spec.cols << ";\n"
       << "  setp.lt.u32 %p_active, %r_myCol, " << spec.n << ";\n"
       << "  and.pred %p_active, %p_inN, %p_active;\n";
    if (useDoubleBuf) {
      os << "  mul.lo.u32 %r_sBcol, %r_tid, " << (spec.shStrideB * bB) << ";\n"
         << "  mov.u32 %r_sArow, 0;\n";
    } else {
      os << "  mad.lo.u32 %r_sBcol, %r_tid, " << (spec.shStrideB * bB) << ", %r_sB;\n"
         << "  mov.u32 %r_sArow, %r_sA;\n";
    }
  }

  auto emitCpOrVecStore = [&](int vecBytes, bool streamingCg) {
    if (useCpAsync) {
      if (streamingCg && vecBytes == 16) {
        os << "  cp.async.cg.shared.global [%r_s], [%rd_g], 16;\n";
      } else {
        os << "  cp.async.ca.shared.global [%r_s], [%rd_g], " << vecBytes << ";\n";
      }
    } else if (vecBytes == 16) {
      os << "  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd_g];\n"
         << "  st.shared.v4.u32 [%r_s], {%v0, %v1, %v2, %v3};\n";
    } else if (vecBytes == 8) {
      os << "  ld.global.nc.v2.u32 {%v0, %v1}, [%rd_g];\n"
         << "  st.shared.v2.u32 [%r_s], {%v0, %v1};\n";
    } else {
      os << "  ld.global.nc.b32 %v0, [%rd_g];\n"
         << "  st.shared.b32 [%r_s], %v0;\n";
    }
  };

  auto emitLoadTile = [&](const char* kBaseReg, const char* sABaseReg, const char* sBBaseReg,
                          const std::string& pfx) {
    if (vecFastA && mExactRows && spec.warps == 1) {
      os << "  @!%p_vecA bra " << pfx << "_LA_GEN;\n"
         << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << aB << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_laneBytesA;\n"
         << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
         << "  add.u64 %rd_gRow, %rd_aBase, %rd_kOff;\n"
         << "  add.u32 %r_sRow, " << sABaseReg << ", %r_laneBytesA;\n";
      for (int r = 0; r < spec.rowsM; ++r) {
        if (r == 0) {
          os << "  mov.u64 %rd_g, %rd_gRow;\n"
             << "  mov.u32 %r_s, %r_sRow;\n";
        } else {
          os << "  add.u64 %rd_g, %rd_gRow, " << (static_cast<int64_t>(r) * spec.aStrideM * aB) << ";\n"
             << "  add.u32 %r_s, %r_sRow, " << (r * spec.shStrideA * aB) << ";\n";
        }
        emitCpOrVecStore(vecBytesA, false);
      }
      os << "  bra " << pfx << "_LOAD_B;\n"
         << pfx << "_LA_GEN:\n";
    }
    if (spec.warps > 1 && spec.rowsM >= 2) {
      if (vecFastA && mExactRows) {
        const int aIters = (spec.rowsM + spec.warps - 1) / spec.warps;
        os << "  @!%p_vecA bra " << pfx << "_LA_GEN_M;\n"
           << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << aB << ";\n"
           << "  cvt.u64.u32 %rd_tmp, %r_laneBytesA;\n"
           << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
           << "  add.u64 %rd_gRow, %rd_aBase, %rd_kOff;\n"
           << "  add.u32 %r_sRow, " << sABaseReg << ", %r_laneBytesA;\n";
        if (aIters <= 8) {
          os << "  cvt.u64.u32 %rd_tmp, %r_warp;\n"
             << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_gRow;\n"
             << "  mad.lo.u32 %r_sRow, %r_warp, " << (spec.shStrideA * aB) << ", %r_sRow;\n";
          for (int i = 0; i < aIters; ++i) {
            const int rowBase = i * spec.warps;
            const bool isTailIter = (rowBase + spec.warps > spec.rowsM);
            if (isTailIter) {
              os << "  add.u32 %r_c, %r_warp, " << rowBase << ";\n"
                 << "  setp.ge.u32 %p_inM, %r_c, " << spec.rowsM << ";\n"
                 << "  @%p_inM bra " << pfx << "_LOAD_B;\n";
            }
            if (i == 0) {
              os << "  mov.u64 %rd_g, %rd_gRow;\n"
                 << "  mov.u32 %r_s, %r_sRow;\n";
            } else {
              os << "  add.u64 %rd_g, %rd_gRow, " << (static_cast<int64_t>(rowBase) * spec.aStrideM * aB) << ";\n"
                 << "  add.u32 %r_s, %r_sRow, " << (rowBase * spec.shStrideA * aB) << ";\n";
            }
            emitCpOrVecStore(vecBytesA, false);
          }
          os << "  bra " << pfx << "_LOAD_B;\n";
        } else {
          os << "  mov.u32 %r_c, %r_warp;\n"
             << pfx << "_LA_FAST_LOOP:\n"
             << "  setp.ge.u32 %p_inM, %r_c, " << spec.rowsM << ";\n"
             << "  @%p_inM bra " << pfx << "_LOAD_B;\n"
             << "  cvt.u64.u32 %rd_tmp, %r_c;\n"
             << "  mad.lo.u64 %rd_g, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_gRow;\n"
             << "  mad.lo.u32 %r_s, %r_c, " << (spec.shStrideA * aB) << ", %r_sRow;\n";
          emitCpOrVecStore(vecBytesA, false);
          os << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
             << "  bra " << pfx << "_LA_FAST_LOOP;\n";
        }
        os << pfx << "_LA_GEN_M:\n";
      }
      os << "  mov.u32 %r_c, %r_warp;\n"
         << pfx << "_LA_LOOP:\n"
         << "  setp.ge.u32 %p_inM, %r_c, " << spec.rowsM << ";\n"
         << "  @%p_inM bra " << pfx << "_LOAD_B;\n"
         << "  add.u32 %r_rowIdx, %r_mBase, %r_c;\n"
         << "  setp.ge.u32 %p_oob, %r_rowIdx, " << spec.m << ";\n"
         << "  @%p_oob bra " << pfx << "_LA_NEXT;\n"
         << "  cvt.u64.u32 %rd_tmp, %r_rowIdx;\n"
         << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_aB;\n"
         << "  mad.lo.u32 %r_sRow, %r_c, " << (spec.shStrideA * aB) << ", " << sABaseReg << ";\n";
      emitPtxWarpLoadRow(os, spec.leftType, spec.tileK, kBaseReg, "%rd_gRow", "%r_sRow", "%p_vecA",
                         pfx + "_LA", useCpAsync, false);
      os << pfx << "_LA_NEXT:\n"
         << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
         << "  bra " << pfx << "_LA_LOOP;\n";
    } else {
      if (spec.warps > 1) {
        os << "  setp.ne.u32 %p_warp0, %r_warp, 0;\n"
           << "  @%p_warp0 bra " << pfx << "_LOAD_B;\n";
      }
      for (int r = 0; r < spec.rowsM; ++r) {
        os << "  add.u32 %r_rowIdx, %r_mBase, " << r << ";\n"
           << "  setp.ge.u32 %p_inM, %r_rowIdx, " << spec.m << ";\n"
           << "  @%p_inM bra " << pfx << "_LA_" << r << "_skip;\n"
           << "  cvt.u64.u32 %rd_tmp, %r_rowIdx;\n"
           << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.aStrideM * aB) << ", %rd_aB;\n"
           << "  add.u32 %r_sRow, " << sABaseReg << ", " << (r * spec.shStrideA * aB) << ";\n";
        emitPtxWarpLoadRow(os, spec.leftType, spec.tileK, kBaseReg, "%rd_gRow", "%r_sRow", "%p_vecA",
                           pfx + "_LA_" + std::to_string(r), useCpAsync, false);
        os << pfx << "_LA_" << r << "_skip:\n";
      }
    }

    os << pfx << "_LOAD_B:\n";
    const int bIters = (spec.cols + spec.warps - 1) / spec.warps;
    if (vecFastB && ((spec.cols % spec.warps) == 0) && bIters <= 8) {
      os << "  @!%p_vecB bra " << pfx << "_LB_GEN;\n"
         << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << bB << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_laneBytesB;\n"
         << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
         << "  add.u64 %rd_gRow, %rd_bBase, %rd_kOff;\n"
         << "  add.u32 %r_sRow, " << sBBaseReg << ", %r_laneBytesB;\n";
      if (!nExactCols) {
        os << "  add.u32 %r_c, %r_nBase, " << spec.cols << ";\n"
           << "  setp.gt.u32 %p_oob, %r_c, " << spec.n << ";\n"
           << "  @%p_oob bra " << pfx << "_LB_FAST_TAIL;\n";
      }
      if (spec.warps > 1) {
        os << "  cvt.u64.u32 %rd_tmp, %r_warp;\n"
           << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_gRow;\n"
           << "  mad.lo.u32 %r_sRow, %r_warp, " << (spec.shStrideB * bB) << ", %r_sRow;\n";
      }
      for (int i = 0; i < bIters; ++i) {
        const int colBase = i * spec.warps;
        if (i == 0) {
          os << "  mov.u64 %rd_g, %rd_gRow;\n"
             << "  mov.u32 %r_s, %r_sRow;\n";
        } else {
          os << "  add.u64 %rd_g, %rd_gRow, " << (static_cast<int64_t>(colBase) * spec.bStrideN * bB) << ";\n"
             << "  add.u32 %r_s, %r_sRow, " << (colBase * spec.shStrideB * bB) << ";\n";
        }
        emitCpOrVecStore(vecBytesB, true);
      }
      os << "  bra " << pfx << "_LB_DONE;\n";
      if (!nExactCols) {
        os << pfx << "_LB_FAST_TAIL:\n"
           << "  mov.u32 %r_c, %r_warp;\n"
           << pfx << "_LB_FAST_LOOP:\n"
           << "  setp.ge.u32 %p_inN, %r_c, " << spec.cols << ";\n"
           << "  @%p_inN bra " << pfx << "_LB_DONE;\n"
           << "  add.u32 %r_colIdx, %r_nBase, %r_c;\n"
           << "  setp.ge.u32 %p_oob, %r_colIdx, " << spec.n << ";\n"
           << "  @%p_oob bra " << pfx << "_LB_FAST_NEXT;\n"
           << "  cvt.u64.u32 %rd_tmp, %r_c;\n"
           << "  mad.lo.u64 %rd_g, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_gRow;\n"
           << "  mad.lo.u32 %r_s, %r_c, " << (spec.shStrideB * bB) << ", %r_sRow;\n";
        emitCpOrVecStore(vecBytesB, true);
        os << pfx << "_LB_FAST_NEXT:\n"
           << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
           << "  bra " << pfx << "_LB_FAST_LOOP;\n";
      }
      os << pfx << "_LB_GEN:\n";
    } else if (vecFastB) {
      os << "  @!%p_vecB bra " << pfx << "_LB_GEN;\n"
         << "  mul.wide.u32 %rd_kOff, " << kBaseReg << ", " << bB << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_laneBytesB;\n"
         << "  add.u64 %rd_kOff, %rd_kOff, %rd_tmp;\n"
         << "  add.u64 %rd_gRow, %rd_bBase, %rd_kOff;\n"
         << "  add.u32 %r_sRow, " << sBBaseReg << ", %r_laneBytesB;\n"
         << "  mov.u32 %r_c, %r_warp;\n"
         << pfx << "_LB_FAST_LOOP:\n"
         << "  setp.ge.u32 %p_inN, %r_c, " << spec.cols << ";\n"
         << "  @%p_inN bra " << pfx << "_LB_DONE;\n";
      if (!nExactCols) {
        os << "  add.u32 %r_colIdx, %r_nBase, %r_c;\n"
           << "  setp.ge.u32 %p_oob, %r_colIdx, " << spec.n << ";\n"
           << "  @%p_oob bra " << pfx << "_LB_FAST_NEXT;\n";
      }
      os << "  cvt.u64.u32 %rd_tmp, %r_c;\n"
         << "  mad.lo.u64 %rd_g, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_gRow;\n"
         << "  mad.lo.u32 %r_s, %r_c, " << (spec.shStrideB * bB) << ", %r_sRow;\n";
      emitCpOrVecStore(vecBytesB, true);
      if (!nExactCols) {
        os << pfx << "_LB_FAST_NEXT:\n";
      }
      os << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
         << "  bra " << pfx << "_LB_FAST_LOOP;\n"
         << pfx << "_LB_GEN:\n";
    }
    os << "  mov.u32 %r_c, %r_warp;\n"
       << pfx << "_LB_LOOP:\n"
       << "  setp.ge.u32 %p_inN, %r_c, " << spec.cols << ";\n"
       << "  @%p_inN bra " << pfx << "_LB_DONE;\n"
       << "  add.u32 %r_colIdx, %r_nBase, %r_c;\n"
       << "  setp.ge.u32 %p_oob, %r_colIdx, " << spec.n << ";\n"
       << "  @%p_oob bra " << pfx << "_LB_NEXT;\n"
       << "  cvt.u64.u32 %rd_tmp, %r_colIdx;\n"
       << "  mad.lo.u64 %rd_gRow, %rd_tmp, " << (spec.bStrideN * bB) << ", %rd_bB;\n"
       << "  mad.lo.u32 %r_sRow, %r_c, " << (spec.shStrideB * bB) << ", " << sBBaseReg << ";\n";
    emitPtxWarpLoadRow(os, spec.rightType, spec.tileK, kBaseReg, "%rd_gRow", "%r_sRow", "%p_vecB",
                       pfx + "_LB", useCpAsync, true);
    os << pfx << "_LB_NEXT:\n"
       << "  add.u32 %r_c, %r_c, " << spec.warps << ";\n"
       << "  bra " << pfx << "_LB_LOOP;\n"
       << pfx << "_LB_DONE:\n";
    if (useCpAsync) {
      os << "  cp.async.commit_group;\n";
    }
  };

  os << "  mov.u32 %r_kBase, 0;\n";
  if (useDoubleBuf) {
    os << "  mov.u32 %r_sAcomp, %r_sA;\n"
       << "  mov.u32 %r_sBcomp, %r_sB;\n"
       << "  add.u32 %r_sAload, %r_sA, " << sABytes << ";\n"
       << "  add.u32 %r_sBload, %r_sB, " << sBBytes << ";\n";
    emitLoadTile("%r_kBase", "%r_sAcomp", "%r_sBcomp", "PRO");
    os << "K_LOOP:\n"
       << "  add.u32 %r_kNext, %r_kBase, " << spec.tileK << ";\n"
       << "  setp.lt.u32 %p_hasNext, %r_kNext, %r_K;\n"
       << "  @!%p_hasNext bra WAIT_LAST;\n";
    emitLoadTile("%r_kNext", "%r_sAload", "%r_sBload", "PF");
    os << "  cp.async.wait_group 1;\n"
       << "  bra SYNC_COMP;\n"
       << "WAIT_LAST:\n"
       << "  cp.async.wait_group 0;\n"
       << "SYNC_COMP:\n";
  } else {
    os << "K_LOOP:\n"
       << "  setp.ge.u32 %p_kLoop, %r_kBase, %r_K;\n"
       << "  @%p_kLoop bra K_DONE;\n";
    emitLoadTile("%r_kBase", "%r_sA", "%r_sB", "S0");
    if (useCpAsync) {
      os << "  cp.async.wait_group 0;\n";
    }
  }

  if (spec.warps == 1) {
    os << "  bar.warp.sync 0xffffffff;\n";
  } else {
    os << "  bar.sync 0;\n";
  }

  os << "  @!%p_active bra ACC_DONE;\n"
     << "  mov.u32 %r_k, 0;\n";
  if (useDoubleBuf) {
    os << "  add.u32 %r_sAcur, %r_sAcomp, %r_sArow;\n"
       << "  add.u32 %r_sBcur, %r_sBcomp, %r_sBcol;\n";
  } else {
    os << "  mov.u32 %r_sAcur, %r_sArow;\n"
       << "  mov.u32 %r_sBcur, %r_sBcol;\n";
  }
  if (!kExactTile) {
    os << "  sub.u32 %r_activeK, %r_K, %r_kBase;\n"
       << "  min.u32 %r_activeK, %r_activeK, " << spec.tileK << ";\n"
       << "  setp.eq.u32 %p_fullTile, %r_activeK, " << spec.tileK << ";\n"
       << "  @!%p_fullTile bra ACC_TAIL;\n";
  }
  if (pipe16) {
    os << "  ld.shared.v4.u32 {%vb0, %vb1, %vb2, %vb3}, [%r_sBcur];\n"
       << "  ld.shared.v4.u32 {%v0, %v1, %v2, %v3}, [%r_sAcur];\n"
       << "ACC_UNROLL:\n"
       << "  ld.shared.v4.u32 {%nb0, %nb1, %nb2, %nb3}, [%r_sBcur + 16];\n"
       << "  ld.shared.v4.u32 {%na0, %na1, %na2, %na3}, [%r_sAcur + 16];\n";
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v0", "%vb0", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v1", "%vb1", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v2", "%vb2", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v3", "%vb3", "%acc0");
    os << "  add.u32 %r_sAcur, %r_sAcur, 32;\n"
       << "  add.u32 %r_sBcur, %r_sBcur, 32;\n"
       << "  add.u32 %r_k, %r_k, 16;\n"
       << "  setp.lt.u32 %p_k4, %r_k, " << spec.tileK << ";\n"
       << "  @%p_k4 ld.shared.v4.u32 {%vb0, %vb1, %vb2, %vb3}, [%r_sBcur];\n"
       << "  @%p_k4 ld.shared.v4.u32 {%v0, %v1, %v2, %v3}, [%r_sAcur];\n";
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%na0", "%nb0", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%na1", "%nb1", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%na2", "%nb2", "%acc0");
    emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%na3", "%nb3", "%acc0");
    os << "  @%p_k4 bra ACC_UNROLL;\n";
  } else {
    os << "ACC_UNROLL:\n";
    if (unroll8) {
      os << "  ld.shared.v4.u32 {%vb0, %vb1, %vb2, %vb3}, [%r_sBcur];\n";
      if (interleaveAcc) {
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb0", "%fb0", "%fb1");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb1", "%fb2", "%fb3");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb2", "%fb4", "%fb5");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb3", "%fb6", "%fb7");
        for (int r = 0; r < accRows; ++r) {
          const int bIdx = r * 4;
          os << "  ld.shared.v4.u32 {%va" << bIdx << ", %va" << (bIdx + 1)
             << ", %va" << (bIdx + 2) << ", %va" << (bIdx + 3) << "}, [%r_sAcur + "
             << (r * spec.shStrideA * aB) << "];\n";
        }
        for (int u = 0; u < 4; ++u) {
          const std::string fbLo = "%fb" + std::to_string(2 * u);
          const std::string fbHi = "%fb" + std::to_string(2 * u + 1);
          for (int r = 0; r < accRows; ++r) {
            const std::string vaReg = "%va" + std::to_string(r * 4 + u);
            const std::string faHi = "%fa_hi" + std::to_string(r);
            const std::string accReg = "%acc" + std::to_string(r);
            emitPtxUnpack2ToF32(os, spec.leftType, vaReg.c_str(), "%fa0", faHi.c_str());
            os << "  fma.rn.f32 " << accReg << ", %fa0, " << fbLo << ", " << accReg << ";\n";
          }
          for (int r = 0; r < accRows; ++r) {
            const std::string faHi = "%fa_hi" + std::to_string(r);
            const std::string accReg = "%acc" + std::to_string(r);
            os << "  fma.rn.f32 " << accReg << ", " << faHi << ", " << fbHi << ", " << accReg << ";\n";
          }
        }
      } else if (accRows > 1) {
        // Unpack the 8 right-operand values once across all M rows instead of
        // re-converting them inside every accRows iteration.
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb0", "%fb0", "%fb1");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb1", "%fb2", "%fb3");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb2", "%fb4", "%fb5");
        emitPtxUnpack2ToF32(os, spec.rightType, "%vb3", "%fb6", "%fb7");
        for (int r = 0; r < accRows; ++r) {
          os << "  ld.shared.v4.u32 {%v0, %v1, %v2, %v3}, [%r_sAcur + " << (r * spec.shStrideA * aB) << "];\n";
          const std::string accReg = "%acc" + std::to_string(r);
          emitPtxUnpack2ToF32(os, spec.leftType, "%v0", "%fa0", "%fa1");
          os << "  fma.rn.f32 " << accReg << ", %fa0, %fb0, " << accReg << ";\n"
             << "  fma.rn.f32 " << accReg << ", %fa1, %fb1, " << accReg << ";\n";
          emitPtxUnpack2ToF32(os, spec.leftType, "%v1", "%fa0", "%fa1");
          os << "  fma.rn.f32 " << accReg << ", %fa0, %fb2, " << accReg << ";\n"
             << "  fma.rn.f32 " << accReg << ", %fa1, %fb3, " << accReg << ";\n";
          emitPtxUnpack2ToF32(os, spec.leftType, "%v2", "%fa0", "%fa1");
          os << "  fma.rn.f32 " << accReg << ", %fa0, %fb4, " << accReg << ";\n"
             << "  fma.rn.f32 " << accReg << ", %fa1, %fb5, " << accReg << ";\n";
          emitPtxUnpack2ToF32(os, spec.leftType, "%v3", "%fa0", "%fa1");
          os << "  fma.rn.f32 " << accReg << ", %fa0, %fb6, " << accReg << ";\n"
             << "  fma.rn.f32 " << accReg << ", %fa1, %fb7, " << accReg << ";\n";
        }
      } else {
        for (int r = 0; r < accRows; ++r) {
          os << "  ld.shared.v4.u32 {%v0, %v1, %v2, %v3}, [%r_sAcur + " << (r * spec.shStrideA * aB) << "];\n";
          const std::string accReg = "%acc" + std::to_string(r);
          emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v0", "%vb0", accReg);
          emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v1", "%vb1", accReg);
          emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v2", "%vb2", accReg);
          emitPtxFmaPacked8Pair(os, spec.leftType, spec.rightType, "%v3", "%vb3", accReg);
        }
      }
    } else {
      emitPtxLoadShared4ToF32(os, spec.rightType, "%fb", "%r_sBcur", 0);
      for (int r = 0; r < accRows; ++r) {
        emitPtxLoadShared4ToF32(os, spec.leftType, "%fa", "%r_sAcur", r * spec.shStrideA * aB);
        for (int u = 0; u < 4; ++u) {
          os << "  fma.rn.f32 %acc" << r << ", %fa" << u << ", %fb" << u << ", %acc" << r << ";\n";
        }
      }
    }
    os << "  add.u32 %r_sAcur, %r_sAcur, " << (unrollStep * aB) << ";\n"
       << "  add.u32 %r_sBcur, %r_sBcur, " << (unrollStep * bB) << ";\n"
       << "  add.u32 %r_k, %r_k, " << unrollStep << ";\n"
       << "  setp.lt.u32 %p_k4, %r_k, " << spec.tileK << ";\n"
       << "  @%p_k4 bra ACC_UNROLL;\n";
  }
  if (!kExactTile) {
    os << "  bra ACC_DONE;\n"
       << "ACC_TAIL:\n"
       << "  setp.ge.u32 %p_k1, %r_k, %r_activeK;\n"
       << "  @%p_k1 bra ACC_DONE;\n";
    emitPtxLoadSharedToF32(os, spec.rightType, "%fb", "%r_sBcur", 0);
    for (int r = 0; r < accRows; ++r) {
      emitPtxLoadSharedToF32(os, spec.leftType, "%fa", "%r_sAcur", r * spec.shStrideA * aB);
      os << "  fma.rn.f32 %acc" << r << ", %fa, %fb, %acc" << r << ";\n";
    }
    os << "  add.u32 %r_sAcur, %r_sAcur, " << aB << ";\n"
       << "  add.u32 %r_sBcur, %r_sBcur, " << bB << ";\n"
       << "  add.u32 %r_k, %r_k, 1;\n"
       << "  bra ACC_TAIL;\n";
  }
  os << "ACC_DONE:\n";

  if (useDoubleBuf) {
    os << "  @!%p_hasNext bra K_DONE;\n";
    if (spec.warps == 1) {
      os << "  bar.warp.sync 0xffffffff;\n";
    } else {
      os << "  bar.sync 0;\n";
    }
    os << "  mov.u32 %r_tmp, %r_sAcomp;\n"
       << "  mov.u32 %r_sAcomp, %r_sAload;\n"
       << "  mov.u32 %r_sAload, %r_tmp;\n"
       << "  mov.u32 %r_tmp, %r_sBcomp;\n"
       << "  mov.u32 %r_sBcomp, %r_sBload;\n"
       << "  mov.u32 %r_sBload, %r_tmp;\n"
       << "  mov.u32 %r_kBase, %r_kNext;\n"
       << "  bra K_LOOP;\n";
  } else {
    if (spec.warps == 1) {
      os << "  bar.warp.sync 0xffffffff;\n";
    } else {
      os << "  bar.sync 0;\n";
    }
    os << "  add.u32 %r_kBase, %r_kBase, " << spec.tileK << ";\n"
       << "  bra K_LOOP;\n";
  }
  os << "K_DONE:\n"
     << "  @!%p_active bra EXIT;\n";

  if (spec.mParallel) {
    os << "  cvt.u64.u32 %rd_tmp, %r_myRow;\n"
       << "  mad.lo.u64 %rd_g, %rd_tmp, " << (spec.cStrideM * cB) << ", %rd_cB;\n"
       << "  mul.wide.u32 %rd_off, %r_myCol, " << cB << ";\n"
       << "  add.u64 %rd_g, %rd_g, %rd_off;\n";
    emitPtxCastAndStoreGlobalFromF32(os, spec.matmulOutType, spec.storeOutType, "%rd_g", "%acc0");
  } else {
    for (int r = 0; r < spec.rowsM; ++r) {
      os << "  add.u32 %r_rowIdx, %r_mBase, " << r << ";\n"
         << "  setp.ge.u32 %p_inM, %r_rowIdx, " << spec.m << ";\n"
         << "  @%p_inM bra ST_" << r << "_skip;\n"
         << "  cvt.u64.u32 %rd_tmp, %r_rowIdx;\n"
         << "  mad.lo.u64 %rd_g, %rd_tmp, " << (spec.cStrideM * cB) << ", %rd_cB;\n"
         << "  mul.wide.u32 %rd_off, %r_myCol, " << cB << ";\n"
         << "  add.u64 %rd_g, %rd_g, %rd_off;\n";
      const std::string accName = "%acc" + std::to_string(r);
      emitPtxCastAndStoreGlobalFromF32(os, spec.matmulOutType, spec.storeOutType, "%rd_g", accName.c_str());
      os << "ST_" << r << "_skip:\n";
    }
  }
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.warps;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.totalBlocks);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

// Direct cooperative-block CUDA PTX emitter for single-stage forward ATTENTION
// (e.g. dot_product_attention_v2 prefill with seqK <= 256, headDim <= 256,
// valueDim <= 256). Preserves bit-exact ascending-d Q@K^T, exact OnlineSoftmaxTemplates
// softmaxRowMax / softmaxWeightRule / softmaxInverseMass, and bit-exact ascending-k
// P@V accumulation while running all seqK threads in parallel for Phase 1 and all
// valueDim threads in parallel for Phase 2 (coalesced V loads, 1 Q@K^T pass instead
// of 18, ~20x faster on Qwen3.5 prefill headDim=256).
struct CudaFlashAttentionSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  int qArgIdx = 0;
  int kArgIdx = 1;
  int vArgIdx = 2;
  int biasArgIdx = -1;
  int outArgIdx = 3;
  DataType storageType = DataType::FLOAT32;
  DataType biasType = DataType::FLOAT32;
  int64_t batch = 1;
  int64_t seqQ = 1;
  int64_t seqK = 1;
  int64_t qHeads = 1;
  int64_t kvHeads = 1;
  int64_t headDim = 1;
  int64_t valueDim = 1;
  float scale = 1.0f;
  bool causal = false;
  int64_t window = 0;
  int64_t posOffset = 0;
  bool hasBias = false;
  bool deferNormalize = false;
  int64_t qSB = 0, qSS = 0, qSH = 0, qSD = 1;
  int64_t kSB = 0, kSS = 0, kSH = 0, kSD = 1;
  int64_t vSB = 0, vSS = 0, vSH = 0, vSD = 1;
  int64_t oSB = 0, oSS = 0, oSH = 0, oSD = 1;
  int64_t bSB = 0, bSH = 0, bSS = 0, bSK = 0;
  int64_t totalBlocks = 1;
  bool useWideIndex = false;
};

bool extractAttentionBshdStrides(const kernelspec::SlotOperand& op,
                                 int64_t batch, int64_t heads, int64_t features,
                                 int64_t& sB, int64_t& sS, int64_t& sH, int64_t& sD) {
  for (LongType st : op.strides) {
    if (st < 0) return false;
  }
  const size_t rank = op.strides.size();
  if (rank == 4) {
    sB = op.strides[0];
    sS = op.strides[1];
    sH = op.strides[2];
    sD = op.strides[3];
    return true;
  }
  if (rank == 3) {
    sB = op.strides[0];
    sS = op.strides[1];
    sD = op.strides[2];
    sH = (heads == 1) ? 0 : (op.strides[2] * features);
    return true;
  }
  if (rank == 2 && batch == 1 && heads == 1) {
    sB = 0;
    sS = op.strides[0];
    sH = 0;
    sD = op.strides[1];
    return true;
  }
  return false;
}

bool planCudaFlashAttentionSingle(const kernelspec::RowDispatch& d,
                                  const kernelspec::DispatchKernel& kernel,
                                  const kernelspec::KernelStages& stages,
                                  CudaFlashAttentionSpec& spec) {
  spec = CudaFlashAttentionSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  if (smVersion < 70) return false;
  const char* ptxIsa = cudaSerialMatmulPtxIsa(smVersion);
  if (ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::ATTENTION || !d.runtimeState.empty()) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || stages.stages[0].part != -1 || !stages.scratch.empty()) {
    return false;
  }
  if (d.compute != DataType::FLOAT32) return false;

  const kernelspec::AttentionContract& c = d.attention;
  if (!c.reason.empty() || c.projected || c.channelFirst || c.dualBuffer || c.gguf || c.cacheBhsd ||
      !c.qIsBSHD || !c.kIsBSHD ||
      c.presentKeySlot >= 0 || c.presentValueSlot >= 0 ||
      c.scoresSlot >= 0 || c.logitsSlot >= 0 ||
      c.keyMaskSrc >= 0 || c.weightsSlot >= 0 ||
      c.valueMaskSrc >= 0 || c.queryMaskSrc >= 0) {
    return false;
  }
  if (c.batch < 1 || c.seqQ < 1 || c.seqK < 1 || c.qHeads < 1 || c.kvHeads < 1 ||
      (c.qHeads % c.kvHeads) != 0 ||
      c.headDim < 1 || c.headDim > 256 || c.valueDim < 1 || c.valueDim > 256 ||
      c.seqK > 256) {
    return false;
  }
  const int64_t totalBlocks =
      static_cast<int64_t>(c.batch) * static_cast<int64_t>(c.seqQ) * static_cast<int64_t>(c.qHeads);
  if (totalBlocks < 1 || totalBlocks > 2147483647LL) return false;

  const int qIn = kernelspec::dispatchInputOf(d, c.qSrc);
  const int kIn = kernelspec::dispatchInputOf(d, c.kSrc);
  const int vIn = kernelspec::dispatchInputOf(d, c.vSrc);
  const int bIn = c.hasBias ? kernelspec::dispatchInputOf(d, c.biasSrc) : -1;
  const int oOut = kernelspec::dispatchOutputOf(d, c.outSlot);
  if (qIn < 0 || kIn < 0 || vIn < 0 || oOut < 0 || (c.hasBias && bIn < 0)) return false;

  auto findKernelInputArg = [&](int id) -> int {
    for (size_t i = 0; i < kernel.inputs.size(); ++i) {
      if (kernel.inputs[i].id == id) return static_cast<int>(i);
    }
    return -1;
  };
  auto findKernelOutputArg = [&](int id) -> int {
    for (size_t i = 0; i < kernel.outputs.size(); ++i) {
      if (kernel.outputs[i].id == id) return static_cast<int>(kernel.inputs.size() + i);
    }
    return -1;
  };

  const kernelspec::SlotOperand& qOp = d.slot.inputs[static_cast<size_t>(qIn)];
  const kernelspec::SlotOperand& kOp = d.slot.inputs[static_cast<size_t>(kIn)];
  const kernelspec::SlotOperand& vOp = d.slot.inputs[static_cast<size_t>(vIn)];
  const kernelspec::SlotOperand& oOp = d.slot.outputs[static_cast<size_t>(oOut)];
  if (qOp.liveType != DataType::UNKNOWN || kOp.liveType != DataType::UNKNOWN ||
      vOp.liveType != DataType::UNKNOWN || oOp.liveType != DataType::UNKNOWN) {
    return false;
  }
  auto supportedStorage = [&](DataType dt) {
    if (dt == DataType::HALF || dt == DataType::FLOAT32) return true;
    if (dt == DataType::BFLOAT16) return smVersion >= 80;
    return false;
  };
  if (!supportedStorage(qOp.type) || kOp.type != qOp.type || vOp.type != qOp.type || oOp.type != qOp.type) {
    return false;
  }

  const int qArg = findKernelInputArg(qOp.id);
  const int kArg = findKernelInputArg(kOp.id);
  const int vArg = findKernelInputArg(vOp.id);
  const int oArg = findKernelOutputArg(oOp.id);
  if (qArg < 0 || kArg < 0 || vArg < 0 || oArg < 0) return false;

  if (!extractAttentionBshdStrides(qOp, c.batch, c.qHeads, c.headDim, spec.qSB, spec.qSS, spec.qSH, spec.qSD) ||
      !extractAttentionBshdStrides(kOp, c.batch, c.kvHeads, c.headDim, spec.kSB, spec.kSS, spec.kSH, spec.kSD) ||
      !extractAttentionBshdStrides(vOp, c.batch, c.kvHeads, c.valueDim, spec.vSB, spec.vSS, spec.vSH, spec.vSD) ||
      !extractAttentionBshdStrides(oOp, c.batch, c.qHeads, c.valueDim, spec.oSB, spec.oSS, spec.oSH, spec.oSD)) {
    return false;
  }

  if (c.hasBias) {
    const kernelspec::SlotOperand& bOp = d.slot.inputs[static_cast<size_t>(bIn)];
    if (bOp.liveType != DataType::UNKNOWN || !supportedStorage(bOp.type)) return false;
    const int bArg = findKernelInputArg(bOp.id);
    if (bArg < 0) return false;
    const auto& bs = c.biasShape;
    if (bs.empty() || bs.size() > 4 || bOp.strides.size() != bs.size()) return false;
    for (LongType st : bOp.strides) if (st < 0) return false;
    auto effStride = [&](size_t axis) -> int64_t {
      return (bs[axis] == 1) ? 0 : static_cast<int64_t>(bOp.strides[axis]);
    };
    const bool biasTransposed =
        (c.seqQ != c.seqK) && (bs.size() >= 2) && (bs[bs.size() - 2] == c.seqK) && (bs.back() == c.seqQ);
    if (bs.size() == 4) {
      spec.bSB = effStride(0);
      spec.bSH = effStride(1);
      spec.bSS = biasTransposed ? effStride(3) : effStride(2);
      spec.bSK = biasTransposed ? effStride(2) : effStride(3);
    } else if (bs.size() == 3) {
      spec.bSB = effStride(0);
      spec.bSH = 0;
      spec.bSS = biasTransposed ? effStride(2) : effStride(1);
      spec.bSK = biasTransposed ? effStride(1) : effStride(2);
    } else if (bs.size() == 2) {
      spec.bSB = 0;
      spec.bSH = 0;
      spec.bSS = biasTransposed ? effStride(1) : effStride(0);
      spec.bSK = biasTransposed ? effStride(0) : effStride(1);
    } else {
      spec.bSB = 0;
      spec.bSH = 0;
      spec.bSS = 0;
      spec.bSK = effStride(0);
    }
    spec.hasBias = true;
    spec.biasArgIdx = bArg;
    spec.biasType = bOp.type;
  }

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.qArgIdx = qArg;
  spec.kArgIdx = kArg;
  spec.vArgIdx = vArg;
  spec.outArgIdx = oArg;
  spec.storageType = qOp.type;
  spec.batch = c.batch;
  spec.seqQ = c.seqQ;
  spec.seqK = c.seqK;
  spec.qHeads = c.qHeads;
  spec.kvHeads = c.kvHeads;
  spec.headDim = c.headDim;
  spec.valueDim = c.valueDim;
  spec.scale = static_cast<float>(c.scale);
  spec.causal = c.causal;
  spec.window = c.window;
  spec.posOffset = std::max<int64_t>(static_cast<int64_t>(c.seqK) - static_cast<int64_t>(c.seqQ), 0);
  // Match AttentionStageHooks.h CUDA seqK<=256 two-pass lowering (always scales weight * invMass before P@V).
  spec.deferNormalize = false;
  spec.totalBlocks = totalBlocks;
  spec.useWideIndex = (totalBlocks * static_cast<int64_t>(c.valueDim)) > 2147483647LL;
  return true;
}

std::string formatPtxF32Hex(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0f%08X", bits);
  return std::string(buf);
}

void emitPtxLoadGlobalToF32(std::ostringstream& os, DataType dt,
                            const char* dstF, const char* gAddr64, int immOff) {
  if (dt == DataType::FLOAT32) {
    os << "  ld.global.nc.f32 " << dstF << ", [" << gAddr64 << " + " << immOff << "];\n";
  } else if (dt == DataType::HALF) {
    os << "  ld.global.nc.b16 %h_tmp, [" << gAddr64 << " + " << immOff << "];\n"
       << "  cvt.f32.f16 " << dstF << ", %h_tmp;\n";
  } else {
    os << "  ld.global.nc.b16 %h_tmp, [" << gAddr64 << " + " << immOff << "];\n"
       << "  cvt.u32.u16 %r_bf, %h_tmp;\n"
       << "  shl.b32 %r_bf, %r_bf, 16;\n"
       << "  mov.b32 " << dstF << ", %r_bf;\n";
  }
}

TritonIRModule emitCudaFlashAttentionPtx(const CudaFlashAttentionSpec& spec,
                                         const kernelspec::DispatchKernel& kernel,
                                         const kernelspec::KernelStages& stages,
                                         const std::vector<int>& memberSlots,
                                         const std::string& kernelPrefix) {
  const int eB = cudaSerialMatmulElemBytes(spec.storageType);
  const int bB = spec.hasBias ? cudaSerialMatmulElemBytes(spec.biasType) : 4;
  const int64_t gqaRatio = spec.qHeads / spec.kvHeads;
  const std::string kName = kernelPrefix + "_s0_flash_attn";
  const std::string scaleHex = formatPtxF32Hex(spec.scale);

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ") {\n"
     << "  .shared .align 16 .f32 sQ[256];\n"
     << "  .shared .align 16 .f32 sScores[256];\n"
     << "  .shared .align 16 .f32 sWarpMax[8];\n"
     << "  .shared .align 16 .f32 sWarpSum[8];\n"
     << "  .reg .pred %p_qLoad, %p_kIn, %p_excl, %p_tmp, %p_dLoop, %p_lane0;\n"
     << "  .reg .pred %p_gt, %p_isInf, %p_under, %p_vanish, %p_eqMax, %p_posMass, %p_vIn, %p_kLoop;\n"
     << "  .reg .b16 %h_tmp, %h_out;\n"
     << "  .reg .b32 %r_tid, %r_warp, %r_lane, %r_bid, %r_bf, %r_tmp, %r_shIn, %r_shOut;\n"
     << "  .reg .b32 %r_head, %r_br, %r_batch, %r_posRow, %r_kvHead, %r_qPos;\n"
     << "  .reg .b32 %r_d, %r_k, %r_sAddr, %r_sQ, %r_sScores, %r_sWMax, %r_sWSum, %r_lo, %r_hi;\n"
     << "  .reg .u64 %rd_tbl, %rd_Q, %rd_K, %rd_V, %rd_O, %rd_B;\n"
     << "  .reg .u64 %rd_qBase, %rd_kBase, %rd_vBase, %rd_oBase, %rd_bBase, %rd_ptr, %rd_off, %rd_tmp;\n"
     << "  .reg .f32 %f_tmp, %f_dot, %f_score, %f_m, %f_other, %f_max;\n"
     << "  .reg .f32 %f_shift, %f_exp, %f_w, %f_mass, %f_invRaw, %f_invMass, %f_acc;\n"
     << "  .reg .f32 %fq<4>, %fk<4>, %fw<4>, %fv<4>;\n\n"
     << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_Q, [%rd_tbl + " << (spec.qArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_K, [%rd_tbl + " << (spec.kArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_V, [%rd_tbl + " << (spec.vArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_O, [%rd_tbl + " << (spec.outArgIdx * 8) << "];\n";
  if (spec.hasBias) {
    os << "  ld.global.u64 %rd_B, [%rd_tbl + " << (spec.biasArgIdx * 8) << "];\n";
  }

  os << "  mov.u32 %r_tid, %tid.x;\n"
     << "  shr.u32 %r_warp, %r_tid, 5;\n"
     << "  and.b32 %r_lane, %r_tid, 31;\n"
     << "  mov.u32 %r_bid, %ctaid.x;\n"
     << "  mov.u32 %r_sQ, sQ;\n"
     << "  mov.u32 %r_sScores, sScores;\n"
     << "  mov.u32 %r_sWMax, sWarpMax;\n"
     << "  mov.u32 %r_sWSum, sWarpSum;\n";

  // Decode block index in attentionQueryPosition order: (batch, posRow, head).
  if (spec.qHeads == 1) {
    os << "  mov.u32 %r_head, 0;\n"
       << "  mov.u32 %r_br, %r_bid;\n";
  } else {
    os << "  rem.u32 %r_head, %r_bid, " << spec.qHeads << ";\n"
       << "  div.u32 %r_br, %r_bid, " << spec.qHeads << ";\n";
  }
  if (spec.batch == 1) {
    os << "  mov.u32 %r_batch, 0;\n"
       << "  mov.u32 %r_posRow, %r_br;\n";
  } else if (spec.seqQ == 1) {
    os << "  mov.u32 %r_batch, %r_br;\n"
       << "  mov.u32 %r_posRow, 0;\n";
  } else {
    os << "  div.u32 %r_batch, %r_br, " << spec.seqQ << ";\n"
       << "  rem.u32 %r_posRow, %r_br, " << spec.seqQ << ";\n";
  }
  if (gqaRatio == 1) {
    os << "  mov.u32 %r_kvHead, %r_head;\n";
  } else {
    os << "  div.u32 %r_kvHead, %r_head, " << gqaRatio << ";\n";
  }

  auto emitAddScaled64 = [&](const char* dst, const char* reg32, int64_t byteStride) {
    if (byteStride == 0) return;
    os << "  cvt.u64.u32 %rd_tmp, " << reg32 << ";\n"
       << "  mad.lo.u64 " << dst << ", %rd_tmp, " << byteStride << ", " << dst << ";\n";
  };

  os << "  mov.u64 %rd_qBase, %rd_Q;\n";
  emitAddScaled64("%rd_qBase", "%r_batch", spec.qSB * eB);
  emitAddScaled64("%rd_qBase", "%r_posRow", spec.qSS * eB);
  emitAddScaled64("%rd_qBase", "%r_head", spec.qSH * eB);

  os << "  mov.u64 %rd_kBase, %rd_K;\n";
  emitAddScaled64("%rd_kBase", "%r_batch", spec.kSB * eB);
  emitAddScaled64("%rd_kBase", "%r_kvHead", spec.kSH * eB);

  os << "  mov.u64 %rd_vBase, %rd_V;\n";
  emitAddScaled64("%rd_vBase", "%r_batch", spec.vSB * eB);
  emitAddScaled64("%rd_vBase", "%r_kvHead", spec.vSH * eB);

  os << "  mov.u64 %rd_oBase, %rd_O;\n";
  emitAddScaled64("%rd_oBase", "%r_batch", spec.oSB * eB);
  emitAddScaled64("%rd_oBase", "%r_posRow", spec.oSS * eB);
  emitAddScaled64("%rd_oBase", "%r_head", spec.oSH * eB);

  if (spec.hasBias) {
    os << "  mov.u64 %rd_bBase, %rd_B;\n";
    emitAddScaled64("%rd_bBase", "%r_batch", spec.bSB * bB);
    emitAddScaled64("%rd_bBase", "%r_head", spec.bSH * bB);
    emitAddScaled64("%rd_bBase", "%r_posRow", spec.bSS * bB);
  }

  // Step 1: Cooperatively load Q[0..headDim-1] into shared memory sQ.
  os << "  setp.lt.u32 %p_qLoad, %r_tid, " << spec.headDim << ";\n"
     << "  @!%p_qLoad bra Q_LOAD_DONE;\n"
     << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
     << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.qSD * eB) << ", %rd_qBase;\n";
  emitPtxLoadGlobalToF32(os, spec.storageType, "%f_tmp", "%rd_ptr", 0);
  os << "  shl.b32 %r_tmp, %r_tid, 2;\n"
     << "  add.u32 %r_sAddr, %r_sQ, %r_tmp;\n"
     << "  st.shared.f32 [%r_sAddr], %f_tmp;\n"
     << "Q_LOAD_DONE:\n"
     << "  bar.sync 0;\n\n";

  // Step 2: Thread k = tid (< seqK) computes Q . K[k] in strictly ascending d = 0..headDim-1.
  os << "  mov.f32 %f_score, 0fFF800000;\n"
     << "  setp.lt.u32 %p_kIn, %r_tid, " << spec.seqK << ";\n"
     << "  @!%p_kIn bra SCORE_DONE;\n";

  if (spec.causal || spec.window > 0) {
    os << "  add.u32 %r_qPos, %r_posRow, " << spec.posOffset << ";\n";
    if (spec.causal) {
      os << "  setp.gt.u32 %p_excl, %r_tid, %r_qPos;\n";
    } else {
      os << "  setp.eq.u32 %p_excl, 0, 1;\n";
    }
    if (spec.window > 0) {
      const int64_t reach = spec.window - 1;
      os << "  sub.s32 %r_lo, %r_qPos, " << reach << ";\n"
         << "  setp.lt.s32 %p_tmp, %r_tid, %r_lo;\n"
         << "  or.pred %p_excl, %p_excl, %p_tmp;\n";
      if (!spec.causal) {
        os << "  add.s32 %r_hi, %r_qPos, " << reach << ";\n"
           << "  setp.gt.s32 %p_tmp, %r_tid, %r_hi;\n"
           << "  or.pred %p_excl, %p_excl, %p_tmp;\n";
      }
    }
    os << "  @%p_excl bra SCORE_DONE;\n";
  }

  os << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
     << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.kSS * eB) << ", %rd_kBase;\n"
     << "  mov.f32 %f_dot, 0f00000000;\n"
     << "  mov.u32 %r_sAddr, %r_sQ;\n";

  const int64_t headDim4 = (spec.headDim / 4) * 4;
  if (headDim4 > 0) {
    os << "  mov.u32 %r_d, 0;\n"
       << "QK_LOOP4:\n"
       << "  setp.ge.u32 %p_dLoop, %r_d, " << headDim4 << ";\n"
       << "  @%p_dLoop bra QK_LOOP4_DONE;\n"
       << "  ld.shared.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%r_sAddr];\n";
    if (spec.kSD == 1) {
      emitPtxLoadGlobalToF32(os, spec.storageType, "%fk0", "%rd_ptr", 0);
      emitPtxLoadGlobalToF32(os, spec.storageType, "%fk1", "%rd_ptr", eB);
      emitPtxLoadGlobalToF32(os, spec.storageType, "%fk2", "%rd_ptr", 2 * eB);
      emitPtxLoadGlobalToF32(os, spec.storageType, "%fk3", "%rd_ptr", 3 * eB);
      os << "  add.u64 %rd_ptr, %rd_ptr, " << (4 * eB) << ";\n";
    } else {
      for (int i = 0; i < 4; ++i) {
        const std::string fkReg = "%fk" + std::to_string(i);
        emitPtxLoadGlobalToF32(os, spec.storageType, fkReg.c_str(), "%rd_ptr", 0);
        os << "  add.u64 %rd_ptr, %rd_ptr, " << (spec.kSD * eB) << ";\n";
      }
    }
    // Match native CUDA (--fmad=false) and AttentionStageHooks dotStep: mul.rn then add.rn.
    os << "  mul.rn.f32 %f_tmp, %fq0, %fk0;\n"
       << "  add.rn.f32 %f_dot, %f_dot, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fq1, %fk1;\n"
       << "  add.rn.f32 %f_dot, %f_dot, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fq2, %fk2;\n"
       << "  add.rn.f32 %f_dot, %f_dot, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fq3, %fk3;\n"
       << "  add.rn.f32 %f_dot, %f_dot, %f_tmp;\n"
       << "  add.u32 %r_sAddr, %r_sAddr, 16;\n"
       << "  add.u32 %r_d, %r_d, 4;\n"
       << "  bra QK_LOOP4;\n"
       << "QK_LOOP4_DONE:\n";
  }
  for (int64_t d = headDim4; d < spec.headDim; ++d) {
    os << "  ld.shared.f32 %fq0, [%r_sAddr];\n";
    emitPtxLoadGlobalToF32(os, spec.storageType, "%fk0", "%rd_ptr", 0);
    os << "  mul.rn.f32 %f_tmp, %fq0, %fk0;\n"
       << "  add.rn.f32 %f_dot, %f_dot, %f_tmp;\n"
       << "  add.u32 %r_sAddr, %r_sAddr, 4;\n"
       << "  add.u64 %rd_ptr, %rd_ptr, " << (spec.kSD * eB) << ";\n";
  }

  os << "  mul.rn.f32 %f_score, %f_dot, " << scaleHex << ";\n";
  if (spec.hasBias) {
    os << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
       << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.bSK * bB) << ", %rd_bBase;\n";
    emitPtxLoadGlobalToF32(os, spec.biasType, "%f_tmp", "%rd_ptr", 0);
    os << "  add.rn.f32 %f_score, %f_score, %f_tmp;\n";
  }

  // Step 3: Exact softmaxRowMax (a > b ? a : b) across all 256 threads.
  os << "SCORE_DONE:\n"
     << "  mov.f32 %f_m, %f_score;\n";
  for (int off : {16, 8, 4, 2, 1}) {
    os << "  mov.b32 %r_shIn, %f_m;\n"
       << "  shfl.sync.down.b32 %r_shOut, %r_shIn, " << off << ", 31, 0xffffffff;\n"
       << "  mov.b32 %f_other, %r_shOut;\n"
       << "  setp.gt.f32 %p_gt, %f_m, %f_other;\n"
       << "  selp.f32 %f_m, %f_m, %f_other, %p_gt;\n";
  }
  os << "  setp.eq.u32 %p_lane0, %r_lane, 0;\n"
     << "  @!%p_lane0 bra WMAX_STORED;\n"
     << "  shl.b32 %r_tmp, %r_warp, 2;\n"
     << "  add.u32 %r_sAddr, %r_sWMax, %r_tmp;\n"
     << "  st.shared.f32 [%r_sAddr], %f_m;\n"
     << "WMAX_STORED:\n"
     << "  bar.sync 0;\n"
     << "  ld.shared.f32 %f_max, [%r_sWMax];\n";
  for (int w = 1; w < 8; ++w) {
    os << "  ld.shared.f32 %f_other, [%r_sWMax + " << (w * 4) << "];\n"
       << "  setp.gt.f32 %p_gt, %f_max, %f_other;\n"
       << "  selp.f32 %f_max, %f_max, %f_other, %p_gt;\n";
  }

  // Step 4: Exact softmaxWeightRule + block-wide mass sum + softmaxInverseMass.
  os << "  mov.f32 %f_w, 0f00000000;\n"
     << "  @!%p_kIn bra WEIGHT_DONE;\n"
     << "  sub.rn.f32 %f_shift, %f_score, %f_max;\n"
     << "  setp.eq.f32 %p_isInf, %f_score, 0fFF800000;\n"
     << "  setp.lt.f32 %p_under, %f_shift, 0fC2B00000;\n"
     << "  or.pred %p_vanish, %p_isInf, %p_under;\n"
     << "  setp.eq.f32 %p_eqMax, %f_score, %f_max;\n"
     << "  mul.rn.f32 %f_tmp, %f_shift, 0f3FB8AA3B;\n"
     << "  ex2.approx.f32 %f_exp, %f_tmp;\n"
     << "  selp.f32 %f_w, 0f3F800000, %f_exp, %p_eqMax;\n"
     << "  selp.f32 %f_w, 0f00000000, %f_w, %p_vanish;\n"
     << "  shl.b32 %r_tmp, %r_tid, 2;\n"
     << "  add.u32 %r_sAddr, %r_sScores, %r_tmp;\n"
     << "  st.shared.f32 [%r_sAddr], %f_w;\n"
     << "WEIGHT_DONE:\n"
     << "  mov.f32 %f_mass, %f_w;\n";
  for (int off : {16, 8, 4, 2, 1}) {
    os << "  mov.b32 %r_shIn, %f_mass;\n"
       << "  shfl.sync.down.b32 %r_shOut, %r_shIn, " << off << ", 31, 0xffffffff;\n"
       << "  mov.b32 %f_other, %r_shOut;\n"
       << "  add.rn.f32 %f_mass, %f_mass, %f_other;\n";
  }
  os << "  @!%p_lane0 bra WSUM_STORED;\n"
     << "  shl.b32 %r_tmp, %r_warp, 2;\n"
     << "  add.u32 %r_sAddr, %r_sWSum, %r_tmp;\n"
     << "  st.shared.f32 [%r_sAddr], %f_mass;\n"
     << "WSUM_STORED:\n"
     << "  bar.sync 0;\n"
     << "  ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%r_sWSum];\n"
     << "  ld.shared.v4.f32 {%fv0, %fv1, %fv2, %fv3}, [%r_sWSum + 16];\n"
     << "  add.rn.f32 %fw0, %fw0, %fv0;\n"
     << "  add.rn.f32 %fw1, %fw1, %fv1;\n"
     << "  add.rn.f32 %fw2, %fw2, %fv2;\n"
     << "  add.rn.f32 %fw3, %fw3, %fv3;\n"
     << "  add.rn.f32 %fw0, %fw0, %fw2;\n"
     << "  add.rn.f32 %fw1, %fw1, %fw3;\n"
     << "  add.rn.f32 %f_mass, %fw0, %fw1;\n";
  os << "  setp.gt.f32 %p_posMass, %f_mass, 0f00000000;\n"
     << "  div.rn.f32 %f_invRaw, 0f3F800000, %f_mass;\n"
     << "  selp.f32 %f_invMass, %f_invRaw, 0f00000000, %p_posMass;\n";

  if (!spec.deferNormalize) {
    os << "  @!%p_kIn bra SCALE_W_DONE;\n"
       << "  mul.rn.f32 %f_w, %f_w, %f_invMass;\n"
       << "  shl.b32 %r_tmp, %r_tid, 2;\n"
       << "  add.u32 %r_sAddr, %r_sScores, %r_tmp;\n"
       << "  st.shared.f32 [%r_sAddr], %f_w;\n"
       << "SCALE_W_DONE:\n"
       << "  bar.sync 0;\n";
  }

  // Step 5: All valueDim threads run in parallel, accumulating P @ V in strictly ascending k = 0..seqK-1.
  os << "  setp.lt.u32 %p_vIn, %r_tid, " << spec.valueDim << ";\n"
     << "  @!%p_vIn bra EXIT;\n"
     << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
     << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.vSD * eB) << ", %rd_vBase;\n"
     << "  mov.f32 %f_acc, 0f00000000;\n"
     << "  mov.u32 %r_sAddr, %r_sScores;\n";

  const int64_t seqK4 = (spec.seqK / 4) * 4;
  if (seqK4 > 0) {
    os << "  mov.u32 %r_k, 0;\n"
       << "PV_LOOP4:\n"
       << "  setp.ge.u32 %p_kLoop, %r_k, " << seqK4 << ";\n"
       << "  @%p_kLoop bra PV_LOOP4_DONE;\n"
       << "  ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%r_sAddr];\n";
    for (int i = 0; i < 4; ++i) {
      const std::string fvReg = "%fv" + std::to_string(i);
      emitPtxLoadGlobalToF32(os, spec.storageType, fvReg.c_str(), "%rd_ptr", 0);
      os << "  add.u64 %rd_ptr, %rd_ptr, " << (spec.vSS * eB) << ";\n";
    }
    // Match native CUDA (--fmad=false) and AttentionStageHooks dotStep: mul.rn then add.rn.
    os << "  mul.rn.f32 %f_tmp, %fw0, %fv0;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fw1, %fv1;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fw2, %fv2;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_tmp;\n"
       << "  mul.rn.f32 %f_tmp, %fw3, %fv3;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_tmp;\n"
       << "  add.u32 %r_sAddr, %r_sAddr, 16;\n"
       << "  add.u32 %r_k, %r_k, 4;\n"
       << "  bra PV_LOOP4;\n"
       << "PV_LOOP4_DONE:\n";
  }
  for (int64_t k = seqK4; k < spec.seqK; ++k) {
    os << "  ld.shared.f32 %fw0, [%r_sAddr];\n";
    emitPtxLoadGlobalToF32(os, spec.storageType, "%fv0", "%rd_ptr", 0);
    os << "  mul.rn.f32 %f_tmp, %fw0, %fv0;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_tmp;\n"
       << "  add.u32 %r_sAddr, %r_sAddr, 4;\n"
       << "  add.u64 %rd_ptr, %rd_ptr, " << (spec.vSS * eB) << ";\n";
  }
  if (spec.deferNormalize) {
    os << "  mul.rn.f32 %f_acc, %f_acc, %f_invMass;\n";
  }
  os << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
     << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.oSD * eB) << ", %rd_oBase;\n";
  emitPtxStoreGlobalFromF32(os, spec.storageType, "%rd_ptr", "%f_acc");
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = 8;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.totalBlocks);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = 256u;
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

// Direct PTX emitter for CUDA rms_norm and skip_rms_norm (single-stage, last-axis,
// FLOAT32 accumulator). Matches the exact rmsNormRowBlock() warp/block reduction tree
// and uncontracted IEEE-754 arithmetic (mul.rn / add.rn / div.rn / sqrt.rn) of
// NormContract.cpp and helpers/cuda/rms_norm.cu while eliminating Triton MLIR overhead,
// keeping the row in registers (1 global read pass), avoiding idle warps when cols <= 128,
// and using a single CTA barrier (0 barriers when cols <= 32).
struct CudaRmsNormSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  bool isSkip = false;
  bool hasGamma = false;
  bool hasBias = false;
  bool hasHidden = false;
  int xArgIdx = -1;
  int skipArgIdx = -1;
  int gammaArgIdx = -1;
  int biasArgIdx = -1;
  int outArgIdx = -1;
  int hiddenArgIdx = -1;
  DataType xType = DataType::UNKNOWN;
  DataType skipType = DataType::UNKNOWN;
  DataType gammaType = DataType::UNKNOWN;
  DataType biasType = DataType::UNKNOWN;
  DataType outType = DataType::UNKNOWN;
  DataType hiddenType = DataType::UNKNOWN;
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<int64_t> outerExtents;
  bool xContigRows = true;
  bool skipContigRows = true;
  bool outContigRows = true;
  bool hiddenContigRows = true;
  std::vector<int64_t> xOuterStrides;
  std::vector<int64_t> skipOuterStrides;
  std::vector<int64_t> outOuterStrides;
  std::vector<int64_t> hiddenOuterStrides;
  int64_t xRowStride = 0;
  int64_t xElemStride = 1;
  int64_t skipRowStride = 0;
  int64_t skipElemStride = 1;
  int64_t outRowStride = 0;
  int64_t outElemStride = 1;
  int64_t hiddenRowStride = 0;
  int64_t hiddenElemStride = 1;
  int64_t gammaStride = 1;
  int64_t biasStride = 1;
  int blockThreads = 256;
  float epsilon = 1e-5f;
  bool useWideIndex = false;
};

bool extractRmsNormRowLayout(const kernelspec::SlotOperand& op,
                             const std::vector<LongType>& shape,
                             const std::vector<int>& outerDims,
                             bool& contigRows,
                             int64_t& rowStride,
                             std::vector<int64_t>& outerStrides,
                             int64_t& elemStride) {
  const size_t rank = shape.size();
  if (rank == 0 || op.strides.size() != rank) return false;
  elemStride = op.strides[rank - 1];
  if (elemStride < 0) return false;
  outerStrides.clear();
  if (outerDims.empty()) {
    contigRows = true;
    rowStride = 0;
    return true;
  }
  outerStrides.reserve(outerDims.size());
  for (int d : outerDims) {
    const int64_t st = op.strides[static_cast<size_t>(d)];
    if (st < 0) return false;
    outerStrides.push_back(st);
  }
  rowStride = outerStrides.back();
  contigRows = true;
  int64_t expected = rowStride * shape[static_cast<size_t>(outerDims.back())];
  for (int i = static_cast<int>(outerDims.size()) - 2; i >= 0; --i) {
    if (outerStrides[static_cast<size_t>(i)] != expected) {
      contigRows = false;
      break;
    }
    expected *= shape[static_cast<size_t>(outerDims[static_cast<size_t>(i)])];
  }
  return true;
}

bool planCudaRmsNormSingle(const kernelspec::RowDispatch& d,
                           const kernelspec::DispatchKernel& kernel,
                           const kernelspec::KernelStages& stages,
                           CudaRmsNormSpec& spec) {
  spec = CudaRmsNormSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  if (smVersion < 70) return false;
  const char* ptxIsa = cudaSerialMatmulPtxIsa(smVersion);
  if (ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::NORM || !d.runtimeState.empty() ||
      d.row == nullptr) {
    return false;
  }
  const bool isRms = (d.row->normExpansion == kernelspec::NormExpansion::RMS_NORM);
  const bool isSkip = (d.row->normExpansion == kernelspec::NormExpansion::SKIP_RMS_NORM);
  if (!isRms && !isSkip) return false;
  if (!stages.ok() || stages.stages.size() != 1 || stages.stages[0].part != -1 || !stages.scratch.empty()) {
    return false;
  }

  const kernelspec::NormContract& c = d.norm;
  if (!c.supported() || c.accumulatorType != DataType::FLOAT32 || c.convertsOperand() ||
      !c.paramOutSlots.empty() || !c.outputShape.empty() || c.inputShape.empty() ||
      c.scalars.empty()) {
    return false;
  }
  const int rank = static_cast<int>(c.inputShape.size());
  if (c.axes.size() != 1 || c.axes[0] != rank - 1) return false;
  const int64_t cols = c.count;
  if (cols < 1 || cols > 8192) return false;
  int64_t rows = 1;
  std::vector<int> outerDims;
  for (int i = 0; i < rank - 1; ++i) {
    const int64_t dim = c.inputShape[static_cast<size_t>(i)];
    if (dim < 1 || rows > 2147483647LL / dim) return false;
    rows *= dim;
    if (dim > 1) {
      outerDims.push_back(i);
      spec.outerExtents.push_back(dim);
    }
  }
  if (rows < 1 || rows > 2147483647LL || outerDims.size() > 4) return false;

  if (!kernelspec::reduceBlockDefect(d.row->reduceBlock).empty()) return false;
  const kernelspec::ReduceBlock rb = kernelspec::resolveReduceBlock(d.row->reduceBlock, cols);
  if (rb.threads < 32 || rb.threads > 256 || (rb.threads & (rb.threads - 1)) != 0 ||
      rb.group != 32 || rb.blocks != 1) {
    return false;
  }
  // When cols <= resolved block width, lanes >= cols contribute +0.0f to sumSq (v*v >= +0.0f
  // or NaN), so trimming unused high warps to the smallest power-of-two multiple of 32 >= cols
  // preserves the exact warp-tree reduction sum bit-for-bit.
  int blockThreads = rb.threads;
  if (cols <= 32) blockThreads = 32;
  else if (cols <= 64 && rb.threads >= 64) blockThreads = 64;
  else if (cols <= 128 && rb.threads >= 128) blockThreads = 128;

  auto supportedStorage = [&](DataType dt) {
    if (dt == DataType::HALF || dt == DataType::FLOAT32) return true;
    if (dt == DataType::BFLOAT16) return smVersion >= 80;
    return false;
  };
  auto findKernelInputArg = [&](int id) -> int {
    for (size_t i = 0; i < kernel.inputs.size(); ++i) {
      if (kernel.inputs[i].id == id) return static_cast<int>(i);
    }
    return -1;
  };
  auto findKernelOutputArg = [&](int id) -> int {
    for (size_t i = 0; i < kernel.outputs.size(); ++i) {
      if (kernel.outputs[i].id == id) return static_cast<int>(kernel.inputs.size() + i);
    }
    return -1;
  };

  const int xIn = kernelspec::dispatchInputOf(d, c.dataSrc);
  const int outOut = kernelspec::dispatchOutputOf(d, c.outSlot);
  if (xIn < 0 || outOut < 0) return false;
  const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(xIn)];
  const kernelspec::SlotOperand& outOp = d.slot.outputs[static_cast<size_t>(outOut)];
  if (xOp.liveType != DataType::UNKNOWN || outOp.liveType != DataType::UNKNOWN ||
      !supportedStorage(xOp.type) || !supportedStorage(outOp.type)) {
    return false;
  }
  const int xArg = findKernelInputArg(xOp.id);
  const int outArg = findKernelOutputArg(outOp.id);
  if (xArg < 0 || outArg < 0) return false;
  if (!extractRmsNormRowLayout(xOp, c.inputShape, outerDims, spec.xContigRows, spec.xRowStride,
                               spec.xOuterStrides, spec.xElemStride) ||
      !extractRmsNormRowLayout(outOp, c.inputShape, outerDims, spec.outContigRows, spec.outRowStride,
                               spec.outOuterStrides, spec.outElemStride)) {
    return false;
  }

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.isSkip = isSkip;
  spec.xArgIdx = xArg;
  spec.outArgIdx = outArg;
  spec.xType = xOp.type;
  spec.outType = outOp.type;
  spec.rows = rows;
  spec.cols = cols;
  spec.blockThreads = blockThreads;
  spec.epsilon = static_cast<float>(c.scalars[0]);
  spec.useWideIndex = (rows * cols) > 2147483647LL;

  if (isRms) {
    if (c.params.size() > 1) return false;
    if (c.params.size() == 1) {
      const int gIn = kernelspec::dispatchInputOf(d, c.params[0].src);
      if (gIn < 0) return false;
      const kernelspec::SlotOperand& gOp = d.slot.inputs[static_cast<size_t>(gIn)];
      if (gOp.liveType != DataType::UNKNOWN || !supportedStorage(gOp.type) ||
          gOp.strides.size() != 1 || gOp.strides[0] < 0) {
        return false;
      }
      const int gArg = findKernelInputArg(gOp.id);
      if (gArg < 0) return false;
      spec.hasGamma = true;
      spec.gammaArgIdx = gArg;
      spec.gammaType = gOp.type;
      spec.gammaStride = gOp.strides[0];
    }
  } else {
    if (c.params.size() != 2 && c.params.size() != 3) return false;
    const int sIn = kernelspec::dispatchInputOf(d, c.params[0].src);
    const int gIn = kernelspec::dispatchInputOf(d, c.params[1].src);
    if (sIn < 0 || gIn < 0) return false;
    const kernelspec::SlotOperand& sOp = d.slot.inputs[static_cast<size_t>(sIn)];
    const kernelspec::SlotOperand& gOp = d.slot.inputs[static_cast<size_t>(gIn)];
    if (sOp.liveType != DataType::UNKNOWN || gOp.liveType != DataType::UNKNOWN ||
        !supportedStorage(sOp.type) || !supportedStorage(gOp.type) ||
        gOp.strides.size() != 1 || gOp.strides[0] < 0) {
      return false;
    }
    const int sArg = findKernelInputArg(sOp.id);
    const int gArg = findKernelInputArg(gOp.id);
    if (sArg < 0 || gArg < 0) return false;
    if (!extractRmsNormRowLayout(sOp, c.inputShape, outerDims, spec.skipContigRows, spec.skipRowStride,
                                 spec.skipOuterStrides, spec.skipElemStride)) {
      return false;
    }
    spec.skipArgIdx = sArg;
    spec.skipType = sOp.type;
    spec.hasGamma = true;
    spec.gammaArgIdx = gArg;
    spec.gammaType = gOp.type;
    spec.gammaStride = gOp.strides[0];

    if (c.params.size() == 3) {
      const int bIn = kernelspec::dispatchInputOf(d, c.params[2].src);
      if (bIn < 0) return false;
      const kernelspec::SlotOperand& bOp = d.slot.inputs[static_cast<size_t>(bIn)];
      if (bOp.liveType != DataType::UNKNOWN || !supportedStorage(bOp.type) ||
          bOp.strides.size() != 1 || bOp.strides[0] < 0) {
        return false;
      }
      const int bArg = findKernelInputArg(bOp.id);
      if (bArg < 0) return false;
      spec.hasBias = true;
      spec.biasArgIdx = bArg;
      spec.biasType = bOp.type;
      spec.biasStride = bOp.strides[0];
    }

    if (c.hiddenSlot >= 0) {
      const int hOut = kernelspec::dispatchOutputOf(d, c.hiddenSlot);
      if (hOut < 0) return false;
      const kernelspec::SlotOperand& hOp = d.slot.outputs[static_cast<size_t>(hOut)];
      if (hOp.liveType != DataType::UNKNOWN || !supportedStorage(hOp.type)) return false;
      const int hArg = findKernelOutputArg(hOp.id);
      if (hArg < 0) return false;
      if (!extractRmsNormRowLayout(hOp, c.inputShape, outerDims, spec.hiddenContigRows, spec.hiddenRowStride,
                                   spec.hiddenOuterStrides, spec.hiddenElemStride)) {
        return false;
      }
      spec.hasHidden = true;
      spec.hiddenArgIdx = hArg;
      spec.hiddenType = hOp.type;
    }
  }
  return true;
}

TritonIRModule emitCudaRmsNormPtx(const CudaRmsNormSpec& spec,
                                  const kernelspec::DispatchKernel& kernel,
                                  const kernelspec::KernelStages& stages,
                                  const std::vector<int>& memberSlots,
                                  const std::string& kernelPrefix) {
  const int xB = cudaSerialMatmulElemBytes(spec.xType);
  const int oB = cudaSerialMatmulElemBytes(spec.outType);
  const int sB = spec.isSkip ? cudaSerialMatmulElemBytes(spec.skipType) : 4;
  const int gB = spec.hasGamma ? cudaSerialMatmulElemBytes(spec.gammaType) : 4;
  const int bB = spec.hasBias ? cudaSerialMatmulElemBytes(spec.biasType) : 4;
  const int hB = spec.hasHidden ? cudaSerialMatmulElemBytes(spec.hiddenType) : 4;
  const int numWarps = spec.blockThreads / 32;
  const int iters = static_cast<int>((spec.cols + spec.blockThreads - 1) / spec.blockThreads);
  const int fullIters = static_cast<int>(spec.cols / spec.blockThreads);
  const std::string kName = kernelPrefix + (spec.isSkip ? "_s0_skip_rms_norm" : "_s0_rms_norm");
  const std::string colsHex = formatPtxF32Hex(static_cast<float>(spec.cols));
  const std::string epsHex = formatPtxF32Hex(spec.epsilon);

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ") {\n";
  if (numWarps > 1) {
    os << "  .shared .align 16 .f32 sWarp[" << numWarps << "];\n";
  }
  const bool needOuterDecomp =
      (!spec.xContigRows || !spec.outContigRows ||
       (spec.isSkip && !spec.skipContigRows) ||
       (spec.hasHidden && !spec.hiddenContigRows)) &&
      spec.outerExtents.size() > 1;
  const int nOuter = static_cast<int>(spec.outerExtents.size());
  os << "  .reg .pred %p_in, %p_l0;\n"
     << "  .reg .b16 %h_tmp, %h_out;\n"
     << "  .reg .b32 %r_tid, %r_row, %r_warp, %r_lane, %r_col, %r_bf, %r_s;\n";
  if (needOuterDecomp) {
    os << "  .reg .b32 %r_rem, %r_oc<" << nOuter << ">;\n";
  }
  os << "  .reg .u64 %rd_tbl, %rd_X, %rd_O, %rd_xRow, %rd_oRow, %rd_ptr, %rd_tmp;\n";
  if (spec.isSkip) os << "  .reg .u64 %rd_S, %rd_sRow;\n";
  if (spec.hasGamma) os << "  .reg .u64 %rd_G;\n";
  if (spec.hasBias) os << "  .reg .u64 %rd_B;\n";
  if (spec.hasHidden) os << "  .reg .u64 %rd_H, %rd_hRow;\n";
  const bool preloadGamma = spec.hasGamma && (iters <= 8 || (spec.rows <= 64 && iters <= 32));
  const auto fitsImm32 = [&](int64_t strideElems, int elemBytes) {
    const int64_t maxOff = std::abs(strideElems) * static_cast<int64_t>(elemBytes) *
                           static_cast<int64_t>(iters) * static_cast<int64_t>(spec.blockThreads);
    return maxOff < (1LL << 28);
  };
  const bool useBasePtrImm =
      fitsImm32(spec.xElemStride, xB) &&
      fitsImm32(spec.outElemStride, oB) &&
      (!spec.isSkip || fitsImm32(spec.skipElemStride, sB)) &&
      (!spec.hasGamma || fitsImm32(spec.gammaStride, gB)) &&
      (!spec.hasBias || fitsImm32(spec.biasStride, bB)) &&
      (!spec.hasHidden || fitsImm32(spec.hiddenElemStride, hB));
  const bool burstPreloadFullIters = useBasePtrImm && spec.rows <= 64 && fullIters > 1 && iters <= 32;
  const auto emitStoreOff = [&](DataType dt, const char* gAddr64, int immOff, const char* srcF) {
    if (dt == DataType::HALF) {
      os << "  cvt.rn.f16.f32 %h_out, " << srcF << ";\n"
         << "  st.global.b16 [" << gAddr64 << " + " << immOff << "], %h_out;\n";
    } else if (dt == DataType::BFLOAT16) {
      os << "  cvt.rn.bf16.f32 %h_out, " << srcF << ";\n"
         << "  st.global.b16 [" << gAddr64 << " + " << immOff << "], %h_out;\n";
    } else {
      os << "  st.global.f32 [" << gAddr64 << " + " << immOff << "], " << srcF << ";\n";
    }
  };
  const auto emitLoadRaw = [&](DataType dt, const char* dstRaw, const char* gAddr64, int immOff) {
    if (dt == DataType::FLOAT32) {
      os << "  ld.global.nc.f32 " << dstRaw << ", [" << gAddr64 << " + " << immOff << "];\n";
    } else {
      os << "  ld.global.nc.b16 " << dstRaw << ", [" << gAddr64 << " + " << immOff << "];\n";
    }
  };
  const auto emitUnpackRawToF32 = [&](DataType dt, const char* dstF, const char* srcRaw) {
    if (dt == DataType::FLOAT32) {
      if (std::string(dstF) != std::string(srcRaw)) {
        os << "  mov.f32 " << dstF << ", " << srcRaw << ";\n";
      }
    } else if (dt == DataType::HALF) {
      os << "  cvt.f32.f16 " << dstF << ", " << srcRaw << ";\n";
    } else {
      os << "  cvt.u32.u16 %r_bf, " << srcRaw << ";\n"
         << "  shl.b32 %r_bf, %r_bf, 16;\n"
         << "  mov.b32 " << dstF << ", %r_bf;\n";
    }
  };
  os << "  .reg .f32 %f_sum, %f_sq, %f_shfl, %f_tot, %f_inv, %f_tmp, %f_add;\n"
     << "  .reg .f32 %v<" << iters << ">;\n";
  if (preloadGamma) {
    if (burstPreloadFullIters && spec.gammaType != DataType::FLOAT32) {
      os << "  .reg .b16 %hg<" << iters << ">;\n";
    } else {
      os << "  .reg .f32 %g<" << iters << ">;\n";
    }
  }
  if (burstPreloadFullIters) {
    if (spec.xType != DataType::FLOAT32) {
      os << "  .reg .b16 %hx<" << fullIters << ">;\n";
    }
    if (spec.isSkip) {
      if (spec.skipType != DataType::FLOAT32) {
        os << "  .reg .b16 %hs<" << fullIters << ">;\n";
      } else {
        os << "  .reg .f32 %fs<" << fullIters << ">;\n";
      }
    }
  }
  if (numWarps > 1) {
    os << "  .reg .f32 %w<" << numWarps << ">;\n";
  }
  os << "\n"
     << "  mov.u32 %r_row, %ctaid.x;\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_X, [%rd_tbl + " << (spec.xArgIdx * 8) << "];\n"
     << "  ld.global.u64 %rd_O, [%rd_tbl + " << (spec.outArgIdx * 8) << "];\n";
  if (spec.isSkip) os << "  ld.global.u64 %rd_S, [%rd_tbl + " << (spec.skipArgIdx * 8) << "];\n";
  if (spec.hasGamma) os << "  ld.global.u64 %rd_G, [%rd_tbl + " << (spec.gammaArgIdx * 8) << "];\n";
  if (spec.hasBias) os << "  ld.global.u64 %rd_B, [%rd_tbl + " << (spec.biasArgIdx * 8) << "];\n";
  if (spec.hasHidden) os << "  ld.global.u64 %rd_H, [%rd_tbl + " << (spec.hiddenArgIdx * 8) << "];\n";

  if (needOuterDecomp) {
    os << "  mov.u32 %r_rem, %r_row;\n";
    for (int i = nOuter - 1; i >= 1; --i) {
      os << "  rem.u32 %r_oc" << i << ", %r_rem, " << spec.outerExtents[static_cast<size_t>(i)] << ";\n"
         << "  div.u32 %r_rem, %r_rem, " << spec.outerExtents[static_cast<size_t>(i)] << ";\n";
    }
    os << "  mov.u32 %r_oc0, %r_rem;\n";
  }
  auto emitRowPtr = [&](const char* dstRow, const char* basePtr, bool contig, int64_t rowStride,
                        const std::vector<int64_t>& outerStrides, int elemBytes) {
    if (spec.rows == 1) {
      os << "  mov.u64 " << dstRow << ", " << basePtr << ";\n";
    } else if (contig || !needOuterDecomp) {
      os << "  cvt.u64.u32 %rd_tmp, %r_row;\n"
         << "  mad.lo.u64 " << dstRow << ", %rd_tmp, " << (rowStride * elemBytes) << ", " << basePtr << ";\n";
    } else {
      os << "  mov.u64 " << dstRow << ", " << basePtr << ";\n";
      for (int i = 0; i < nOuter; ++i) {
        const int64_t byteStride = outerStrides[static_cast<size_t>(i)] * elemBytes;
        if (byteStride != 0) {
          os << "  cvt.u64.u32 %rd_tmp, %r_oc" << i << ";\n"
             << "  mad.lo.u64 " << dstRow << ", %rd_tmp, " << byteStride << ", " << dstRow << ";\n";
        }
      }
    }
  };
  emitRowPtr("%rd_xRow", "%rd_X", spec.xContigRows, spec.xRowStride, spec.xOuterStrides, xB);
  emitRowPtr("%rd_oRow", "%rd_O", spec.outContigRows, spec.outRowStride, spec.outOuterStrides, oB);
  if (spec.isSkip) {
    emitRowPtr("%rd_sRow", "%rd_S", spec.skipContigRows, spec.skipRowStride, spec.skipOuterStrides, sB);
  }
  if (spec.hasHidden) {
    emitRowPtr("%rd_hRow", "%rd_H", spec.hiddenContigRows, spec.hiddenRowStride, spec.hiddenOuterStrides, hB);
  }
  if (useBasePtrImm) {
    os << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
       << "  mad.lo.u64 %rd_xRow, %rd_tmp, " << (spec.xElemStride * xB) << ", %rd_xRow;\n"
       << "  mad.lo.u64 %rd_oRow, %rd_tmp, " << (spec.outElemStride * oB) << ", %rd_oRow;\n";
    if (spec.isSkip) {
      os << "  mad.lo.u64 %rd_sRow, %rd_tmp, " << (spec.skipElemStride * sB) << ", %rd_sRow;\n";
    }
    if (spec.hasGamma) {
      os << "  mad.lo.u64 %rd_G, %rd_tmp, " << (spec.gammaStride * gB) << ", %rd_G;\n";
    }
    if (spec.hasBias) {
      os << "  mad.lo.u64 %rd_B, %rd_tmp, " << (spec.biasStride * bB) << ", %rd_B;\n";
    }
    if (spec.hasHidden) {
      os << "  mad.lo.u64 %rd_hRow, %rd_tmp, " << (spec.hiddenElemStride * hB) << ", %rd_hRow;\n";
    }
  }

  os << "  mov.f32 %f_sum, 0f00000000;\n";
  if (burstPreloadFullIters) {
    // Issue all full-iteration global loads back-to-back with distinct destination registers
    // so DRAM/L2 requests for x, skip, and gamma fly in parallel without load-use stalls.
    for (int k = 0; k < fullIters; ++k) {
      const int kBase = k * spec.blockThreads;
      const std::string xDst = (spec.xType == DataType::FLOAT32) ? ("%v" + std::to_string(k)) : ("%hx" + std::to_string(k));
      emitLoadRaw(spec.xType, xDst.c_str(), "%rd_xRow", static_cast<int>(kBase * spec.xElemStride * xB));
      if (spec.isSkip) {
        const std::string sDst = (spec.skipType == DataType::FLOAT32) ? ("%fs" + std::to_string(k)) : ("%hs" + std::to_string(k));
        emitLoadRaw(spec.skipType, sDst.c_str(), "%rd_sRow", static_cast<int>(kBase * spec.skipElemStride * sB));
      }
      if (preloadGamma) {
        const std::string gDst = (spec.gammaType == DataType::FLOAT32) ? ("%g" + std::to_string(k)) : ("%hg" + std::to_string(k));
        emitLoadRaw(spec.gammaType, gDst.c_str(), "%rd_G", static_cast<int>(kBase * spec.gammaStride * gB));
      }
    }
    for (int k = 0; k < fullIters; ++k) {
      const std::string vReg = "%v" + std::to_string(k);
      const int kBase = k * spec.blockThreads;
      if (spec.xType != DataType::FLOAT32) {
        const std::string xSrc = "%hx" + std::to_string(k);
        emitUnpackRawToF32(spec.xType, vReg.c_str(), xSrc.c_str());
      }
      if (spec.isSkip) {
        const std::string sSrc = (spec.skipType == DataType::FLOAT32) ? ("%fs" + std::to_string(k)) : ("%hs" + std::to_string(k));
        emitUnpackRawToF32(spec.skipType, "%f_add", sSrc.c_str());
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      if (spec.hasBias) {
        emitPtxLoadGlobalToF32(os, spec.biasType, "%f_add", "%rd_B",
                               static_cast<int>(kBase * spec.biasStride * bB));
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      os << "  mul.rn.f32 %f_sq, " << vReg << ", " << vReg << ";\n"
         << "  add.rn.f32 %f_sum, %f_sum, %f_sq;\n";
    }
  }
  const int loopStart = burstPreloadFullIters ? fullIters : 0;
  for (int k = loopStart; k < iters; ++k) {
    const std::string vReg = "%v" + std::to_string(k);
    const std::string gReg = (burstPreloadFullIters && spec.gammaType != DataType::FLOAT32)
                                 ? ("%hg" + std::to_string(k))
                                 : ("%g" + std::to_string(k));
    const bool isTail = (k >= fullIters);
    const int kBase = k * spec.blockThreads;
    if (isTail || !useBasePtrImm) {
      if (k == 0) {
        os << "  mov.u32 %r_col, %r_tid;\n";
      } else {
        os << "  add.u32 %r_col, %r_tid, " << kBase << ";\n";
      }
      if (isTail) {
        os << "  setp.lt.u32 %p_in, %r_col, " << spec.cols << ";\n"
           << "  @!%p_in bra L_LOAD_END_" << k << ";\n";
      }
    }
    if (useBasePtrImm) {
      emitPtxLoadGlobalToF32(os, spec.xType, vReg.c_str(), "%rd_xRow",
                             static_cast<int>(kBase * spec.xElemStride * xB));
      if (spec.isSkip) {
        emitPtxLoadGlobalToF32(os, spec.skipType, "%f_add", "%rd_sRow",
                               static_cast<int>(kBase * spec.skipElemStride * sB));
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      if (spec.hasBias) {
        emitPtxLoadGlobalToF32(os, spec.biasType, "%f_add", "%rd_B",
                               static_cast<int>(kBase * spec.biasStride * bB));
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      if (preloadGamma) {
        if (burstPreloadFullIters && spec.gammaType != DataType::FLOAT32) {
          emitLoadRaw(spec.gammaType, gReg.c_str(), "%rd_G",
                      static_cast<int>(kBase * spec.gammaStride * gB));
        } else {
          emitPtxLoadGlobalToF32(os, spec.gammaType, gReg.c_str(), "%rd_G",
                                 static_cast<int>(kBase * spec.gammaStride * gB));
        }
      }
      if (spec.hasHidden && !burstPreloadFullIters) {
        emitStoreOff(spec.hiddenType, "%rd_hRow",
                     static_cast<int>(kBase * spec.hiddenElemStride * hB), vReg.c_str());
      }
    } else {
      os << "  cvt.u64.u32 %rd_tmp, %r_col;\n"
         << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.xElemStride * xB) << ", %rd_xRow;\n";
      emitPtxLoadGlobalToF32(os, spec.xType, vReg.c_str(), "%rd_ptr", 0);
      if (spec.isSkip) {
        os << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.skipElemStride * sB) << ", %rd_sRow;\n";
        emitPtxLoadGlobalToF32(os, spec.skipType, "%f_add", "%rd_ptr", 0);
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      if (spec.hasBias) {
        os << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.biasStride * bB) << ", %rd_B;\n";
        emitPtxLoadGlobalToF32(os, spec.biasType, "%f_add", "%rd_ptr", 0);
        os << "  add.rn.f32 " << vReg << ", " << vReg << ", %f_add;\n";
      }
      if (preloadGamma) {
        os << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.gammaStride * gB) << ", %rd_G;\n";
        emitPtxLoadGlobalToF32(os, spec.gammaType, gReg.c_str(), "%rd_ptr", 0);
      }
      if (spec.hasHidden) {
        os << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.hiddenElemStride * hB) << ", %rd_hRow;\n";
        emitPtxStoreGlobalFromF32(os, spec.hiddenType, "%rd_ptr", vReg.c_str());
      }
    }
    os << "  mul.rn.f32 %f_sq, " << vReg << ", " << vReg << ";\n"
       << "  add.rn.f32 %f_sum, %f_sum, %f_sq;\n";
    if (isTail) {
      os << "L_LOAD_END_" << k << ":\n";
    }
  }

  // Exact warp reduction matching sd::device::warpReduceSum (offsets 16, 8, 4, 2, 1).
  for (int off = 16; off >= 1; off >>= 1) {
    os << "  shfl.sync.down.b32 %f_shfl, %f_sum, " << off << ", 31, 0xffffffff;\n"
       << "  add.rn.f32 %f_sum, %f_sum, %f_shfl;\n";
  }

  if (numWarps == 1) {
    os << "  shfl.sync.idx.b32 %f_tot, %f_sum, 0, 31, 0xffffffff;\n";
  } else {
    os << "  shr.u32 %r_warp, %r_tid, 5;\n"
       << "  and.b32 %r_lane, %r_tid, 31;\n"
       << "  mov.u32 %r_s, sWarp;\n"
       << "  setp.eq.u32 %p_l0, %r_lane, 0;\n"
       << "  @!%p_l0 bra L_SKIP_SWARP;\n"
       << "  mad.lo.u32 %r_col, %r_warp, 4, %r_s;\n"
       << "  st.shared.f32 [%r_col], %f_sum;\n"
       << "L_SKIP_SWARP:\n"
       << "  bar.sync 0;\n";
    // Every thread broadcasts sWarp[0..numWarps-1] (0 bank conflicts) and folds in the
    // exact shfl_down(numWarps/2 .. 1) binary tree order, avoiding a second bar.sync.
    if (numWarps == 2) {
      os << "  ld.shared.v2.f32 {%w0, %w1}, [%r_s];\n";
    } else if (numWarps == 4) {
      os << "  ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [%r_s];\n";
    } else if (numWarps == 8) {
      os << "  ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [%r_s];\n"
         << "  ld.shared.v4.f32 {%w4, %w5, %w6, %w7}, [%r_s + 16];\n";
    } else {
      for (int w = 0; w < numWarps; ++w) {
        os << "  ld.shared.f32 %w" << w << ", [%r_s + " << (w * 4) << "];\n";
      }
    }
    for (int off = numWarps / 2; off >= 1; off >>= 1) {
      for (int w = 0; w < off; ++w) {
        os << "  add.rn.f32 %w" << w << ", %w" << w << ", %w" << (w + off) << ";\n";
      }
    }
    os << "  mov.f32 %f_tot, %w0;\n";
  }

  // Exact IEEE-754 inv = 1.0f / sqrt(total / float(cols) + eps).
  os << "  div.rn.f32 %f_tmp, %f_tot, " << colsHex << ";\n"
     << "  add.rn.f32 %f_tmp, %f_tmp, " << epsHex << ";\n"
     << "  sqrt.rn.f32 %f_tmp, %f_tmp;\n"
     << "  div.rn.f32 %f_inv, 0f3F800000, %f_tmp;\n";

  for (int k = 0; k < iters; ++k) {
    const std::string vReg = "%v" + std::to_string(k);
    const std::string gReg = (burstPreloadFullIters && spec.gammaType != DataType::FLOAT32)
                                 ? ("%hg" + std::to_string(k))
                                 : ("%g" + std::to_string(k));
    const bool isTail = (k >= fullIters);
    const int kBase = k * spec.blockThreads;
    if (isTail || !useBasePtrImm) {
      if (k == 0) {
        os << "  mov.u32 %r_col, %r_tid;\n";
      } else {
        os << "  add.u32 %r_col, %r_tid, " << kBase << ";\n";
      }
      if (isTail) {
        os << "  setp.lt.u32 %p_in, %r_col, " << spec.cols << ";\n"
           << "  @!%p_in bra L_STORE_END_" << k << ";\n";
      }
    }
    if (spec.hasHidden && burstPreloadFullIters) {
      emitStoreOff(spec.hiddenType, "%rd_hRow",
                   static_cast<int>(kBase * spec.hiddenElemStride * hB), vReg.c_str());
    }
    os << "  mul.rn.f32 %f_tmp, " << vReg << ", %f_inv;\n";
    if (preloadGamma) {
      if (burstPreloadFullIters && spec.gammaType != DataType::FLOAT32) {
        emitUnpackRawToF32(spec.gammaType, "%f_add", gReg.c_str());
        os << "  mul.rn.f32 %f_tmp, %f_tmp, %f_add;\n";
      } else {
        os << "  mul.rn.f32 %f_tmp, %f_tmp, " << gReg << ";\n";
      }
    } else if (spec.hasGamma) {
      if (useBasePtrImm) {
        emitPtxLoadGlobalToF32(os, spec.gammaType, "%f_add", "%rd_G",
                               static_cast<int>(kBase * spec.gammaStride * gB));
      } else {
        os << "  cvt.u64.u32 %rd_tmp, %r_col;\n"
           << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.gammaStride * gB) << ", %rd_G;\n";
        emitPtxLoadGlobalToF32(os, spec.gammaType, "%f_add", "%rd_ptr", 0);
      }
      os << "  mul.rn.f32 %f_tmp, %f_tmp, %f_add;\n";
    }
    if (useBasePtrImm) {
      emitStoreOff(spec.outType, "%rd_oRow",
                   static_cast<int>(kBase * spec.outElemStride * oB), "%f_tmp");
    } else {
      os << "  cvt.u64.u32 %rd_tmp, %r_col;\n"
         << "  mad.lo.u64 %rd_ptr, %rd_tmp, " << (spec.outElemStride * oB) << ", %rd_oRow;\n";
      emitPtxStoreGlobalFromF32(os, spec.outType, "%rd_ptr", "%f_tmp");
    }
    if (isTail) {
      os << "L_STORE_END_" << k << ":\n";
    }
  }
  os << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = numWarps;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.rows);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockThreads);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

// Direct MLIR AVX2/SIMD emitter for Triton-CPU SERIAL_FMA matmuls (and fused
// [matmul, cast] ranges). Preserves bit-exact strictly-ascending k = 0..K-1
// IEEE-754 single-rounding math.fma accumulation (identical to
// MmulHelper::matmulSerial) while streaming contiguous 8-element K-vectors from
// B (with in-register 8x8 vector.shuffle transpose when bStrideK == 1, or direct
// contiguous 8-col loads when bStrideN == 1) and reusing loaded B tiles across
// up to 4 M rows (MTP M=5). Compiled via TritonCpuTarget::compile's direct LLIR
// pipeline + createStrictFusionEngine(AllowFPOpFusion::Strict).
struct CpuSerialMatmulSpec {
  int leftArgIdx = 0;
  int rightArgIdx = 1;
  int outArgIdx = 2;
  DataType leftType = DataType::FLOAT32;
  DataType rightType = DataType::FLOAT32;
  DataType matmulOutType = DataType::FLOAT32;
  DataType storeOutType = DataType::FLOAT32;
  enum class EpilogueAddKind : uint8_t {
    NONE = 0,
    TENSOR = 1,
    COL_BROADCAST = 2,
  };
  EpilogueAddKind epilogueAddKind = EpilogueAddKind::NONE;
  int epilogueAddArgIdx = -1;
  DataType epilogueAddType = DataType::FLOAT32;
  DataType epilogueAddOutType = DataType::FLOAT32;
  bool hasFusedCast = false;
  int64_t batch = 1;
  int64_t m = 1;
  int64_t n = 1;
  int64_t k = 1;
  int64_t aStrideM = 0;
  int64_t aStrideBatch = 0;
  int64_t bStrideK = 1;
  int64_t bStrideN = 1;
  int64_t bStrideBatch = 0;
  int64_t cStrideM = 0;
  int64_t cStrideBatch = 0;
  bool bKContig = true;
  int nVecs = 1;
  int64_t mTile = 1;
  int64_t mGroups = 1;
  int64_t nGroups = 1;
  int64_t totalTiles = 1;
  int64_t gridX = 1;
  bool useWideIndex = false;
};

bool planCpuSerialMatmulCore(const kernelspec::RowDispatch& d,
                             const kernelspec::SlotOperand& storeOutOp,
                             const kernelspec::DispatchKernel& kernel,
                             const kernelspec::KernelStages& stages,
                             int leftArgIdx,
                             int rightArgIdx,
                             CpuSerialMatmulSpec& spec) {
  spec = CpuSerialMatmulSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::CPU) return false;
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::MATMUL ||
      d.matmul.kind != kernelspec::MatmulProgramKind::SERIAL_FMA ||
      d.slot.opName != "matmul" || !d.matmulParts.empty() || !d.runtimeState.empty()) {
    return false;
  }
  const kernelspec::MatmulAddressing& a = d.matmulAddressing;
  if (!a.supported() || !d.matmulProgram.passes.empty() || d.matmulProgram.hasLeftPrologue() ||
      a.rightInputs.size() != 1 || !a.paramInputs.empty() || a.outputScratch >= 0) {
    return false;
  }
  if (d.matmul.alpha != 1.0 || d.matmul.beta != 0.0 || d.matmulProgram.epilogue.nodes().size() > 1) {
    return false;
  }
  if (d.compute != DataType::FLOAT32) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      stages.stages[0].lanes != 0 || !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (a.batch < 1 || a.m < 1 || a.k < 1 || a.n < 1 ||
      a.batch > 2147483647LL || a.m > 2147483647LL || a.k > 2147483647LL || a.n > 2147483647LL) {
    return false;
  }
  const size_t numInputs = d.slot.inputs.size();
  const size_t numOutputs = d.slot.outputs.size();
  if (numOutputs < 1 || a.leftInput < 0 || static_cast<size_t>(a.leftInput) >= numInputs ||
      a.rightInputs[0] < 0 || static_cast<size_t>(a.rightInputs[0]) >= numInputs ||
      leftArgIdx < 0 || static_cast<size_t>(leftArgIdx) >= kernel.inputs.size() ||
      rightArgIdx < 0 || static_cast<size_t>(rightArgIdx) >= kernel.inputs.size() ||
      kernel.outputs.size() < 1) {
    return false;
  }
  const kernelspec::SlotOperand& leftOp = d.slot.inputs[static_cast<size_t>(a.leftInput)];
  const kernelspec::SlotOperand& rightOp = d.slot.inputs[static_cast<size_t>(a.rightInputs[0])];
  const kernelspec::SlotOperand& mmOutOp = d.slot.outputs[0];
  if (kernel.inputs[static_cast<size_t>(leftArgIdx)].id != leftOp.id ||
      kernel.inputs[static_cast<size_t>(rightArgIdx)].id != rightOp.id ||
      kernel.outputs[0].id != storeOutOp.id) {
    return false;
  }
  if (leftOp.liveType != DataType::UNKNOWN || rightOp.liveType != DataType::UNKNOWN ||
      mmOutOp.liveType != DataType::UNKNOWN || storeOutOp.liveType != DataType::UNKNOWN) {
    return false;
  }
  auto supportedStorage = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };
  if (!supportedStorage(leftOp.type) || !supportedStorage(rightOp.type) ||
      !supportedStorage(mmOutOp.type) || !supportedStorage(storeOutOp.type)) {
    return false;
  }
  if (leftOp.strides.size() != a.left.size() || rightOp.strides.size() != a.rights[0].size() ||
      storeOutOp.strides.size() != a.output.size()) {
    return false;
  }
  for (LongType st : leftOp.strides) if (st < 0) return false;
  for (LongType st : rightOp.strides) if (st < 0) return false;
  for (LongType st : storeOutOp.strides) if (st < 0) return false;

  // Validate A: K-contiguous (stride(K) == 1 when K > 1), simple M and optional BATCH.
  int aKCount = 0, aMCount = 0, aBCount = 0;
  LongType aStrideK = 1, aStrideM = 0, aStrideBatch = 0;
  for (size_t i = 0; i < a.left.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.left[i];
    if (dim.component == kernelspec::MatmulDim::N) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      aStrideK = leftOp.strides[i];
      ++aKCount;
    } else if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) return false;
      aStrideM = leftOp.strides[i];
      ++aMCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      aStrideBatch = leftOp.strides[i];
      ++aBCount;
    }
  }
  if (aKCount != 1 || (a.k > 1 && aStrideK != 1) || aMCount > 1 || aBCount > 1) return false;
  if (a.m > 1 && aMCount != 1) return false;

  // Validate B: either K-contiguous (stride(K)==1) or N-contiguous (stride(N)==1).
  int bKCount = 0, bNCount = 0, bBCount = 0;
  LongType bStrideK = 1, bStrideN = 1, bStrideBatch = 0;
  for (size_t i = 0; i < a.rights[0].size(); ++i) {
    const kernelspec::MatmulDim& dim = a.rights[0][i];
    if (dim.component == kernelspec::MatmulDim::M) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::K) {
      if (dim.divisor != 1 || dim.extent != a.k) return false;
      bStrideK = rightOp.strides[i];
      ++bKCount;
    } else if (dim.component == kernelspec::MatmulDim::N) {
      if (dim.divisor != 1 || dim.extent != a.n) return false;
      bStrideN = rightOp.strides[i];
      ++bNCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      bStrideBatch = rightOp.strides[i];
      ++bBCount;
    }
  }
  if (bKCount != 1 || bNCount > 1 || bBCount > 1) return false;
  if (a.n > 1 && bNCount != 1) return false;
  const bool bKContig = (a.k == 1 || bStrideK == 1);
  const bool bNContig = (!bKContig && (a.n == 1 || bStrideN == 1));
  if (!bKContig && !bNContig) return false;

  // Validate C: N-contiguous (stride(N)==1 when N>1), simple M and optional BATCH.
  int cMCount = 0, cNCount = 0, cBCount = 0;
  LongType cStrideM = 0, cStrideN = 1, cStrideBatch = 0;
  for (size_t i = 0; i < a.output.size(); ++i) {
    const kernelspec::MatmulDim& dim = a.output[i];
    if (dim.component == kernelspec::MatmulDim::K) return false;
    if (dim.component == kernelspec::MatmulDim::ZERO) {
      if (dim.at != 0) return false;
    } else if (dim.component == kernelspec::MatmulDim::M) {
      if (dim.divisor != 1 || dim.extent != a.m) return false;
      cStrideM = storeOutOp.strides[i];
      ++cMCount;
    } else if (dim.component == kernelspec::MatmulDim::N) {
      if (dim.divisor != 1 || dim.extent != a.n) return false;
      cStrideN = storeOutOp.strides[i];
      ++cNCount;
    } else if (dim.component == kernelspec::MatmulDim::BATCH) {
      if (dim.divisor != 1 || dim.extent != a.batch) return false;
      cStrideBatch = storeOutOp.strides[i];
      ++cBCount;
    }
  }
  if (cMCount > 1 || cNCount > 1 || cBCount > 1) return false;
  if (a.m > 1 && cMCount != 1) return false;
  if (a.n > 1 && (cNCount != 1 || cStrideN != 1)) return false;

  const int64_t mTile = (a.m <= 8) ? a.m : 6;
  const int64_t mGroups = (a.m + mTile - 1) / mTile;
  int nVecs = 1;
  if (!bKContig) {
    if (mTile == 1 && a.n >= 64 && (a.n % 64 == 0) && (a.batch * mGroups * (a.n / 64) >= 16)) {
      nVecs = 8;
    } else if (mTile == 1 && a.n >= 32 && (a.n % 32 == 0) && (a.batch * mGroups * (a.n / 32) >= 32)) {
      nVecs = 4;
    } else if (mTile <= 6 && a.n >= 16 && (a.n % 16 == 0) && (a.batch * mGroups * (a.n / 16) >= 16)) {
      nVecs = 2;
    }
  } else {
    // bKContig (row-major B transposed: each output column is a contiguous K-row of B).
    // Keep nVecs = 1 (8 B row streams) for all mTile: nVecs = 2 (16 B row streams) spills
    // bColBase[16] GPRs on x86-64, fills all 8 ways of Zen 3's 32KB L1D sets on 2048B/4096B
    // row strides (e.g. Qwen3.5 K=1024 FP16 -> 2048B stride leaves zero ways for A/prefetch),
    // and exceeds the hardware L1/L2 stream prefetcher, slowing M=1 FP16 lm_head by ~22%
    // (15.26ms vs 12.54ms on M=5 nVecs=1). With nVecs=1, 8 FMA steps/iter still exceed 3x
    // DDR4 bandwidth across 8 cores with zero GPR/YMM spills.
    nVecs = 1;
  }
  const int64_t nBlock = 8 * static_cast<int64_t>(nVecs);
  const int64_t nGroups = (a.n + nBlock - 1) / nBlock;
  const int64_t totalTiles = a.batch * mGroups * nGroups;
  if (totalTiles < 1 || totalTiles > 2147483647LL) return false;
  const int64_t gridX = std::min<int64_t>(totalTiles, 128);

  spec.leftArgIdx = leftArgIdx;
  spec.rightArgIdx = rightArgIdx;
  spec.outArgIdx = static_cast<int>(kernel.inputs.size());
  spec.leftType = leftOp.type;
  spec.rightType = rightOp.type;
  spec.matmulOutType = mmOutOp.type;
  spec.storeOutType = storeOutOp.type;
  spec.batch = a.batch;
  spec.m = a.m;
  spec.n = a.n;
  spec.k = a.k;
  spec.aStrideM = aStrideM;
  spec.aStrideBatch = aStrideBatch;
  spec.bStrideK = bStrideK;
  spec.bStrideN = bStrideN;
  spec.bStrideBatch = bStrideBatch;
  spec.cStrideM = cStrideM;
  spec.cStrideBatch = cStrideBatch;
  spec.bKContig = bKContig;
  spec.nVecs = nVecs;
  spec.mTile = mTile;
  spec.mGroups = mGroups;
  spec.nGroups = nGroups;
  spec.totalTiles = totalTiles;
  spec.gridX = gridX;
  spec.useWideIndex = (a.batch * a.m * a.n) > 2147483647LL;
  return true;
}

bool planCpuSerialMatmulSingle(const kernelspec::RowDispatch& d,
                               const kernelspec::DispatchKernel& kernel,
                               const kernelspec::KernelStages& stages,
                               CpuSerialMatmulSpec& spec) {
  if (d.slot.outputs.size() < 1 || d.matmulAddressing.rightInputs.size() != 1) return false;
  return planCpuSerialMatmulCore(d, d.slot.outputs[0], kernel, stages,
                                 d.matmulAddressing.leftInput, d.matmulAddressing.rightInputs[0], spec);
}

bool planCpuSerialMatmulRange(const std::vector<kernelspec::RowDispatch>& members,
                              const kernelspec::DispatchRangePlan& rangePlan,
                              const kernelspec::KernelStages& stages,
                              CpuSerialMatmulSpec& spec) {
  if ((members.size() != 2 && members.size() != 3) || !rangePlan.ok()) return false;
  const kernelspec::RowDispatch& mm = members[0];
  if (mm.kind != kernelspec::RowProgramKind::MATMUL || mm.slot.opName != "matmul" ||
      mm.slot.outputs.size() != 1 || !mm.runtimeState.empty()) {
    return false;
  }
  if (rangePlan.kernel.outputs.size() != 1 || !rangePlan.kernel.runtimeStateSources.empty()) {
    return false;
  }
  if (rangePlan.inputs.size() != members.size() || rangePlan.outputs.size() != members.size() ||
      rangePlan.outputs[0].size() != 1 || rangePlan.outputs[0][0] != -1) {
    return false;
  }

  auto isValidCastMember = [](const kernelspec::RowDispatch& c) {
    if (c.slot.opName != "cast" || !c.runtimeState.empty() ||
        c.slot.inputs.size() != 1 || c.slot.outputs.size() != 1) {
      return false;
    }
    if (c.kind == kernelspec::RowProgramKind::CAST) {
      return c.layout.storageAction == kernelspec::LayoutStorageAction::LOGICAL &&
             c.castPairs.size() == 1 && c.castPairs[0].source == 0;
    }
    return c.kind == kernelspec::RowProgramKind::MAP;
  };
  auto supportedStorage = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };

  const kernelspec::SlotOperand& mmOut = mm.slot.outputs[0];
  const kernelspec::MatmulAddressing& a = mm.matmulAddressing;
  if (a.rightInputs.size() != 1 || a.leftInput < 0 || a.rightInputs[0] < 0 ||
      static_cast<size_t>(a.leftInput) >= rangePlan.inputs[0].size() ||
      static_cast<size_t>(a.rightInputs[0]) >= rangePlan.inputs[0].size()) {
    return false;
  }
  const int leftArgIdx = rangePlan.inputs[0][static_cast<size_t>(a.leftInput)].argument;
  const int rightArgIdx = rangePlan.inputs[0][static_cast<size_t>(a.rightInputs[0])].argument;

  // Pattern 1: [matmul, cast]
  if (members.size() == 2 && isValidCastMember(members[1])) {
    const kernelspec::RowDispatch& ep = members[1];
    if (rangePlan.kernel.inputs.size() != mm.slot.inputs.size() ||
        rangePlan.outputs[1].size() != 1 || rangePlan.outputs[1][0] != 0 ||
        rangePlan.inputs[1].size() != 1 || rangePlan.inputs[1][0].argument >= 0 ||
        rangePlan.inputs[1][0].member != 0 || rangePlan.inputs[1][0].output != 0) {
      return false;
    }
    const kernelspec::SlotOperand& epOut = ep.slot.outputs[0];
    if (epOut.shape != mmOut.shape || epOut.strides.size() != mmOut.strides.size()) {
      return false;
    }
    if (!planCpuSerialMatmulCore(mm, epOut, rangePlan.kernel, stages, leftArgIdx, rightArgIdx, spec)) {
      return false;
    }
    spec.hasFusedCast = true;
    return true;
  }

  // Pattern 2 & 3: [matmul, add] or [matmul, add, cast] (bias/residual fusion)
  const kernelspec::RowDispatch& addM = members[1];
  if (!addM.hasProgram() || addM.kind != kernelspec::RowProgramKind::MAP || addM.slot.opName != "add" ||
      !addM.runtimeState.empty() || addM.compute != DataType::FLOAT32 || addM.map.indexRead.present ||
      addM.map.outputs.size() != 1 || addM.map.outputs[0].summed || addM.map.outputs[0].boolean ||
      addM.map.inputs.size() != 2 || addM.slot.inputs.size() != 2 || addM.slot.outputs.size() != 1 ||
      addM.map.space != mmOut.shape || rangePlan.inputs[1].size() != 2 || rangePlan.outputs[1].size() != 1) {
    return false;
  }
  const kernelspec::SlotOperand& addOut = addM.slot.outputs[0];
  if (addOut.liveType != DataType::UNKNOWN || !supportedStorage(addOut.type) ||
      addOut.shape != mmOut.shape || addOut.strides.size() != mmOut.strides.size()) {
    return false;
  }

  int mmStream = -1;
  int rhsStream = -1;
  int rhsArgIdx = -1;
  for (int idx = 0; idx < 2; ++idx) {
    const auto& mi = addM.map.inputs[static_cast<size_t>(idx)];
    if (mi.viaOutput || mi.gathered || mi.rawTruthiness || mi.bound) return false;
    if (mi.stream < 0 || static_cast<size_t>(mi.stream) >= rangePlan.inputs[1].size()) return false;
    const kernelspec::RangeSource& rs = rangePlan.inputs[1][static_cast<size_t>(mi.stream)];
    if (rs.scratchBound() || rs.outputBound()) return false;
    if (rs.internal()) {
      if (rs.member != 0 || rs.output != 0 || mmStream >= 0) return false;
      mmStream = mi.stream;
    } else {
      if (rs.argument < 0 || static_cast<size_t>(rs.argument) >= rangePlan.kernel.inputs.size() || rhsStream >= 0) {
        return false;
      }
      rhsStream = mi.stream;
      rhsArgIdx = rs.argument;
    }
  }
  if (mmStream < 0 || rhsStream < 0 || rhsArgIdx < 0) return false;

  const kernelspec::SlotOperand& rhsOp = addM.slot.inputs[static_cast<size_t>(rhsStream)];
  if (rhsOp.liveType != DataType::UNKNOWN || !supportedStorage(rhsOp.type) ||
      rangePlan.kernel.inputs[static_cast<size_t>(rhsArgIdx)].id != rhsOp.id ||
      rangePlan.kernel.inputs[static_cast<size_t>(rhsArgIdx)].type != rhsOp.type) {
    return false;
  }

  const bool hasTrailingCast = (members.size() == 3);
  const kernelspec::SlotOperand* storeOutPtr = &addOut;
  if (hasTrailingCast) {
    const kernelspec::RowDispatch& castM = members[2];
    if (!isValidCastMember(castM)) return false;
    if (rangePlan.outputs[1][0] != -1 || rangePlan.outputs[2].size() != 1 || rangePlan.outputs[2][0] != 0 ||
        rangePlan.inputs[2].size() != 1 || rangePlan.inputs[2][0].argument >= 0 ||
        rangePlan.inputs[2][0].member != 1 || rangePlan.inputs[2][0].output != 0) {
      return false;
    }
    storeOutPtr = &castM.slot.outputs[0];
    if (storeOutPtr->shape != mmOut.shape || storeOutPtr->strides.size() != mmOut.strides.size()) {
      return false;
    }
  } else {
    if (rangePlan.outputs[1][0] != 0) return false;
  }

  CpuSerialMatmulSpec::EpilogueAddKind addKind = CpuSerialMatmulSpec::EpilogueAddKind::NONE;
  if (rhsOp.shape == storeOutPtr->shape && rhsOp.strides == storeOutPtr->strides) {
    addKind = CpuSerialMatmulSpec::EpilogueAddKind::TENSOR;
  } else if (!rhsOp.shape.empty() && rhsOp.shape.size() <= storeOutPtr->shape.size() &&
             rhsOp.strides.size() == rhsOp.shape.size() && rhsOp.shape.back() == a.n &&
             (a.n == 1 || rhsOp.strides.back() == 1) &&
             !a.output.empty() && (a.n == 1 || a.output.back().component == kernelspec::MatmulDim::N)) {
    bool allLeadingOnes = true;
    for (size_t i = 0; i + 1 < rhsOp.shape.size(); ++i) {
      if (rhsOp.shape[i] != 1) {
        allLeadingOnes = false;
        break;
      }
    }
    if (allLeadingOnes) {
      addKind = CpuSerialMatmulSpec::EpilogueAddKind::COL_BROADCAST;
    }
  }
  if (addKind == CpuSerialMatmulSpec::EpilogueAddKind::NONE) return false;

  if (!planCpuSerialMatmulCore(mm, *storeOutPtr, rangePlan.kernel, stages, leftArgIdx, rightArgIdx, spec)) {
    return false;
  }
  spec.epilogueAddKind = addKind;
  spec.epilogueAddArgIdx = rhsArgIdx;
  spec.epilogueAddType = rhsOp.type;
  spec.epilogueAddOutType = addOut.type;
  spec.hasFusedCast = hasTrailingCast;
  return true;
}

TritonIRModule emitCpuSerialMatmulMlir(const CpuSerialMatmulSpec& spec,
                                       const kernelspec::DispatchKernel& kernel,
                                       const kernelspec::KernelStages& stages,
                                       const std::vector<int>& memberSlots,
                                       const std::string& kernelPrefix,
                                       bool fusedCast) {
  auto* context = acquireTritonMlirContext_();
  context->getOrLoadDialect<mlir::func::FuncDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  context->getOrLoadDialect<mlir::vector::VectorDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::math::MathDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();

  mlir::OpBuilder b(context);
  const mlir::Location loc = b.getUnknownLoc();
  const mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(context);
  const mlir::Type i16Ty = b.getI16Type();
  const mlir::Type i32Ty = b.getI32Type();
  const mlir::Type i64Ty = b.getI64Type();
  const mlir::Type f16Ty = b.getF16Type();
  const mlir::Type f32Ty = b.getF32Type();
  const mlir::VectorType v8i16Ty = mlir::VectorType::get({8}, i16Ty);
  const mlir::VectorType v8i32Ty = mlir::VectorType::get({8}, i32Ty);
  const mlir::VectorType v8f16Ty = mlir::VectorType::get({8}, f16Ty);
  const mlir::VectorType v8f32Ty = mlir::VectorType::get({8}, f32Ty);

  auto storageElemTy = [&](DataType dt) -> mlir::Type {
    if (dt == DataType::FLOAT32) return f32Ty;
    if (dt == DataType::HALF) return f16Ty;
    return i16Ty;  // BFLOAT16 raw IEEE-754 bits
  };
  auto storageVec8Ty = [&](DataType dt) -> mlir::VectorType {
    if (dt == DataType::FLOAT32) return v8f32Ty;
    if (dt == DataType::HALF) return v8f16Ty;
    return v8i16Ty;
  };
  auto cI64 = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIntOp>(loc, v, 64);
  };
  auto cIdx = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIndexOp>(loc, v);
  };
  auto idxToI64 = [&](mlir::Value v) -> mlir::Value {
    return b.create<mlir::arith::IndexCastOp>(loc, i64Ty, v);
  };
  auto loadScalarF32 = [&](mlir::Value basePtr, mlir::Value elemOffI64, DataType dt) -> mlir::Value {
    mlir::Type elemTy = storageElemTy(dt);
    mlir::Value ptr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, elemTy, basePtr, mlir::ValueRange{elemOffI64});
    mlir::Value raw = b.create<mlir::LLVM::LoadOp>(loc, elemTy, ptr, /*alignment=*/1);
    if (dt == DataType::FLOAT32) return raw;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, f32Ty, raw);
    // BFLOAT16: zero-extend i16 -> i32, shift left 16, bitcast to f32.
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, i32Ty, raw);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    mlir::Value shl = b.create<mlir::arith::ShLIOp>(loc, ext, c16);
    return b.create<mlir::arith::BitcastOp>(loc, f32Ty, shl);
  };
  auto loadVec8F32 = [&](mlir::Value basePtr, mlir::Value elemOffI64, DataType dt) -> mlir::Value {
    mlir::Type elemTy = storageElemTy(dt);
    mlir::VectorType vTy = storageVec8Ty(dt);
    mlir::Value ptr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, elemTy, basePtr, mlir::ValueRange{elemOffI64});
    mlir::Value raw = b.create<mlir::LLVM::LoadOp>(loc, vTy, ptr, /*alignment=*/1);
    if (dt == DataType::FLOAT32) return raw;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, v8f32Ty, raw);
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, v8i32Ty, raw);
    mlir::Value c16 = b.create<mlir::arith::ConstantOp>(
        loc, v8i32Ty, mlir::DenseElementsAttr::get(v8i32Ty, static_cast<int32_t>(16)));
    mlir::Value shl = b.create<mlir::arith::ShLIOp>(loc, ext, c16);
    return b.create<mlir::arith::BitcastOp>(loc, v8f32Ty, shl);
  };
  auto f32ToBf16BitsScalar = [&](mlir::Value x) -> mlir::Value {
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, x);
    mlir::Value cAbsMask = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fffffff, 32);
    mlir::Value cInf = b.create<mlir::arith::ConstantIntOp>(loc, 0x7f800000, 32);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    mlir::Value c1 = b.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
    mlir::Value cBiasBase = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fff, 32);
    mlir::Value cQnanBit = b.create<mlir::arith::ConstantIntOp>(loc, 0x0040, 32);
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, cAbsMask);
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, cInf);
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, c16);
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, c1);
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, cBiasBase, lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), c16);
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, cQnanBit);
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, i16Ty, sel);
  };
  auto f32ToBf16BitsVec8 = [&](mlir::Value x) -> mlir::Value {
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, v8i32Ty, x);
    auto vConst = [&](int32_t v) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(loc, v8i32Ty, mlir::DenseElementsAttr::get(v8i32Ty, v));
    };
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, vConst(0x7fffffff));
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, vConst(0x7f800000));
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, vConst(16));
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, vConst(1));
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, vConst(0x7fff), lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), vConst(16));
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, vConst(0x0040));
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, v8i16Ty, sel);
  };
  auto roundToStorageScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32) return v;
    if (dt == DataType::HALF) {
      mlir::Value h = b.create<mlir::arith::TruncFOp>(loc, f16Ty, v);
      return b.create<mlir::arith::ExtFOp>(loc, f32Ty, h);
    }
    mlir::Value bf = f32ToBf16BitsScalar(v);
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, i32Ty, bf);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    return b.create<mlir::arith::BitcastOp>(loc, f32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
  };
  auto roundToStorageVec8 = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32) return v;
    if (dt == DataType::HALF) {
      mlir::Value h = b.create<mlir::arith::TruncFOp>(loc, v8f16Ty, v);
      return b.create<mlir::arith::ExtFOp>(loc, v8f32Ty, h);
    }
    mlir::Value bf = f32ToBf16BitsVec8(v);
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, v8i32Ty, bf);
    mlir::Value c16 = b.create<mlir::arith::ConstantOp>(
        loc, v8i32Ty, mlir::DenseElementsAttr::get(v8i32Ty, static_cast<int32_t>(16)));
    return b.create<mlir::arith::BitcastOp>(loc, v8f32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
  };
  auto storeScalarF32 = [&](mlir::Value basePtr, mlir::Value elemOffI64, mlir::Value valF32,
                            mlir::Value biasValF32) {
    mlir::Value v = valF32;
    if (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE) {
      v = roundToStorageScalar(v, spec.matmulOutType);
      v = b.create<mlir::arith::AddFOp>(loc, v, biasValF32);
      if (spec.epilogueAddOutType != spec.storeOutType) {
        v = roundToStorageScalar(v, spec.epilogueAddOutType);
      }
    } else if (spec.matmulOutType != spec.storeOutType) {
      v = roundToStorageScalar(v, spec.matmulOutType);
    }
    mlir::Type elemTy = storageElemTy(spec.storeOutType);
    mlir::Value ptr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, elemTy, basePtr, mlir::ValueRange{elemOffI64});
    mlir::Value outVal = v;
    if (spec.storeOutType == DataType::HALF) outVal = b.create<mlir::arith::TruncFOp>(loc, f16Ty, v);
    else if (spec.storeOutType == DataType::BFLOAT16) outVal = f32ToBf16BitsScalar(v);
    b.create<mlir::LLVM::StoreOp>(loc, outVal, ptr, /*alignment=*/1);
  };
  auto storeVec8F32 = [&](mlir::Value basePtr, mlir::Value elemOffI64, mlir::Value valF32,
                          mlir::Value biasVecF32) {
    mlir::Value v = valF32;
    if (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE) {
      v = roundToStorageVec8(v, spec.matmulOutType);
      v = b.create<mlir::arith::AddFOp>(loc, v, biasVecF32);
      if (spec.epilogueAddOutType != spec.storeOutType) {
        v = roundToStorageVec8(v, spec.epilogueAddOutType);
      }
    } else if (spec.matmulOutType != spec.storeOutType) {
      v = roundToStorageVec8(v, spec.matmulOutType);
    }
    mlir::Type elemTy = storageElemTy(spec.storeOutType);
    mlir::Value ptr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, elemTy, basePtr, mlir::ValueRange{elemOffI64});
    mlir::Value outVal = v;
    if (spec.storeOutType == DataType::HALF) outVal = b.create<mlir::arith::TruncFOp>(loc, v8f16Ty, v);
    else if (spec.storeOutType == DataType::BFLOAT16) outVal = f32ToBf16BitsVec8(v);
    b.create<mlir::LLVM::StoreOp>(loc, outVal, ptr, /*alignment=*/1);
  };

  const char* suffix = "_s0_matmul";
  if (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE) {
    suffix = spec.hasFusedCast ? "_s0_matmul_add_cast" : "_s0_matmul_add";
  } else if (fusedCast || spec.hasFusedCast) {
    suffix = "_s0_matmul_cast";
  }
  const std::string kName = kernelPrefix + suffix;
  mlir::ModuleOp module = mlir::ModuleOp::create(loc);
  module->setAttr("sd.triton_cpu_direct", b.getUnitAttr());
  b.setInsertionPointToEnd(module.getBody());

  // Exact TritonCpuKernel::FnPtr ABI:
  // void(void* argTable, int64_t elementCount, uint32_t pidX, pidY, pidZ, gridX, gridY, gridZ)
  auto fnType = b.getFunctionType({ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, {});
  auto func = b.create<mlir::func::FuncOp>(loc, kName, fnType);
  func.setPublic();
  mlir::Block* entry = func.addEntryBlock();
  b.setInsertionPointToStart(entry);

  mlir::Value argTable = entry->getArgument(0);
  mlir::Value pidX32 = entry->getArgument(2);

  auto loadTablePtr = [&](int argIdx) -> mlir::Value {
    mlir::Value slotPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, i64Ty, argTable, mlir::ValueRange{cI64(argIdx)});
    mlir::Value addr = b.create<mlir::LLVM::LoadOp>(loc, i64Ty, slotPtr, /*alignment=*/8);
    return b.create<mlir::LLVM::IntToPtrOp>(loc, ptrTy, addr);
  };
  mlir::Value ptrA = loadTablePtr(spec.leftArgIdx);
  mlir::Value ptrB = loadTablePtr(spec.rightArgIdx);
  mlir::Value ptrC = loadTablePtr(spec.outArgIdx);
  mlir::Value ptrBias = (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE)
                            ? loadTablePtr(spec.epilogueAddArgIdx)
                            : mlir::Value();

  // Exact Bresenham proportional tile partition across pid in [0, gridX): guarantees ±1 tile
  // load balance for every worker count under CpuKernelLauncher's static contiguous slicing
  // (eliminating trailing empty pids that starved Worker 7 on N=3584 and SmolDocling lm_head).
  mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
  mlir::Value totalTilesIdx = cIdx(spec.totalTiles);
  mlir::Value tileStart;
  mlir::Value tileEnd;
  if (spec.gridX == 1) {
    tileStart = cIdx(0);
    tileEnd = totalTilesIdx;
  } else {
    mlir::Value gridIdx = cIdx(spec.gridX);
    mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
    tileStart = b.create<mlir::arith::DivUIOp>(
        loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalTilesIdx), gridIdx);
    tileEnd = b.create<mlir::arith::DivUIOp>(
        loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalTilesIdx), gridIdx);
  }

  mlir::Value zeroF32 = b.create<mlir::arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
  mlir::Value zeroV8F32 = b.create<mlir::arith::ConstantOp>(
      loc, v8f32Ty, mlir::DenseElementsAttr::get(v8f32Ty, 0.0f));

  const int mTile = static_cast<int>(spec.mTile);
  const int64_t kMain = (spec.k / 8) * 8;

  // Contiguous tile loop per CPU thread for maximum hardware prefetcher locality.
  auto tileLoop = b.create<mlir::scf::ForOp>(loc, tileStart, tileEnd, cIdx(1));
  b.setInsertionPointToStart(tileLoop.getBody());
  mlir::Value tileIdx = tileLoop.getInductionVar();

  mlir::Value nGroupIdx = tileIdx;
  mlir::Value mGroupIdx = cIdx(0);
  mlir::Value batchIdx = cIdx(0);
  if (spec.mGroups >= 4 && spec.nGroups >= 4) {
    // Cache-blocked (mBlock, nGroup, mInner) order for large-M prefill: each thread
    // reuses the same K x nBlock strip of B across 16 consecutive mGroups (96 rows of A)
    // in L1/L2 cache instead of streaming the full weight matrix B once per mGroup.
    mlir::Value localTile = tileIdx;
    if (spec.batch > 1) {
      mlir::Value mnTilesC = cIdx(spec.mGroups * spec.nGroups);
      batchIdx = b.create<mlir::arith::DivUIOp>(loc, tileIdx, mnTilesC);
      localTile = b.create<mlir::arith::RemUIOp>(loc, tileIdx, mnTilesC);
    }
    constexpr int64_t kMBlock = 16;
    const int64_t fullBlocks = spec.mGroups / kMBlock;
    const int64_t remM = spec.mGroups % kMBlock;
    if (fullBlocks == 0) {
      mlir::Value mGroupsC = cIdx(spec.mGroups);
      nGroupIdx = b.create<mlir::arith::DivUIOp>(loc, localTile, mGroupsC);
      mGroupIdx = b.create<mlir::arith::RemUIOp>(loc, localTile, mGroupsC);
    } else if (remM == 0) {
      mlir::Value blkTilesC = cIdx(kMBlock * spec.nGroups);
      mlir::Value blk = b.create<mlir::arith::DivUIOp>(loc, localTile, blkTilesC);
      mlir::Value inBlk = b.create<mlir::arith::RemUIOp>(loc, localTile, blkTilesC);
      mlir::Value mBlockC = cIdx(kMBlock);
      nGroupIdx = b.create<mlir::arith::DivUIOp>(loc, inBlk, mBlockC);
      mlir::Value mInner = b.create<mlir::arith::RemUIOp>(loc, inBlk, mBlockC);
      mGroupIdx = b.create<mlir::arith::AddIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blk, mBlockC), mInner);
    } else {
      const int64_t fullTiles = fullBlocks * kMBlock * spec.nGroups;
      mlir::Value inFull = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, localTile, cIdx(fullTiles));
      auto idxTy = b.getIndexType();
      auto ifOp = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{idxTy, idxTy}, inFull, /*withElseRegion=*/true);
      {
        mlir::OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(&ifOp.getThenRegion().front());
        mlir::Value blkTilesC = cIdx(kMBlock * spec.nGroups);
        mlir::Value blk = b.create<mlir::arith::DivUIOp>(loc, localTile, blkTilesC);
        mlir::Value inBlk = b.create<mlir::arith::RemUIOp>(loc, localTile, blkTilesC);
        mlir::Value mBlockC = cIdx(kMBlock);
        mlir::Value ng = b.create<mlir::arith::DivUIOp>(loc, inBlk, mBlockC);
        mlir::Value mInner = b.create<mlir::arith::RemUIOp>(loc, inBlk, mBlockC);
        mlir::Value mg = b.create<mlir::arith::AddIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blk, mBlockC), mInner);
        b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{ng, mg});

        b.setInsertionPointToStart(&ifOp.getElseRegion().front());
        mlir::Value tailTile = b.create<mlir::arith::SubIOp>(loc, localTile, cIdx(fullTiles));
        mlir::Value remMC = cIdx(remM);
        mlir::Value ngT = b.create<mlir::arith::DivUIOp>(loc, tailTile, remMC);
        mlir::Value mInnerT = b.create<mlir::arith::RemUIOp>(loc, tailTile, remMC);
        mlir::Value mgT = b.create<mlir::arith::AddIOp>(loc, cIdx(fullBlocks * kMBlock), mInnerT);
        b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{ngT, mgT});
      }
      nGroupIdx = ifOp.getResult(0);
      mGroupIdx = ifOp.getResult(1);
    }
  } else if (spec.mGroups > 1 || spec.batch > 1) {
    mlir::Value nGroupsC = cIdx(spec.nGroups);
    nGroupIdx = b.create<mlir::arith::RemUIOp>(loc, tileIdx, nGroupsC);
    mlir::Value rem = b.create<mlir::arith::DivUIOp>(loc, tileIdx, nGroupsC);
    if (spec.batch > 1) {
      mlir::Value mGroupsC = cIdx(spec.mGroups);
      mGroupIdx = b.create<mlir::arith::RemUIOp>(loc, rem, mGroupsC);
      batchIdx = b.create<mlir::arith::DivUIOp>(loc, rem, mGroupsC);
    } else {
      mGroupIdx = rem;
    }
  }

  const int nVecs = spec.nVecs;
  const int64_t nBlock = 8 * static_cast<int64_t>(nVecs);
  mlir::Value jBaseIdx = b.create<mlir::arith::MulIOp>(loc, nGroupIdx, cIdx(nBlock));
  mlir::Value jBaseI64 = idxToI64(jBaseIdx);
  mlir::Value mBaseIdx = b.create<mlir::arith::MulIOp>(loc, mGroupIdx, cIdx(mTile));
  mlir::Value batchI64 = idxToI64(batchIdx);

  mlir::Value aBatchOff = (spec.batch > 1 && spec.aStrideBatch != 0)
      ? b.create<mlir::arith::MulIOp>(loc, batchI64, cI64(spec.aStrideBatch)) : cI64(0);
  mlir::Value bBatchOff = (spec.batch > 1 && spec.bStrideBatch != 0)
      ? b.create<mlir::arith::MulIOp>(loc, batchI64, cI64(spec.bStrideBatch)) : cI64(0);
  mlir::Value cBatchOff = (spec.batch > 1 && spec.cStrideBatch != 0)
      ? b.create<mlir::arith::MulIOp>(loc, batchI64, cI64(spec.cStrideBatch)) : cI64(0);

  // Compute clamped row offsets for mTile rows (bounds-safe for edge mGroups).
  llvm::SmallVector<mlir::Value, 4> aRowOff(mTile);
  llvm::SmallVector<mlir::Value, 4> cRowOff(mTile);
  llvm::SmallVector<mlir::Value, 4> rowInBounds(mTile);
  mlir::Value maxRowI64 = cI64(spec.m - 1);
  mlir::Value mLimitI64 = cI64(spec.m);
  mlir::Value mBaseI64 = idxToI64(mBaseIdx);
  for (int r = 0; r < mTile; ++r) {
    mlir::Value rawRow = (r == 0) ? mBaseI64 : b.create<mlir::arith::AddIOp>(loc, mBaseI64, cI64(r));
    mlir::Value clampedRow = (mTile > 1 && (spec.m % mTile != 0))
        ? b.create<mlir::arith::MinSIOp>(loc, rawRow, maxRowI64).getResult() : rawRow;
    aRowOff[r] = (spec.m > 1 && spec.aStrideM != 0)
        ? b.create<mlir::arith::AddIOp>(loc, aBatchOff, b.create<mlir::arith::MulIOp>(loc, clampedRow, cI64(spec.aStrideM)))
        : aBatchOff;
    cRowOff[r] = (spec.m > 1 && spec.cStrideM != 0)
        ? b.create<mlir::arith::AddIOp>(loc, cBatchOff, b.create<mlir::arith::MulIOp>(loc, clampedRow, cI64(spec.cStrideM)))
        : cBatchOff;
    if (mTile > 1 && (spec.m % mTile != 0)) {
      rowInBounds[r] = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, rawRow, mLimitI64);
    }
  }

  auto emitVec8Body = [&]() {
    const int numAccs = mTile * nVecs;
    llvm::SmallVector<mlir::Value, 8> initAccs(numAccs, zeroV8F32);
    llvm::SmallVector<mlir::Value, 8> curAccs = initAccs;

    if (spec.bKContig) {
      // Precompute 8*nVecs row base offsets into B: B[j + v*8 + lane, 0]
      llvm::SmallVector<mlir::Value, 16> bColBase(8 * nVecs);
      for (int v = 0; v < nVecs; ++v) {
        for (int lane = 0; lane < 8; ++lane) {
          const int colOff = v * 8 + lane;
          mlir::Value col = (colOff == 0) ? jBaseI64 : b.create<mlir::arith::AddIOp>(loc, jBaseI64, cI64(colOff));
          bColBase[colOff] = b.create<mlir::arith::AddIOp>(
              loc, bBatchOff, b.create<mlir::arith::MulIOp>(loc, col, cI64(spec.bStrideN)));
        }
      }
      if (kMain > 0) {
        const int64_t bElemBytes = (spec.rightType == DataType::FLOAT32) ? 4 : 2;
        const bool emitPrefetchK = (mTile <= 8) && (spec.k >= 64);
        // For small mTile (mTile <= 2, e.g. M=1 decode / MTP draft lm_head), unroll the bKContig
        // k-loop to exact 64-byte cache-line steps (32 elems for FP16/BF16, 16 elems for FP32)
        // with 1x prefetcht0 per cache line at 256B ahead: eliminates 4x redundant FP16 prefetches
        // and fits cleanly inside Zen 3's op cache (M=1 lm_head 14.18 -> 11.27-12.43 ms).
        // For mTile >= 3 (e.g. M=5 MTP verify, M=6 prefill), keep k+=8 with 128B prefetch so the
        // larger mTile body stays compact in the op cache with zero register spills / JIT bloat.
        const bool useCacheLineUnroll = (mTile <= 2);
        const int64_t kLineStep = useCacheLineUnroll ? (64 / bElemBytes) : 8;
        const int64_t kLineMain = (spec.k / kLineStep) * kLineStep;
        const int64_t pfStepK = (useCacheLineUnroll ? 256 : 128) / bElemBytes;
        const mlir::Type bElemTy = storageElemTy(spec.rightType);
        mlir::Value kMaxI64 = cI64(spec.k - 1);
        // Preload A vectors when reused across multiple nVecs groups OR for mTile == 1
        // (1 YMM hides L1+F16C load latency behind the transpose). For nVecs == 1 with
        // FP32 A (or mTile >= 4, where holding mTile A-vectors alongside 8 transposed B cols
        // and mTile accumulators exceeds AVX2's 16 YMM registers and spills to stack on every
        // k+=8 iteration), load each scalar A[r, k+stepK] directly from L1 and broadcast.
        const bool directScalarBroadcastA = (nVecs == 1 && (spec.leftType == DataType::FLOAT32 || mTile >= 4));
        const bool preloadA = (nVecs > 1) || (mTile == 1 && !directScalarBroadcastA);
        // In-register 8x8 transpose masks: col[t][lane] == B[j+v*8+lane, k+t]
        static constexpr int64_t kS1Lo[8] = {0, 8, 1, 9, 2, 10, 3, 11};
        static constexpr int64_t kS1Hi[8] = {4, 12, 5, 13, 6, 14, 7, 15};
        static constexpr int64_t kS2Lo[8] = {0, 1, 8, 9, 2, 3, 10, 11};
        static constexpr int64_t kS2Hi[8] = {4, 5, 12, 13, 6, 7, 14, 15};
        static constexpr int64_t kS3Lo[8] = {0, 1, 2, 3, 8, 9, 10, 11};
        static constexpr int64_t kS3Hi[8] = {4, 5, 6, 7, 12, 13, 14, 15};

        auto emitK8SubStep = [&](mlir::Value kSubI64, llvm::SmallVector<mlir::Value, 8>& stepAccs) {
          llvm::SmallVector<mlir::Value, 4> aVecs(mTile);
          if (preloadA) {
            for (int r = 0; r < mTile; ++r) {
              mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kSubI64);
              aVecs[r] = loadVec8F32(ptrA, aOff, spec.leftType);
            }
          }
          for (int v = 0; v < nVecs; ++v) {
            mlir::Value bRow[8];
            for (int lane = 0; lane < 8; ++lane) {
              mlir::Value bOff = b.create<mlir::arith::AddIOp>(loc, bColBase[v * 8 + lane], kSubI64);
              bRow[lane] = loadVec8F32(ptrB, bOff, spec.rightType);
            }
            mlir::Value t[8];
            t[0] = b.create<mlir::vector::ShuffleOp>(loc, bRow[0], bRow[1], kS1Lo);
            t[1] = b.create<mlir::vector::ShuffleOp>(loc, bRow[0], bRow[1], kS1Hi);
            t[2] = b.create<mlir::vector::ShuffleOp>(loc, bRow[2], bRow[3], kS1Lo);
            t[3] = b.create<mlir::vector::ShuffleOp>(loc, bRow[2], bRow[3], kS1Hi);
            t[4] = b.create<mlir::vector::ShuffleOp>(loc, bRow[4], bRow[5], kS1Lo);
            t[5] = b.create<mlir::vector::ShuffleOp>(loc, bRow[4], bRow[5], kS1Hi);
            t[6] = b.create<mlir::vector::ShuffleOp>(loc, bRow[6], bRow[7], kS1Lo);
            t[7] = b.create<mlir::vector::ShuffleOp>(loc, bRow[6], bRow[7], kS1Hi);
            mlir::Value u[8];
            u[0] = b.create<mlir::vector::ShuffleOp>(loc, t[0], t[2], kS2Lo);
            u[1] = b.create<mlir::vector::ShuffleOp>(loc, t[0], t[2], kS2Hi);
            u[2] = b.create<mlir::vector::ShuffleOp>(loc, t[1], t[3], kS2Lo);
            u[3] = b.create<mlir::vector::ShuffleOp>(loc, t[1], t[3], kS2Hi);
            u[4] = b.create<mlir::vector::ShuffleOp>(loc, t[4], t[6], kS2Lo);
            u[5] = b.create<mlir::vector::ShuffleOp>(loc, t[4], t[6], kS2Hi);
            u[6] = b.create<mlir::vector::ShuffleOp>(loc, t[5], t[7], kS2Lo);
            u[7] = b.create<mlir::vector::ShuffleOp>(loc, t[5], t[7], kS2Hi);
            mlir::Value col[8];
            col[0] = b.create<mlir::vector::ShuffleOp>(loc, u[0], u[4], kS3Lo);
            col[1] = b.create<mlir::vector::ShuffleOp>(loc, u[0], u[4], kS3Hi);
            col[2] = b.create<mlir::vector::ShuffleOp>(loc, u[1], u[5], kS3Lo);
            col[3] = b.create<mlir::vector::ShuffleOp>(loc, u[1], u[5], kS3Hi);
            col[4] = b.create<mlir::vector::ShuffleOp>(loc, u[2], u[6], kS3Lo);
            col[5] = b.create<mlir::vector::ShuffleOp>(loc, u[2], u[6], kS3Hi);
            col[6] = b.create<mlir::vector::ShuffleOp>(loc, u[3], u[7], kS3Lo);
            col[7] = b.create<mlir::vector::ShuffleOp>(loc, u[3], u[7], kS3Hi);

            if (!preloadA && !directScalarBroadcastA) {
              for (int r = 0; r < mTile; ++r) {
                mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kSubI64);
                aVecs[r] = loadVec8F32(ptrA, aOff, spec.leftType);
              }
            }

            // Strictly ascending k = kSub + 0..7 IEEE-754 single-rounding FMA per row.
            llvm::SmallVector<mlir::Value, 8> rowAccs(mTile);
            for (int r = 0; r < mTile; ++r) rowAccs[r] = stepAccs[r * nVecs + v];
            for (int stepK = 0; stepK < 8; ++stepK) {
              mlir::Value kStepI64 = (directScalarBroadcastA && stepK > 0)
                                         ? b.create<mlir::arith::AddIOp>(loc, kSubI64, cI64(stepK))
                                         : kSubI64;
              for (int r = 0; r < mTile; ++r) {
                mlir::Value aScalar =
                    directScalarBroadcastA
                        ? loadScalarF32(ptrA, b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kStepI64), spec.leftType)
                        : b.create<mlir::vector::ExtractOp>(loc, aVecs[r], llvm::ArrayRef<int64_t>{stepK}).getResult();
                mlir::Value aBroad = b.create<mlir::vector::BroadcastOp>(loc, v8f32Ty, aScalar);
                rowAccs[r] = b.create<mlir::math::FmaOp>(loc, aBroad, col[stepK], rowAccs[r]);
              }
            }
            for (int r = 0; r < mTile; ++r) stepAccs[r * nVecs + v] = rowAccs[r];
          }
        };

        if (kLineMain > 0) {
          const int subSteps = static_cast<int>(kLineStep / 8);
          auto kLineLoop = b.create<mlir::scf::ForOp>(loc, cIdx(0), cIdx(kLineMain), cIdx(kLineStep), curAccs);
          b.setInsertionPointToStart(kLineLoop.getBody());
          mlir::Value kI64 = idxToI64(kLineLoop.getInductionVar());
          if (emitPrefetchK) {
            mlir::Value pfKI64 = b.create<mlir::arith::MinSIOp>(
                loc, b.create<mlir::arith::AddIOp>(loc, kI64, cI64(pfStepK)), kMaxI64);
            for (int v = 0; v < nVecs; ++v) {
              for (int lane = 0; lane < 8; ++lane) {
                mlir::Value pfOff = b.create<mlir::arith::AddIOp>(loc, bColBase[v * 8 + lane], pfKI64);
                mlir::Value pfPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, bElemTy, ptrB, mlir::ValueRange{pfOff});
                b.create<mlir::LLVM::Prefetch>(loc, pfPtr, /*rw=*/0u, /*hint=*/3u, /*cache=*/1u);
              }
            }
          }
          llvm::SmallVector<mlir::Value, 8> stepAccs(numAccs);
          for (int i = 0; i < numAccs; ++i) stepAccs[i] = kLineLoop.getRegionIterArgs()[i];
          for (int sub = 0; sub < subSteps; ++sub) {
            mlir::Value kSubI64 = (sub == 0) ? kI64 : b.create<mlir::arith::AddIOp>(loc, kI64, cI64(sub * 8));
            emitK8SubStep(kSubI64, stepAccs);
          }
          b.create<mlir::scf::YieldOp>(loc, stepAccs);
          b.setInsertionPointAfter(kLineLoop);
          for (int i = 0; i < numAccs; ++i) curAccs[i] = kLineLoop.getResult(i);
        }
        if (kLineMain < kMain) {
          auto kLoop = b.create<mlir::scf::ForOp>(loc, cIdx(kLineMain), cIdx(kMain), cIdx(8), curAccs);
          b.setInsertionPointToStart(kLoop.getBody());
          mlir::Value kI64 = idxToI64(kLoop.getInductionVar());
          llvm::SmallVector<mlir::Value, 8> stepAccs(numAccs);
          for (int i = 0; i < numAccs; ++i) stepAccs[i] = kLoop.getRegionIterArgs()[i];
          emitK8SubStep(kI64, stepAccs);
          b.create<mlir::scf::YieldOp>(loc, stepAccs);
          b.setInsertionPointAfter(kLoop);
          for (int i = 0; i < numAccs; ++i) curAccs[i] = kLoop.getResult(i);
        }
      }
      if (kMain < spec.k) {
        auto ktLoop = b.create<mlir::scf::ForOp>(loc, cIdx(kMain), cIdx(spec.k), cIdx(1), curAccs);
        b.setInsertionPointToStart(ktLoop.getBody());
        mlir::Value kI64 = idxToI64(ktLoop.getInductionVar());
        llvm::SmallVector<mlir::Value, 4> aBroads(mTile);
        for (int r = 0; r < mTile; ++r) {
          mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kI64);
          mlir::Value aVal = loadScalarF32(ptrA, aOff, spec.leftType);
          aBroads[r] = b.create<mlir::vector::BroadcastOp>(loc, v8f32Ty, aVal);
        }
        llvm::SmallVector<mlir::Value, 8> nextAccs(numAccs);
        for (int v = 0; v < nVecs; ++v) {
          mlir::Value bCol = zeroV8F32;
          for (int lane = 0; lane < 8; ++lane) {
            mlir::Value bOff = b.create<mlir::arith::AddIOp>(loc, bColBase[v * 8 + lane], kI64);
            mlir::Value bVal = loadScalarF32(ptrB, bOff, spec.rightType);
            bCol = b.create<mlir::vector::InsertOp>(loc, bVal, bCol, llvm::ArrayRef<int64_t>{lane});
          }
          for (int r = 0; r < mTile; ++r) {
            nextAccs[r * nVecs + v] =
                b.create<mlir::math::FmaOp>(loc, aBroads[r], bCol, ktLoop.getRegionIterArgs()[r * nVecs + v]);
          }
        }
        b.create<mlir::scf::YieldOp>(loc, nextAccs);
        b.setInsertionPointAfter(ktLoop);
        for (int i = 0; i < numAccs; ++i) curAccs[i] = ktLoop.getResult(i);
      }
    } else {
      // N-contiguous B (bStrideN == 1): contiguous vector<8xf32> loads across j..j+8*nVecs-1.
      // Unroll K by 4 in strictly ascending k order (IEEE-754 bit-exact) and emit branchless
      // software prefetches when bStrideK crosses 4KB page boundaries (defeating Zen 3 HW prefetch).
      mlir::Value bColBase = b.create<mlir::arith::AddIOp>(loc, bBatchOff, jBaseI64);
      const int64_t bElemBytes = (spec.rightType == DataType::FLOAT32) ? 4 : 2;
      const bool emitPrefetchB = (spec.k >= 16) && (spec.bStrideK * bElemBytes >= 2048);
      const bool prefetchSecondLine = (nVecs * 8 * bElemBytes) > 64;
      const mlir::Type bElemTy = storageElemTy(spec.rightType);
      mlir::Value kMaxI64 = cI64(spec.k - 1);
      auto prefetchRowB = [&](mlir::Value kCurI64) {
        if (!emitPrefetchB) return;
        mlir::Value pfK = b.create<mlir::arith::MinSIOp>(
            loc, b.create<mlir::arith::AddIOp>(loc, kCurI64, cI64(8)), kMaxI64);
        mlir::Value pfOff = b.create<mlir::arith::AddIOp>(
            loc, bColBase, b.create<mlir::arith::MulIOp>(loc, pfK, cI64(spec.bStrideK)));
        mlir::Value pfPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, bElemTy, ptrB, mlir::ValueRange{pfOff});
        b.create<mlir::LLVM::Prefetch>(loc, pfPtr, /*rw=*/0u, /*hint=*/3u, /*cache=*/1u);
        if (prefetchSecondLine) {
          mlir::Value pfOff2 = b.create<mlir::arith::AddIOp>(loc, pfOff, cI64(64 / bElemBytes));
          mlir::Value pfPtr2 = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, bElemTy, ptrB, mlir::ValueRange{pfOff2});
          b.create<mlir::LLVM::Prefetch>(loc, pfPtr2, /*rw=*/0u, /*hint=*/3u, /*cache=*/1u);
        }
      };

      const int64_t kMain4 = (spec.k / 4) * 4;
      if (kMain4 > 0) {
        auto kLoop = b.create<mlir::scf::ForOp>(loc, cIdx(0), cIdx(kMain4), cIdx(4), curAccs);
        b.setInsertionPointToStart(kLoop.getBody());
        mlir::Value kBaseI64 = idxToI64(kLoop.getInductionVar());
        mlir::Value bOffBase = b.create<mlir::arith::AddIOp>(
            loc, bColBase, b.create<mlir::arith::MulIOp>(loc, kBaseI64, cI64(spec.bStrideK)));
        llvm::SmallVector<mlir::Value, 8> accs(numAccs);
        for (int i = 0; i < numAccs; ++i) accs[i] = kLoop.getRegionIterArgs()[i];
        // Strictly ascending k = kBase + 0..3 single-rounding FMA per row.
        for (int u = 0; u < 4; ++u) {
          mlir::Value kuI64 = (u == 0) ? kBaseI64 : b.create<mlir::arith::AddIOp>(loc, kBaseI64, cI64(u));
          prefetchRowB(kuI64);
          mlir::Value bOff =
              (u == 0) ? bOffBase : b.create<mlir::arith::AddIOp>(loc, bOffBase, cI64(u * spec.bStrideK));
          llvm::SmallVector<mlir::Value, 4> bVecs(nVecs);
          for (int v = 0; v < nVecs; ++v) {
            mlir::Value bOffV = (v == 0) ? bOff : b.create<mlir::arith::AddIOp>(loc, bOff, cI64(v * 8));
            bVecs[v] = loadVec8F32(ptrB, bOffV, spec.rightType);
          }
          for (int r = 0; r < mTile; ++r) {
            mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kuI64);
            mlir::Value aVal = loadScalarF32(ptrA, aOff, spec.leftType);
            mlir::Value aBroad = b.create<mlir::vector::BroadcastOp>(loc, v8f32Ty, aVal);
            for (int v = 0; v < nVecs; ++v) {
              accs[r * nVecs + v] = b.create<mlir::math::FmaOp>(loc, aBroad, bVecs[v], accs[r * nVecs + v]);
            }
          }
        }
        b.create<mlir::scf::YieldOp>(loc, accs);
        b.setInsertionPointAfter(kLoop);
        for (int i = 0; i < numAccs; ++i) curAccs[i] = kLoop.getResult(i);
      }
      if (kMain4 < spec.k) {
        auto ktLoop = b.create<mlir::scf::ForOp>(loc, cIdx(kMain4), cIdx(spec.k), cIdx(1), curAccs);
        b.setInsertionPointToStart(ktLoop.getBody());
        mlir::Value kI64 = idxToI64(ktLoop.getInductionVar());
        mlir::Value bOff = b.create<mlir::arith::AddIOp>(
            loc, bColBase, b.create<mlir::arith::MulIOp>(loc, kI64, cI64(spec.bStrideK)));
        llvm::SmallVector<mlir::Value, 4> bVecs(nVecs);
        for (int v = 0; v < nVecs; ++v) {
          mlir::Value bOffV = (v == 0) ? bOff : b.create<mlir::arith::AddIOp>(loc, bOff, cI64(v * 8));
          bVecs[v] = loadVec8F32(ptrB, bOffV, spec.rightType);
        }
        llvm::SmallVector<mlir::Value, 8> nextAccs(numAccs);
        for (int r = 0; r < mTile; ++r) {
          mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kI64);
          mlir::Value aVal = loadScalarF32(ptrA, aOff, spec.leftType);
          mlir::Value aBroad = b.create<mlir::vector::BroadcastOp>(loc, v8f32Ty, aVal);
          for (int v = 0; v < nVecs; ++v) {
            nextAccs[r * nVecs + v] =
                b.create<mlir::math::FmaOp>(loc, aBroad, bVecs[v], ktLoop.getRegionIterArgs()[r * nVecs + v]);
          }
        }
        b.create<mlir::scf::YieldOp>(loc, nextAccs);
        b.setInsertionPointAfter(ktLoop);
        for (int i = 0; i < numAccs; ++i) curAccs[i] = ktLoop.getResult(i);
      }
    }

    const bool hasEpilogueAdd = (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE);
    const bool isColBias = (spec.epilogueAddKind == CpuSerialMatmulSpec::EpilogueAddKind::COL_BROADCAST);
    llvm::SmallVector<mlir::Value, 8> colBiasVecs;
    if (isColBias) {
      colBiasVecs.resize(nVecs);
      for (int v = 0; v < nVecs; ++v) {
        mlir::Value bOffV = (v == 0) ? jBaseI64 : b.create<mlir::arith::AddIOp>(loc, jBaseI64, cI64(v * 8));
        colBiasVecs[v] = loadVec8F32(ptrBias, bOffV, spec.epilogueAddType);
      }
    }
    for (int r = 0; r < mTile; ++r) {
      mlir::Value cOff = b.create<mlir::arith::AddIOp>(loc, cRowOff[r], jBaseI64);
      auto storeRow = [&]() {
        for (int v = 0; v < nVecs; ++v) {
          mlir::Value cOffV = (v == 0) ? cOff : b.create<mlir::arith::AddIOp>(loc, cOff, cI64(v * 8));
          mlir::Value biasV;
          if (isColBias) {
            biasV = colBiasVecs[v];
          } else if (hasEpilogueAdd) {
            biasV = loadVec8F32(ptrBias, cOffV, spec.epilogueAddType);
          }
          storeVec8F32(ptrC, cOffV, curAccs[r * nVecs + v], biasV);
        }
      };
      if (rowInBounds[r]) {
        auto ifOp = b.create<mlir::scf::IfOp>(loc, rowInBounds[r], /*withElseRegion=*/false);
        b.setInsertionPointToStart(&ifOp.getThenRegion().front());
        storeRow();
        b.setInsertionPointAfter(ifOp);
      } else {
        storeRow();
      }
    }
  };

  auto emitScalarTailBody = [&]() {
    auto colLoop = b.create<mlir::scf::ForOp>(loc, jBaseIdx, cIdx(spec.n), cIdx(1));
    b.setInsertionPointToStart(colLoop.getBody());
    mlir::Value colI64 = idxToI64(colLoop.getInductionVar());
    mlir::Value bColBase = spec.bKContig
        ? b.create<mlir::arith::AddIOp>(loc, bBatchOff, b.create<mlir::arith::MulIOp>(loc, colI64, cI64(spec.bStrideN)))
        : b.create<mlir::arith::AddIOp>(loc, bBatchOff, colI64);
    llvm::SmallVector<mlir::Value, 4> initSums(mTile, zeroF32);
    auto kLoop = b.create<mlir::scf::ForOp>(loc, cIdx(0), cIdx(spec.k), cIdx(1), initSums);
    b.setInsertionPointToStart(kLoop.getBody());
    mlir::Value kI64 = idxToI64(kLoop.getInductionVar());
    mlir::Value bOff = spec.bKContig
        ? b.create<mlir::arith::AddIOp>(loc, bColBase, kI64)
        : b.create<mlir::arith::AddIOp>(loc, bColBase, b.create<mlir::arith::MulIOp>(loc, kI64, cI64(spec.bStrideK)));
    mlir::Value bVal = loadScalarF32(ptrB, bOff, spec.rightType);
    llvm::SmallVector<mlir::Value, 4> nextSums(mTile);
    for (int r = 0; r < mTile; ++r) {
      mlir::Value aOff = b.create<mlir::arith::AddIOp>(loc, aRowOff[r], kI64);
      mlir::Value aVal = loadScalarF32(ptrA, aOff, spec.leftType);
      nextSums[r] = b.create<mlir::math::FmaOp>(loc, aVal, bVal, kLoop.getRegionIterArgs()[r]);
    }
    b.create<mlir::scf::YieldOp>(loc, nextSums);
    b.setInsertionPointAfter(kLoop);
    const bool hasEpilogueAdd = (spec.epilogueAddKind != CpuSerialMatmulSpec::EpilogueAddKind::NONE);
    const bool isColBias = (spec.epilogueAddKind == CpuSerialMatmulSpec::EpilogueAddKind::COL_BROADCAST);
    mlir::Value colBiasScalar = isColBias ? loadScalarF32(ptrBias, colI64, spec.epilogueAddType) : mlir::Value();
    for (int r = 0; r < mTile; ++r) {
      mlir::Value cOff = b.create<mlir::arith::AddIOp>(loc, cRowOff[r], colI64);
      auto storeScalarRow = [&]() {
        mlir::Value biasS;
        if (isColBias) {
          biasS = colBiasScalar;
        } else if (hasEpilogueAdd) {
          biasS = loadScalarF32(ptrBias, cOff, spec.epilogueAddType);
        }
        storeScalarF32(ptrC, cOff, kLoop.getResult(r), biasS);
      };
      if (rowInBounds[r]) {
        auto ifOp = b.create<mlir::scf::IfOp>(loc, rowInBounds[r], /*withElseRegion=*/false);
        b.setInsertionPointToStart(&ifOp.getThenRegion().front());
        storeScalarRow();
        b.setInsertionPointAfter(ifOp);
      } else {
        storeScalarRow();
      }
    }
    b.setInsertionPointAfter(colLoop);
  };

  if (spec.n % nBlock == 0) {
    emitVec8Body();
  } else if (spec.n < nBlock) {
    emitScalarTailBody();
  } else {
    mlir::Value jEnd = b.create<mlir::arith::AddIOp>(loc, jBaseIdx, cIdx(nBlock));
    mlir::Value fullVec = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ule, jEnd, cIdx(spec.n));
    auto ifOp = b.create<mlir::scf::IfOp>(loc, fullVec, /*withElseRegion=*/true);
    b.setInsertionPointToStart(&ifOp.getThenRegion().front());
    emitVec8Body();
    b.setInsertionPointToStart(&ifOp.getElseRegion().front());
    emitScalarTailBody();
    b.setInsertionPointAfter(ifOp);
  }

  b.setInsertionPointAfter(tileLoop);
  b.create<mlir::func::ReturnOp>(loc);

  TritonIRModule out{};
  out.mlirModule = new mlir::ModuleOp(module);
  out.mlirContext = context;
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = 1;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = 1;
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

struct CpuDirectCastSpec {
  DataType srcType = DataType::UNKNOWN;
  DataType dstType = DataType::UNKNOWN;
  int64_t totalElems = 0;
  int64_t gridX = 1;
  bool useWideIndex = false;
};

static bool isContigPackedC_(const std::vector<LongType>& shape, const std::vector<LongType>& strides) {
  if (shape.size() != strides.size()) return false;
  int64_t expected = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[static_cast<size_t>(i)] <= 0) return false;
    if (shape[static_cast<size_t>(i)] == 1) continue;
    if (strides[static_cast<size_t>(i)] != expected) return false;
    expected *= shape[static_cast<size_t>(i)];
  }
  return true;
}

static bool isContigPackedF_(const std::vector<LongType>& shape, const std::vector<LongType>& strides) {
  if (shape.size() != strides.size()) return false;
  int64_t expected = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0) return false;
    if (shape[i] == 1) continue;
    if (strides[i] != expected) return false;
    expected *= shape[i];
  }
  return true;
}

bool planCpuDirectCastSingle(const kernelspec::RowDispatch& d,
                             const kernelspec::DispatchKernel& kernel,
                             const kernelspec::KernelStages& stages,
                             CpuDirectCastSpec& spec) {
  spec = CpuDirectCastSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::CPU) return false;
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::CAST || d.slot.opName != "cast" ||
      d.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
      d.castPairs.size() != 1 || d.castPairs[0].source != 0 || !d.runtimeState.empty()) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (d.slot.inputs.size() != 1 || d.slot.outputs.size() != 1 ||
      kernel.inputs.size() != 1 || kernel.outputs.size() != 1 || !kernel.runtimeStateSources.empty()) {
    return false;
  }
  const kernelspec::SlotOperand& srcOp = d.slot.inputs[0];
  const kernelspec::SlotOperand& dstOp = d.slot.outputs[0];
  if (kernel.inputs[0].id != srcOp.id || kernel.outputs[0].id != dstOp.id ||
      kernel.inputs[0].role == kernelspec::OperandRole::RUNTIME_STATE ||
      kernel.inputs[0].role == kernelspec::OperandRole::STATUS_RECORD) {
    return false;
  }
  if (srcOp.liveType != DataType::UNKNOWN || dstOp.liveType != DataType::UNKNOWN) return false;
  if (srcOp.shape != dstOp.shape) return false;

  const bool bothC = isContigPackedC_(srcOp.shape, srcOp.strides) && isContigPackedC_(dstOp.shape, dstOp.strides);
  const bool bothF = !bothC && isContigPackedF_(srcOp.shape, srcOp.strides) && isContigPackedF_(dstOp.shape, dstOp.strides);
  if (!bothC && !bothF) return false;

  const DataType s = srcOp.type;
  const DataType t = dstOp.type;
  auto isF32Family = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };
  const bool okF32Family = isF32Family(s) && isF32Family(t);
  const bool okF64Pair =
      (s == DataType::DOUBLE && (t == DataType::FLOAT32 || t == DataType::DOUBLE)) ||
      (s == DataType::FLOAT32 && t == DataType::DOUBLE);
  if (!okF32Family && !okF64Pair) return false;

  int64_t total = 1;
  for (LongType dim : srcOp.shape) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  spec.srcType = s;
  spec.dstType = t;
  spec.totalElems = total;
  // Single-call gridX=1 for <= 8192 elements keeps tiny M=1 decode ops inline; medium decode/MTP
  // tensors (> 8192, e.g. Qwen3.5 M=5 17920-elem casts/chains) parallelize across the warm spin pool.
  spec.gridX = (total <= 8192) ? 1 : std::min<int64_t>(8, (total + 4095) / 4096);
  spec.useWideIndex = total > 2147483647LL;
  return true;
}

TritonIRModule emitCpuDirectCastMlir(const CpuDirectCastSpec& spec,
                                     const kernelspec::DispatchKernel& kernel,
                                     const kernelspec::KernelStages& stages,
                                     const std::vector<int>& memberSlots,
                                     const std::string& kernelPrefix) {
  auto* context = acquireTritonMlirContext_();
  context->getOrLoadDialect<mlir::func::FuncDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  context->getOrLoadDialect<mlir::vector::VectorDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();

  mlir::OpBuilder b(context);
  const mlir::Location loc = b.getUnknownLoc();
  const mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(context);
  const mlir::Type i16Ty = b.getI16Type();
  const mlir::Type i32Ty = b.getI32Type();
  const mlir::Type i64Ty = b.getI64Type();
  const mlir::Type f16Ty = b.getF16Type();
  const mlir::Type f32Ty = b.getF32Type();
  const mlir::Type f64Ty = b.getF64Type();

  const bool isF64Mode = (spec.srcType == DataType::DOUBLE || spec.dstType == DataType::DOUBLE);
  const int64_t vecW = isF64Mode ? 4 : 8;
  const mlir::VectorType vI16Ty = mlir::VectorType::get({vecW}, i16Ty);
  const mlir::VectorType vI32Ty = mlir::VectorType::get({vecW}, i32Ty);
  const mlir::VectorType vF16Ty = mlir::VectorType::get({vecW}, f16Ty);
  const mlir::VectorType vF32Ty = mlir::VectorType::get({vecW}, f32Ty);
  const mlir::VectorType vF64Ty = mlir::VectorType::get({vecW}, f64Ty);

  auto storageElemTy = [&](DataType dt) -> mlir::Type {
    if (dt == DataType::FLOAT32) return f32Ty;
    if (dt == DataType::HALF) return f16Ty;
    if (dt == DataType::DOUBLE) return f64Ty;
    return i16Ty;  // BFLOAT16 raw IEEE-754 bits
  };
  auto storageVecTy = [&](DataType dt) -> mlir::VectorType {
    if (dt == DataType::FLOAT32) return vF32Ty;
    if (dt == DataType::HALF) return vF16Ty;
    if (dt == DataType::DOUBLE) return vF64Ty;
    return vI16Ty;
  };
  auto cI64 = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIntOp>(loc, v, 64);
  };
  auto cIdx = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIndexOp>(loc, v);
  };
  auto idxToI64 = [&](mlir::Value v) -> mlir::Value {
    return b.create<mlir::arith::IndexCastOp>(loc, i64Ty, v);
  };
  auto f32ToBf16Scalar = [&](mlir::Value x) -> mlir::Value {
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, x);
    mlir::Value cAbsMask = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fffffff, 32);
    mlir::Value cInf = b.create<mlir::arith::ConstantIntOp>(loc, 0x7f800000, 32);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    mlir::Value c1 = b.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
    mlir::Value cBiasBase = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fff, 32);
    mlir::Value cQnanBit = b.create<mlir::arith::ConstantIntOp>(loc, 0x0040, 32);
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, cAbsMask);
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, cInf);
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, c16);
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, c1);
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, cBiasBase, lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), c16);
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, cQnanBit);
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, i16Ty, sel);
  };
  auto f32ToBf16Vec = [&](mlir::Value x) -> mlir::Value {
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, vI32Ty, x);
    auto vConst = [&](int32_t v) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, v));
    };
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, vConst(0x7fffffff));
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, vConst(0x7f800000));
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, vConst(16));
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, vConst(1));
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, vConst(0x7fff), lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), vConst(16));
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, vConst(0x0040));
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, vI16Ty, sel);
  };
  auto convertVec = [&](mlir::Value raw) -> mlir::Value {
    if (spec.srcType == spec.dstType) return raw;
    if (isF64Mode) {
      if (spec.srcType == DataType::DOUBLE) return b.create<mlir::arith::TruncFOp>(loc, vF32Ty, raw);
      return b.create<mlir::arith::ExtFOp>(loc, vF64Ty, raw);
    }
    mlir::Value asF32 = raw;
    if (spec.srcType == DataType::HALF) {
      asF32 = b.create<mlir::arith::ExtFOp>(loc, vF32Ty, raw);
    } else if (spec.srcType == DataType::BFLOAT16) {
      mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, vI32Ty, raw);
      mlir::Value c16 = b.create<mlir::arith::ConstantOp>(
          loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, static_cast<int32_t>(16)));
      asF32 = b.create<mlir::arith::BitcastOp>(loc, vF32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
    }
    if (spec.dstType == DataType::FLOAT32) return asF32;
    if (spec.dstType == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, vF16Ty, asF32);
    return f32ToBf16Vec(asF32);
  };
  auto convertScalar = [&](mlir::Value raw) -> mlir::Value {
    if (spec.srcType == spec.dstType) return raw;
    if (isF64Mode) {
      if (spec.srcType == DataType::DOUBLE) return b.create<mlir::arith::TruncFOp>(loc, f32Ty, raw);
      return b.create<mlir::arith::ExtFOp>(loc, f64Ty, raw);
    }
    mlir::Value asF32 = raw;
    if (spec.srcType == DataType::HALF) {
      asF32 = b.create<mlir::arith::ExtFOp>(loc, f32Ty, raw);
    } else if (spec.srcType == DataType::BFLOAT16) {
      mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, i32Ty, raw);
      mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
      asF32 = b.create<mlir::arith::BitcastOp>(loc, f32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
    }
    if (spec.dstType == DataType::FLOAT32) return asF32;
    if (spec.dstType == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, f16Ty, asF32);
    return f32ToBf16Scalar(asF32);
  };

  const std::string kName = kernelPrefix + "_s0_cast";
  mlir::ModuleOp module = mlir::ModuleOp::create(loc);
  module->setAttr("sd.triton_cpu_direct", b.getUnitAttr());
  b.setInsertionPointToEnd(module.getBody());

  auto fnType = b.getFunctionType({ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, {});
  auto func = b.create<mlir::func::FuncOp>(loc, kName, fnType);
  func.setPublic();
  mlir::Block* entry = func.addEntryBlock();
  b.setInsertionPointToStart(entry);

  mlir::Value argTable = entry->getArgument(0);
  mlir::Value pidX32 = entry->getArgument(2);
  auto loadTablePtr = [&](int argIdx) -> mlir::Value {
    mlir::Value slotPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, i64Ty, argTable, mlir::ValueRange{cI64(argIdx)});
    mlir::Value addr = b.create<mlir::LLVM::LoadOp>(loc, i64Ty, slotPtr, /*alignment=*/8);
    return b.create<mlir::LLVM::IntToPtrOp>(loc, ptrTy, addr);
  };
  mlir::Value ptrSrc = loadTablePtr(0);
  mlir::Value ptrDst = loadTablePtr(1);

  const mlir::Type srcElemTy = storageElemTy(spec.srcType);
  const mlir::Type dstElemTy = storageElemTy(spec.dstType);
  const mlir::VectorType srcVecTy = storageVecTy(spec.srcType);

  mlir::Value totalI64 = entry->getArgument(1);
  mlir::Value gridX32 = entry->getArgument(5);
  mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
  mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
  mlir::Value gridIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), gridX32);
  mlir::Value totalIdx = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), totalI64);
  mlir::Value totalBlocksIdx = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::AddIOp>(loc, totalIdx, cIdx(vecW - 1)), cIdx(vecW));
  mlir::Value blkStart = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalBlocksIdx), gridIdx);
  mlir::Value blkEnd = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalBlocksIdx), gridIdx);
  mlir::Value startIdx = b.create<mlir::arith::MinUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, blkStart, cIdx(vecW)), totalIdx);
  mlir::Value endIdx = b.create<mlir::arith::MinUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, blkEnd, cIdx(vecW)), totalIdx);

  mlir::Value lenIdx = b.create<mlir::arith::SubIOp>(loc, endIdx, startIdx);
  const int64_t step4 = 4 * vecW;
  mlir::Value n4 = b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(step4)), cIdx(step4));
  mlir::Value end4 = b.create<mlir::arith::AddIOp>(loc, startIdx, n4);
  mlir::Value nV = b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(vecW)), cIdx(vecW));
  mlir::Value endV = b.create<mlir::arith::AddIOp>(loc, startIdx, nV);

  // 4x unrolled vector loop (32 elems/iter for F32/F16/BF16, 16 elems/iter for F64).
  auto loop4 = b.create<mlir::scf::ForOp>(loc, startIdx, end4, cIdx(step4));
  b.setInsertionPointToStart(loop4.getBody());
  mlir::Value i4 = idxToI64(loop4.getInductionVar());
  mlir::Value raw4[4];
  mlir::Value off4[4];
  for (int u = 0; u < 4; ++u) {
    off4[u] = (u == 0) ? i4 : b.create<mlir::arith::AddIOp>(loc, i4, cI64(u * vecW));
    mlir::Value sPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, srcElemTy, ptrSrc, mlir::ValueRange{off4[u]});
    raw4[u] = b.create<mlir::LLVM::LoadOp>(loc, srcVecTy, sPtr, /*alignment=*/1);
  }
  for (int u = 0; u < 4; ++u) {
    mlir::Value outVal = convertVec(raw4[u]);
    mlir::Value dPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, dstElemTy, ptrDst, mlir::ValueRange{off4[u]});
    b.create<mlir::LLVM::StoreOp>(loc, outVal, dPtr, /*alignment=*/1);
  }
  b.setInsertionPointAfter(loop4);

  // Single-vector remainder loop.
  auto loopV = b.create<mlir::scf::ForOp>(loc, end4, endV, cIdx(vecW));
  b.setInsertionPointToStart(loopV.getBody());
  mlir::Value iV = idxToI64(loopV.getInductionVar());
  mlir::Value sPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, srcElemTy, ptrSrc, mlir::ValueRange{iV});
  mlir::Value rawV = b.create<mlir::LLVM::LoadOp>(loc, srcVecTy, sPtrV, /*alignment=*/1);
  mlir::Value outV = convertVec(rawV);
  mlir::Value dPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, dstElemTy, ptrDst, mlir::ValueRange{iV});
  b.create<mlir::LLVM::StoreOp>(loc, outV, dPtrV, /*alignment=*/1);
  b.setInsertionPointAfter(loopV);

  // Scalar tail loop.
  auto loopS = b.create<mlir::scf::ForOp>(loc, endV, endIdx, cIdx(1));
  b.setInsertionPointToStart(loopS.getBody());
  mlir::Value iS = idxToI64(loopS.getInductionVar());
  mlir::Value sPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, srcElemTy, ptrSrc, mlir::ValueRange{iS});
  mlir::Value rawS = b.create<mlir::LLVM::LoadOp>(loc, srcElemTy, sPtrS, /*alignment=*/1);
  mlir::Value outS = convertScalar(rawS);
  mlir::Value dPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, dstElemTy, ptrDst, mlir::ValueRange{iS});
  b.create<mlir::LLVM::StoreOp>(loc, outS, dPtrS, /*alignment=*/1);
  b.setInsertionPointAfter(loopS);

  b.create<mlir::func::ReturnOp>(loc);

  TritonIRModule out{};
  out.mlirModule = new mlir::ModuleOp(module);
  out.mlirContext = context;
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = 1;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = 1;
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  out.cpuDynamicShapeMode = 1;
  out.cpuDynamicGridPolicy = 0;
  return out;
}

enum class CpuDirectElemwiseOp : uint8_t {
  ADD = 0,
  SUB = 1,
  MUL = 2,
  DIV = 3,
  SQRT = 4,
  SWISH_MUL = 5,
  SIGMOID = 6,
  SOFTPLUS = 7,
  TANH = 8,
  EXP = 9,
  CAST = 10,
  SIN = 11,
  COS = 12,
  SQUARE = 13,
  POW = 14,
  LEAKYRELU = 15,
  GELU_TANH_MUL = 16,
};

enum class CpuDirectRhsKind : uint8_t {
  NONE = 0,          // unary (sqrt)
  TENSOR = 1,        // same-shape contiguous tensor
  SCALAR_TENSOR = 2, // 1-element runtime tensor broadcast
  SCALAR_CONST = 3,  // bound tArg scalar constant
  ROW_BROADCAST = 4, // packed-C [..., R, 1] -> [..., R, D] (rhs[row] broadcast across inner)
  COL_BROADCAST = 5, // packed-C [1, ..., D] -> [..., R, D] (rhs[col] repeated across outer)
};

struct CpuDirectElemwiseSpec {
  CpuDirectElemwiseOp op = CpuDirectElemwiseOp::ADD;
  CpuDirectRhsKind rhsKind = CpuDirectRhsKind::TENSOR;
  DataType lhsType = DataType::UNKNOWN;
  DataType rhsType = DataType::UNKNOWN;
  DataType outType = DataType::UNKNOWN;
  DataType computeType = DataType::FLOAT32;
  double scalarConst = 0.0;
  int64_t totalElems = 0;
  int64_t outerRows = 1;
  int64_t innerCols = 1;
  int64_t gridX = 1;
  bool useWideIndex = false;
};

bool planCpuDirectElemwiseSingle(const kernelspec::RowDispatch& d,
                                 const kernelspec::DispatchKernel& kernel,
                                 const kernelspec::KernelStages& stages,
                                 CpuDirectElemwiseSpec& spec) {
  spec = CpuDirectElemwiseSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::CPU) return false;
  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::MAP || !d.runtimeState.empty() ||
      d.map.indexRead.present || d.map.outputs.size() != 1 || d.map.outputs[0].summed ||
      d.map.outputs[0].boolean) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (!kernel.runtimeStateSources.empty() || kernel.outputs.size() != 1 || d.slot.outputs.size() != 1) {
    return false;
  }

  const std::string& name = d.slot.opName;
  CpuDirectElemwiseOp op;
  bool isUnary = false;
  bool isTranscendental = false;
  if (name == "add" || name == "add_scalar") {
    op = CpuDirectElemwiseOp::ADD;
  } else if (name == "subtract" || name == "subtract_scalar") {
    op = CpuDirectElemwiseOp::SUB;
  } else if (name == "multiply" || name == "mul_scalar" || name == "multiply_scalar") {
    op = CpuDirectElemwiseOp::MUL;
  } else if (name == "divide" || name == "divide_scalar") {
    op = CpuDirectElemwiseOp::DIV;
  } else if (name == "sqrt") {
    op = CpuDirectElemwiseOp::SQRT;
    isUnary = true;
  } else if (name == "swish_mul" || name == "silu_and_mul") {
    op = CpuDirectElemwiseOp::SWISH_MUL;
    isTranscendental = true;
  } else if (name == "sigmoid") {
    op = CpuDirectElemwiseOp::SIGMOID;
    isUnary = true;
    isTranscendental = true;
  } else if (name == "softplus") {
    op = CpuDirectElemwiseOp::SOFTPLUS;
    isUnary = true;
    isTranscendental = true;
  } else if (name == "tanh") {
    op = CpuDirectElemwiseOp::TANH;
    isUnary = true;
    isTranscendental = true;
  } else if (name == "exp") {
    op = CpuDirectElemwiseOp::EXP;
    isUnary = true;
    isTranscendental = true;
  } else {
    return false;
  }

  const kernelspec::SlotOperand& outOp = d.slot.outputs[0];
  if (kernel.outputs[0].id != outOp.id || outOp.liveType != DataType::UNKNOWN) return false;
  if (outOp.shape != d.map.space) return false;

  const bool outC = isContigPackedC_(outOp.shape, outOp.strides);
  const bool outF = !outC && isContigPackedF_(outOp.shape, outOp.strides);
  if (!outC && !outF) return false;

  int64_t total = 1;
  for (LongType dim : outOp.shape) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  auto isF32Family = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };
  const bool f32Compute = (d.compute == DataType::FLOAT32);
  const bool f64Compute = (d.compute == DataType::DOUBLE);
  if (!f32Compute && !f64Compute) return false;
  if (f32Compute && !isF32Family(outOp.type)) return false;
  if (f64Compute && outOp.type != DataType::DOUBLE) return false;

  auto validOperandType = [&](DataType dt) {
    return f32Compute ? isF32Family(dt) : (dt == DataType::DOUBLE);
  };
  auto checkTensorInput = [&](const kernelspec::SlotOperand& opnd, const kernelspec::SlotOperand& kOpnd) {
    return kOpnd.id == opnd.id && opnd.liveType == DataType::UNKNOWN &&
           kOpnd.role != kernelspec::OperandRole::RUNTIME_STATE &&
           kOpnd.role != kernelspec::OperandRole::STATUS_RECORD &&
           validOperandType(opnd.type);
  };

  if (isUnary) {
    if (d.map.inputs.size() != 1 || d.slot.inputs.size() != 1 || kernel.inputs.size() != 1) return false;
    const auto& mi0 = d.map.inputs[0];
    if (mi0.bound || mi0.viaOutput || mi0.gathered || mi0.rawTruthiness || mi0.stream != 0) return false;
    const kernelspec::SlotOperand& in0 = d.slot.inputs[0];
    if (!checkTensorInput(in0, kernel.inputs[0]) || in0.shape != outOp.shape) return false;
    const bool sameOrder = outC ? isContigPackedC_(in0.shape, in0.strides) : isContigPackedF_(in0.shape, in0.strides);
    if (!sameOrder) return false;
    spec.op = op;
    spec.rhsKind = CpuDirectRhsKind::NONE;
    spec.lhsType = in0.type;
    spec.rhsType = in0.type;
    spec.outType = outOp.type;
    spec.computeType = d.compute;
    spec.totalElems = total;
    if (isTranscendental) {
      if (total <= 2048) {
        spec.gridX = 1;
      } else if (total >= 8192) {
        spec.gridX = std::min<int64_t>(16, (total + 1023) / 1024);
      } else {
        spec.gridX = std::min<int64_t>(8, (total + 1023) / 1024);
      }
    } else {
      spec.gridX = (total <= 8192) ? 1 : std::min<int64_t>(8, (total + 4095) / 4096);
    }
    spec.useWideIndex = total > 2147483647LL;
    return true;
  }

  // Binary ops: 2 logical map inputs (either 2 tensor streams or 1 tensor + 1 bound tArg scalar).
  if (d.map.inputs.size() != 2) return false;
  const auto& mi0 = d.map.inputs[0];
  const auto& mi1 = d.map.inputs[1];
  if (mi0.bound || mi0.viaOutput || mi0.gathered || mi0.rawTruthiness || mi0.stream != 0) return false;
  if (mi1.viaOutput || mi1.gathered || mi1.rawTruthiness) return false;

  if (d.slot.inputs.empty() || kernel.inputs.empty()) return false;
  const kernelspec::SlotOperand& in0 = d.slot.inputs[0];
  if (!checkTensorInput(in0, kernel.inputs[0]) || in0.shape != outOp.shape) return false;
  const bool in0SameOrder = outC ? isContigPackedC_(in0.shape, in0.strides) : isContigPackedF_(in0.shape, in0.strides);
  if (!in0SameOrder) return false;

  CpuDirectRhsKind rhsKind;
  DataType rhsType = d.compute;
  double scalarConst = 0.0;
  int64_t outerRows = 1;
  int64_t innerCols = total;
  if (mi1.bound) {
    if (mi1.boundWord >= 0 || d.slot.inputs.size() != 1 || kernel.inputs.size() != 1) return false;
    rhsKind = CpuDirectRhsKind::SCALAR_CONST;
    scalarConst = mi1.constant;
  } else {
    if (mi1.stream != 1 || d.slot.inputs.size() != 2 || kernel.inputs.size() != 2) return false;
    const kernelspec::SlotOperand& in1 = d.slot.inputs[1];
    if (!checkTensorInput(in1, kernel.inputs[1])) return false;
    rhsType = in1.type;
    int64_t in1Elems = 1;
    for (LongType dim : in1.shape) {
      if (dim <= 0) return false;
      in1Elems *= dim;
    }
    if (in1.shape == outOp.shape &&
        (outC ? isContigPackedC_(in1.shape, in1.strides) : isContigPackedF_(in1.shape, in1.strides))) {
      rhsKind = CpuDirectRhsKind::TENSOR;
    } else if (in1Elems == 1) {
      rhsKind = CpuDirectRhsKind::SCALAR_TENSOR;
    } else if (outC && isContigPackedC_(in1.shape, in1.strides) && in1.shape.size() <= outOp.shape.size()) {
      const size_t rank = outOp.shape.size();
      const size_t pad = rank - in1.shape.size();
      std::vector<LongType> in1Pad(rank, 1);
      for (size_t i = 0; i < in1.shape.size(); ++i) in1Pad[pad + i] = in1.shape[i];
      for (size_t i = 0; i < rank; ++i) {
        if (in1Pad[i] != outOp.shape[i] && in1Pad[i] != 1) return false;
      }
      // Check ROW_BROADCAST: leading prefix matches outOp, trailing suffix is all 1s.
      bool matchedRow = false;
      bool matchedCol = false;
      for (size_t split = 1; split < rank; ++split) {
        bool okRow = true;
        for (size_t i = 0; i < split; ++i) {
          if (in1Pad[i] != outOp.shape[i]) { okRow = false; break; }
        }
        for (size_t i = split; okRow && i < rank; ++i) {
          if (in1Pad[i] != 1) { okRow = false; break; }
        }
        if (okRow) {
          int64_t o = 1, inn = 1;
          for (size_t i = 0; i < split; ++i) o *= outOp.shape[i];
          for (size_t i = split; i < rank; ++i) inn *= outOp.shape[i];
          if (o > 1 && inn > 1 && o == in1Elems) {
            rhsKind = CpuDirectRhsKind::ROW_BROADCAST;
            outerRows = o;
            innerCols = inn;
            matchedRow = true;
            break;
          }
        }
      }
      if (!matchedRow) {
        // Check COL_BROADCAST: leading prefix is all 1s, trailing suffix matches outOp.
        for (size_t split = 1; split < rank; ++split) {
          bool okCol = true;
          for (size_t i = 0; i < split; ++i) {
            if (in1Pad[i] != 1) { okCol = false; break; }
          }
          for (size_t i = split; okCol && i < rank; ++i) {
            if (in1Pad[i] != outOp.shape[i]) { okCol = false; break; }
          }
          if (okCol) {
            int64_t o = 1, inn = 1;
            for (size_t i = 0; i < split; ++i) o *= outOp.shape[i];
            for (size_t i = split; i < rank; ++i) inn *= outOp.shape[i];
            if (o > 1 && inn > 1 && inn == in1Elems) {
              rhsKind = CpuDirectRhsKind::COL_BROADCAST;
              outerRows = o;
              innerCols = inn;
              matchedCol = true;
              break;
            }
          }
        }
      }
      if (!matchedRow && !matchedCol) return false;
    } else {
      return false;
    }
  }

  if (op == CpuDirectElemwiseOp::SWISH_MUL) {
    // Require exact same storage type on gate and output so storageRound(silu(gate)) matches both
    // swish_mul and silu_and_mul contracts with 0 ULP difference, and require same-shape contiguous up.
    if (in0.type != outOp.type || rhsKind != CpuDirectRhsKind::TENSOR) return false;
  }

  spec.op = op;
  spec.rhsKind = rhsKind;
  spec.lhsType = in0.type;
  spec.rhsType = rhsType;
  spec.outType = outOp.type;
  spec.computeType = d.compute;
  spec.scalarConst = scalarConst;
  spec.totalElems = total;
  spec.outerRows = outerRows;
  spec.innerCols = innerCols;
  if (isTranscendental) {
    if (total <= 2048) {
      spec.gridX = 1;
    } else if (total >= 8192) {
      spec.gridX = std::min<int64_t>(16, (total + 1023) / 1024);
    } else {
      spec.gridX = std::min<int64_t>(8, (total + 1023) / 1024);
    }
  } else if (rhsKind == CpuDirectRhsKind::ROW_BROADCAST || rhsKind == CpuDirectRhsKind::COL_BROADCAST) {
    spec.gridX = (total <= 8192) ? 1 : std::min<int64_t>(8, std::min<int64_t>(outerRows, (total + 4095) / 4096));
  } else {
    spec.gridX = (total <= 8192) ? 1 : std::min<int64_t>(8, (total + 4095) / 4096);
  }
  spec.useWideIndex = total > 2147483647LL;
  return true;
}

// ADR-0196 SIMD vector lane over MLIR vector<vecW x f32> for sd.triton_cpu_direct kernels.
// Compiled under AllowFPOpFusion::Strict so every arith.mulf + arith.addf rounds separately,
// guaranteeing 0-ULP bit-identity with ScalarCompositionLane<32> (sd_expf_raw / sd_tanhf_raw).
struct MlirVectorF32CompositionLane {
  using Value = mlir::Value;
  mlir::OpBuilder& b;
  mlir::Location loc;
  mlir::VectorType vF32Ty;
  mlir::VectorType vI32Ty;

  Value c(double value) const {
    const float fv = static_cast<float>(value);
    return b.create<mlir::arith::ConstantOp>(loc, vF32Ty, mlir::DenseElementsAttr::get(vF32Ty, fv));
  }
  Value cu(unsigned long long word) const {
    const int32_t iw = static_cast<int32_t>(static_cast<uint32_t>(word));
    return b.create<mlir::arith::ConstantOp>(loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, iw));
  }
  Value ci(long long value) const {
    const int32_t iv = static_cast<int32_t>(value);
    return b.create<mlir::arith::ConstantOp>(loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, iv));
  }
  Value bits(Value x) const { return b.create<mlir::arith::BitcastOp>(loc, vI32Ty, x); }
  Value fromBits(Value x) const { return b.create<mlir::arith::BitcastOp>(loc, vF32Ty, x); }
  Value iand(Value x, Value y) const { return b.create<mlir::arith::AndIOp>(loc, x, y); }
  Value ior(Value x, Value y) const { return b.create<mlir::arith::OrIOp>(loc, x, y); }
  Value iadd(Value x, Value y) const { return b.create<mlir::arith::AddIOp>(loc, x, y); }
  Value isub(Value x, Value y) const { return b.create<mlir::arith::SubIOp>(loc, x, y); }
  Value ishl(Value x, Value cnt) const { return b.create<mlir::arith::ShLIOp>(loc, x, cnt); }
  Value ishru(Value x, Value cnt) const { return b.create<mlir::arith::ShRUIOp>(loc, x, cnt); }
  Value ishr(Value x, Value cnt) const { return b.create<mlir::arith::ShRSIOp>(loc, x, cnt); }
  Value iult(Value x, Value y) const {
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, x, y);
  }
  Value islt(Value x, Value y) const {
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, x, y);
  }
  Value ieq(Value x, Value y) const {
    return b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, x, y);
  }
  Value both(Value p, Value q) const { return b.create<mlir::arith::AndIOp>(loc, p, q); }
  Value either(Value p, Value q) const { return b.create<mlir::arith::OrIOp>(loc, p, q); }
  Value select(Value p, Value t, Value f) const { return b.create<mlir::arith::SelectOp>(loc, p, t, f); }
  Value add(Value x, Value y) const { return b.create<mlir::arith::AddFOp>(loc, x, y); }
  Value sub(Value x, Value y) const { return b.create<mlir::arith::SubFOp>(loc, x, y); }
  Value mul(Value x, Value y) const { return b.create<mlir::arith::MulFOp>(loc, x, y); }
  Value div(Value x, Value y) const { return b.create<mlir::arith::DivFOp>(loc, x, y); }
  Value neg(Value x) const { return b.create<mlir::arith::NegFOp>(loc, x); }
};

TritonIRModule emitCpuDirectElemwiseMlir(const CpuDirectElemwiseSpec& spec,
                                         const kernelspec::DispatchKernel& kernel,
                                         const kernelspec::KernelStages& stages,
                                         const std::vector<int>& memberSlots,
                                         const std::string& kernelPrefix) {
  auto* context = acquireTritonMlirContext_();
  context->getOrLoadDialect<mlir::func::FuncDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  context->getOrLoadDialect<mlir::vector::VectorDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::math::MathDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();

  mlir::OpBuilder b(context);
  const mlir::Location loc = b.getUnknownLoc();
  const mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(context);
  const mlir::Type i16Ty = b.getI16Type();
  const mlir::Type i32Ty = b.getI32Type();
  const mlir::Type i64Ty = b.getI64Type();
  const mlir::Type f16Ty = b.getF16Type();
  const mlir::Type f32Ty = b.getF32Type();
  const mlir::Type f64Ty = b.getF64Type();

  const bool isF64 = (spec.computeType == DataType::DOUBLE);
  const int64_t vecW = isF64 ? 4 : 8;
  const mlir::VectorType vI16Ty = mlir::VectorType::get({vecW}, i16Ty);
  const mlir::VectorType vI32Ty = mlir::VectorType::get({vecW}, i32Ty);
  const mlir::VectorType vF16Ty = mlir::VectorType::get({vecW}, f16Ty);
  const mlir::VectorType vF32Ty = mlir::VectorType::get({vecW}, f32Ty);
  const mlir::VectorType vF64Ty = mlir::VectorType::get({vecW}, f64Ty);
  const mlir::VectorType vCompTy = isF64 ? vF64Ty : vF32Ty;

  auto storageElemTy = [&](DataType dt) -> mlir::Type {
    if (dt == DataType::FLOAT32) return f32Ty;
    if (dt == DataType::HALF) return f16Ty;
    if (dt == DataType::DOUBLE) return f64Ty;
    return i16Ty;
  };
  auto storageVecTy = [&](DataType dt) -> mlir::VectorType {
    if (dt == DataType::FLOAT32) return vF32Ty;
    if (dt == DataType::HALF) return vF16Ty;
    if (dt == DataType::DOUBLE) return vF64Ty;
    return vI16Ty;
  };
  auto cI64 = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIntOp>(loc, v, 64);
  };
  auto cIdx = [&](int64_t v) -> mlir::Value {
    return b.create<mlir::arith::ConstantIndexOp>(loc, v);
  };
  auto idxToI64 = [&](mlir::Value v) -> mlir::Value {
    return b.create<mlir::arith::IndexCastOp>(loc, i64Ty, v);
  };
  auto widenVec = [&](mlir::Value raw, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return raw;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, vF32Ty, raw);
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, vI32Ty, raw);
    mlir::Value c16 = b.create<mlir::arith::ConstantOp>(
        loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, static_cast<int32_t>(16)));
    return b.create<mlir::arith::BitcastOp>(loc, vF32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
  };
  auto widenScalar = [&](mlir::Value raw, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return raw;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, f32Ty, raw);
    mlir::Value ext = b.create<mlir::arith::ExtUIOp>(loc, i32Ty, raw);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    return b.create<mlir::arith::BitcastOp>(loc, f32Ty, b.create<mlir::arith::ShLIOp>(loc, ext, c16));
  };
  auto narrowVec = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, vF16Ty, v);
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, vI32Ty, v);
    auto vConst = [&](int32_t c) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, c));
    };
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, vConst(0x7fffffff));
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, vConst(0x7f800000));
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, vConst(16));
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, vConst(1));
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, vConst(0x7fff), lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), vConst(16));
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, vConst(0x0040));
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, vI16Ty, sel);
  };
  auto narrowScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, f16Ty, v);
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, v);
    mlir::Value cAbsMask = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fffffff, 32);
    mlir::Value cInf = b.create<mlir::arith::ConstantIntOp>(loc, 0x7f800000, 32);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    mlir::Value c1 = b.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
    mlir::Value cBiasBase = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fff, 32);
    mlir::Value cQnanBit = b.create<mlir::arith::ConstantIntOp>(loc, 0x0040, 32);
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, cAbsMask);
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, cInf);
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, c16);
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, c1);
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, cBiasBase, lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), c16);
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, cQnanBit);
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, i16Ty, sel);
  };
  const bool isScalarTranscendental =
      (spec.op == CpuDirectElemwiseOp::SWISH_MUL || spec.op == CpuDirectElemwiseOp::SIGMOID ||
       spec.op == CpuDirectElemwiseOp::SOFTPLUS || spec.op == CpuDirectElemwiseOp::TANH ||
       spec.op == CpuDirectElemwiseOp::EXP);
  const bool isVecF32Transcendental =
      !isF64 && (spec.op == CpuDirectElemwiseOp::SWISH_MUL || spec.op == CpuDirectElemwiseOp::SIGMOID ||
                 spec.op == CpuDirectElemwiseOp::TANH || spec.op == CpuDirectElemwiseOp::EXP);
  auto cFloatScalar = [&](double v) -> mlir::Value {
    if (isF64) return b.create<mlir::arith::ConstantOp>(loc, b.getF64FloatAttr(v));
    return b.create<mlir::arith::ConstantOp>(loc, b.getF32FloatAttr(static_cast<float>(v)));
  };
  auto cFloatVec = [&](double v) -> mlir::Value {
    if (isF64) return b.create<mlir::arith::ConstantOp>(loc, vF64Ty, mlir::DenseElementsAttr::get(vF64Ty, v));
    return b.create<mlir::arith::ConstantOp>(loc, vF32Ty,
                                             mlir::DenseElementsAttr::get(vF32Ty, static_cast<float>(v)));
  };
  auto storageRoundScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    return widenScalar(narrowScalar(v, dt), dt);
  };
  auto storageRoundVec = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    return widenVec(narrowVec(v, dt), dt);
  };
  auto clampScalar = [&](mlir::Value x, mlir::Value lo, mlir::Value hi) -> mlir::Value {
    mlir::Value ltLo = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
    mlir::Value s1 = b.create<mlir::arith::SelectOp>(loc, ltLo, lo, x);
    mlir::Value gtHi = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
    return b.create<mlir::arith::SelectOp>(loc, gtHi, hi, s1);
  };
  auto clampVec = [&](mlir::Value x, mlir::Value lo, mlir::Value hi) -> mlir::Value {
    mlir::Value ltLo = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
    mlir::Value s1 = b.create<mlir::arith::SelectOp>(loc, ltLo, lo, x);
    mlir::Value gtHi = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
    return b.create<mlir::arith::SelectOp>(loc, gtHi, hi, s1);
  };
  auto applyScalarTranscendental = [&](mlir::Value lhs, mlir::Value rhs, mlir::Value cZero, mlir::Value cOne,
                                       mlir::Value cNeg88, mlir::Value cPos88,
                                       mlir::func::FuncOp expFn, mlir::func::FuncOp externFn) -> mlir::Value {
    if (spec.op == CpuDirectElemwiseOp::TANH) {
      return b.create<mlir::func::CallOp>(loc, externFn, mlir::ValueRange{lhs}).getResult(0);
    }
    if (spec.op == CpuDirectElemwiseOp::EXP) {
      mlir::Value clamped = clampScalar(lhs, cNeg88, cPos88);
      mlir::Value res = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
      if (spec.outType == DataType::HALF) {
        mlir::Value cHalfMax = cFloatScalar(math::kernel::kHalfMax);
        mlir::Value gtMax = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, res, cHalfMax);
        res = b.create<mlir::arith::SelectOp>(loc, gtMax, cHalfMax, res);
      }
      return res;
    }
    if (spec.op == CpuDirectElemwiseOp::SIGMOID) {
      mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, lhs);
      mlir::Value clamped = clampScalar(negX, cNeg88, cPos88);
      mlir::Value e = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
      mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, cOne, e);
      return b.create<mlir::arith::DivFOp>(loc, cOne, denom);
    }
    if (spec.op == CpuDirectElemwiseOp::SWISH_MUL) {
      mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, lhs);
      mlir::Value clamped = clampScalar(negX, cNeg88, cPos88);
      mlir::Value e = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
      mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, cOne, e);
      mlir::Value sig = b.create<mlir::arith::DivFOp>(loc, cOne, denom);
      mlir::Value silu = storageRoundScalar(b.create<mlir::arith::MulFOp>(loc, lhs, sig), spec.outType);
      return b.create<mlir::arith::MulFOp>(loc, silu, rhs);
    }
    // SOFTPLUS (KernelExpr.cpp): absX = select(x < 0, -x, x), maxVal = select(x > 0, x, 0),
    // tail = storageRound(log1p(storageRound(exp(clamp(-absX, -88, 88))))), out = maxVal + tail.
    mlir::Value isNeg = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, cZero);
    mlir::Value negLhs = b.create<mlir::arith::NegFOp>(loc, lhs);
    mlir::Value absX = b.create<mlir::arith::SelectOp>(loc, isNeg, negLhs, lhs);
    mlir::Value isPos = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lhs, cZero);
    mlir::Value maxVal = b.create<mlir::arith::SelectOp>(loc, isPos, lhs, cZero);
    mlir::Value negAbs = b.create<mlir::arith::NegFOp>(loc, absX);
    mlir::Value clamped = clampScalar(negAbs, cNeg88, cPos88);
    mlir::Value expVal = storageRoundScalar(
        b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0), spec.outType);
    mlir::Value log1pRes = b.create<mlir::func::CallOp>(loc, externFn, mlir::ValueRange{expVal}).getResult(0);
    mlir::Value tail = storageRoundScalar(log1pRes, spec.outType);
    return b.create<mlir::arith::AddFOp>(loc, maxVal, tail);
  };
  auto applyVecF32Transcendental = [&](mlir::Value lhs, mlir::Value rhs, mlir::Value vOne,
                                       mlir::Value vNeg88, mlir::Value vPos88) -> mlir::Value {
    MlirVectorF32CompositionLane m{b, loc, vF32Ty, vI32Ty};
    if (spec.op == CpuDirectElemwiseOp::TANH) {
      return math::kernel::composeTanhF32(m, lhs);
    }
    if (spec.op == CpuDirectElemwiseOp::EXP) {
      mlir::Value clamped = clampVec(lhs, vNeg88, vPos88);
      mlir::Value res = math::kernel::composeExpF32(m, clamped);
      if (spec.outType == DataType::HALF) {
        mlir::Value vHalfMax = cFloatVec(math::kernel::kHalfMax);
        mlir::Value gtMax = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, res, vHalfMax);
        res = b.create<mlir::arith::SelectOp>(loc, gtMax, vHalfMax, res);
      }
      return res;
    }
    if (spec.op == CpuDirectElemwiseOp::SIGMOID) {
      mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, lhs);
      mlir::Value clamped = clampVec(negX, vNeg88, vPos88);
      mlir::Value e = math::kernel::composeExpF32(m, clamped);
      mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, vOne, e);
      return b.create<mlir::arith::DivFOp>(loc, vOne, denom);
    }
    // SWISH_MUL
    mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, lhs);
    mlir::Value clamped = clampVec(negX, vNeg88, vPos88);
    mlir::Value e = math::kernel::composeExpF32(m, clamped);
    mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, vOne, e);
    mlir::Value sig = b.create<mlir::arith::DivFOp>(loc, vOne, denom);
    mlir::Value silu = storageRoundVec(b.create<mlir::arith::MulFOp>(loc, lhs, sig), spec.outType);
    return b.create<mlir::arith::MulFOp>(loc, silu, rhs);
  };
  auto applyOp = [&](mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
    switch (spec.op) {
      case CpuDirectElemwiseOp::ADD: return b.create<mlir::arith::AddFOp>(loc, lhs, rhs);
      case CpuDirectElemwiseOp::SUB: return b.create<mlir::arith::SubFOp>(loc, lhs, rhs);
      case CpuDirectElemwiseOp::MUL: return b.create<mlir::arith::MulFOp>(loc, lhs, rhs);
      case CpuDirectElemwiseOp::DIV: return b.create<mlir::arith::DivFOp>(loc, lhs, rhs);
      case CpuDirectElemwiseOp::SQRT: return b.create<mlir::math::SqrtOp>(loc, lhs);
      case CpuDirectElemwiseOp::SWISH_MUL:
      case CpuDirectElemwiseOp::SIGMOID:
      case CpuDirectElemwiseOp::SOFTPLUS:
      case CpuDirectElemwiseOp::TANH:
      case CpuDirectElemwiseOp::EXP:
      case CpuDirectElemwiseOp::CAST:
      case CpuDirectElemwiseOp::SIN:
      case CpuDirectElemwiseOp::COS:
      case CpuDirectElemwiseOp::SQUARE:
      case CpuDirectElemwiseOp::POW:
      case CpuDirectElemwiseOp::LEAKYRELU:
      case CpuDirectElemwiseOp::GELU_TANH_MUL:
        break;
    }
    return lhs;
  };

  const char* opTag = "add";
  if (spec.op == CpuDirectElemwiseOp::SUB) opTag = "sub";
  else if (spec.op == CpuDirectElemwiseOp::MUL) opTag = "mul";
  else if (spec.op == CpuDirectElemwiseOp::DIV) opTag = "div";
  else if (spec.op == CpuDirectElemwiseOp::SQRT) opTag = "sqrt";
  else if (spec.op == CpuDirectElemwiseOp::SWISH_MUL) opTag = "swish_mul";
  else if (spec.op == CpuDirectElemwiseOp::SIGMOID) opTag = "sigmoid";
  else if (spec.op == CpuDirectElemwiseOp::SOFTPLUS) opTag = "softplus";
  else if (spec.op == CpuDirectElemwiseOp::TANH) opTag = "tanh";
  else if (spec.op == CpuDirectElemwiseOp::EXP) opTag = "exp";
  const std::string kName = kernelPrefix + "_s0_direct_" + opTag;

  mlir::ModuleOp module = mlir::ModuleOp::create(loc);
  module->setAttr("sd.triton_cpu_direct", b.getUnitAttr());
  b.setInsertionPointToEnd(module.getBody());

  mlir::func::FuncOp expFn;
  mlir::func::FuncOp log1pFn;
  const mlir::Type compScalarTy = isF64 ? f64Ty : f32Ty;
  if (spec.op == CpuDirectElemwiseOp::EXP || spec.op == CpuDirectElemwiseOp::SIGMOID ||
      spec.op == CpuDirectElemwiseOp::SWISH_MUL || spec.op == CpuDirectElemwiseOp::SOFTPLUS) {
    expFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "exp" : "sd_expf",
                                         b.getFunctionType({compScalarTy}, {compScalarTy}));
    expFn.setPrivate();
  }
  if (spec.op == CpuDirectElemwiseOp::SOFTPLUS || spec.op == CpuDirectElemwiseOp::TANH) {
    const char* extName = (spec.op == CpuDirectElemwiseOp::SOFTPLUS) ? (isF64 ? "log1p" : "log1pf")
                                                                     : (isF64 ? "tanh" : "sd_tanhf");
    log1pFn = b.create<mlir::func::FuncOp>(loc, extName, b.getFunctionType({compScalarTy}, {compScalarTy}));
    log1pFn.setPrivate();
  }

  auto fnType = b.getFunctionType({ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, {});
  auto func = b.create<mlir::func::FuncOp>(loc, kName, fnType);
  func.setPublic();
  mlir::Block* entry = func.addEntryBlock();
  b.setInsertionPointToStart(entry);

  mlir::Value argTable = entry->getArgument(0);
  mlir::Value pidX32 = entry->getArgument(2);
  auto loadTablePtr = [&](int argIdx) -> mlir::Value {
    mlir::Value slotPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, i64Ty, argTable, mlir::ValueRange{cI64(argIdx)});
    mlir::Value addr = b.create<mlir::LLVM::LoadOp>(loc, i64Ty, slotPtr, /*alignment=*/8);
    return b.create<mlir::LLVM::IntToPtrOp>(loc, ptrTy, addr);
  };
  const int outArgIdx = static_cast<int>(kernel.inputs.size());
  mlir::Value ptrLhs = loadTablePtr(0);
  mlir::Value ptrRhs = (spec.rhsKind == CpuDirectRhsKind::TENSOR || spec.rhsKind == CpuDirectRhsKind::SCALAR_TENSOR ||
                        spec.rhsKind == CpuDirectRhsKind::ROW_BROADCAST || spec.rhsKind == CpuDirectRhsKind::COL_BROADCAST)
                           ? loadTablePtr(1)
                           : mlir::Value();
  mlir::Value ptrOut = loadTablePtr(outArgIdx);

  const mlir::Type lhsElemTy = storageElemTy(spec.lhsType);
  const mlir::Type rhsElemTy = storageElemTy(spec.rhsType);
  const mlir::Type outElemTy = storageElemTy(spec.outType);
  const mlir::VectorType lhsVecTy = storageVecTy(spec.lhsType);
  const mlir::VectorType rhsVecTy = storageVecTy(spec.rhsType);

  if (spec.rhsKind == CpuDirectRhsKind::ROW_BROADCAST || spec.rhsKind == CpuDirectRhsKind::COL_BROADCAST) {
    const bool isDynamicRowBroadcast = (spec.rhsKind == CpuDirectRhsKind::ROW_BROADCAST && spec.outerRows > 0);
    mlir::Value rStartIdx;
    mlir::Value rEndIdx;
    if (isDynamicRowBroadcast) {
      mlir::Value gridX32 = entry->getArgument(5);
      mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
      mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
      mlir::Value totalRowsIdx = cIdx(spec.outerRows);
      mlir::Value gridIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), gridX32);
      rStartIdx = b.create<mlir::arith::DivUIOp>(
          loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalRowsIdx), gridIdx);
      rEndIdx = b.create<mlir::arith::DivUIOp>(
          loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalRowsIdx), gridIdx);
    } else if (spec.gridX == 1) {
      rStartIdx = cIdx(0);
      rEndIdx = cIdx(spec.outerRows);
    } else {
      mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
      mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
      mlir::Value totalRowsIdx = cIdx(spec.outerRows);
      mlir::Value gridIdx = cIdx(spec.gridX);
      rStartIdx = b.create<mlir::arith::DivUIOp>(
          loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalRowsIdx), gridIdx);
      rEndIdx = b.create<mlir::arith::DivUIOp>(
          loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalRowsIdx), gridIdx);
    }

    const int64_t step4 = 4 * vecW;
    mlir::Value innerI64;
    mlir::Value innerIdx;
    mlir::Value inner4Idx;
    mlir::Value innerVIdx;
    const int64_t inner4 = (spec.innerCols / step4) * step4;
    const int64_t innerV = (spec.innerCols / vecW) * vecW;
    if (isDynamicRowBroadcast) {
      mlir::Value totalI64 = entry->getArgument(1);
      innerI64 = b.create<mlir::arith::DivUIOp>(loc, totalI64, cI64(spec.outerRows));
      innerIdx = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), innerI64);
      inner4Idx = b.create<mlir::arith::MulIOp>(
          loc, b.create<mlir::arith::DivUIOp>(loc, innerIdx, cIdx(step4)), cIdx(step4));
      innerVIdx = b.create<mlir::arith::MulIOp>(
          loc, b.create<mlir::arith::DivUIOp>(loc, innerIdx, cIdx(vecW)), cIdx(vecW));
    } else {
      innerI64 = cI64(spec.innerCols);
      innerIdx = cIdx(spec.innerCols);
      inner4Idx = cIdx(inner4);
      innerVIdx = cIdx(innerV);
    }

    auto rowLoop = b.create<mlir::scf::ForOp>(loc, rStartIdx, rEndIdx, cIdx(1));
    b.setInsertionPointToStart(rowLoop.getBody());
    mlir::Value rowI64 = idxToI64(rowLoop.getInductionVar());
    mlir::Value rowBaseOff = b.create<mlir::arith::MulIOp>(loc, rowI64, innerI64);

    mlir::Value rowScalarVal;
    mlir::Value rowVecVal;
    if (spec.rhsKind == CpuDirectRhsKind::ROW_BROADCAST) {
      mlir::Value rPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{rowI64});
      mlir::Value rawR = b.create<mlir::LLVM::LoadOp>(loc, rhsElemTy, rPtr, /*alignment=*/1);
      rowScalarVal = widenScalar(rawR, spec.rhsType);
      rowVecVal = b.create<mlir::vector::BroadcastOp>(loc, vCompTy, rowScalarVal);
    }

    if (isDynamicRowBroadcast || inner4 > 0) {
      auto cLoop4 = b.create<mlir::scf::ForOp>(loc, cIdx(0), inner4Idx, cIdx(step4));
      b.setInsertionPointToStart(cLoop4.getBody());
      mlir::Value c4 = idxToI64(cLoop4.getInductionVar());
      mlir::Value off4[4];
      mlir::Value a4[4];
      mlir::Value b4[4];
      for (int u = 0; u < 4; ++u) {
        mlir::Value colU = (u == 0) ? c4 : b.create<mlir::arith::AddIOp>(loc, c4, cI64(u * vecW));
        off4[u] = b.create<mlir::arith::AddIOp>(loc, rowBaseOff, colU);
        mlir::Value lPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{off4[u]});
        a4[u] = widenVec(b.create<mlir::LLVM::LoadOp>(loc, lhsVecTy, lPtr, /*alignment=*/1), spec.lhsType);
        if (spec.rhsKind == CpuDirectRhsKind::COL_BROADCAST) {
          mlir::Value rPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{colU});
          b4[u] = widenVec(b.create<mlir::LLVM::LoadOp>(loc, rhsVecTy, rPtr, /*alignment=*/1), spec.rhsType);
        } else {
          b4[u] = rowVecVal;
        }
      }
      for (int u = 0; u < 4; ++u) {
        mlir::Value res = narrowVec(applyOp(a4[u], b4[u]), spec.outType);
        mlir::Value dPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{off4[u]});
        b.create<mlir::LLVM::StoreOp>(loc, res, dPtr, /*alignment=*/1);
      }
      b.setInsertionPointAfter(cLoop4);
    }

    if (isDynamicRowBroadcast || innerV > inner4) {
      auto cLoopV = b.create<mlir::scf::ForOp>(loc, inner4Idx, innerVIdx, cIdx(vecW));
      b.setInsertionPointToStart(cLoopV.getBody());
      mlir::Value cV = idxToI64(cLoopV.getInductionVar());
      mlir::Value offV = b.create<mlir::arith::AddIOp>(loc, rowBaseOff, cV);
      mlir::Value lPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{offV});
      mlir::Value aV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, lhsVecTy, lPtrV, /*alignment=*/1), spec.lhsType);
      mlir::Value bV = rowVecVal;
      if (spec.rhsKind == CpuDirectRhsKind::COL_BROADCAST) {
        mlir::Value rPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{cV});
        bV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, rhsVecTy, rPtrV, /*alignment=*/1), spec.rhsType);
      }
      mlir::Value dPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{offV});
      b.create<mlir::LLVM::StoreOp>(loc, narrowVec(applyOp(aV, bV), spec.outType), dPtrV, /*alignment=*/1);
      b.setInsertionPointAfter(cLoopV);
    }

    if (isDynamicRowBroadcast || spec.innerCols > innerV) {
      auto cLoopS = b.create<mlir::scf::ForOp>(loc, innerVIdx, innerIdx, cIdx(1));
      b.setInsertionPointToStart(cLoopS.getBody());
      mlir::Value cS = idxToI64(cLoopS.getInductionVar());
      mlir::Value offS = b.create<mlir::arith::AddIOp>(loc, rowBaseOff, cS);
      mlir::Value lPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{offS});
      mlir::Value aS = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, lhsElemTy, lPtrS, /*alignment=*/1), spec.lhsType);
      mlir::Value bS = rowScalarVal;
      if (spec.rhsKind == CpuDirectRhsKind::COL_BROADCAST) {
        mlir::Value rPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{cS});
        bS = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, rhsElemTy, rPtrS, /*alignment=*/1), spec.rhsType);
      }
      mlir::Value dPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{offS});
      b.create<mlir::LLVM::StoreOp>(loc, narrowScalar(applyOp(aS, bS), spec.outType), dPtrS, /*alignment=*/1);
      b.setInsertionPointAfter(cLoopS);
    }

    b.setInsertionPointAfter(rowLoop);
    b.create<mlir::func::ReturnOp>(loc);

    TritonIRModule out{};
    out.mlirModule = new mlir::ModuleOp(module);
    out.mlirContext = context;
    out.kernelName = kName;
    out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
    out.numWarps = 1;
    out.numStages = 1;
    out.gridX = static_cast<unsigned int>(spec.gridX);
    out.gridY = 1;
    out.gridZ = 1;
    out.blockX = 1;
    out.blockY = 1;
    out.blockZ = 1;
    out.valid = true;
    out.useIndirectArgs = true;
    out.useWideIndex = spec.useWideIndex;
    out.sharedMemBytes = 0;
    if (isDynamicRowBroadcast) {
      out.cpuDynamicShapeMode = 2;
      out.cpuDynamicStaticOuterRows = spec.outerRows;
      out.cpuDynamicGridPolicy = isScalarTranscendental ? 1 : 0;
    }
    return out;
  }

  mlir::Value rhsScalarVal;
  mlir::Value rhsVecVal;
  if (spec.rhsKind == CpuDirectRhsKind::SCALAR_CONST) {
    if (isF64) {
      rhsScalarVal = b.create<mlir::arith::ConstantOp>(loc, b.getF64FloatAttr(spec.scalarConst));
      rhsVecVal = b.create<mlir::arith::ConstantOp>(
          loc, vF64Ty, mlir::DenseElementsAttr::get(vF64Ty, spec.scalarConst));
    } else {
      const float cf = static_cast<float>(spec.scalarConst);
      rhsScalarVal = b.create<mlir::arith::ConstantOp>(loc, b.getF32FloatAttr(cf));
      rhsVecVal = b.create<mlir::arith::ConstantOp>(loc, vF32Ty, mlir::DenseElementsAttr::get(vF32Ty, cf));
    }
  } else if (spec.rhsKind == CpuDirectRhsKind::SCALAR_TENSOR) {
    mlir::Value rawS = b.create<mlir::LLVM::LoadOp>(loc, rhsElemTy, ptrRhs, /*alignment=*/1);
    rhsScalarVal = widenScalar(rawS, spec.rhsType);
    rhsVecVal = b.create<mlir::vector::BroadcastOp>(loc, vCompTy, rhsScalarVal);
  }

  const int64_t chunkAlign = (isScalarTranscendental && !isVecF32Transcendental) ? 1 : vecW;
  mlir::Value totalI64 = entry->getArgument(1);
  mlir::Value gridX32 = entry->getArgument(5);
  mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
  mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
  mlir::Value gridIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), gridX32);
  mlir::Value totalIdx = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), totalI64);
  mlir::Value totalBlocksIdx = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::AddIOp>(loc, totalIdx, cIdx(chunkAlign - 1)), cIdx(chunkAlign));
  mlir::Value blkStart = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalBlocksIdx), gridIdx);
  mlir::Value blkEnd = b.create<mlir::arith::DivUIOp>(
      loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalBlocksIdx), gridIdx);
  mlir::Value startIdx =
      b.create<mlir::arith::MinUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blkStart, cIdx(chunkAlign)), totalIdx);
  mlir::Value endIdx =
      b.create<mlir::arith::MinUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blkEnd, cIdx(chunkAlign)), totalIdx);

  if (isScalarTranscendental) {
    mlir::Value cZero = cFloatScalar(0.0);
    mlir::Value cOne = cFloatScalar(1.0);
    mlir::Value cNeg88 = cFloatScalar(-88.0);
    mlir::Value cPos88 = cFloatScalar(88.0);
    mlir::Value tailStart = startIdx;
    if (isVecF32Transcendental) {
      mlir::Value vOne = cFloatVec(1.0);
      mlir::Value vNeg88 = cFloatVec(-88.0);
      mlir::Value vPos88 = cFloatVec(88.0);
      mlir::Value lenIdx = b.create<mlir::arith::SubIOp>(loc, endIdx, startIdx);
      mlir::Value nV =
          b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(vecW)), cIdx(vecW));
      mlir::Value endV = b.create<mlir::arith::AddIOp>(loc, startIdx, nV);
      auto loopV = b.create<mlir::scf::ForOp>(loc, startIdx, endV, cIdx(vecW));
      b.setInsertionPointToStart(loopV.getBody());
      mlir::Value iV = idxToI64(loopV.getInductionVar());
      mlir::Value lPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{iV});
      mlir::Value aV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, lhsVecTy, lPtrV, /*alignment=*/1), spec.lhsType);
      mlir::Value bV = rhsVecVal;
      if (spec.rhsKind == CpuDirectRhsKind::TENSOR) {
        mlir::Value rPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{iV});
        bV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, rhsVecTy, rPtrV, /*alignment=*/1), spec.rhsType);
      }
      mlir::Value resV = applyVecF32Transcendental(aV, bV, vOne, vNeg88, vPos88);
      mlir::Value dPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{iV});
      b.create<mlir::LLVM::StoreOp>(loc, narrowVec(resV, spec.outType), dPtrV, /*alignment=*/1);
      b.setInsertionPointAfter(loopV);
      tailStart = endV;
    }
    auto loopT = b.create<mlir::scf::ForOp>(loc, tailStart, endIdx, cIdx(1));
    b.setInsertionPointToStart(loopT.getBody());
    mlir::Value iT = idxToI64(loopT.getInductionVar());
    mlir::Value lPtrT = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{iT});
    mlir::Value aT = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, lhsElemTy, lPtrT, /*alignment=*/1), spec.lhsType);
    mlir::Value bT = rhsScalarVal;
    if (spec.rhsKind == CpuDirectRhsKind::TENSOR) {
      mlir::Value rPtrT = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{iT});
      bT = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, rhsElemTy, rPtrT, /*alignment=*/1), spec.rhsType);
    }
    mlir::Value resT = applyScalarTranscendental(aT, bT, cZero, cOne, cNeg88, cPos88, expFn, log1pFn);
    mlir::Value dPtrT = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{iT});
    b.create<mlir::LLVM::StoreOp>(loc, narrowScalar(resT, spec.outType), dPtrT, /*alignment=*/1);
    b.setInsertionPointAfter(loopT);

    b.create<mlir::func::ReturnOp>(loc);

    TritonIRModule out{};
    out.mlirModule = new mlir::ModuleOp(module);
    out.mlirContext = context;
    out.kernelName = kName;
    out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
    out.numWarps = 1;
    out.numStages = 1;
    out.gridX = static_cast<unsigned int>(spec.gridX);
    out.gridY = 1;
    out.gridZ = 1;
    out.blockX = 1;
    out.blockY = 1;
    out.blockZ = 1;
    out.valid = true;
    out.useIndirectArgs = true;
    out.useWideIndex = spec.useWideIndex;
    out.sharedMemBytes = 0;
    out.cpuDynamicShapeMode = 1;
    out.cpuDynamicGridPolicy = 1;
    return out;
  }

  mlir::Value lenIdx = b.create<mlir::arith::SubIOp>(loc, endIdx, startIdx);
  const int64_t step4 = 4 * vecW;
  mlir::Value n4 =
      b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(step4)), cIdx(step4));
  mlir::Value end4 = b.create<mlir::arith::AddIOp>(loc, startIdx, n4);
  mlir::Value nV =
      b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(vecW)), cIdx(vecW));
  mlir::Value endV = b.create<mlir::arith::AddIOp>(loc, startIdx, nV);

  auto loop4 = b.create<mlir::scf::ForOp>(loc, startIdx, end4, cIdx(step4));
  b.setInsertionPointToStart(loop4.getBody());
  mlir::Value i4 = idxToI64(loop4.getInductionVar());
  mlir::Value off4[4];
  mlir::Value a4[4];
  mlir::Value b4[4];
  for (int u = 0; u < 4; ++u) {
    off4[u] = (u == 0) ? i4 : b.create<mlir::arith::AddIOp>(loc, i4, cI64(u * vecW));
    mlir::Value lPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{off4[u]});
    a4[u] = widenVec(b.create<mlir::LLVM::LoadOp>(loc, lhsVecTy, lPtr, /*alignment=*/1), spec.lhsType);
    if (spec.rhsKind == CpuDirectRhsKind::TENSOR) {
      mlir::Value rPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{off4[u]});
      b4[u] = widenVec(b.create<mlir::LLVM::LoadOp>(loc, rhsVecTy, rPtr, /*alignment=*/1), spec.rhsType);
    } else {
      b4[u] = rhsVecVal;
    }
  }
  for (int u = 0; u < 4; ++u) {
    mlir::Value res = narrowVec(applyOp(a4[u], b4[u]), spec.outType);
    mlir::Value dPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{off4[u]});
    b.create<mlir::LLVM::StoreOp>(loc, res, dPtr, /*alignment=*/1);
  }
  b.setInsertionPointAfter(loop4);

  auto loopV = b.create<mlir::scf::ForOp>(loc, end4, endV, cIdx(vecW));
  b.setInsertionPointToStart(loopV.getBody());
  mlir::Value iV = idxToI64(loopV.getInductionVar());
  mlir::Value lPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{iV});
  mlir::Value aV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, lhsVecTy, lPtrV, /*alignment=*/1), spec.lhsType);
  mlir::Value bV = rhsVecVal;
  if (spec.rhsKind == CpuDirectRhsKind::TENSOR) {
    mlir::Value rPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{iV});
    bV = widenVec(b.create<mlir::LLVM::LoadOp>(loc, rhsVecTy, rPtrV, /*alignment=*/1), spec.rhsType);
  }
  mlir::Value dPtrV = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{iV});
  b.create<mlir::LLVM::StoreOp>(loc, narrowVec(applyOp(aV, bV), spec.outType), dPtrV, /*alignment=*/1);
  b.setInsertionPointAfter(loopV);

  auto loopS = b.create<mlir::scf::ForOp>(loc, endV, endIdx, cIdx(1));
  b.setInsertionPointToStart(loopS.getBody());
  mlir::Value iS = idxToI64(loopS.getInductionVar());
  mlir::Value lPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, lhsElemTy, ptrLhs, mlir::ValueRange{iS});
  mlir::Value aS = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, lhsElemTy, lPtrS, /*alignment=*/1), spec.lhsType);
  mlir::Value bS = rhsScalarVal;
  if (spec.rhsKind == CpuDirectRhsKind::TENSOR) {
    mlir::Value rPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, rhsElemTy, ptrRhs, mlir::ValueRange{iS});
    bS = widenScalar(b.create<mlir::LLVM::LoadOp>(loc, rhsElemTy, rPtrS, /*alignment=*/1), spec.rhsType);
  }
  mlir::Value dPtrS = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, outElemTy, ptrOut, mlir::ValueRange{iS});
  b.create<mlir::LLVM::StoreOp>(loc, narrowScalar(applyOp(aS, bS), spec.outType), dPtrS, /*alignment=*/1);
  b.setInsertionPointAfter(loopS);

  b.create<mlir::func::ReturnOp>(loc);

  TritonIRModule out{};
  out.mlirModule = new mlir::ModuleOp(module);
  out.mlirContext = context;
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = 1;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = 1;
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  out.cpuDynamicShapeMode = 1;
  out.cpuDynamicGridPolicy = 0;
  return out;
}

enum class CpuDirectChainOperandKind : uint8_t {
  NONE = 0,
  KERNEL_TENSOR = 1,
  KERNEL_SCALAR = 2,
  CONST = 3,
  INTERNAL = 4,
  KERNEL_ROW_BROADCAST = 5,
};

enum class CpuDirectChainInputKind : uint8_t {
  TENSOR = 0,
  SCALAR = 1,
  ROW_BROADCAST = 2,
};

struct CpuDirectChainOperand {
  CpuDirectChainOperandKind kind = CpuDirectChainOperandKind::NONE;
  int index = -1;
  double constant = 0.0;
};

struct CpuDirectChainStep {
  CpuDirectElemwiseOp op = CpuDirectElemwiseOp::ADD;
  CpuDirectChainOperand arg0;
  CpuDirectChainOperand arg1;
  DataType outType = DataType::FLOAT32;
  int kernelOutIdx = -1;
};

struct CpuDirectElemwiseChainSpec {
  DataType computeType = DataType::FLOAT32;
  int64_t totalElems = 0;
  int64_t outerRows = 1;
  int64_t innerCols = 1;
  int64_t gridX = 1;
  bool useWideIndex = false;
  bool hasRowBroadcast = false;
  bool hasTranscendental = false;
  bool needsZero = false;
  bool needsTanh = false;
  bool needsExp = false;
  bool needsLog1p = false;
  bool needsSin = false;
  bool needsCos = false;
  bool needsPow = false;
  std::vector<CpuDirectChainInputKind> inputKinds;
  std::vector<DataType> inputTypes;
  std::vector<DataType> outputTypes;
  std::vector<CpuDirectChainStep> steps;
};

bool planCpuDirectElemwiseChain(const std::vector<kernelspec::RowDispatch>& members,
                                const kernelspec::DispatchRangePlan& rangePlan,
                                const kernelspec::KernelStages& stages,
                                CpuDirectElemwiseChainSpec& spec) {
  spec = CpuDirectElemwiseChainSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::CPU) return false;
  if (members.size() < 2 || !rangePlan.ok() || rangePlan.producer != -1) return false;
  if (rangePlan.inputs.size() != members.size() || rangePlan.outputs.size() != members.size()) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  const kernelspec::DispatchKernel& kernel = rangePlan.kernel;
  if (!kernel.runtimeStateSources.empty() || kernel.outputs.empty()) return false;

  DataType computeType = DataType::UNKNOWN;
  const std::vector<LongType>* spacePtr = nullptr;
  for (const kernelspec::RowDispatch& dm : members) {
    if (dm.kind == kernelspec::RowProgramKind::MAP) {
      if (computeType == DataType::UNKNOWN && dm.slot.opName != "cast") computeType = dm.compute;
      if (spacePtr == nullptr && !dm.map.space.empty()) spacePtr = &dm.map.space;
    }
  }
  if (spacePtr == nullptr) {
    if (kernel.outputs[0].shape.empty()) return false;
    spacePtr = &kernel.outputs[0].shape;
  }
  if (computeType == DataType::UNKNOWN) {
    bool anyDouble = false;
    for (const kernelspec::SlotOperand& ki : kernel.inputs) {
      if (ki.type == DataType::DOUBLE) anyDouble = true;
    }
    for (const kernelspec::SlotOperand& ko : kernel.outputs) {
      if (ko.type == DataType::DOUBLE) anyDouble = true;
    }
    computeType = anyDouble ? DataType::DOUBLE : DataType::FLOAT32;
  }
  const bool f32Compute = (computeType == DataType::FLOAT32);
  const bool f64Compute = (computeType == DataType::DOUBLE);
  if (!f32Compute && !f64Compute) return false;
  auto validOperandType = [&](DataType dt) {
    if (f32Compute) return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
    return dt == DataType::DOUBLE;
  };

  const std::vector<LongType>& space = *spacePtr;
  int64_t total = 1;
  for (LongType dim : space) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  const kernelspec::SlotOperand& out0 = kernel.outputs[0];
  if (out0.shape != space) return false;
  const bool outC = isContigPackedC_(out0.shape, out0.strides);
  const bool outF = !outC && isContigPackedF_(out0.shape, out0.strides);
  if (!outC && !outF) return false;
  auto sameOrder = [&](const kernelspec::SlotOperand& opnd) {
    return outC ? isContigPackedC_(opnd.shape, opnd.strides) : isContigPackedF_(opnd.shape, opnd.strides);
  };

  spec.outputTypes.reserve(kernel.outputs.size());
  for (const kernelspec::SlotOperand& ko : kernel.outputs) {
    if (ko.liveType != DataType::UNKNOWN || !validOperandType(ko.type)) return false;
    if (ko.shape != space || !sameOrder(ko)) return false;
    spec.outputTypes.push_back(ko.type);
  }

  spec.inputKinds.reserve(kernel.inputs.size());
  spec.inputTypes.reserve(kernel.inputs.size());
  int64_t sharedOuterRows = 0;
  int64_t sharedInnerCols = 0;
  for (const kernelspec::SlotOperand& ki : kernel.inputs) {
    if (ki.liveType != DataType::UNKNOWN || ki.role == kernelspec::OperandRole::RUNTIME_STATE ||
        ki.role == kernelspec::OperandRole::STATUS_RECORD || !validOperandType(ki.type)) {
      return false;
    }
    int64_t kiElems = 1;
    for (LongType dim : ki.shape) {
      if (dim <= 0) return false;
      kiElems *= dim;
    }
    if (ki.shape == space && sameOrder(ki)) {
      spec.inputKinds.push_back(CpuDirectChainInputKind::TENSOR);
    } else if (kiElems == 1) {
      spec.inputKinds.push_back(CpuDirectChainInputKind::SCALAR);
    } else if (outC && isContigPackedC_(ki.shape, ki.strides) && ki.shape.size() <= space.size()) {
      const size_t rank = space.size();
      const size_t pad = rank - ki.shape.size();
      std::vector<LongType> kiPad(rank, 1);
      for (size_t i = 0; i < ki.shape.size(); ++i) kiPad[pad + i] = ki.shape[i];
      for (size_t i = 0; i < rank; ++i) {
        if (kiPad[i] != space[i] && kiPad[i] != 1) return false;
      }
      bool matchedRow = false;
      for (size_t split = 1; split < rank; ++split) {
        bool okRow = true;
        for (size_t i = 0; i < split; ++i) {
          if (kiPad[i] != space[i]) { okRow = false; break; }
        }
        for (size_t i = split; okRow && i < rank; ++i) {
          if (kiPad[i] != 1) { okRow = false; break; }
        }
        if (okRow) {
          int64_t o = 1, inn = 1;
          for (size_t i = 0; i < split; ++i) o *= space[i];
          for (size_t i = split; i < rank; ++i) inn *= space[i];
          if (o > 1 && inn > 1 && o == kiElems) {
            if (sharedOuterRows == 0) {
              sharedOuterRows = o;
              sharedInnerCols = inn;
            } else if (sharedOuterRows != o || sharedInnerCols != inn) {
              return false;
            }
            spec.inputKinds.push_back(CpuDirectChainInputKind::ROW_BROADCAST);
            spec.hasRowBroadcast = true;
            matchedRow = true;
            break;
          }
        }
      }
      if (!matchedRow) return false;
    } else {
      return false;
    }
    spec.inputTypes.push_back(ki.type);
  }
  if (spec.hasRowBroadcast) {
    if (sharedOuterRows < 8 && total >= 65536) return false;
    spec.outerRows = sharedOuterRows;
    spec.innerCols = sharedInnerCols;
  }

  spec.steps.reserve(members.size());
  for (size_t m = 0; m < members.size(); ++m) {
    const kernelspec::RowDispatch& d = members[m];
    if (!d.hasProgram() || !d.runtimeState.empty() || d.slot.outputs.size() != 1) {
      return false;
    }
    const kernelspec::SlotOperand& mOut = d.slot.outputs[0];
    if (mOut.liveType != DataType::UNKNOWN || !validOperandType(mOut.type)) return false;
    if (rangePlan.outputs[m].size() != 1) return false;
    const int kOutIdx = rangePlan.outputs[m][0];
    if (kOutIdx >= 0) {
      if (static_cast<size_t>(kOutIdx) >= kernel.outputs.size() || kernel.outputs[static_cast<size_t>(kOutIdx)].type != mOut.type) {
        return false;
      }
    }

    auto resolveRangeSource = [&](const kernelspec::RangeSource& rs, CpuDirectChainOperand& outOpnd) -> bool {
      if (rs.scratchBound() || rs.outputBound()) return false;
      if (rs.internal()) {
        if (rs.member < 0 || static_cast<size_t>(rs.member) >= m || rs.output != 0) return false;
        outOpnd.kind = CpuDirectChainOperandKind::INTERNAL;
        outOpnd.index = rs.member;
        return true;
      }
      if (rs.argument < 0 || static_cast<size_t>(rs.argument) >= kernel.inputs.size()) return false;
      const CpuDirectChainInputKind ik = spec.inputKinds[static_cast<size_t>(rs.argument)];
      outOpnd.kind = (ik == CpuDirectChainInputKind::SCALAR)
                         ? CpuDirectChainOperandKind::KERNEL_SCALAR
                         : (ik == CpuDirectChainInputKind::ROW_BROADCAST
                                ? CpuDirectChainOperandKind::KERNEL_ROW_BROADCAST
                                : CpuDirectChainOperandKind::KERNEL_TENSOR);
      outOpnd.index = rs.argument;
      return true;
    };

    if (d.kind == kernelspec::RowProgramKind::CAST && d.slot.opName == "cast" &&
        d.layout.storageAction == kernelspec::LayoutStorageAction::LOGICAL &&
        d.castPairs.size() == 1 && d.castPairs[0].source == 0) {
      if (d.slot.inputs.size() != 1 || rangePlan.inputs[m].size() != 1) return false;
      const kernelspec::SlotOperand& mIn = d.slot.inputs[0];
      if (mIn.liveType != DataType::UNKNOWN || !validOperandType(mIn.type) ||
          mIn.shape != space || mOut.shape != space) {
        return false;
      }
      CpuDirectChainStep step;
      step.op = CpuDirectElemwiseOp::CAST;
      step.outType = mOut.type;
      step.kernelOutIdx = kOutIdx;
      if (!resolveRangeSource(rangePlan.inputs[m][0], step.arg0)) return false;
      spec.steps.push_back(step);
      continue;
    }

    if (d.kind != kernelspec::RowProgramKind::MAP || d.map.indexRead.present || d.map.outputs.size() != 1 ||
        d.map.outputs[0].summed || d.map.outputs[0].boolean || d.map.space != space ||
        (d.compute != computeType && d.slot.opName != "cast")) {
      return false;
    }

    const std::string& name = d.slot.opName;
    CpuDirectElemwiseOp op;
    bool isUnary = false;
    if (name == "add" || name == "add_scalar") {
      op = CpuDirectElemwiseOp::ADD;
    } else if (name == "subtract" || name == "subtract_scalar") {
      op = CpuDirectElemwiseOp::SUB;
    } else if (name == "multiply" || name == "mul_scalar" || name == "multiply_scalar") {
      op = CpuDirectElemwiseOp::MUL;
    } else if (name == "divide" || name == "divide_scalar") {
      op = CpuDirectElemwiseOp::DIV;
    } else if (name == "sqrt") {
      op = CpuDirectElemwiseOp::SQRT;
      isUnary = true;
    } else if (name == "cast") {
      op = CpuDirectElemwiseOp::CAST;
      isUnary = true;
    } else if (name == "tanh") {
      op = CpuDirectElemwiseOp::TANH;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsTanh = true;
    } else if (name == "exp") {
      op = CpuDirectElemwiseOp::EXP;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "sigmoid") {
      op = CpuDirectElemwiseOp::SIGMOID;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "softplus") {
      op = CpuDirectElemwiseOp::SOFTPLUS;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
      spec.needsLog1p = true;
    } else if (name == "swish_mul" || name == "silu_and_mul") {
      op = CpuDirectElemwiseOp::SWISH_MUL;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "sin" || name == "Sin") {
      op = CpuDirectElemwiseOp::SIN;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsSin = true;
    } else if (name == "cos" || name == "Cosine") {
      op = CpuDirectElemwiseOp::COS;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsCos = true;
    } else if (name == "Pow" || name == "pow" || name == "pow_scalar") {
      op = CpuDirectElemwiseOp::POW;
    } else if (name == "leakyrelu" || name == "LeakyRELU") {
      op = CpuDirectElemwiseOp::LEAKYRELU;
      spec.needsZero = true;
    } else {
      return false;
    }

    const size_t expectedArity = isUnary ? 1 : 2;
    if (d.map.inputs.size() != expectedArity) return false;

    auto resolveOperand = [&](const auto& mi, CpuDirectChainOperand& outOpnd) -> bool {
      if (mi.viaOutput || mi.gathered || mi.rawTruthiness) return false;
      if (mi.bound) {
        if (mi.boundWord >= 0) return false;
        outOpnd.kind = CpuDirectChainOperandKind::CONST;
        outOpnd.index = -1;
        outOpnd.constant = mi.constant;
        return true;
      }
      if (mi.stream < 0 || static_cast<size_t>(mi.stream) >= rangePlan.inputs[m].size()) return false;
      return resolveRangeSource(rangePlan.inputs[m][static_cast<size_t>(mi.stream)], outOpnd);
    };

    CpuDirectChainStep step;
    step.op = op;
    step.outType = mOut.type;
    step.kernelOutIdx = kOutIdx;
    if (!resolveOperand(d.map.inputs[0], step.arg0)) return false;
    if (!isUnary && !resolveOperand(d.map.inputs[1], step.arg1)) return false;
    if (step.op == CpuDirectElemwiseOp::POW) {
      bool knownSquare = (step.arg1.kind == CpuDirectChainOperandKind::CONST && step.arg1.constant == 2.0);
      if (!knownSquare && step.arg1.kind == CpuDirectChainOperandKind::KERNEL_SCALAR) {
        const auto& expKi = kernel.inputs[static_cast<size_t>(step.arg1.index)];
        if (expKi.valuesKnown && expKi.values.size() == 1 && expKi.values[0] == 2.0) {
          knownSquare = true;
        }
      }
      if (knownSquare) {
        step.op = CpuDirectElemwiseOp::SQUARE;
        step.arg1 = CpuDirectChainOperand{};
      } else {
        spec.hasTranscendental = true;
        spec.needsPow = true;
      }
    }

    if (op == CpuDirectElemwiseOp::SWISH_MUL) {
      DataType gateType = DataType::UNKNOWN;
      if (step.arg0.kind == CpuDirectChainOperandKind::KERNEL_TENSOR ||
          step.arg0.kind == CpuDirectChainOperandKind::KERNEL_SCALAR ||
          step.arg0.kind == CpuDirectChainOperandKind::KERNEL_ROW_BROADCAST) {
        gateType = spec.inputTypes[static_cast<size_t>(step.arg0.index)];
      } else if (step.arg0.kind == CpuDirectChainOperandKind::INTERNAL) {
        gateType = spec.steps[static_cast<size_t>(step.arg0.index)].outType;
      }
      if (gateType != step.outType) return false;
    }

    spec.steps.push_back(step);
  }

  spec.computeType = computeType;
  spec.totalElems = total;
  if (spec.hasTranscendental) {
    if (total <= 2048) {
      spec.gridX = 1;
    } else if (total >= 8192) {
      spec.gridX = std::min<int64_t>(16, (total + 1023) / 1024);
    } else {
      spec.gridX = std::min<int64_t>(8, (total + 1023) / 1024);
    }
  } else {
    const int64_t maxGrid = (total >= 65536) ? 16 : 8;
    spec.gridX = (total <= 8192) ? 1 : std::min<int64_t>(maxGrid, (total + 4095) / 4096);
  }
  if (spec.hasRowBroadcast) {
    spec.gridX = std::max<int64_t>(1, std::min<int64_t>(spec.gridX, spec.outerRows));
  }
  spec.useWideIndex = total > 2147483647LL;
  return true;
}

TritonIRModule emitCpuDirectElemwiseChainMlir(const CpuDirectElemwiseChainSpec& spec,
                                              const kernelspec::DispatchKernel& kernel,
                                              const kernelspec::KernelStages& stages,
                                              const std::vector<int>& memberSlots,
                                              const std::string& kernelPrefix) {
  auto* context = acquireTritonMlirContext_();
  context->getOrLoadDialect<mlir::func::FuncDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  context->getOrLoadDialect<mlir::vector::VectorDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::math::MathDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();

  mlir::OpBuilder b(context);
  const mlir::Location loc = b.getUnknownLoc();
  const mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(context);
  const mlir::Type i16Ty = b.getI16Type();
  const mlir::Type i32Ty = b.getI32Type();
  const mlir::Type i64Ty = b.getI64Type();
  const mlir::Type f16Ty = b.getF16Type();
  const mlir::Type f32Ty = b.getF32Type();
  const mlir::Type f64Ty = b.getF64Type();

  const bool isF64 = (spec.computeType == DataType::DOUBLE);
  const int64_t vecW = isF64 ? 4 : 8;
  const mlir::Type compScalarTy = isF64 ? f64Ty : f32Ty;
  const mlir::VectorType vI16Ty = mlir::VectorType::get({vecW}, i16Ty);
  const mlir::VectorType vI32Ty = mlir::VectorType::get({vecW}, i32Ty);
  const mlir::VectorType vF16Ty = mlir::VectorType::get({vecW}, f16Ty);
  const mlir::VectorType vF32Ty = mlir::VectorType::get({vecW}, f32Ty);
  const mlir::VectorType vF64Ty = mlir::VectorType::get({vecW}, f64Ty);
  const mlir::VectorType vCompTy = isF64 ? vF64Ty : vF32Ty;

  auto storageElemTy = [&](DataType dt) -> mlir::Type {
    if (dt == DataType::FLOAT32) return f32Ty;
    if (dt == DataType::HALF) return f16Ty;
    if (dt == DataType::DOUBLE) return f64Ty;
    return i16Ty;
  };
  auto storageVecTy = [&](DataType dt) -> mlir::VectorType {
    if (dt == DataType::FLOAT32) return vF32Ty;
    if (dt == DataType::HALF) return vF16Ty;
    if (dt == DataType::DOUBLE) return vF64Ty;
    return vI16Ty;
  };
  auto cIdx = [&](int64_t v) -> mlir::Value { return b.create<mlir::arith::ConstantIndexOp>(loc, v); };
  auto cI64 = [&](int64_t v) -> mlir::Value { return b.create<mlir::arith::ConstantIntOp>(loc, v, 64); };
  auto idxToI64 = [&](mlir::Value idx) -> mlir::Value {
    return b.create<mlir::arith::IndexCastOp>(loc, i64Ty, idx);
  };
  auto cFloatScalar = [&](double v) -> mlir::Value {
    if (isF64) return b.create<mlir::arith::ConstantOp>(loc, b.getF64FloatAttr(v));
    return b.create<mlir::arith::ConstantOp>(loc, b.getF32FloatAttr(static_cast<float>(v)));
  };
  auto cFloatVec = [&](double v) -> mlir::Value {
    if (isF64) {
      return b.create<mlir::arith::ConstantOp>(loc, vF64Ty, mlir::DenseElementsAttr::get(vF64Ty, v));
    }
    return b.create<mlir::arith::ConstantOp>(
        loc, vF32Ty, mlir::DenseElementsAttr::get(vF32Ty, static_cast<float>(v)));
  };

  auto widenVec = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, vF32Ty, v);
    mlir::Value u32 = b.create<mlir::arith::ExtUIOp>(loc, vI32Ty, v);
    mlir::Value sh = b.create<mlir::arith::ConstantOp>(
        loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, static_cast<int32_t>(16)));
    return b.create<mlir::arith::BitcastOp>(loc, vF32Ty, b.create<mlir::arith::ShLIOp>(loc, u32, sh));
  };
  auto narrowVec = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, vF16Ty, v);
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, vI32Ty, v);
    auto vC = [&](int32_t val) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(loc, vI32Ty, mlir::DenseElementsAttr::get(vI32Ty, val));
    };
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, vC(0x7fffffff));
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, vC(0x7f800000));
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, vC(16));
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, vC(1));
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, vC(0x7fff), lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), vC(16));
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, vC(0x0040));
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, vI16Ty, sel);
  };
  auto storageRoundVec = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    return widenVec(narrowVec(v, dt), dt);
  };
  auto widenScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::ExtFOp>(loc, f32Ty, v);
    mlir::Value u32 = b.create<mlir::arith::ExtUIOp>(loc, i32Ty, v);
    mlir::Value sh = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    return b.create<mlir::arith::BitcastOp>(loc, f32Ty, b.create<mlir::arith::ShLIOp>(loc, u32, sh));
  };
  auto narrowScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    if (dt == DataType::HALF) return b.create<mlir::arith::TruncFOp>(loc, f16Ty, v);
    mlir::Value bits = b.create<mlir::arith::BitcastOp>(loc, i32Ty, v);
    mlir::Value cAbsMask = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fffffff, 32);
    mlir::Value cInf = b.create<mlir::arith::ConstantIntOp>(loc, 0x7f800000, 32);
    mlir::Value c16 = b.create<mlir::arith::ConstantIntOp>(loc, 16, 32);
    mlir::Value c1 = b.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
    mlir::Value cBiasBase = b.create<mlir::arith::ConstantIntOp>(loc, 0x7fff, 32);
    mlir::Value cQnanBit = b.create<mlir::arith::ConstantIntOp>(loc, 0x0040, 32);
    mlir::Value absBits = b.create<mlir::arith::AndIOp>(loc, bits, cAbsMask);
    mlir::Value isNan = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ugt, absBits, cInf);
    mlir::Value shifted = b.create<mlir::arith::ShRUIOp>(loc, bits, c16);
    mlir::Value lsb = b.create<mlir::arith::AndIOp>(loc, shifted, c1);
    mlir::Value bias = b.create<mlir::arith::AddIOp>(loc, cBiasBase, lsb);
    mlir::Value rounded = b.create<mlir::arith::ShRUIOp>(loc, b.create<mlir::arith::AddIOp>(loc, bits, bias), c16);
    mlir::Value qnan = b.create<mlir::arith::OrIOp>(loc, shifted, cQnanBit);
    mlir::Value sel = b.create<mlir::arith::SelectOp>(loc, isNan, qnan, rounded);
    return b.create<mlir::arith::TruncIOp>(loc, i16Ty, sel);
  };
  auto storageRoundScalar = [&](mlir::Value v, DataType dt) -> mlir::Value {
    if (dt == DataType::FLOAT32 || dt == DataType::DOUBLE) return v;
    return widenScalar(narrowScalar(v, dt), dt);
  };
  auto clampScalar = [&](mlir::Value x, mlir::Value lo, mlir::Value hi) -> mlir::Value {
    mlir::Value ltLo = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
    mlir::Value s1 = b.create<mlir::arith::SelectOp>(loc, ltLo, lo, x);
    mlir::Value gtHi = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
    return b.create<mlir::arith::SelectOp>(loc, gtHi, hi, s1);
  };

  const std::string kName = kernelPrefix + "_s0_direct_chain";
  mlir::ModuleOp module = mlir::ModuleOp::create(loc);
  module->setAttr("sd.triton_cpu_direct", b.getUnitAttr());
  b.setInsertionPointToEnd(module.getBody());

  mlir::func::FuncOp tanhFn;
  mlir::func::FuncOp expFn;
  mlir::func::FuncOp log1pFn;
  mlir::func::FuncOp sinFn;
  mlir::func::FuncOp cosFn;
  mlir::func::FuncOp powFn;
  if (spec.needsTanh) {
    tanhFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "tanh" : "sd_tanhf",
                                          b.getFunctionType({compScalarTy}, {compScalarTy}));
    tanhFn.setPrivate();
  }
  if (spec.needsExp) {
    expFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "exp" : "sd_expf",
                                         b.getFunctionType({compScalarTy}, {compScalarTy}));
    expFn.setPrivate();
  }
  if (spec.needsLog1p) {
    log1pFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "log1p" : "log1pf",
                                           b.getFunctionType({compScalarTy}, {compScalarTy}));
    log1pFn.setPrivate();
  }
  if (spec.needsSin) {
    sinFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "sin" : "sinf",
                                         b.getFunctionType({compScalarTy}, {compScalarTy}));
    sinFn.setPrivate();
  }
  if (spec.needsCos) {
    cosFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "cos" : "cosf",
                                         b.getFunctionType({compScalarTy}, {compScalarTy}));
    cosFn.setPrivate();
  }
  if (spec.needsPow) {
    powFn = b.create<mlir::func::FuncOp>(loc, isF64 ? "pow" : "powf",
                                         b.getFunctionType({compScalarTy, compScalarTy}, {compScalarTy}));
    powFn.setPrivate();
  }

  const bool canVectorizeChain = !spec.hasTranscendental || (!isF64 && !spec.needsLog1p);

  auto fnType = b.getFunctionType({ptrTy, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, {});
  auto func = b.create<mlir::func::FuncOp>(loc, kName, fnType);
  func.setPublic();
  mlir::Block* entry = func.addEntryBlock();
  b.setInsertionPointToStart(entry);

  mlir::Value argTable = entry->getArgument(0);
  mlir::Value pidX32 = entry->getArgument(2);
  auto loadTablePtr = [&](int argIdx) -> mlir::Value {
    mlir::Value slotPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, i64Ty, argTable, mlir::ValueRange{cI64(argIdx)});
    mlir::Value addr = b.create<mlir::LLVM::LoadOp>(loc, i64Ty, slotPtr, /*alignment=*/8);
    return b.create<mlir::LLVM::IntToPtrOp>(loc, ptrTy, addr);
  };

  const size_t numInputs = kernel.inputs.size();
  const size_t numOutputs = kernel.outputs.size();
  std::vector<mlir::Value> ptrIn(numInputs);
  std::vector<mlir::Value> hoistedScalars(numInputs);
  std::vector<mlir::Value> hoistedVecs(numInputs);
  std::vector<mlir::Value> hoistedScalarIsTwo(numInputs);
  mlir::Value cTwoScalar = spec.needsPow ? cFloatScalar(2.0) : mlir::Value();
  for (size_t k = 0; k < numInputs; ++k) {
    ptrIn[k] = loadTablePtr(static_cast<int>(k));
    if (spec.inputKinds[k] == CpuDirectChainInputKind::SCALAR) {
      mlir::Value rawS = b.create<mlir::LLVM::LoadOp>(loc, storageElemTy(spec.inputTypes[k]), ptrIn[k], /*alignment=*/1);
      hoistedScalars[k] = widenScalar(rawS, spec.inputTypes[k]);
      if (canVectorizeChain) {
        hoistedVecs[k] = b.create<mlir::vector::BroadcastOp>(loc, vCompTy, hoistedScalars[k]);
      }
      if (spec.needsPow) {
        hoistedScalarIsTwo[k] =
            b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OEQ, hoistedScalars[k], cTwoScalar);
      }
    }
  }
  std::vector<mlir::Value> ptrOut(numOutputs);
  for (size_t o = 0; o < numOutputs; ++o) {
    ptrOut[o] = loadTablePtr(static_cast<int>(numInputs + o));
  }

  mlir::Value cZero = (spec.hasTranscendental || spec.needsZero) ? cFloatScalar(0.0) : mlir::Value();
  mlir::Value cOne = spec.hasTranscendental ? cFloatScalar(1.0) : mlir::Value();
  mlir::Value cNeg88 = spec.hasTranscendental ? cFloatScalar(-88.0) : mlir::Value();
  mlir::Value cPos88 = spec.hasTranscendental ? cFloatScalar(88.0) : mlir::Value();

  auto emitScalarBody = [&](mlir::Value elemOff, const std::vector<mlir::Value>& rowScalars) {
    std::vector<mlir::Value> cachedTensor(numInputs);
    std::vector<mlir::Value> stepVals(spec.steps.size());
    auto getScalarOpnd = [&](const CpuDirectChainOperand& opnd) -> mlir::Value {
      switch (opnd.kind) {
        case CpuDirectChainOperandKind::KERNEL_TENSOR: {
          const size_t k = static_cast<size_t>(opnd.index);
          if (!cachedTensor[k]) {
            mlir::Value p = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, storageElemTy(spec.inputTypes[k]), ptrIn[k],
                                                        mlir::ValueRange{elemOff});
            cachedTensor[k] = widenScalar(
                b.create<mlir::LLVM::LoadOp>(loc, storageElemTy(spec.inputTypes[k]), p, /*alignment=*/1),
                spec.inputTypes[k]);
          }
          return cachedTensor[k];
        }
        case CpuDirectChainOperandKind::KERNEL_SCALAR:
          return hoistedScalars[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::KERNEL_ROW_BROADCAST:
          return rowScalars[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::CONST:
          return cFloatScalar(opnd.constant);
        case CpuDirectChainOperandKind::INTERNAL:
          return stepVals[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::NONE:
          break;
      }
      return mlir::Value();
    };

    for (size_t s = 0; s < spec.steps.size(); ++s) {
      const CpuDirectChainStep& st = spec.steps[s];
      mlir::Value a = getScalarOpnd(st.arg0);
      mlir::Value rhs = (st.arg1.kind != CpuDirectChainOperandKind::NONE) ? getScalarOpnd(st.arg1) : mlir::Value();
      mlir::Value res;
      switch (st.op) {
        case CpuDirectElemwiseOp::ADD:
          res = b.create<mlir::arith::AddFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::SUB:
          res = b.create<mlir::arith::SubFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::MUL:
          res = b.create<mlir::arith::MulFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::DIV:
          res = b.create<mlir::arith::DivFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::SQRT:
          res = b.create<mlir::math::SqrtOp>(loc, a);
          break;
        case CpuDirectElemwiseOp::CAST:
          res = a;
          break;
        case CpuDirectElemwiseOp::SIN:
          res = b.create<mlir::func::CallOp>(loc, sinFn, mlir::ValueRange{a}).getResult(0);
          break;
        case CpuDirectElemwiseOp::COS:
          res = b.create<mlir::func::CallOp>(loc, cosFn, mlir::ValueRange{a}).getResult(0);
          break;
        case CpuDirectElemwiseOp::SQUARE:
          res = b.create<mlir::arith::MulFOp>(loc, a, a);
          break;
        case CpuDirectElemwiseOp::POW:
          if (st.arg1.kind == CpuDirectChainOperandKind::KERNEL_SCALAR &&
              hoistedScalarIsTwo[static_cast<size_t>(st.arg1.index)]) {
            auto ifSq = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{compScalarTy},
                                                  hoistedScalarIsTwo[static_cast<size_t>(st.arg1.index)],
                                                  /*withElseRegion=*/true);
            b.setInsertionPointToStart(ifSq.thenBlock());
            b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{b.create<mlir::arith::MulFOp>(loc, a, a)});
            b.setInsertionPointToStart(ifSq.elseBlock());
            b.create<mlir::scf::YieldOp>(
                loc, mlir::ValueRange{b.create<mlir::func::CallOp>(loc, powFn, mlir::ValueRange{a, rhs}).getResult(0)});
            b.setInsertionPointAfter(ifSq);
            res = ifSq.getResult(0);
          } else {
            res = b.create<mlir::func::CallOp>(loc, powFn, mlir::ValueRange{a, rhs}).getResult(0);
          }
          break;
        case CpuDirectElemwiseOp::LEAKYRELU: {
          mlir::Value alphaS = storageRoundScalar(rhs, st.outType);
          mlir::Value ltZero = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, a, cZero);
          mlir::Value negBranch = b.create<mlir::arith::MulFOp>(loc, alphaS, a);
          res = b.create<mlir::arith::SelectOp>(loc, ltZero, negBranch, a);
          break;
        }
        case CpuDirectElemwiseOp::TANH:
          res = b.create<mlir::func::CallOp>(loc, tanhFn, mlir::ValueRange{a}).getResult(0);
          break;
        case CpuDirectElemwiseOp::EXP: {
          mlir::Value clamped = clampScalar(a, cNeg88, cPos88);
          res = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
          if (st.outType == DataType::HALF) {
            mlir::Value cHalfMax = cFloatScalar(math::kernel::kHalfMax);
            mlir::Value gtMax = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, res, cHalfMax);
            res = b.create<mlir::arith::SelectOp>(loc, gtMax, cHalfMax, res);
          }
          break;
        }
        case CpuDirectElemwiseOp::SIGMOID: {
          mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, a);
          mlir::Value clamped = clampScalar(negX, cNeg88, cPos88);
          mlir::Value e = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
          mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, cOne, e);
          res = b.create<mlir::arith::DivFOp>(loc, cOne, denom);
          break;
        }
        case CpuDirectElemwiseOp::SWISH_MUL: {
          mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, a);
          mlir::Value clamped = clampScalar(negX, cNeg88, cPos88);
          mlir::Value e = b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0);
          mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, cOne, e);
          mlir::Value sig = b.create<mlir::arith::DivFOp>(loc, cOne, denom);
          mlir::Value silu = storageRoundScalar(b.create<mlir::arith::MulFOp>(loc, a, sig), st.outType);
          res = b.create<mlir::arith::MulFOp>(loc, silu, rhs);
          break;
        }
        case CpuDirectElemwiseOp::SOFTPLUS: {
          mlir::Value isNeg = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, a, cZero);
          mlir::Value absX = b.create<mlir::arith::SelectOp>(loc, isNeg, b.create<mlir::arith::NegFOp>(loc, a), a);
          mlir::Value isPos = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, a, cZero);
          mlir::Value maxVal = b.create<mlir::arith::SelectOp>(loc, isPos, a, cZero);
          mlir::Value clamped = clampScalar(b.create<mlir::arith::NegFOp>(loc, absX), cNeg88, cPos88);
          mlir::Value expVal = storageRoundScalar(
              b.create<mlir::func::CallOp>(loc, expFn, mlir::ValueRange{clamped}).getResult(0), st.outType);
          mlir::Value tail = storageRoundScalar(
              b.create<mlir::func::CallOp>(loc, log1pFn, mlir::ValueRange{expVal}).getResult(0), st.outType);
          res = b.create<mlir::arith::AddFOp>(loc, maxVal, tail);
          break;
        }
        case CpuDirectElemwiseOp::GELU_TANH_MUL:
          res = a;
          break;
      }
      if (st.kernelOutIdx >= 0) {
        const size_t oi = static_cast<size_t>(st.kernelOutIdx);
        mlir::Value dPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, storageElemTy(spec.outputTypes[oi]), ptrOut[oi],
                                                       mlir::ValueRange{elemOff});
        b.create<mlir::LLVM::StoreOp>(loc, narrowScalar(res, spec.outputTypes[oi]), dPtr, /*alignment=*/1);
      }
      stepVals[s] = storageRoundScalar(res, st.outType);
    }
  };

  mlir::Value vZero = (canVectorizeChain && (spec.hasTranscendental || spec.needsZero)) ? cFloatVec(0.0) : mlir::Value();
  mlir::Value vOne = (canVectorizeChain && spec.hasTranscendental) ? cFloatVec(1.0) : mlir::Value();
  mlir::Value vNeg88 = (canVectorizeChain && spec.hasTranscendental) ? cFloatVec(-88.0) : mlir::Value();
  mlir::Value vPos88 = (canVectorizeChain && spec.hasTranscendental) ? cFloatVec(88.0) : mlir::Value();
  auto clampVec = [&](mlir::Value x, mlir::Value lo, mlir::Value hi) -> mlir::Value {
    mlir::Value ltLo = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, x, lo);
    mlir::Value s1 = b.create<mlir::arith::SelectOp>(loc, ltLo, lo, x);
    mlir::Value gtHi = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, x, hi);
    return b.create<mlir::arith::SelectOp>(loc, gtHi, hi, s1);
  };

  auto emitVecBody = [&](mlir::Value iV, const std::vector<mlir::Value>& rowVecs) {
    std::vector<mlir::Value> cachedVec(numInputs);
    std::vector<mlir::Value> stepVecVals(spec.steps.size());
    auto getVecOpnd = [&](const CpuDirectChainOperand& opnd) -> mlir::Value {
      switch (opnd.kind) {
        case CpuDirectChainOperandKind::KERNEL_TENSOR: {
          const size_t k = static_cast<size_t>(opnd.index);
          if (!cachedVec[k]) {
            mlir::Value p = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, storageElemTy(spec.inputTypes[k]), ptrIn[k],
                                                        mlir::ValueRange{iV});
            cachedVec[k] = widenVec(
                b.create<mlir::LLVM::LoadOp>(loc, storageVecTy(spec.inputTypes[k]), p, /*alignment=*/1),
                spec.inputTypes[k]);
          }
          return cachedVec[k];
        }
        case CpuDirectChainOperandKind::KERNEL_SCALAR:
          return hoistedVecs[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::KERNEL_ROW_BROADCAST:
          return rowVecs[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::CONST:
          return cFloatVec(opnd.constant);
        case CpuDirectChainOperandKind::INTERNAL:
          return stepVecVals[static_cast<size_t>(opnd.index)];
        case CpuDirectChainOperandKind::NONE:
          break;
      }
      return mlir::Value();
    };
    auto applyUnaryLibmVec = [&](mlir::func::FuncOp fn, mlir::Value xVec) -> mlir::Value {
      mlir::Value acc = b.create<mlir::LLVM::UndefOp>(loc, vCompTy);
      for (int64_t lane = 0; lane < vecW; ++lane) {
        mlir::Value elem = b.create<mlir::vector::ExtractOp>(loc, xVec, llvm::ArrayRef<int64_t>{lane}).getResult();
        mlir::Value called = b.create<mlir::func::CallOp>(loc, fn, mlir::ValueRange{elem}).getResult(0);
        acc = b.create<mlir::vector::InsertOp>(loc, called, acc, llvm::ArrayRef<int64_t>{lane});
      }
      return acc;
    };
    auto applyBinaryLibmVec = [&](mlir::func::FuncOp fn, mlir::Value aVec, mlir::Value bVec) -> mlir::Value {
      mlir::Value acc = b.create<mlir::LLVM::UndefOp>(loc, vCompTy);
      for (int64_t lane = 0; lane < vecW; ++lane) {
        mlir::Value ea = b.create<mlir::vector::ExtractOp>(loc, aVec, llvm::ArrayRef<int64_t>{lane}).getResult();
        mlir::Value eb = b.create<mlir::vector::ExtractOp>(loc, bVec, llvm::ArrayRef<int64_t>{lane}).getResult();
        mlir::Value called = b.create<mlir::func::CallOp>(loc, fn, mlir::ValueRange{ea, eb}).getResult(0);
        acc = b.create<mlir::vector::InsertOp>(loc, called, acc, llvm::ArrayRef<int64_t>{lane});
      }
      return acc;
    };
    MlirVectorF32CompositionLane vecMath{b, loc, vF32Ty, vI32Ty};
    for (size_t s = 0; s < spec.steps.size(); ++s) {
      const CpuDirectChainStep& st = spec.steps[s];
      mlir::Value a = getVecOpnd(st.arg0);
      mlir::Value rhs = (st.arg1.kind != CpuDirectChainOperandKind::NONE) ? getVecOpnd(st.arg1) : mlir::Value();
      mlir::Value res;
      switch (st.op) {
        case CpuDirectElemwiseOp::ADD:
          res = b.create<mlir::arith::AddFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::SUB:
          res = b.create<mlir::arith::SubFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::MUL:
          res = b.create<mlir::arith::MulFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::DIV:
          res = b.create<mlir::arith::DivFOp>(loc, a, rhs);
          break;
        case CpuDirectElemwiseOp::SQRT:
          res = b.create<mlir::math::SqrtOp>(loc, a);
          break;
        case CpuDirectElemwiseOp::CAST:
          res = a;
          break;
        case CpuDirectElemwiseOp::SIN:
          res = applyUnaryLibmVec(sinFn, a);
          break;
        case CpuDirectElemwiseOp::COS:
          res = applyUnaryLibmVec(cosFn, a);
          break;
        case CpuDirectElemwiseOp::SQUARE:
          res = b.create<mlir::arith::MulFOp>(loc, a, a);
          break;
        case CpuDirectElemwiseOp::POW:
          if (st.arg1.kind == CpuDirectChainOperandKind::KERNEL_SCALAR &&
              hoistedScalarIsTwo[static_cast<size_t>(st.arg1.index)]) {
            auto ifSq = b.create<mlir::scf::IfOp>(loc, mlir::TypeRange{vCompTy},
                                                  hoistedScalarIsTwo[static_cast<size_t>(st.arg1.index)],
                                                  /*withElseRegion=*/true);
            b.setInsertionPointToStart(ifSq.thenBlock());
            b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{b.create<mlir::arith::MulFOp>(loc, a, a)});
            b.setInsertionPointToStart(ifSq.elseBlock());
            b.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{applyBinaryLibmVec(powFn, a, rhs)});
            b.setInsertionPointAfter(ifSq);
            res = ifSq.getResult(0);
          } else {
            res = applyBinaryLibmVec(powFn, a, rhs);
          }
          break;
        case CpuDirectElemwiseOp::LEAKYRELU: {
          mlir::Value alphaV = storageRoundVec(rhs, st.outType);
          mlir::Value ltZero = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, a, vZero);
          mlir::Value negBranch = b.create<mlir::arith::MulFOp>(loc, alphaV, a);
          res = b.create<mlir::arith::SelectOp>(loc, ltZero, negBranch, a);
          break;
        }
        case CpuDirectElemwiseOp::TANH:
          res = math::kernel::composeTanhF32(vecMath, a);
          break;
        case CpuDirectElemwiseOp::EXP: {
          mlir::Value clamped = clampVec(a, vNeg88, vPos88);
          res = math::kernel::composeExpF32(vecMath, clamped);
          if (st.outType == DataType::HALF) {
            mlir::Value vHalfMax = cFloatVec(math::kernel::kHalfMax);
            mlir::Value gtMax = b.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, res, vHalfMax);
            res = b.create<mlir::arith::SelectOp>(loc, gtMax, vHalfMax, res);
          }
          break;
        }
        case CpuDirectElemwiseOp::SIGMOID: {
          mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, a);
          mlir::Value clamped = clampVec(negX, vNeg88, vPos88);
          mlir::Value e = math::kernel::composeExpF32(vecMath, clamped);
          mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, vOne, e);
          res = b.create<mlir::arith::DivFOp>(loc, vOne, denom);
          break;
        }
        case CpuDirectElemwiseOp::SWISH_MUL: {
          mlir::Value negX = b.create<mlir::arith::NegFOp>(loc, a);
          mlir::Value clamped = clampVec(negX, vNeg88, vPos88);
          mlir::Value e = math::kernel::composeExpF32(vecMath, clamped);
          mlir::Value denom = b.create<mlir::arith::AddFOp>(loc, vOne, e);
          mlir::Value sig = b.create<mlir::arith::DivFOp>(loc, vOne, denom);
          mlir::Value silu = storageRoundVec(b.create<mlir::arith::MulFOp>(loc, a, sig), st.outType);
          res = b.create<mlir::arith::MulFOp>(loc, silu, rhs);
          break;
        }
        default:
          res = a;
          break;
      }
      if (st.kernelOutIdx >= 0) {
        const size_t oi = static_cast<size_t>(st.kernelOutIdx);
        mlir::Value dPtr = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, storageElemTy(spec.outputTypes[oi]), ptrOut[oi],
                                                       mlir::ValueRange{iV});
        b.create<mlir::LLVM::StoreOp>(loc, narrowVec(res, spec.outputTypes[oi]), dPtr, /*alignment=*/1);
      }
      stepVecVals[s] = storageRoundVec(res, st.outType);
    }
  };

  if (spec.hasRowBroadcast) {
    mlir::Value totalI64 = entry->getArgument(1);
    mlir::Value gridX32 = entry->getArgument(5);
    mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
    mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
    mlir::Value rowsIdx = cIdx(spec.outerRows);
    mlir::Value gridIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), gridX32);
    mlir::Value rowStart = b.create<mlir::arith::DivUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, rowsIdx), gridIdx);
    mlir::Value rowEnd = b.create<mlir::arith::DivUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, rowsIdx), gridIdx);
    mlir::Value innerI64 = b.create<mlir::arith::DivUIOp>(loc, totalI64, cI64(spec.outerRows));
    mlir::Value innerIdx = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), innerI64);
    mlir::Value innerVecEndIdx = b.create<mlir::arith::MulIOp>(
        loc, b.create<mlir::arith::DivUIOp>(loc, innerIdx, cIdx(vecW)), cIdx(vecW));
    auto loopRow = b.create<mlir::scf::ForOp>(loc, rowStart, rowEnd, cIdx(1));
    b.setInsertionPointToStart(loopRow.getBody());
    mlir::Value rowIdx = loopRow.getInductionVar();
    mlir::Value rowI64 = idxToI64(rowIdx);
    mlir::Value rowBaseI64 = b.create<mlir::arith::MulIOp>(loc, rowI64, innerI64);
    std::vector<mlir::Value> rowScalars(numInputs);
    std::vector<mlir::Value> rowVecs(numInputs);
    for (size_t k = 0; k < numInputs; ++k) {
      if (spec.inputKinds[k] == CpuDirectChainInputKind::ROW_BROADCAST) {
        mlir::Value pRow = b.create<mlir::LLVM::GEPOp>(loc, ptrTy, storageElemTy(spec.inputTypes[k]), ptrIn[k],
                                                       mlir::ValueRange{rowI64});
        mlir::Value rawR = b.create<mlir::LLVM::LoadOp>(loc, storageElemTy(spec.inputTypes[k]), pRow, /*alignment=*/1);
        rowScalars[k] = widenScalar(rawR, spec.inputTypes[k]);
        if (canVectorizeChain) {
          rowVecs[k] = b.create<mlir::vector::BroadcastOp>(loc, vCompTy, rowScalars[k]);
        }
      }
    }
    if (!canVectorizeChain) {
      auto loopCol = b.create<mlir::scf::ForOp>(loc, cIdx(0), innerIdx, cIdx(1));
      b.setInsertionPointToStart(loopCol.getBody());
      mlir::Value elemOff = b.create<mlir::arith::AddIOp>(loc, rowBaseI64, idxToI64(loopCol.getInductionVar()));
      emitScalarBody(elemOff, rowScalars);
      b.setInsertionPointAfter(loopCol);
    } else {
      auto loopV = b.create<mlir::scf::ForOp>(loc, cIdx(0), innerVecEndIdx, cIdx(vecW));
      b.setInsertionPointToStart(loopV.getBody());
      mlir::Value elemOff = b.create<mlir::arith::AddIOp>(loc, rowBaseI64, idxToI64(loopV.getInductionVar()));
      emitVecBody(elemOff, rowVecs);
      b.setInsertionPointAfter(loopV);

      auto loopTail = b.create<mlir::scf::ForOp>(loc, innerVecEndIdx, innerIdx, cIdx(1));
      b.setInsertionPointToStart(loopTail.getBody());
      mlir::Value elemOffTail = b.create<mlir::arith::AddIOp>(loc, rowBaseI64, idxToI64(loopTail.getInductionVar()));
      emitScalarBody(elemOffTail, rowScalars);
      b.setInsertionPointAfter(loopTail);
    }
    b.setInsertionPointAfter(loopRow);
  } else {
    const int64_t chunkAlign = spec.hasTranscendental ? 16 : vecW;
    mlir::Value totalI64 = entry->getArgument(1);
    mlir::Value gridX32 = entry->getArgument(5);
    mlir::Value pidIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), pidX32);
    mlir::Value nextPidIdx = b.create<mlir::arith::AddIOp>(loc, pidIdx, cIdx(1));
    mlir::Value gridIdx = b.create<mlir::arith::IndexCastUIOp>(loc, b.getIndexType(), gridX32);
    mlir::Value totalIdx = b.create<mlir::arith::IndexCastOp>(loc, b.getIndexType(), totalI64);
    mlir::Value totalBlocksIdx = b.create<mlir::arith::DivUIOp>(
        loc, b.create<mlir::arith::AddIOp>(loc, totalIdx, cIdx(chunkAlign - 1)), cIdx(chunkAlign));
    mlir::Value blkStart = b.create<mlir::arith::DivUIOp>(
        loc, b.create<mlir::arith::MulIOp>(loc, pidIdx, totalBlocksIdx), gridIdx);
    mlir::Value blkEnd = b.create<mlir::arith::DivUIOp>(
        loc, b.create<mlir::arith::MulIOp>(loc, nextPidIdx, totalBlocksIdx), gridIdx);
    mlir::Value startIdx =
        b.create<mlir::arith::MinUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blkStart, cIdx(chunkAlign)), totalIdx);
    mlir::Value endIdx =
        b.create<mlir::arith::MinUIOp>(loc, b.create<mlir::arith::MulIOp>(loc, blkEnd, cIdx(chunkAlign)), totalIdx);
    const std::vector<mlir::Value> emptyRowScalars;
    const std::vector<mlir::Value> emptyRowVecs;
    if (!canVectorizeChain) {
      auto loopS = b.create<mlir::scf::ForOp>(loc, startIdx, endIdx, cIdx(1));
      b.setInsertionPointToStart(loopS.getBody());
      emitScalarBody(idxToI64(loopS.getInductionVar()), emptyRowScalars);
      b.setInsertionPointAfter(loopS);
    } else {
      mlir::Value lenIdx = b.create<mlir::arith::SubIOp>(loc, endIdx, startIdx);
      mlir::Value nV =
          b.create<mlir::arith::MulIOp>(loc, b.create<mlir::arith::DivUIOp>(loc, lenIdx, cIdx(vecW)), cIdx(vecW));
      mlir::Value endV = b.create<mlir::arith::AddIOp>(loc, startIdx, nV);

      auto loopV = b.create<mlir::scf::ForOp>(loc, startIdx, endV, cIdx(vecW));
      b.setInsertionPointToStart(loopV.getBody());
      emitVecBody(idxToI64(loopV.getInductionVar()), emptyRowVecs);
      b.setInsertionPointAfter(loopV);

      auto loopTail = b.create<mlir::scf::ForOp>(loc, endV, endIdx, cIdx(1));
      b.setInsertionPointToStart(loopTail.getBody());
      emitScalarBody(idxToI64(loopTail.getInductionVar()), emptyRowScalars);
      b.setInsertionPointAfter(loopTail);
    }
  }

  b.create<mlir::func::ReturnOp>(loc);

  TritonIRModule out{};
  out.mlirModule = new mlir::ModuleOp(module);
  out.mlirContext = context;
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = 1;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = 1;
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  if (spec.hasRowBroadcast && spec.outerRows > 0) {
    out.cpuDynamicShapeMode = 2;
    out.cpuDynamicStaticOuterRows = spec.outerRows;
  } else {
    out.cpuDynamicShapeMode = 1;
  }
  out.cpuDynamicGridPolicy = spec.hasTranscendental ? 1 : 2;
  return out;
}

#ifdef SD_CUDA

// Direct PTX emitters for NVIDIA CUDA contiguous cast, elementwise MAP ops,
// and fused elementwise chains. Preserves exact IEEE-754 non-contracted (.rn)
// rounding and bit-exact libdevice transcendentals via PtxLibmModule while
// choosing SM-saturating grid/block geometry and 128-bit/64-bit vectorized
// loads/stores with runtime 16-byte pointer alignment guards.

std::string ptxHexF32(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0f%08x", u);
  return std::string(buf);
}

std::string ptxHexF64(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0d%016llx", static_cast<unsigned long long>(u));
  return std::string(buf);
}

int cudaDirectElemBytes(DataType dt) {
  if (dt == DataType::DOUBLE) return 8;
  if (dt == DataType::FLOAT32) return 4;
  return 2;
}

bool isPowerOfTwoPositive(int64_t v, int& shiftOut) {
  if (v <= 0 || (v & (v - 1)) != 0) return false;
  int s = 0;
  while ((int64_t{1} << s) < v) ++s;
  shiftOut = s;
  return true;
}

void chooseCudaElemwiseLaunch(int64_t totalElems, int vecW, int& blockXOut, int64_t& gridXOut) {
  const int64_t workItems = (totalElems + vecW - 1) / vecW;
  if (workItems <= 128) {
    blockXOut = static_cast<int>(((workItems + 31) / 32) * 32);
    if (blockXOut < 32) blockXOut = 32;
    gridXOut = 1;
  } else if (workItems <= 6144) {
    blockXOut = 32;
    gridXOut = (workItems + 31) / 32;
  } else if (workItems <= 16384) {
    blockXOut = 64;
    gridXOut = (workItems + 63) / 64;
  } else {
    blockXOut = 128;
    gridXOut = (workItems + 127) / 128;
  }
}

void emitPtxElemLoadScalar(std::ostringstream& os, DataType dt, bool isF64,
                           const char* dstReg, const char* addrReg) {
  if (isF64) {
    os << "  ld.global.nc.f64 " << dstReg << ", [" << addrReg << "];\n";
  } else {
    emitPtxLoadGlobalToF32(os, dt, dstReg, addrReg, 0);
  }
}

void emitPtxElemStoreScalar(std::ostringstream& os, DataType dt, bool isF64,
                            const char* addrReg, const char* srcReg) {
  if (isF64) {
    os << "  st.global.f64 [" << addrReg << "], " << srcReg << ";\n";
  } else {
    emitPtxStoreGlobalFromF32(os, dt, addrReg, srcReg);
  }
}

void emitPtxElemLoadVec4F32(std::ostringstream& os, DataType dt, const char* addrReg,
                            const char* f0, const char* f1, const char* f2, const char* f3) {
  if (dt == DataType::FLOAT32) {
    os << "  ld.global.nc.v4.f32 {" << f0 << ", " << f1 << ", " << f2 << ", " << f3
       << "}, [" << addrReg << "];\n";
  } else {
    os << "  ld.global.nc.v2.u32 {%vu0, %vu1}, [" << addrReg << "];\n";
    emitPtxUnpack2ToF32(os, dt, "%vu0", f0, f1);
    emitPtxUnpack2ToF32(os, dt, "%vu1", f2, f3);
  }
}

void emitPtxElemStoreVec4F32(std::ostringstream& os, DataType dt, const char* addrReg,
                             const char* f0, const char* f1, const char* f2, const char* f3) {
  if (dt == DataType::FLOAT32) {
    os << "  st.global.v4.f32 [" << addrReg << "], {" << f0 << ", " << f1 << ", " << f2 << ", " << f3 << "};\n";
  } else {
    const char* cvt = (dt == DataType::HALF) ? "cvt.rn.f16.f32" : "cvt.rn.bf16.f32";
    os << "  " << cvt << " %h_lo, " << f0 << ";\n"
       << "  " << cvt << " %h_hi, " << f1 << ";\n"
       << "  mov.b32 %vu0, {%h_lo, %h_hi};\n"
       << "  " << cvt << " %h_lo, " << f2 << ";\n"
       << "  " << cvt << " %h_hi, " << f3 << ";\n"
       << "  mov.b32 %vu1, {%h_lo, %h_hi};\n"
       << "  st.global.v2.u32 [" << addrReg << "], {%vu0, %vu1};\n";
  }
}

void emitPtxStorageRoundVal(std::ostringstream& os, DataType dt, bool isF64, const char* reg) {
  if (isF64 || dt == DataType::FLOAT32) return;
  if (dt == DataType::HALF) {
    os << "  cvt.rn.f16.f32 %h_tmp, " << reg << ";\n"
       << "  cvt.f32.f16 " << reg << ", %h_tmp;\n";
  } else if (dt == DataType::BFLOAT16) {
    os << "  cvt.rn.bf16.f32 %h_tmp, " << reg << ";\n"
       << "  cvt.u32.u16 %r_bf, %h_tmp;\n"
       << "  shl.b32 %r_bf, %r_bf, 16;\n"
       << "  mov.b32 " << reg << ", %r_bf;\n";
  }
}

void emitPtxLibmUnaryCall(std::ostringstream& os, sd::kernelspec::ExprOp op, bool isF64,
                          const char* inReg, const char* outReg) {
  const PtxLibmFunction& fn = ptxLibmFunctionFor(op, isF64);
  const char* W = isF64 ? "f64" : "f32";
  os << "  {\n"
     << "  .param ." << W << " p0;\n"
     << "  .param ." << W << " rv;\n"
     << "  st.param." << W << " [p0], " << inReg << ";\n"
     << "  call.uni (rv), " << fn.symbol << ", (p0);\n"
     << "  ld.param." << W << " " << outReg << ", [rv];\n"
     << "  }\n";
}

void emitPtxClampNeg88Pos88(std::ostringstream& os, bool isF64, const char* inReg, const char* outReg) {
  const char* W = isF64 ? "f64" : "f32";
  const std::string neg88 = isF64 ? ptxHexF64(-88.0) : ptxHexF32(-88.0f);
  const std::string pos88 = isF64 ? ptxHexF64(88.0) : ptxHexF32(88.0f);
  os << "  setp.lt." << W << " %p_c, " << inReg << ", " << neg88 << ";\n"
     << "  selp." << W << " " << outReg << ", " << neg88 << ", " << inReg << ", %p_c;\n"
     << "  setp.gt." << W << " %p_c, " << outReg << ", " << pos88 << ";\n"
     << "  selp." << W << " " << outReg << ", " << pos88 << ", " << outReg << ", %p_c;\n";
}

struct CudaStridedTensorLayout {
  bool contiguous = true;
  bool isScalar = false;
  int nDims = 0;
  int64_t extents[4] = {1, 1, 1, 1};
  int64_t strides[4] = {1, 1, 1, 1};
};

bool extractCudaStridedLayout(const kernelspec::SlotOperand& opnd,
                              const std::vector<LongType>& space,
                              bool allowBroadcast,
                              CudaStridedTensorLayout& out) {
  out = CudaStridedTensorLayout{};
  if (opnd.shape.size() != opnd.strides.size() || opnd.shape.size() > space.size()) return false;
  int64_t opndElems = 1;
  for (LongType d : opnd.shape) {
    if (d <= 0) return false;
    opndElems *= d;
  }
  if (allowBroadcast && opndElems == 1) {
    out.contiguous = false;
    out.isScalar = true;
    out.nDims = 0;
    return true;
  }
  const size_t rank = space.size();
  const size_t pad = rank - opnd.shape.size();
  std::vector<int64_t> ext;
  std::vector<int64_t> str;
  ext.reserve(rank);
  str.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    if (space[i] <= 0) return false;
    if (space[i] == 1) continue;
    const LongType od = (i < pad) ? 1 : opnd.shape[i - pad];
    const LongType os = (i < pad) ? 0 : opnd.strides[i - pad];
    if (od == space[i]) {
      if (os < 0 || (!allowBroadcast && os == 0)) return false;
      ext.push_back(space[i]);
      str.push_back(os);
    } else if (allowBroadcast && od == 1) {
      ext.push_back(space[i]);
      str.push_back(0);
    } else {
      return false;
    }
  }
  // Merge adjacent dimensions whose strides form a contiguous inner block (including adjacent broadcasts).
  std::vector<int64_t> mExt;
  std::vector<int64_t> mStr;
  for (size_t i = 0; i < ext.size(); ++i) {
    if (!mExt.empty() && mStr.back() == ext[i] * str[i]) {
      mExt.back() *= ext[i];
      mStr.back() = str[i];
    } else {
      mExt.push_back(ext[i]);
      mStr.push_back(str[i]);
    }
  }
  if (mExt.empty()) {
    out.contiguous = true;
    out.isScalar = allowBroadcast;
    out.nDims = 0;
    return true;
  }
  if (mExt.size() == 1 && mStr[0] == 1) {
    out.contiguous = true;
    out.isScalar = false;
    out.nDims = 1;
    out.extents[0] = mExt[0];
    out.strides[0] = 1;
    return true;
  }
  if (mExt.size() > 4) return false;
  out.contiguous = false;
  out.isScalar = false;
  out.nDims = static_cast<int>(mExt.size());
  for (int i = 0; i < out.nDims; ++i) {
    out.extents[i] = mExt[static_cast<size_t>(i)];
    out.strides[i] = mStr[static_cast<size_t>(i)];
  }
  return true;
}

bool cudaLayoutCanVec4(const CudaStridedTensorLayout& layout) {
  if (layout.isScalar || layout.contiguous) return true;
  if (layout.nDims <= 0) return true;
  if (layout.strides[layout.nDims - 1] != 1) return false;
  if ((layout.extents[layout.nDims - 1] & 3) != 0) return false;
  for (int i = 0; i < layout.nDims - 1; ++i) {
    if ((layout.strides[i] & 3) != 0) return false;
  }
  return true;
}

void emitPtxLayoutAddr(std::ostringstream& os, const char* idxReg, const CudaStridedTensorLayout& layout,
                       const char* basePtrReg, int elemBytes, const char* dstPtrReg) {
  if (layout.isScalar) {
    os << "  mov.u64 " << dstPtrReg << ", " << basePtrReg << ";\n";
    return;
  }
  if (layout.contiguous || layout.nDims == 0) {
    os << "  mad.lo.u64 " << dstPtrReg << ", " << idxReg << ", " << elemBytes << ", " << basePtrReg << ";\n";
    return;
  }
  os << "  mov.u64 %rd_q, " << idxReg << ";\n"
     << "  mov.u64 %rd_off, 0;\n";
  for (int d = layout.nDims - 1; d >= 0; --d) {
    if (d > 0) {
      int shift = 0;
      if (isPowerOfTwoPositive(layout.extents[d], shift)) {
        os << "  and.b64 %rd_dc, %rd_q, " << (layout.extents[d] - 1) << ";\n"
           << "  shr.u64 %rd_q, %rd_q, " << shift << ";\n";
      } else {
        os << "  rem.u64 %rd_dc, %rd_q, " << layout.extents[d] << ";\n"
           << "  div.u64 %rd_q, %rd_q, " << layout.extents[d] << ";\n";
      }
    } else {
      os << "  mov.u64 %rd_dc, %rd_q;\n";
    }
    if (layout.strides[d] != 0) {
      os << "  mad.lo.u64 %rd_off, %rd_dc, " << layout.strides[d] << ", %rd_off;\n";
    }
  }
  os << "  mad.lo.u64 " << dstPtrReg << ", %rd_off, " << elemBytes << ", " << basePtrReg << ";\n";
}

void emitPtxElemwiseOp(std::ostringstream& os, CpuDirectElemwiseOp op, bool isF64, DataType outType,
                       DataType siluRoundType, const char* lhsReg, const char* rhsReg, const char* dstReg) {
  const char* W = isF64 ? "f64" : "f32";
  const char* t0 = isF64 ? "%d_t0" : "%f_t0";
  const char* t1 = isF64 ? "%d_t1" : "%f_t1";
  const char* t2 = isF64 ? "%d_t2" : "%f_t2";
  const char* cZero = isF64 ? "0d0000000000000000" : "0f00000000";
  const char* cOne = isF64 ? "0d3ff0000000000000" : "0f3f800000";
  switch (op) {
    case CpuDirectElemwiseOp::ADD:
      os << "  add.rn." << W << " " << dstReg << ", " << lhsReg << ", " << rhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::SUB:
      os << "  sub.rn." << W << " " << dstReg << ", " << lhsReg << ", " << rhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::MUL:
      os << "  mul.rn." << W << " " << dstReg << ", " << lhsReg << ", " << rhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::DIV:
      os << "  div.rn." << W << " " << dstReg << ", " << lhsReg << ", " << rhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::SQRT:
      os << "  sqrt.rn." << W << " " << dstReg << ", " << lhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::CAST:
      if (std::strcmp(dstReg, lhsReg) != 0) {
        os << "  mov." << W << " " << dstReg << ", " << lhsReg << ";\n";
      }
      break;
    case CpuDirectElemwiseOp::TANH:
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::TANH, isF64, lhsReg, dstReg);
      break;
    case CpuDirectElemwiseOp::EXP:
      emitPtxClampNeg88Pos88(os, isF64, lhsReg, t0);
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, isF64, t0, dstReg);
      if (!isF64 && outType == DataType::HALF) {
        os << "  setp.gt.f32 %p_c, " << dstReg << ", 0f477fe000;\n"
           << "  selp.f32 " << dstReg << ", 0f477fe000, " << dstReg << ", %p_c;\n";
      }
      break;
    case CpuDirectElemwiseOp::SIGMOID:
      os << "  neg." << W << " " << t0 << ", " << lhsReg << ";\n";
      emitPtxClampNeg88Pos88(os, isF64, t0, t0);
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, isF64, t0, t1);
      os << "  add.rn." << W << " " << t1 << ", " << cOne << ", " << t1 << ";\n"
         << "  div.rn." << W << " " << dstReg << ", " << cOne << ", " << t1 << ";\n";
      break;
    case CpuDirectElemwiseOp::SWISH_MUL:
      os << "  neg." << W << " " << t0 << ", " << lhsReg << ";\n";
      emitPtxClampNeg88Pos88(os, isF64, t0, t0);
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, isF64, t0, t1);
      os << "  add.rn." << W << " " << t1 << ", " << cOne << ", " << t1 << ";\n"
         << "  div.rn." << W << " " << t1 << ", " << cOne << ", " << t1 << ";\n"
         << "  mul.rn." << W << " " << t1 << ", " << lhsReg << ", " << t1 << ";\n";
      emitPtxStorageRoundVal(os, siluRoundType, isF64, t1);
      os << "  mul.rn." << W << " " << dstReg << ", " << t1 << ", " << rhsReg << ";\n";
      break;
    case CpuDirectElemwiseOp::GELU_TANH_MUL: {
      // Bit-exact match to KernelSpecRowsMO.cpp geluAndMulProduct(tanhApproximation=true):
      // inner = kSqrtTwoOverPi * (gate + ((kTanhGeluCubic * gate) * gate) * gate)
      // gelu = storageRound((0.5 * gate) * (1.0 + tanh(inner)))
      // out = gelu * up
      const std::string cHalf = isF64 ? "0d3fe0000000000000" : "0f3f000000";
      const std::string cCubic = isF64 ? ptxHexF64(sd::math::kernel::kTanhGeluCubic)
                                       : ptxHexF32(static_cast<float>(sd::math::kernel::kTanhGeluCubic));
      const std::string cSqrtTwoOverPi = isF64 ? ptxHexF64(sd::math::kernel::kSqrtTwoOverPi)
                                               : ptxHexF32(static_cast<float>(sd::math::kernel::kSqrtTwoOverPi));
      os << "  mul.rn." << W << " " << t0 << ", " << cCubic << ", " << lhsReg << ";\n"
         << "  mul.rn." << W << " " << t0 << ", " << t0 << ", " << lhsReg << ";\n"
         << "  mul.rn." << W << " " << t0 << ", " << t0 << ", " << lhsReg << ";\n"
         << "  add.rn." << W << " " << t0 << ", " << lhsReg << ", " << t0 << ";\n"
         << "  mul.rn." << W << " " << t0 << ", " << cSqrtTwoOverPi << ", " << t0 << ";\n";
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::TANH, isF64, t0, t1);
      os << "  add.rn." << W << " " << t1 << ", " << cOne << ", " << t1 << ";\n"
         << "  mul.rn." << W << " " << t0 << ", " << cHalf << ", " << lhsReg << ";\n"
         << "  mul.rn." << W << " " << t1 << ", " << t0 << ", " << t1 << ";\n";
      emitPtxStorageRoundVal(os, siluRoundType, isF64, t1);
      os << "  mul.rn." << W << " " << dstReg << ", " << t1 << ", " << rhsReg << ";\n";
      break;
    }
    case CpuDirectElemwiseOp::SOFTPLUS:
      os << "  setp.lt." << W << " %p_c, " << lhsReg << ", " << cZero << ";\n"
         << "  neg." << W << " " << t0 << ", " << lhsReg << ";\n"
         << "  selp." << W << " " << t0 << ", " << t0 << ", " << lhsReg << ", %p_c;\n"
         << "  setp.gt." << W << " %p_c, " << lhsReg << ", " << cZero << ";\n"
         << "  selp." << W << " " << t2 << ", " << lhsReg << ", " << cZero << ", %p_c;\n"
         << "  neg." << W << " " << t0 << ", " << t0 << ";\n";
      emitPtxClampNeg88Pos88(os, isF64, t0, t0);
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, isF64, t0, t1);
      emitPtxStorageRoundVal(os, outType, isF64, t1);
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::LOG1P, isF64, t1, t1);
      emitPtxStorageRoundVal(os, outType, isF64, t1);
      os << "  add.rn." << W << " " << dstReg << ", " << t2 << ", " << t1 << ";\n";
      break;
    case CpuDirectElemwiseOp::SIN:
    case CpuDirectElemwiseOp::COS:
    case CpuDirectElemwiseOp::SQUARE:
    case CpuDirectElemwiseOp::POW:
    case CpuDirectElemwiseOp::LEAKYRELU:
      break;
  }
}

struct CudaDirectCastSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  DataType srcType = DataType::UNKNOWN;
  DataType dstType = DataType::UNKNOWN;
  CudaStridedTensorLayout srcLayout;
  CudaStridedTensorLayout dstLayout;
  int64_t totalElems = 0;
  int vecW = 1;
  int blockX = 32;
  int64_t gridX = 1;
  bool useWideIndex = false;
};

bool planCudaDirectCastSingle(const kernelspec::RowDispatch& d,
                              const kernelspec::DispatchKernel& kernel,
                              const kernelspec::KernelStages& stages,
                              CudaDirectCastSpec& spec) {
  spec = CudaDirectCastSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::CAST || d.slot.opName != "cast" ||
      d.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
      d.castPairs.size() != 1 || d.castPairs[0].source != 0 || !d.runtimeState.empty()) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (d.slot.inputs.size() != 1 || d.slot.outputs.size() != 1 ||
      kernel.inputs.size() != 1 || kernel.outputs.size() != 1 || !kernel.runtimeStateSources.empty()) {
    return false;
  }
  const kernelspec::SlotOperand& srcOp = d.slot.inputs[0];
  const kernelspec::SlotOperand& dstOp = d.slot.outputs[0];
  if (kernel.inputs[0].id != srcOp.id || kernel.outputs[0].id != dstOp.id ||
      kernel.inputs[0].role == kernelspec::OperandRole::RUNTIME_STATE ||
      kernel.inputs[0].role == kernelspec::OperandRole::STATUS_RECORD) {
    return false;
  }
  if (srcOp.liveType != DataType::UNKNOWN || dstOp.liveType != DataType::UNKNOWN) return false;
  if (srcOp.shape != dstOp.shape) return false;

  CudaStridedTensorLayout srcLayout;
  CudaStridedTensorLayout dstLayout;
  const bool bothF = isContigPackedF_(srcOp.shape, srcOp.strides) && isContigPackedF_(dstOp.shape, dstOp.strides);
  if (bothF) {
    srcLayout.contiguous = true;
    dstLayout.contiguous = true;
  } else {
    if (!extractCudaStridedLayout(srcOp, dstOp.shape, false, srcLayout)) return false;
    if (!extractCudaStridedLayout(dstOp, dstOp.shape, false, dstLayout)) return false;
  }

  const DataType s = srcOp.type;
  const DataType t = dstOp.type;
  if ((s == DataType::BFLOAT16 || t == DataType::BFLOAT16) && smVersion < 80) return false;
  auto isF32Family = [](DataType dt) {
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };
  const bool okF32Family = isF32Family(s) && isF32Family(t);
  const bool okF64Pair =
      (s == DataType::DOUBLE && (t == DataType::FLOAT32 || t == DataType::DOUBLE)) ||
      (s == DataType::FLOAT32 && t == DataType::DOUBLE);
  if (!okF32Family && !okF64Pair) return false;

  int64_t total = 1;
  for (LongType dim : srcOp.shape) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  const bool isF64Mode = (s == DataType::DOUBLE || t == DataType::DOUBLE);
  const int vecW = (!isF64Mode && total >= 2048 && cudaLayoutCanVec4(srcLayout) && cudaLayoutCanVec4(dstLayout)) ? 4 : 1;
  int blockX = 32;
  int64_t gridX = 1;
  chooseCudaElemwiseLaunch(total, vecW, blockX, gridX);
  if (gridX < 1 || gridX > 2147483647LL) return false;

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.srcType = s;
  spec.dstType = t;
  spec.srcLayout = srcLayout;
  spec.dstLayout = dstLayout;
  spec.totalElems = total;
  spec.vecW = vecW;
  spec.blockX = blockX;
  spec.gridX = gridX;
  spec.useWideIndex = total > 2147483647LL;
  return true;
}

TritonIRModule emitCudaDirectCastPtx(const CudaDirectCastSpec& spec,
                                     const kernelspec::DispatchKernel& kernel,
                                     const kernelspec::KernelStages& stages,
                                     const std::vector<int>& memberSlots,
                                     const std::string& kernelPrefix) {
  const std::string kName = kernelPrefix + "_s0_ptx_cast";
  const int sB = cudaDirectElemBytes(spec.srcType);
  const int dB = cudaDirectElemBytes(spec.dstType);
  const bool isF64Mode = (spec.srcType == DataType::DOUBLE || spec.dstType == DataType::DOUBLE);

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << spec.blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_vec, %p_full;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %vu0, %vu1;\n"
     << "  .reg .u64 %rd_argTable, %rd_src, %rd_dst, %rd_idx, %rd_s, %rd_d, %rd_or, %rd_rem, %rd_q, %rd_dc, %rd_off;\n"
     << "  .reg .f32 %f0, %f1, %f2, %f3;\n";
  if (isF64Mode) {
    os << "  .reg .f64 %d0;\n";
  }
  os << "  ld.param.u64 %rd_argTable, [argTable];\n"
     << "  ld.global.u64 %rd_src, [%rd_argTable + 0];\n"
     << "  ld.global.u64 %rd_dst, [%rd_argTable + 8];\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << spec.blockX << ", %rd_idx;\n";

  auto emitScalarOne = [&](const char* idxReg) {
    emitPtxLayoutAddr(os, idxReg, spec.srcLayout, "%rd_src", sB, "%rd_s");
    emitPtxLayoutAddr(os, idxReg, spec.dstLayout, "%rd_dst", dB, "%rd_d");
    if (spec.srcType == spec.dstType) {
      if (sB == 2) {
        os << "  ld.global.nc.b16 %h_tmp, [%rd_s];\n"
           << "  st.global.b16 [%rd_d], %h_tmp;\n";
      } else if (sB == 4) {
        os << "  ld.global.nc.f32 %f0, [%rd_s];\n"
           << "  st.global.f32 [%rd_d], %f0;\n";
      } else {
        os << "  ld.global.nc.f64 %d0, [%rd_s];\n"
           << "  st.global.f64 [%rd_d], %d0;\n";
      }
    } else if (spec.srcType == DataType::DOUBLE) {
      os << "  ld.global.nc.f64 %d0, [%rd_s];\n"
         << "  cvt.rn.f32.f64 %f0, %d0;\n"
         << "  st.global.f32 [%rd_d], %f0;\n";
    } else if (spec.dstType == DataType::DOUBLE) {
      os << "  ld.global.nc.f32 %f0, [%rd_s];\n"
         << "  cvt.f64.f32 %d0, %f0;\n"
         << "  st.global.f64 [%rd_d], %d0;\n";
    } else {
      emitPtxLoadGlobalToF32(os, spec.srcType, "%f0", "%rd_s", 0);
      emitPtxStoreGlobalFromF32(os, spec.dstType, "%rd_d", "%f0");
    }
  };

  if (spec.vecW == 4) {
    os << "  shl.b64 %rd_idx, %rd_idx, 2;\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n"
       << "  add.u64 %rd_rem, %rd_idx, 4;\n"
       << "  setp.le.u64 %p_full, %rd_rem, " << spec.totalElems << ";\n"
       << "  or.b64 %rd_or, %rd_src, %rd_dst;\n"
       << "  and.b64 %rd_or, %rd_or, 15;\n"
       << "  setp.eq.u64 %p_vec, %rd_or, 0;\n"
       << "  and.pred %p_vec, %p_vec, %p_full;\n"
       << "  @!%p_vec bra SCALAR_LOOP;\n";
    emitPtxLayoutAddr(os, "%rd_idx", spec.srcLayout, "%rd_src", sB, "%rd_s");
    emitPtxLayoutAddr(os, "%rd_idx", spec.dstLayout, "%rd_dst", dB, "%rd_d");
    if (spec.srcType == spec.dstType) {
      if (sB == 2) {
        os << "  ld.global.nc.v2.u32 {%vu0, %vu1}, [%rd_s];\n"
           << "  st.global.v2.u32 [%rd_d], {%vu0, %vu1};\n";
      } else {
        os << "  ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_s];\n"
           << "  st.global.v4.f32 [%rd_d], {%f0, %f1, %f2, %f3};\n";
      }
    } else {
      emitPtxElemLoadVec4F32(os, spec.srcType, "%rd_s", "%f0", "%f1", "%f2", "%f3");
      emitPtxElemStoreVec4F32(os, spec.dstType, "%rd_d", "%f0", "%f1", "%f2", "%f3");
    }
    os << "  bra EXIT;\n"
       << "SCALAR_LOOP:\n"
       << "  min.u64 %rd_rem, %rd_rem, " << spec.totalElems << ";\n"
       << "SCALAR_ITER:\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, %rd_rem;\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarOne("%rd_idx");
    os << "  add.u64 %rd_idx, %rd_idx, 1;\n"
       << "  bra SCALAR_ITER;\n";
  } else {
    os << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarOne("%rd_idx");
  }
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

struct CudaSmallReduceMeanSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  DataType xType = DataType::UNKNOWN;
  DataType reduceOutType = DataType::UNKNOWN;
  DataType storeOutType = DataType::UNKNOWN;
  int xArgIndex = -1;
  int outArgIndex = -1;
  CudaStridedTensorLayout xOuterLayout;
  CudaStridedTensorLayout outLayout;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t xRedStepBytes = 0;
  int blockX = 256;
  int64_t gridX = 1;
  bool useWideIndex = false;
};

bool planCudaSmallReduceMeanCore(const kernelspec::RowDispatch& d,
                                 const kernelspec::SlotOperand& finalOut,
                                 const kernelspec::DispatchKernel& kernel,
                                 const kernelspec::KernelStages& stages,
                                 int dataArgIdx,
                                 int outArgIdx,
                                 CudaSmallReduceMeanSpec& spec) {
  spec = CudaSmallReduceMeanSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::REDUCE || !kernelspec::reduceIsMean(d) ||
      !d.runtimeState.empty() || d.kernelStatusCode != 0 || d.reduceOutputs.size() > 1) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 ||
      (stages.stages[0].part != -1 && stages.stages[0].part != 0) ||
      !stages.scratch.empty() || !stages.stages[0].scratch.empty()) {
    return false;
  }
  if (!kernel.runtimeStateSources.empty() || dataArgIdx < 0 ||
      static_cast<size_t>(dataArgIdx) >= kernel.inputs.size() ||
      outArgIdx < static_cast<int>(kernel.inputs.size()) ||
      static_cast<size_t>(outArgIdx - static_cast<int>(kernel.inputs.size())) >= kernel.outputs.size()) {
    return false;
  }
  if (kernel.inputs[static_cast<size_t>(dataArgIdx)].role == kernelspec::OperandRole::RUNTIME_STATE ||
      kernel.inputs[static_cast<size_t>(dataArgIdx)].role == kernelspec::OperandRole::STATUS_RECORD) {
    return false;
  }

  const kernelspec::ReduceContract& c = d.reduce;
  if (!c.supported() || c.identity || c.outputScratch != -1 || c.dataSrcs.size() != 1 ||
      c.inputViaOutput || !c.scalars.empty() || c.accumulatorType != DataType::FLOAT32 ||
      c.axes.size() != 1 || c.inputShapes.size() != 1) {
    return false;
  }
  const std::vector<LongType>& inShape = c.inputShapes[0];
  const int rank = static_cast<int>(inShape.size());
  const int redAxis = c.axes[0];
  if (rank < 2 || redAxis < 0 || redAxis >= rank) return false;
  const int64_t cols = c.count;
  if (cols < 2 || cols > 32 || cols != inShape[static_cast<size_t>(redAxis)]) return false;

  const int dataIn = kernelspec::dispatchInputOf(d, c.dataSrcs[0]);
  const int outOut = kernelspec::dispatchOutputOf(d, c.outSlot);
  if (dataIn < 0 || outOut < 0) return false;
  const kernelspec::SlotOperand& xOp = d.slot.inputs[static_cast<size_t>(dataIn)];
  const kernelspec::SlotOperand& redOutOp = d.slot.outputs[static_cast<size_t>(outOut)];
  if (kernel.inputs[static_cast<size_t>(dataArgIdx)].id != xOp.id ||
      kernel.outputs[static_cast<size_t>(outArgIdx - static_cast<int>(kernel.inputs.size()))].id != finalOut.id) {
    return false;
  }
  if (xOp.liveType != DataType::UNKNOWN || redOutOp.liveType != DataType::UNKNOWN ||
      finalOut.liveType != DataType::UNKNOWN) {
    return false;
  }
  auto supportedStorage = [&](DataType dt) {
    if (dt == DataType::FLOAT32 || dt == DataType::HALF) return true;
    if (dt == DataType::BFLOAT16) return smVersion >= 80;
    return false;
  };
  if (!supportedStorage(xOp.type) || !supportedStorage(redOutOp.type) || !supportedStorage(finalOut.type)) {
    return false;
  }
  if (xOp.shape != inShape || xOp.strides.size() != static_cast<size_t>(rank)) return false;
  const int64_t xRedStride = xOp.strides[static_cast<size_t>(redAxis)];
  if (xRedStride <= 0) return false;

  std::vector<LongType> outerShape;
  std::vector<LongType> xOuterStrides;
  outerShape.reserve(static_cast<size_t>(rank - 1));
  xOuterStrides.reserve(static_cast<size_t>(rank - 1));
  int64_t rows = 1;
  for (int i = 0; i < rank; ++i) {
    if (i == redAxis) continue;
    const LongType dim = inShape[static_cast<size_t>(i)];
    if (dim <= 0 || rows > 2147483647LL / dim) return false;
    rows *= dim;
    outerShape.push_back(dim);
    xOuterStrides.push_back(xOp.strides[static_cast<size_t>(i)]);
  }
  // Match native CUDA simpleReduceSmallTad threshold (hostNumTads >= 256, hostTadLen <= 32)
  // so sequential fold order is 100% bit-exact with native CUDA across all row counts.
  if (rows < 256 || rows > 2147483647LL) return false;

  std::vector<LongType> outOuterStrides;
  if (c.keepDims) {
    if (finalOut.shape.size() != static_cast<size_t>(rank) ||
        finalOut.strides.size() != static_cast<size_t>(rank) ||
        finalOut.shape[static_cast<size_t>(redAxis)] != 1) {
      return false;
    }
    outOuterStrides.reserve(static_cast<size_t>(rank - 1));
    for (int i = 0; i < rank; ++i) {
      if (i == redAxis) continue;
      if (finalOut.shape[static_cast<size_t>(i)] != inShape[static_cast<size_t>(i)]) return false;
      outOuterStrides.push_back(finalOut.strides[static_cast<size_t>(i)]);
    }
  } else {
    if (finalOut.shape != outerShape || finalOut.strides.size() != outerShape.size()) return false;
    outOuterStrides = finalOut.strides;
  }

  kernelspec::SlotOperand xOuterView = xOp;
  xOuterView.shape = outerShape;
  xOuterView.strides = xOuterStrides;
  kernelspec::SlotOperand outOuterView = finalOut;
  outOuterView.shape = outerShape;
  outOuterView.strides = outOuterStrides;

  CudaStridedTensorLayout xOuterLayout;
  CudaStridedTensorLayout outLayout;
  if (!extractCudaStridedLayout(xOuterView, outerShape, false, xOuterLayout)) return false;
  if (!extractCudaStridedLayout(outOuterView, outerShape, false, outLayout)) return false;

  const int xB = cudaDirectElemBytes(xOp.type);
  const int64_t xRedStepBytes = xRedStride * static_cast<int64_t>(xB);
  const int blockX = (rows >= 256) ? 256 : ((rows >= 128) ? 128 : 64);
  const int64_t gridX = (rows + blockX - 1) / blockX;
  if (gridX < 1 || gridX > 2147483647LL) return false;

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.xType = xOp.type;
  spec.reduceOutType = redOutOp.type;
  spec.storeOutType = finalOut.type;
  spec.xArgIndex = dataArgIdx;
  spec.outArgIndex = outArgIdx;
  spec.xOuterLayout = xOuterLayout;
  spec.outLayout = outLayout;
  spec.rows = rows;
  spec.cols = cols;
  spec.xRedStepBytes = xRedStepBytes;
  spec.blockX = blockX;
  spec.gridX = gridX;
  spec.useWideIndex = false;
  return true;
}

bool planCudaSmallReduceMeanSingle(const kernelspec::RowDispatch& d,
                                   const kernelspec::DispatchKernel& kernel,
                                   const kernelspec::KernelStages& stages,
                                   CudaSmallReduceMeanSpec& spec) {
  if (d.kind != kernelspec::RowProgramKind::REDUCE || !d.reduce.supported() || d.reduce.dataSrcs.size() != 1) {
    return false;
  }
  const int dataIn = kernelspec::dispatchInputOf(d, d.reduce.dataSrcs[0]);
  const int outOut = kernelspec::dispatchOutputOf(d, d.reduce.outSlot);
  if (dataIn < 0 || outOut < 0) return false;
  const LongType xId = d.slot.inputs[static_cast<size_t>(dataIn)].id;
  const LongType outId = d.slot.outputs[static_cast<size_t>(outOut)].id;
  int dataArgIdx = -1;
  for (size_t i = 0; i < kernel.inputs.size(); ++i) {
    if (kernel.inputs[i].id == xId) {
      dataArgIdx = static_cast<int>(i);
      break;
    }
  }
  int outArgIdx = -1;
  for (size_t i = 0; i < kernel.outputs.size(); ++i) {
    if (kernel.outputs[i].id == outId) {
      outArgIdx = static_cast<int>(kernel.inputs.size() + i);
      break;
    }
  }
  if (dataArgIdx < 0 || outArgIdx < 0) return false;
  return planCudaSmallReduceMeanCore(d, d.slot.outputs[static_cast<size_t>(outOut)], kernel, stages,
                                     dataArgIdx, outArgIdx, spec);
}

bool planCudaSmallReduceMeanRange(const std::vector<kernelspec::RowDispatch>& members,
                                  const kernelspec::DispatchRangePlan& rangePlan,
                                  const kernelspec::KernelStages& stages,
                                  CudaSmallReduceMeanSpec& spec) {
  if (members.size() != 2 || !rangePlan.ok()) return false;
  const kernelspec::RowDispatch& red = members[0];
  const kernelspec::RowDispatch& ep = members[1];
  if (red.kind != kernelspec::RowProgramKind::REDUCE || !kernelspec::reduceIsMean(red) ||
      !red.reduce.supported() || red.reduce.dataSrcs.size() != 1) {
    return false;
  }
  if (ep.kind != kernelspec::RowProgramKind::CAST || ep.slot.opName != "cast" ||
      ep.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL ||
      ep.castPairs.size() != 1 || ep.castPairs[0].source != 0 || !ep.runtimeState.empty()) {
    return false;
  }
  if (red.slot.outputs.size() != 1 || ep.slot.inputs.size() != 1 || ep.slot.outputs.size() != 1) {
    return false;
  }
  if (rangePlan.kernel.outputs.size() != 1 || !rangePlan.kernel.runtimeStateSources.empty() ||
      rangePlan.inputs.size() != 2 || rangePlan.outputs.size() != 2 ||
      rangePlan.outputs[0].size() != 1 || rangePlan.outputs[0][0] != -1 ||
      rangePlan.outputs[1].size() != 1 || rangePlan.outputs[1][0] != 0 ||
      rangePlan.inputs[1].size() != 1 || rangePlan.inputs[1][0].argument >= 0 ||
      rangePlan.inputs[1][0].member != 0 || rangePlan.inputs[1][0].output != 0) {
    return false;
  }
  const int dataIn = kernelspec::dispatchInputOf(red, red.reduce.dataSrcs[0]);
  if (dataIn < 0 || static_cast<size_t>(dataIn) >= rangePlan.inputs[0].size()) return false;
  const int dataArgIdx = rangePlan.inputs[0][static_cast<size_t>(dataIn)].argument;
  const int outArgIdx = static_cast<int>(rangePlan.kernel.inputs.size());
  return planCudaSmallReduceMeanCore(red, ep.slot.outputs[0], rangePlan.kernel, stages,
                                     dataArgIdx, outArgIdx, spec);
}

// Direct PTX for small single-axis reduce_mean (cols in [2, 32], rows >= 64) and fused [reduce_mean, cast].
// Packs 64/128/256 output elements per block (1 thread per output element, zero shared memory, zero barriers)
// instead of launching one 32-thread warp per output element with 87.5%+ idle lanes.
TritonIRModule emitCudaSmallReduceMeanPtx(const CudaSmallReduceMeanSpec& spec,
                                          const kernelspec::DispatchKernel& kernel,
                                          const kernelspec::KernelStages& stages,
                                          const std::vector<int>& memberSlots,
                                          const std::string& kernelPrefix,
                                          bool fusedCast) {
  const std::string kName =
      kernelPrefix + (fusedCast ? "_s0_ptx_small_reduce_mean_cast" : "_s0_ptx_small_reduce_mean");
  const int xB = cudaDirectElemBytes(spec.xType);
  const int outB = cudaDirectElemBytes(spec.storeOutType);
  const bool unrollDirect =
      spec.cols <= 16 && spec.xRedStepBytes >= 0 && (spec.xRedStepBytes * (spec.cols - 1)) <= 32767LL;

  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << spec.blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_loop;\n"
     << "  .reg .b16 %h_tmp, %h_out;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %r_k;\n"
     << "  .reg .u64 %rd_argTable, %rd_src, %rd_dst, %rd_idx, %rd_s, %rd_d, %rd_q, %rd_dc, %rd_off;\n"
     << "  .reg .f32 %f_acc, %f_v, %fa;\n"
     << "  ld.param.u64 %rd_argTable, [argTable];\n"
     << "  ld.global.u64 %rd_src, [%rd_argTable + " << (spec.xArgIndex * 8) << "];\n"
     << "  ld.global.u64 %rd_dst, [%rd_argTable + " << (spec.outArgIndex * 8) << "];\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << spec.blockX << ", %rd_idx;\n"
     << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.rows << ";\n"
     << "  @%p_oob bra EXIT;\n";

  emitPtxLayoutAddr(os, "%rd_idx", spec.xOuterLayout, "%rd_src", xB, "%rd_s");
  emitPtxLayoutAddr(os, "%rd_idx", spec.outLayout, "%rd_dst", outB, "%rd_d");

  os << "  mov.f32 %f_acc, 0f00000000;\n";
  if (unrollDirect) {
    for (int64_t k = 0; k < spec.cols; ++k) {
      emitPtxLoadGlobalToF32(os, spec.xType, "%f_v", "%rd_s", static_cast<int>(k * spec.xRedStepBytes));
      os << "  add.rn.f32 %f_acc, %f_acc, %f_v;\n";
    }
  } else {
    os << "  mov.u32 %r_k, 0;\n"
       << "RED_LOOP:\n";
    emitPtxLoadGlobalToF32(os, spec.xType, "%f_v", "%rd_s", 0);
    os << "  add.rn.f32 %f_acc, %f_acc, %f_v;\n"
       << "  add.u64 %rd_s, %rd_s, " << spec.xRedStepBytes << ";\n"
       << "  add.u32 %r_k, %r_k, 1;\n"
       << "  setp.lt.u32 %p_loop, %r_k, " << spec.cols << ";\n"
       << "  @%p_loop bra RED_LOOP;\n";
  }

  int pow2Shift = 0;
  if (isPowerOfTwoPositive(spec.cols, pow2Shift)) {
    const std::string invColsHex = formatPtxF32Hex(1.0f / static_cast<float>(spec.cols));
    os << "  mul.rn.f32 %f_acc, %f_acc, " << invColsHex << ";\n";
  } else {
    const std::string colsHex = formatPtxF32Hex(static_cast<float>(spec.cols));
    os << "  div.rn.f32 %f_acc, %f_acc, " << colsHex << ";\n";
  }

  emitPtxCastAndStoreGlobalFromF32(os, spec.reduceOutType, spec.storeOutType, "%rd_d", "%f_acc");
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

struct CudaDirectElemwiseSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  CpuDirectElemwiseOp op = CpuDirectElemwiseOp::ADD;
  bool isUnary = false;
  bool rhsIsConst = false;
  DataType lhsType = DataType::UNKNOWN;
  DataType rhsType = DataType::UNKNOWN;
  DataType outType = DataType::UNKNOWN;
  DataType computeType = DataType::FLOAT32;
  CudaStridedTensorLayout lhsLayout;
  CudaStridedTensorLayout rhsLayout;
  CudaStridedTensorLayout outLayout;
  double scalarConst = 0.0;
  int64_t totalElems = 0;
  int vecW = 1;
  int blockX = 32;
  int64_t gridX = 1;
  bool useWideIndex = false;
  bool needsExp = false;
  bool needsLog1p = false;
  bool needsTanh = false;
};

bool planCudaDirectElemwiseSingle(const kernelspec::RowDispatch& d,
                                  const kernelspec::DispatchKernel& kernel,
                                  const kernelspec::KernelStages& stages,
                                  CudaDirectElemwiseSpec& spec) {
  spec = CudaDirectElemwiseSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;

  if (!d.hasProgram() || d.kind != kernelspec::RowProgramKind::MAP || !d.runtimeState.empty() ||
      d.map.indexRead.present || d.map.outputs.size() != 1 || d.map.outputs[0].summed ||
      d.map.outputs[0].boolean) {
    return false;
  }
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  if (!kernel.runtimeStateSources.empty() || kernel.outputs.size() != 1 || d.slot.outputs.size() != 1) {
    return false;
  }

  const std::string& name = d.slot.opName;
  CpuDirectElemwiseOp op;
  bool isUnary = false;
  bool isTranscendental = false;
  bool needsExp = false;
  bool needsLog1p = false;
  bool needsTanh = false;
  if (name == "add" || name == "add_scalar") {
    op = CpuDirectElemwiseOp::ADD;
  } else if (name == "subtract" || name == "subtract_scalar") {
    op = CpuDirectElemwiseOp::SUB;
  } else if (name == "multiply" || name == "mul_scalar" || name == "multiply_scalar") {
    op = CpuDirectElemwiseOp::MUL;
  } else if (name == "divide" || name == "divide_scalar") {
    op = CpuDirectElemwiseOp::DIV;
  } else if (name == "sqrt") {
    op = CpuDirectElemwiseOp::SQRT;
    isUnary = true;
  } else if (name == "swish_mul" || name == "silu_and_mul") {
    op = CpuDirectElemwiseOp::SWISH_MUL;
    isTranscendental = true;
    needsExp = true;
  } else if (name == "gelu_and_mul") {
    bool hasTanh = false;
    bool hasErf = false;
    const kernelspec::KernelSpec* bodySpec =
        d.map.invocation.spec != nullptr ? d.map.invocation.spec
                                         : (d.programSpec != nullptr ? d.programSpec : d.row);
    if (bodySpec != nullptr && bodySpec->hasBody) {
      for (const auto& node : bodySpec->body.nodes()) {
        if (node.op == kernelspec::ExprOp::TANH) hasTanh = true;
        else if (node.op == kernelspec::ExprOp::ERF) hasErf = true;
      }
    }
    if (!hasTanh || hasErf) return false;
    op = CpuDirectElemwiseOp::GELU_TANH_MUL;
    isTranscendental = true;
    needsTanh = true;
  } else if (name == "sigmoid") {
    op = CpuDirectElemwiseOp::SIGMOID;
    isUnary = true;
    isTranscendental = true;
    needsExp = true;
  } else if (name == "softplus") {
    op = CpuDirectElemwiseOp::SOFTPLUS;
    isUnary = true;
    isTranscendental = true;
    needsExp = true;
    needsLog1p = true;
  } else if (name == "tanh") {
    op = CpuDirectElemwiseOp::TANH;
    isUnary = true;
    isTranscendental = true;
    needsTanh = true;
  } else if (name == "exp") {
    op = CpuDirectElemwiseOp::EXP;
    isUnary = true;
    isTranscendental = true;
    needsExp = true;
  } else {
    return false;
  }

  const kernelspec::SlotOperand& outOp = d.slot.outputs[0];
  if (kernel.outputs[0].id != outOp.id || outOp.liveType != DataType::UNKNOWN) return false;
  if (outOp.shape != d.map.space) return false;

  int64_t total = 1;
  for (LongType dim : outOp.shape) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  auto isF32Family = [&](DataType dt) {
    if (dt == DataType::BFLOAT16 && smVersion < 80) return false;
    return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
  };
  const bool f32Compute = (d.compute == DataType::FLOAT32);
  const bool f64Compute = (d.compute == DataType::DOUBLE);
  if (!f32Compute && !f64Compute) return false;
  if (f32Compute && !isF32Family(outOp.type)) return false;
  if (f64Compute && outOp.type != DataType::DOUBLE) return false;

  auto validOperandType = [&](DataType dt) {
    return f32Compute ? isF32Family(dt) : (dt == DataType::DOUBLE);
  };
  auto checkTensorInput = [&](const kernelspec::SlotOperand& opnd, const kernelspec::SlotOperand& kOpnd) {
    return kOpnd.id == opnd.id && opnd.liveType == DataType::UNKNOWN &&
           kOpnd.role != kernelspec::OperandRole::RUNTIME_STATE &&
           kOpnd.role != kernelspec::OperandRole::STATUS_RECORD &&
           validOperandType(opnd.type);
  };

  const bool outF = !isContigPackedC_(outOp.shape, outOp.strides) && isContigPackedF_(outOp.shape, outOp.strides);
  CudaStridedTensorLayout outLayout;
  CudaStridedTensorLayout lhsLayout;
  CudaStridedTensorLayout rhsLayout;
  DataType lhsType = DataType::UNKNOWN;
  DataType rhsType = d.compute;
  bool rhsIsConst = false;
  double scalarConst = 0.0;

  if (isUnary) {
    if (d.map.inputs.size() != 1 || d.slot.inputs.size() != 1 || kernel.inputs.size() != 1) return false;
    const auto& mi0 = d.map.inputs[0];
    if (mi0.bound || mi0.viaOutput || mi0.gathered || mi0.rawTruthiness || mi0.stream != 0) return false;
    const kernelspec::SlotOperand& in0 = d.slot.inputs[0];
    if (!checkTensorInput(in0, kernel.inputs[0]) || in0.shape != outOp.shape) return false;
    if (outF && isContigPackedF_(in0.shape, in0.strides)) {
      outLayout.contiguous = true;
      lhsLayout.contiguous = true;
    } else {
      if (!extractCudaStridedLayout(outOp, outOp.shape, false, outLayout)) return false;
      if (!extractCudaStridedLayout(in0, outOp.shape, true, lhsLayout)) return false;
    }
    lhsType = in0.type;
    rhsType = in0.type;
  } else {
    if (d.map.inputs.size() != 2 || d.slot.inputs.empty() || kernel.inputs.empty()) return false;
    const auto& mi0 = d.map.inputs[0];
    const auto& mi1 = d.map.inputs[1];
    if (mi0.bound || mi0.viaOutput || mi0.gathered || mi0.rawTruthiness || mi0.stream != 0) return false;
    if (mi1.viaOutput || mi1.gathered || mi1.rawTruthiness) return false;

    const kernelspec::SlotOperand& in0 = d.slot.inputs[0];
    if (!checkTensorInput(in0, kernel.inputs[0])) return false;
    lhsType = in0.type;

    if (mi1.bound) {
      if (mi1.boundWord >= 0 || d.slot.inputs.size() != 1 || kernel.inputs.size() != 1) return false;
      rhsIsConst = true;
      scalarConst = mi1.constant;
      if (outF && in0.shape == outOp.shape && isContigPackedF_(in0.shape, in0.strides)) {
        outLayout.contiguous = true;
        lhsLayout.contiguous = true;
      } else {
        if (!extractCudaStridedLayout(outOp, outOp.shape, false, outLayout)) return false;
        if (!extractCudaStridedLayout(in0, outOp.shape, true, lhsLayout)) return false;
      }
    } else {
      if (mi1.stream != 1 || d.slot.inputs.size() != 2 || kernel.inputs.size() != 2) return false;
      const kernelspec::SlotOperand& in1 = d.slot.inputs[1];
      if (!checkTensorInput(in1, kernel.inputs[1])) return false;
      rhsType = in1.type;
      const bool bothSameF = outF && in0.shape == outOp.shape && in1.shape == outOp.shape &&
                             isContigPackedF_(in0.shape, in0.strides) && isContigPackedF_(in1.shape, in1.strides);
      if (bothSameF) {
        outLayout.contiguous = true;
        lhsLayout.contiguous = true;
        rhsLayout.contiguous = true;
      } else {
        if (!extractCudaStridedLayout(outOp, outOp.shape, false, outLayout)) return false;
        if (!extractCudaStridedLayout(in0, outOp.shape, true, lhsLayout)) return false;
        if (!extractCudaStridedLayout(in1, outOp.shape, true, rhsLayout)) return false;
      }
    }
  }

  const bool canVec4 =
      f32Compute &&
      cudaLayoutCanVec4(outLayout) &&
      cudaLayoutCanVec4(lhsLayout) &&
      (isUnary || rhsIsConst || cudaLayoutCanVec4(rhsLayout)) &&
      (isTranscendental ? (total >= 16384) : (total >= 2048));
  const int vecW = canVec4 ? 4 : 1;
  int blockX = 32;
  int64_t gridX = 1;
  chooseCudaElemwiseLaunch(total, vecW, blockX, gridX);
  if (gridX < 1 || gridX > 2147483647LL) return false;

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.op = op;
  spec.isUnary = isUnary;
  spec.rhsIsConst = rhsIsConst;
  spec.lhsType = lhsType;
  spec.rhsType = rhsType;
  spec.outType = outOp.type;
  spec.computeType = d.compute;
  spec.lhsLayout = lhsLayout;
  spec.rhsLayout = rhsLayout;
  spec.outLayout = outLayout;
  spec.scalarConst = scalarConst;
  spec.totalElems = total;
  spec.vecW = vecW;
  spec.blockX = blockX;
  spec.gridX = gridX;
  spec.useWideIndex = total > 2147483647LL;
  spec.needsExp = needsExp;
  spec.needsLog1p = needsLog1p;
  spec.needsTanh = needsTanh;
  return true;
}

TritonIRModule emitCudaDirectElemwisePtx(const CudaDirectElemwiseSpec& spec,
                                         const kernelspec::DispatchKernel& kernel,
                                         const kernelspec::KernelStages& stages,
                                         const std::vector<int>& memberSlots,
                                         const std::string& kernelPrefix) {
  const bool isF64 = (spec.computeType == DataType::DOUBLE);
  const int lB = cudaDirectElemBytes(spec.lhsType);
  const int rB = cudaDirectElemBytes(spec.rhsType);
  const int oB = cudaDirectElemBytes(spec.outType);
  const bool hasRhsPtr = (!spec.isUnary && !spec.rhsIsConst);
  const int outArgIdx = hasRhsPtr ? 2 : 1;

  std::vector<const PtxLibmFunction*> libmFns;
  if (spec.needsExp) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::EXP, isF64));
  if (spec.needsLog1p) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::LOG1P, isF64));
  if (spec.needsTanh) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::TANH, isF64));
  const std::string libmPtx = libmFns.empty() ? std::string() : ptxLibmBundleOrThrow(spec.smVersion, spec.ptxIsa, libmFns);

  const std::string kName = kernelPrefix + "_s0_ptx_ew";
  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n";
  if (!libmPtx.empty()) {
    os << libmPtx << "\n";
  }
  os << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << spec.blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_vec, %p_full, %p_c;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %vu0, %vu1;\n"
     << "  .reg .u64 %rd_argTable, %rd_lhs, %rd_rhs, %rd_out, %rd_idx, %rd_p0, %rd_p1, %rd_po, %rd_q, %rd_dc, %rd_off, %rd_or, %rd_rem;\n";
  if (isF64) {
    os << "  .reg .f64 %d_a, %d_b, %d_o, %d_t0, %d_t1, %d_t2;\n";
  } else {
    os << "  .reg .f32 %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3, %fo0, %fo1, %fo2, %fo3, %f_t0, %f_t1, %f_t2;\n";
  }
  os << "  ld.param.u64 %rd_argTable, [argTable];\n"
     << "  ld.global.u64 %rd_lhs, [%rd_argTable + 0];\n";
  if (hasRhsPtr) {
    os << "  ld.global.u64 %rd_rhs, [%rd_argTable + 8];\n";
  }
  os << "  ld.global.u64 %rd_out, [%rd_argTable + " << (outArgIdx * 8) << "];\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << spec.blockX << ", %rd_idx;\n";

  const char* aReg = isF64 ? "%d_a" : "%fa0";
  const char* bReg = isF64 ? "%d_b" : "%fb0";
  const char* oReg = isF64 ? "%d_o" : "%fo0";

  if (spec.lhsLayout.isScalar) {
    emitPtxElemLoadScalar(os, spec.lhsType, isF64, aReg, "%rd_lhs");
  }
  if (spec.rhsIsConst) {
    if (isF64) {
      os << "  mov.f64 %d_b, " << ptxHexF64(spec.scalarConst) << ";\n";
    } else {
      os << "  mov.f32 %fb0, " << ptxHexF32(static_cast<float>(spec.scalarConst)) << ";\n";
    }
  } else if (hasRhsPtr && spec.rhsLayout.isScalar) {
    emitPtxElemLoadScalar(os, spec.rhsType, isF64, bReg, "%rd_rhs");
  }

  auto emitScalarElem = [&](const char* idxReg) {
    if (!spec.lhsLayout.isScalar) {
      emitPtxLayoutAddr(os, idxReg, spec.lhsLayout, "%rd_lhs", lB, "%rd_p0");
      emitPtxElemLoadScalar(os, spec.lhsType, isF64, aReg, "%rd_p0");
    }
    if (hasRhsPtr && !spec.rhsLayout.isScalar) {
      emitPtxLayoutAddr(os, idxReg, spec.rhsLayout, "%rd_rhs", rB, "%rd_p1");
      emitPtxElemLoadScalar(os, spec.rhsType, isF64, bReg, "%rd_p1");
    }
    emitPtxElemwiseOp(os, spec.op, isF64, spec.outType, spec.lhsType, aReg, bReg, oReg);
    emitPtxLayoutAddr(os, idxReg, spec.outLayout, "%rd_out", oB, "%rd_po");
    emitPtxElemStoreScalar(os, spec.outType, isF64, "%rd_po", oReg);
  };

  if (spec.vecW == 4) {
    os << "  shl.b64 %rd_idx, %rd_idx, 2;\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n"
       << "  add.u64 %rd_rem, %rd_idx, 4;\n"
       << "  setp.le.u64 %p_full, %rd_rem, " << spec.totalElems << ";\n"
       << "  mov.u64 %rd_or, %rd_out;\n";
    if (!spec.lhsLayout.isScalar) {
      os << "  or.b64 %rd_or, %rd_or, %rd_lhs;\n";
    }
    if (hasRhsPtr && !spec.rhsLayout.isScalar) {
      os << "  or.b64 %rd_or, %rd_or, %rd_rhs;\n";
    }
    os << "  and.b64 %rd_or, %rd_or, 15;\n"
       << "  setp.eq.u64 %p_vec, %rd_or, 0;\n"
       << "  and.pred %p_vec, %p_vec, %p_full;\n"
       << "  @!%p_vec bra SCALAR_LOOP;\n";
    if (!spec.lhsLayout.isScalar) {
      emitPtxLayoutAddr(os, "%rd_idx", spec.lhsLayout, "%rd_lhs", lB, "%rd_p0");
      emitPtxElemLoadVec4F32(os, spec.lhsType, "%rd_p0", "%fa0", "%fa1", "%fa2", "%fa3");
    }
    if (hasRhsPtr && !spec.rhsLayout.isScalar) {
      emitPtxLayoutAddr(os, "%rd_idx", spec.rhsLayout, "%rd_rhs", rB, "%rd_p1");
      emitPtxElemLoadVec4F32(os, spec.rhsType, "%rd_p1", "%fb0", "%fb1", "%fb2", "%fb3");
    }
    const char* aRegs[4] = {
        "%fa0",
        spec.lhsLayout.isScalar ? "%fa0" : "%fa1",
        spec.lhsLayout.isScalar ? "%fa0" : "%fa2",
        spec.lhsLayout.isScalar ? "%fa0" : "%fa3",
    };
    const char* bRegs[4] = {
        "%fb0",
        (hasRhsPtr && !spec.rhsLayout.isScalar) ? "%fb1" : "%fb0",
        (hasRhsPtr && !spec.rhsLayout.isScalar) ? "%fb2" : "%fb0",
        (hasRhsPtr && !spec.rhsLayout.isScalar) ? "%fb3" : "%fb0",
    };
    const char* oRegs[4] = {"%fo0", "%fo1", "%fo2", "%fo3"};
    for (int u = 0; u < 4; ++u) {
      emitPtxElemwiseOp(os, spec.op, false, spec.outType, spec.lhsType, aRegs[u], bRegs[u], oRegs[u]);
    }
    emitPtxLayoutAddr(os, "%rd_idx", spec.outLayout, "%rd_out", oB, "%rd_po");
    emitPtxElemStoreVec4F32(os, spec.outType, "%rd_po", "%fo0", "%fo1", "%fo2", "%fo3");
    os << "  bra EXIT;\n"
       << "SCALAR_LOOP:\n"
       << "  min.u64 %rd_rem, %rd_rem, " << spec.totalElems << ";\n"
       << "SCALAR_ITER:\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, %rd_rem;\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarElem("%rd_idx");
    os << "  add.u64 %rd_idx, %rd_idx, 1;\n"
       << "  bra SCALAR_ITER;\n";
  } else {
    os << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarElem("%rd_idx");
  }
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

struct CudaDirectElemwiseChainSpec {
  int smVersion = 0;
  const char* ptxIsa = nullptr;
  DataType computeType = DataType::FLOAT32;
  int64_t totalElems = 0;
  int vecW = 1;
  int blockX = 32;
  int64_t gridX = 1;
  bool useWideIndex = false;
  bool hasTranscendental = false;
  bool needsTanh = false;
  bool needsExp = false;
  bool needsLog1p = false;
  std::vector<CudaStridedTensorLayout> inputLayouts;
  std::vector<CudaStridedTensorLayout> outputLayouts;
  std::vector<DataType> inputTypes;
  std::vector<DataType> outputTypes;
  std::vector<bool> inputUsed;
  std::vector<CpuDirectChainStep> steps;
  std::vector<DataType> stepSiluRoundTypes;
};

bool planCudaDirectElemwiseChain(const std::vector<kernelspec::RowDispatch>& members,
                                 const kernelspec::DispatchRangePlan& rangePlan,
                                 const kernelspec::KernelStages& stages,
                                 CudaDirectElemwiseChainSpec& spec) {
  spec = CudaDirectElemwiseChainSpec{};
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;

  if (members.size() < 2 || !rangePlan.ok() || rangePlan.producer != -1) return false;
  if (rangePlan.inputs.size() != members.size() || rangePlan.outputs.size() != members.size()) return false;
  if (!stages.ok() || stages.stages.size() != 1 || !stages.scratch.empty() ||
      !stages.stages[0].scratch.empty() || stages.stages[0].lanes != 0 ||
      !stages.stages[0].rowExtents.empty()) {
    return false;
  }
  const kernelspec::DispatchKernel& kernel = rangePlan.kernel;
  if (!kernel.runtimeStateSources.empty() || kernel.outputs.empty()) return false;

  DataType computeType = DataType::UNKNOWN;
  const std::vector<LongType>* spacePtr = nullptr;
  for (const kernelspec::RowDispatch& dm : members) {
    if (dm.kind == kernelspec::RowProgramKind::MAP) {
      if (computeType == DataType::UNKNOWN && dm.slot.opName != "cast") computeType = dm.compute;
      if (spacePtr == nullptr && !dm.map.space.empty()) spacePtr = &dm.map.space;
    }
  }
  if (spacePtr == nullptr) {
    if (kernel.outputs[0].shape.empty()) return false;
    spacePtr = &kernel.outputs[0].shape;
  }
  if (computeType == DataType::UNKNOWN) {
    bool anyDouble = false;
    for (const kernelspec::SlotOperand& ki : kernel.inputs) {
      if (ki.type == DataType::DOUBLE) anyDouble = true;
    }
    for (const kernelspec::SlotOperand& ko : kernel.outputs) {
      if (ko.type == DataType::DOUBLE) anyDouble = true;
    }
    computeType = anyDouble ? DataType::DOUBLE : DataType::FLOAT32;
  }
  const bool f32Compute = (computeType == DataType::FLOAT32);
  const bool f64Compute = (computeType == DataType::DOUBLE);
  if (!f32Compute && !f64Compute) return false;
  auto validOperandType = [&](DataType dt) {
    if (dt == DataType::BFLOAT16 && smVersion < 80) return false;
    if (f32Compute) return dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16;
    return dt == DataType::DOUBLE;
  };

  const std::vector<LongType>& space = *spacePtr;
  int64_t total = 1;
  for (LongType dim : space) {
    if (dim <= 0) return false;
    total *= dim;
  }
  if (total <= 0) return false;

  const kernelspec::SlotOperand& out0 = kernel.outputs[0];
  if (out0.shape != space) return false;

  bool allPackedF = !isContigPackedC_(out0.shape, out0.strides) && isContigPackedF_(out0.shape, out0.strides);
  if (allPackedF) {
    for (const kernelspec::SlotOperand& ko : kernel.outputs) {
      if (ko.shape != space || !isContigPackedF_(ko.shape, ko.strides)) { allPackedF = false; break; }
    }
    for (const kernelspec::SlotOperand& ki : kernel.inputs) {
      int64_t kiElems = 1;
      for (LongType d : ki.shape) kiElems *= d;
      if (kiElems != 1 && (ki.shape != space || !isContigPackedF_(ki.shape, ki.strides))) {
        allPackedF = false;
        break;
      }
    }
  }

  bool allVec4Safe = true;
  spec.outputTypes.reserve(kernel.outputs.size());
  spec.outputLayouts.reserve(kernel.outputs.size());
  for (const kernelspec::SlotOperand& ko : kernel.outputs) {
    if (ko.liveType != DataType::UNKNOWN || !validOperandType(ko.type)) return false;
    if (ko.shape != space) return false;
    CudaStridedTensorLayout lo;
    if (allPackedF) {
      lo.contiguous = true;
    } else {
      if (!extractCudaStridedLayout(ko, space, false, lo)) return false;
    }
    if (!cudaLayoutCanVec4(lo)) allVec4Safe = false;
    spec.outputLayouts.push_back(lo);
    spec.outputTypes.push_back(ko.type);
  }

  spec.inputLayouts.reserve(kernel.inputs.size());
  spec.inputTypes.reserve(kernel.inputs.size());
  for (const kernelspec::SlotOperand& ki : kernel.inputs) {
    if (ki.liveType != DataType::UNKNOWN || ki.role == kernelspec::OperandRole::RUNTIME_STATE ||
        ki.role == kernelspec::OperandRole::STATUS_RECORD || !validOperandType(ki.type)) {
      return false;
    }
    CudaStridedTensorLayout li;
    if (allPackedF) {
      int64_t kiElems = 1;
      for (LongType d : ki.shape) {
        if (d <= 0) return false;
        kiElems *= d;
      }
      if (kiElems == 1) {
        li.contiguous = false;
        li.isScalar = true;
      } else {
        li.contiguous = true;
      }
    } else {
      if (!extractCudaStridedLayout(ki, space, true, li)) return false;
    }
    if (!cudaLayoutCanVec4(li)) allVec4Safe = false;
    spec.inputLayouts.push_back(li);
    spec.inputTypes.push_back(ki.type);
  }

  spec.inputUsed.assign(kernel.inputs.size(), false);
  spec.steps.reserve(members.size());
  spec.stepSiluRoundTypes.reserve(members.size());
  for (size_t m = 0; m < members.size(); ++m) {
    const kernelspec::RowDispatch& d = members[m];
    if (!d.hasProgram() || !d.runtimeState.empty() || d.slot.outputs.size() != 1) return false;
    const kernelspec::SlotOperand& mOut = d.slot.outputs[0];
    if (mOut.liveType != DataType::UNKNOWN || !validOperandType(mOut.type)) return false;
    if (rangePlan.outputs[m].size() != 1) return false;
    const int kOutIdx = rangePlan.outputs[m][0];
    if (kOutIdx >= 0) {
      if (static_cast<size_t>(kOutIdx) >= kernel.outputs.size() ||
          kernel.outputs[static_cast<size_t>(kOutIdx)].type != mOut.type) {
        return false;
      }
    }

    auto resolveRangeSource = [&](const kernelspec::RangeSource& rs, CpuDirectChainOperand& outOpnd) -> bool {
      if (rs.scratchBound() || rs.outputBound()) return false;
      if (rs.internal()) {
        if (rs.member < 0 || static_cast<size_t>(rs.member) >= m || rs.output != 0) return false;
        outOpnd.kind = CpuDirectChainOperandKind::INTERNAL;
        outOpnd.index = rs.member;
        return true;
      }
      if (rs.argument < 0 || static_cast<size_t>(rs.argument) >= kernel.inputs.size()) return false;
      // When a fused intermediate is also a requested segment output, planDispatchRange binds
      // downstream consumers via a kernel input arg whose operand id aliases the earlier member's
      // output (guaranteed identity-aligned and layout-identical by RowDispatchRange). Forward
      // directly from that earlier step's storage-rounded register instead of preloading the
      // stale pre-kernel buffer value from global memory.
      const LongType argId = kernel.inputs[static_cast<size_t>(rs.argument)].id;
      if (argId >= 0) {
        for (size_t p = 0; p < m; ++p) {
          if (members[p].slot.outputs[0].id == argId) {
            outOpnd.kind = CpuDirectChainOperandKind::INTERNAL;
            outOpnd.index = static_cast<int>(p);
            return true;
          }
        }
      }
      spec.inputUsed[static_cast<size_t>(rs.argument)] = true;
      outOpnd.kind = spec.inputLayouts[static_cast<size_t>(rs.argument)].isScalar
                         ? CpuDirectChainOperandKind::KERNEL_SCALAR
                         : CpuDirectChainOperandKind::KERNEL_TENSOR;
      outOpnd.index = rs.argument;
      return true;
    };

    if (d.kind == kernelspec::RowProgramKind::CAST && d.slot.opName == "cast" &&
        d.layout.storageAction == kernelspec::LayoutStorageAction::LOGICAL &&
        d.castPairs.size() == 1 && d.castPairs[0].source == 0) {
      if (d.slot.inputs.size() != 1 || rangePlan.inputs[m].size() != 1) return false;
      const kernelspec::SlotOperand& mIn = d.slot.inputs[0];
      if (mIn.liveType != DataType::UNKNOWN || !validOperandType(mIn.type) ||
          mIn.shape != space || mOut.shape != space) {
        return false;
      }
      CpuDirectChainStep step;
      step.op = CpuDirectElemwiseOp::CAST;
      step.outType = mOut.type;
      step.kernelOutIdx = kOutIdx;
      if (!resolveRangeSource(rangePlan.inputs[m][0], step.arg0)) return false;
      spec.steps.push_back(step);
      spec.stepSiluRoundTypes.push_back(mOut.type);
      continue;
    }

    if (d.kind != kernelspec::RowProgramKind::MAP || d.map.indexRead.present || d.map.outputs.size() != 1 ||
        d.map.outputs[0].summed || d.map.outputs[0].boolean || d.map.space != space ||
        (d.compute != computeType && d.slot.opName != "cast")) {
      return false;
    }

    const std::string& name = d.slot.opName;
    CpuDirectElemwiseOp op;
    bool isUnary = false;
    if (name == "add" || name == "add_scalar") {
      op = CpuDirectElemwiseOp::ADD;
    } else if (name == "subtract" || name == "subtract_scalar") {
      op = CpuDirectElemwiseOp::SUB;
    } else if (name == "multiply" || name == "mul_scalar" || name == "multiply_scalar") {
      op = CpuDirectElemwiseOp::MUL;
    } else if (name == "divide" || name == "divide_scalar") {
      op = CpuDirectElemwiseOp::DIV;
    } else if (name == "sqrt") {
      op = CpuDirectElemwiseOp::SQRT;
      isUnary = true;
    } else if (name == "cast") {
      op = CpuDirectElemwiseOp::CAST;
      isUnary = true;
    } else if (name == "tanh") {
      op = CpuDirectElemwiseOp::TANH;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsTanh = true;
    } else if (name == "exp") {
      op = CpuDirectElemwiseOp::EXP;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "sigmoid") {
      op = CpuDirectElemwiseOp::SIGMOID;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "softplus") {
      op = CpuDirectElemwiseOp::SOFTPLUS;
      isUnary = true;
      spec.hasTranscendental = true;
      spec.needsExp = true;
      spec.needsLog1p = true;
    } else if (name == "swish_mul" || name == "silu_and_mul") {
      op = CpuDirectElemwiseOp::SWISH_MUL;
      spec.hasTranscendental = true;
      spec.needsExp = true;
    } else if (name == "gelu_and_mul") {
      bool hasTanh = false;
      bool hasErf = false;
      const kernelspec::KernelSpec* bodySpec =
          d.map.invocation.spec != nullptr ? d.map.invocation.spec
                                           : (d.programSpec != nullptr ? d.programSpec : d.row);
      if (bodySpec != nullptr && bodySpec->hasBody) {
        for (const auto& node : bodySpec->body.nodes()) {
          if (node.op == kernelspec::ExprOp::TANH) hasTanh = true;
          else if (node.op == kernelspec::ExprOp::ERF) hasErf = true;
        }
      }
      if (!hasTanh || hasErf) return false;
      op = CpuDirectElemwiseOp::GELU_TANH_MUL;
      spec.hasTranscendental = true;
      spec.needsTanh = true;
    } else {
      return false;
    }

    const size_t expectedArity = isUnary ? 1 : 2;
    if (d.map.inputs.size() != expectedArity) return false;

    auto resolveOperand = [&](const auto& mi, CpuDirectChainOperand& outOpnd) -> bool {
      if (mi.viaOutput || mi.gathered || mi.rawTruthiness) return false;
      if (mi.bound) {
        if (mi.boundWord >= 0) return false;
        outOpnd.kind = CpuDirectChainOperandKind::CONST;
        outOpnd.index = -1;
        outOpnd.constant = mi.constant;
        return true;
      }
      if (mi.stream < 0 || static_cast<size_t>(mi.stream) >= rangePlan.inputs[m].size()) return false;
      return resolveRangeSource(rangePlan.inputs[m][static_cast<size_t>(mi.stream)], outOpnd);
    };

    CpuDirectChainStep step;
    step.op = op;
    step.outType = mOut.type;
    step.kernelOutIdx = kOutIdx;
    if (!resolveOperand(d.map.inputs[0], step.arg0)) return false;
    if (!isUnary && !resolveOperand(d.map.inputs[1], step.arg1)) return false;

    DataType siluRoundType = mOut.type;
    if (op == CpuDirectElemwiseOp::SWISH_MUL || op == CpuDirectElemwiseOp::GELU_TANH_MUL) {
      if (step.arg0.kind == CpuDirectChainOperandKind::KERNEL_TENSOR ||
          step.arg0.kind == CpuDirectChainOperandKind::KERNEL_SCALAR) {
        siluRoundType = spec.inputTypes[static_cast<size_t>(step.arg0.index)];
      } else if (step.arg0.kind == CpuDirectChainOperandKind::INTERNAL) {
        siluRoundType = spec.steps[static_cast<size_t>(step.arg0.index)].outType;
      } else {
        siluRoundType = computeType;
      }
    }

    spec.steps.push_back(step);
    spec.stepSiluRoundTypes.push_back(siluRoundType);
  }

  size_t vecTensorCount = kernel.outputs.size();
  for (size_t i = 0; i < kernel.inputs.size(); ++i) {
    if (spec.inputUsed[i] && !spec.inputLayouts[i].isScalar) {
      ++vecTensorCount;
    }
  }
  const bool canVec4 = f32Compute && allVec4Safe &&
                       (vecTensorCount <= 8) &&
                       spec.steps.size() <= 16 &&
                       (spec.hasTranscendental ? (total >= 16384) : (total >= 2048));
  const int vecW = canVec4 ? 4 : 1;
  int blockX = 32;
  int64_t gridX = 1;
  chooseCudaElemwiseLaunch(total, vecW, blockX, gridX);
  if (gridX < 1 || gridX > 2147483647LL) return false;

  spec.smVersion = smVersion;
  spec.ptxIsa = ptxIsa;
  spec.computeType = computeType;
  spec.totalElems = total;
  spec.vecW = vecW;
  spec.blockX = blockX;
  spec.gridX = gridX;
  spec.useWideIndex = total > 2147483647LL;
  return true;
}

TritonIRModule emitCudaDirectElemwiseChainPtx(const CudaDirectElemwiseChainSpec& spec,
                                              const kernelspec::DispatchKernel& kernel,
                                              const kernelspec::KernelStages& stages,
                                              const std::vector<int>& memberSlots,
                                              const std::string& kernelPrefix) {
  const bool isF64 = (spec.computeType == DataType::DOUBLE);
  const char* W = isF64 ? "f64" : "f32";
  const char* vPfx = isF64 ? "%d_" : "%f_";
  const size_t nIn = spec.inputTypes.size();
  const size_t nOut = spec.outputTypes.size();
  const size_t nSteps = spec.steps.size();

  std::vector<const PtxLibmFunction*> libmFns;
  if (spec.needsExp) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::EXP, isF64));
  if (spec.needsLog1p) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::LOG1P, isF64));
  if (spec.needsTanh) libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::TANH, isF64));
  const std::string libmPtx = libmFns.empty() ? std::string() : ptxLibmBundleOrThrow(spec.smVersion, spec.ptxIsa, libmFns);

  const std::string kName = kernelPrefix + "_s0_ptx_ewc";
  std::ostringstream os;
  os << ".version " << spec.ptxIsa << "\n"
     << ".target sm_" << spec.smVersion << "\n"
     << ".address_size 64\n\n";
  if (!libmPtx.empty()) {
    os << libmPtx << "\n";
  }
  os << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param ." << (spec.useWideIndex ? "u64" : "u32") << " nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << spec.blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_vec, %p_full, %p_c;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %vu0, %vu1;\n"
     << "  .reg .u64 %rd_argTable, %rd_idx, %rd_ptr, %rd_q, %rd_dc, %rd_off, %rd_or, %rd_rem;\n";
  if (nIn > 0) os << "  .reg .u64 %rd_in<" << nIn << ">;\n";
  if (nOut > 0) os << "  .reg .u64 %rd_out<" << nOut << ">;\n";
  os << "  .reg ." << W << " " << vPfx << "t0, " << vPfx << "t1, " << vPfx << "t2, "
     << vPfx << "lhs, " << vPfx << "rhs, " << vPfx << "res;\n";
  if (nIn > 0) {
    if (spec.vecW == 4) {
      os << "  .reg .f32 %f_iv<" << (nIn * 4) << ">;\n";
    } else {
      os << "  .reg ." << W << " " << vPfx << "in<" << nIn << ">;\n";
    }
  }
  if (nSteps > 0) {
    os << "  .reg ." << W << " " << vPfx << "st<" << nSteps << ">;\n";
  }
  if (spec.vecW == 4 && nOut > 0) {
    os << "  .reg .f32 %f_ov<" << (nOut * 4) << ">;\n";
  }

  os << "  ld.param.u64 %rd_argTable, [argTable];\n";
  for (size_t i = 0; i < nIn; ++i) {
    if (!spec.inputUsed[i]) continue;
    os << "  ld.global.u64 %rd_in" << i << ", [%rd_argTable + " << (i * 8) << "];\n";
  }
  for (size_t o = 0; o < nOut; ++o) {
    os << "  ld.global.u64 %rd_out" << o << ", [%rd_argTable + " << ((nIn + o) * 8) << "];\n";
  }
  os << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << spec.blockX << ", %rd_idx;\n";

  // Preload scalar inputs once before lane work.
  for (size_t i = 0; i < nIn; ++i) {
    if (!spec.inputUsed[i]) continue;
    if (spec.inputLayouts[i].isScalar) {
      const std::string dst = (spec.vecW == 4) ? ("%f_iv" + std::to_string(i * 4)) : (std::string(vPfx) + "in" + std::to_string(i));
      const std::string ptr = "%rd_in" + std::to_string(i);
      emitPtxElemLoadScalar(os, spec.inputTypes[i], isF64, dst.c_str(), ptr.c_str());
    }
  }

  auto emitEvalSteps = [&](int laneIdx, bool vecStore) {
    auto loadOpndReg = [&](const CpuDirectChainOperand& opnd, const char* targetReg) -> std::string {
      if (opnd.kind == CpuDirectChainOperandKind::CONST) {
        os << "  mov." << W << " " << targetReg << ", "
           << (isF64 ? ptxHexF64(opnd.constant) : ptxHexF32(static_cast<float>(opnd.constant))) << ";\n";
        return std::string(targetReg);
      }
      if (opnd.kind == CpuDirectChainOperandKind::INTERNAL) {
        return std::string(vPfx) + "st" + std::to_string(opnd.index);
      }
      if (spec.vecW == 4) {
        const size_t base = static_cast<size_t>(opnd.index) * 4;
        const size_t slot = spec.inputLayouts[static_cast<size_t>(opnd.index)].isScalar
                                ? base
                                : (base + static_cast<size_t>(laneIdx));
        return "%f_iv" + std::to_string(slot);
      }
      return std::string(vPfx) + "in" + std::to_string(opnd.index);
    };

    for (size_t s = 0; s < nSteps; ++s) {
      const CpuDirectChainStep& st = spec.steps[s];
      const std::string lhsR = loadOpndReg(st.arg0, (std::string(vPfx) + "lhs").c_str());
      const std::string rhsR = (st.arg1.kind != CpuDirectChainOperandKind::NONE)
                                   ? loadOpndReg(st.arg1, (std::string(vPfx) + "rhs").c_str())
                                   : std::string();
      const std::string resR = std::string(vPfx) + "res";
      emitPtxElemwiseOp(os, st.op, isF64, st.outType, spec.stepSiluRoundTypes[s],
                        lhsR.c_str(), rhsR.c_str(), resR.c_str());
      if (st.kernelOutIdx >= 0) {
        const size_t oi = static_cast<size_t>(st.kernelOutIdx);
        if (vecStore) {
          os << "  mov.f32 %f_ov" << (oi * 4 + static_cast<size_t>(laneIdx)) << ", %f_res;\n";
        } else {
          const int oB = cudaDirectElemBytes(spec.outputTypes[oi]);
          const std::string outBase = "%rd_out" + std::to_string(oi);
          emitPtxLayoutAddr(os, "%rd_idx", spec.outputLayouts[oi], outBase.c_str(), oB, "%rd_ptr");
          emitPtxElemStoreScalar(os, spec.outputTypes[oi], isF64, "%rd_ptr", resR.c_str());
        }
      }
      const std::string stR = std::string(vPfx) + "st" + std::to_string(s);
      os << "  mov." << W << " " << stR << ", " << resR << ";\n";
      emitPtxStorageRoundVal(os, st.outType, isF64, stR.c_str());
    }
  };

  auto emitScalarElem = [&]() {
    for (size_t i = 0; i < nIn; ++i) {
      if (!spec.inputUsed[i] || spec.inputLayouts[i].isScalar) continue;
      const int iB = cudaDirectElemBytes(spec.inputTypes[i]);
      const std::string dst = (spec.vecW == 4) ? ("%f_iv" + std::to_string(i * 4)) : (std::string(vPfx) + "in" + std::to_string(i));
      const std::string inBase = "%rd_in" + std::to_string(i);
      emitPtxLayoutAddr(os, "%rd_idx", spec.inputLayouts[i], inBase.c_str(), iB, "%rd_ptr");
      emitPtxElemLoadScalar(os, spec.inputTypes[i], isF64, dst.c_str(), "%rd_ptr");
    }
    emitEvalSteps(0, false);
  };

  if (spec.vecW == 4) {
    os << "  shl.b64 %rd_idx, %rd_idx, 2;\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n"
       << "  add.u64 %rd_rem, %rd_idx, 4;\n"
       << "  setp.le.u64 %p_full, %rd_rem, " << spec.totalElems << ";\n"
       << "  mov.u64 %rd_or, 0;\n";
    for (size_t i = 0; i < nIn; ++i) {
      if (spec.inputUsed[i] && !spec.inputLayouts[i].isScalar) {
        os << "  or.b64 %rd_or, %rd_or, %rd_in" << i << ";\n";
      }
    }
    for (size_t o = 0; o < nOut; ++o) {
      os << "  or.b64 %rd_or, %rd_or, %rd_out" << o << ";\n";
    }
    os << "  and.b64 %rd_or, %rd_or, 15;\n"
       << "  setp.eq.u64 %p_vec, %rd_or, 0;\n"
       << "  and.pred %p_vec, %p_vec, %p_full;\n"
       << "  @!%p_vec bra SCALAR_LOOP;\n";
    for (size_t i = 0; i < nIn; ++i) {
      if (!spec.inputUsed[i] || spec.inputLayouts[i].isScalar) continue;
      const int iB = cudaDirectElemBytes(spec.inputTypes[i]);
      const std::string inBase = "%rd_in" + std::to_string(i);
      emitPtxLayoutAddr(os, "%rd_idx", spec.inputLayouts[i], inBase.c_str(), iB, "%rd_ptr");
      const std::string r0 = "%f_iv" + std::to_string(i * 4 + 0);
      const std::string r1 = "%f_iv" + std::to_string(i * 4 + 1);
      const std::string r2 = "%f_iv" + std::to_string(i * 4 + 2);
      const std::string r3 = "%f_iv" + std::to_string(i * 4 + 3);
      emitPtxElemLoadVec4F32(os, spec.inputTypes[i], "%rd_ptr", r0.c_str(), r1.c_str(), r2.c_str(), r3.c_str());
    }
    for (int lane = 0; lane < 4; ++lane) {
      emitEvalSteps(lane, true);
    }
    for (size_t o = 0; o < nOut; ++o) {
      const int oB = cudaDirectElemBytes(spec.outputTypes[o]);
      const std::string outBase = "%rd_out" + std::to_string(o);
      emitPtxLayoutAddr(os, "%rd_idx", spec.outputLayouts[o], outBase.c_str(), oB, "%rd_ptr");
      const std::string r0 = "%f_ov" + std::to_string(o * 4 + 0);
      const std::string r1 = "%f_ov" + std::to_string(o * 4 + 1);
      const std::string r2 = "%f_ov" + std::to_string(o * 4 + 2);
      const std::string r3 = "%f_ov" + std::to_string(o * 4 + 3);
      emitPtxElemStoreVec4F32(os, spec.outputTypes[o], "%rd_ptr", r0.c_str(), r1.c_str(), r2.c_str(), r3.c_str());
    }
    os << "  bra EXIT;\n"
       << "SCALAR_LOOP:\n"
       << "  min.u64 %rd_rem, %rd_rem, " << spec.totalElems << ";\n"
       << "SCALAR_ITER:\n"
       << "  setp.ge.u64 %p_oob, %rd_idx, %rd_rem;\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarElem();
    os << "  add.u64 %rd_idx, %rd_idx, 1;\n"
       << "  bra SCALAR_ITER;\n";
  } else {
    os << "  setp.ge.u64 %p_oob, %rd_idx, " << spec.totalElems << ";\n"
       << "  @%p_oob bra EXIT;\n";
    emitScalarElem();
  }
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  TritonIRModule out{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = tritonStageArguments(kernel, stages.stages[0], stages.scratch, memberSlots);
  out.numWarps = spec.blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = spec.useWideIndex;
  out.sharedMemBytes = 0;
  return out;
}

#endif  // SD_CUDA

}  // namespace

std::string tritonRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                 const std::vector<LongType>& segmentOutputs) {
  if (members.empty()) return "an empty range";
  TritonExprLane lane;
  if (members.size() == 1) return kernelspec::admitDispatch(lane, tritonKernelLane(), members.front()).text();
  // A stateful draw needs its own ordered dispatch (dispatchDrawsRuntimeState,
  // the one stateful-draw predicate). A member's other RUNTIME_STATE operands
  // are range arguments the stage binds per member (TritonKernelArg::
  // runtimeMember / randomSlotIndex); the shared range planner states its own
  // rule for a SHAPE_TABLE (planDispatchRange).
  for (const kernelspec::RowDispatch& member : members)
    if (kernelspec::dispatchDrawsRuntimeState(member)) return "a chained range carries no runtime state";
  // Fast early-out for non-leading dedicated SERIAL_FMA matmuls (mIdx > 0) before running
  // full admitDispatchRange, since a non-leading serial-FMA matmul can never fuse into a prior op.
  if (TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA ||
      TritonTargetTraits::currentTarget() == TritonGpuTarget::CPU) {
    const bool isCuda = TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA;
    const kernelspec::LaneTableTraits& traits = tritonKernelLane().traits;
    for (size_t mIdx = 1; mIdx < members.size(); ++mIdx) {
      const kernelspec::RowDispatch& member = members[mIdx];
      if (member.kind == kernelspec::RowProgramKind::MATMUL && member.slot.opName == "matmul") {
        const kernelspec::DispatchKernel mKernel = kernelspec::dispatchKernelOf(member);
        const kernelspec::KernelStages mStages = kernelspec::dispatchStages(member, traits);
        CudaSerialMatmulSpec cudaSingle;
        CpuSerialMatmulSpec cpuSingle;
        const bool singleMatched = isCuda ? planCudaSerialMatmulSingle(member, mKernel, mStages, cudaSingle)
                                          : planCpuSerialMatmulSingle(member, mKernel, mStages, cpuSingle);
        if (singleMatched) {
          return isCuda ? "matmul uses dedicated coalesced shared-memory PTX lowering"
                        : "matmul uses dedicated vectorized CPU SERIAL_FMA lowering";
        }
      }
    }
  }
  const std::string baseRejection =
      kernelspec::admitDispatchRange(lane, tritonKernelLane(), members, segmentOutputs).text();
  if (!baseRejection.empty()) return baseRejection;
  // Keep NVIDIA CUDA and Triton-CPU SERIAL_FMA matmuls on their dedicated
  // vectorized emitters (either standalone or as a fused [matmul, cast] pair),
  // mirroring VulkanGraphBackend's planVulkanCoalescedMatmulRange guard so
  // longer chains never pull a matmul into the generic MLIR loop.
  if (TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA ||
      TritonTargetTraits::currentTarget() == TritonGpuTarget::CPU) {
    const bool isCuda = TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA;
    const kernelspec::LaneTableTraits& traits = tritonKernelLane().traits;
    for (size_t mIdx = 0; mIdx < members.size(); ++mIdx) {
      const kernelspec::RowDispatch& member = members[mIdx];
      if (member.kind == kernelspec::RowProgramKind::MATMUL && member.slot.opName == "matmul") {
        const kernelspec::DispatchKernel mKernel = kernelspec::dispatchKernelOf(member);
        const kernelspec::KernelStages mStages = kernelspec::dispatchStages(member, traits);
        CudaSerialMatmulSpec cudaSingle;
        CpuSerialMatmulSpec cpuSingle;
        const bool singleMatched = isCuda ? planCudaSerialMatmulSingle(member, mKernel, mStages, cudaSingle)
                                          : planCpuSerialMatmulSingle(member, mKernel, mStages, cpuSingle);
        if (singleMatched) {
          if (mIdx == 0) {
            const kernelspec::DispatchRangePlan rangePlan =
                kernelspec::planDispatchRange(members, segmentOutputs);
            if (rangePlan.ok()) {
              const kernelspec::KernelStages rStages =
                  kernelspec::dispatchRangeStages(members, rangePlan, traits);
              CudaSerialMatmulSpec cudaRange;
              CpuSerialMatmulSpec cpuRange;
              const bool rangeMatched = isCuda ? planCudaSerialMatmulRange(members, rangePlan, rStages, cudaRange)
                                               : planCpuSerialMatmulRange(members, rangePlan, rStages, cpuRange);
              if (rangeMatched) {
                continue;
              }
            }
          }
          return isCuda ? "matmul uses dedicated coalesced shared-memory PTX lowering"
                        : "matmul uses dedicated vectorized CPU SERIAL_FMA lowering";
        }
      }
    }
  }
  return "";
}

std::string tritonAdmittedRangeRejection(const std::vector<kernelspec::RowDispatch>& members,
                                         const std::vector<LongType>& segmentOutputs,
                                         const kernelspec::DispatchRangePlan& plan) {
  if (members.empty()) return "an empty range";
  if (members.size() == 1) return "";
  for (const kernelspec::RowDispatch& member : members)
    if (kernelspec::dispatchDrawsRuntimeState(member)) return "a chained range carries no runtime state";
  const bool isCudaOrCpu = TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA ||
                           TritonTargetTraits::currentTarget() == TritonGpuTarget::CPU;
  const bool isCuda = TritonTargetTraits::currentTarget() == TritonGpuTarget::NVIDIA;
  const kernelspec::KernelLane<TritonExprLane>& tables = tritonKernelLane();
  const kernelspec::LaneTableTraits& traits = tables.traits;
  if (isCudaOrCpu) {
    for (size_t mIdx = 1; mIdx < members.size(); ++mIdx) {
      const kernelspec::RowDispatch& member = members[mIdx];
      if (member.kind == kernelspec::RowProgramKind::MATMUL && member.slot.opName == "matmul") {
        const kernelspec::DispatchKernel mKernel = kernelspec::dispatchKernelOf(member);
        const kernelspec::KernelStages mStages = kernelspec::dispatchStages(member, traits);
        CudaSerialMatmulSpec cudaSingle;
        CpuSerialMatmulSpec cpuSingle;
        const bool singleMatched = isCuda ? planCudaSerialMatmulSingle(member, mKernel, mStages, cudaSingle)
                                          : planCpuSerialMatmulSingle(member, mKernel, mStages, cpuSingle);
        if (singleMatched) {
          return isCuda ? "matmul uses dedicated coalesced shared-memory PTX lowering"
                        : "matmul uses dedicated vectorized CPU SERIAL_FMA lowering";
        }
      }
    }
  }
  const kernelspec::DeviceProfile& device = kernelspec::row_dispatch::admissionDevice(members.front());
  kernelspec::AdmissionDeviceScope scope(device);
  std::vector<kernelspec::SlotOperand> outputs;
  outputs.reserve(members.size());
  for (const kernelspec::RowDispatch& member : members)
    outputs.insert(outputs.end(), member.slot.outputs.begin(), member.slot.outputs.end());
  const std::string workingSet = kernelspec::dispatchWorkingSetRejection(outputs, device);
  if (!workingSet.empty()) return workingSet;
  if (!traits.retypesStorageViewsInRange) {
    const std::string retype = kernelspec::storageRetypeEdgeRejection(members);
    if (!retype.empty()) return retype;
  }
  if (!traits.bindsRangeShapeTable) {
    for (size_t m = 0; m < members.size(); ++m) {
      for (size_t state = 0; state < members[m].runtimeState.size(); ++state) {
        if (kernelspec::runtimeStateContent(members[m], state) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
          return "member " + std::to_string(m) + " (" + kernelspec::row_dispatch::memberName(members[m]) +
                 ") carries a SHAPE_TABLE, which " + std::string(tables.tensors.laneName()) +
                 " binds only per dispatch (LaneTableTraits::bindsRangeShapeTable, ADR-0194 R1)";
        }
      }
    }
  }
  if (!plan.ok()) return plan.rejection;
  const kernelspec::KernelStages stages = kernelspec::dispatchRangeStages(members, plan, traits);
  if (!stages.ok()) return stages.rejection;
  const size_t scheduled = plan.producer >= 0 ? static_cast<size_t>(plan.producer) : 0;
  for (size_t m = 0; m < members.size(); ++m) {
    if (m == scheduled) continue;
    // Every member already passed single-member admission (dispatchStages); dispatchRangeMemberStages
    // only adds SHAPE_TABLE rowExtents remapping, which is non-empty solely when mapReadsShapeTableExtents.
    if (!members[m].mapReadsShapeTableExtents) continue;
    const kernelspec::KernelStages own = kernelspec::dispatchRangeMemberStages(members, plan, traits, m);
    if (!own.ok()) return own.rejection;
  }
  const kernelspec::RouteVerdict widthRej = kernelspec::dispatchStageWidthRejection(stages, traits);
  if (!widthRej.empty()) return widthRej.text();
  if (isCudaOrCpu) {
    const kernelspec::RowDispatch& lead = members[0];
    if (lead.kind == kernelspec::RowProgramKind::MATMUL && lead.slot.opName == "matmul") {
      const kernelspec::DispatchKernel mKernel = kernelspec::dispatchKernelOf(lead);
      const kernelspec::KernelStages mStages = kernelspec::dispatchStages(lead, traits);
      CudaSerialMatmulSpec cudaSingle;
      CpuSerialMatmulSpec cpuSingle;
      const bool singleMatched = isCuda ? planCudaSerialMatmulSingle(lead, mKernel, mStages, cudaSingle)
                                        : planCpuSerialMatmulSingle(lead, mKernel, mStages, cpuSingle);
      if (singleMatched) {
        CudaSerialMatmulSpec cudaRange;
        CpuSerialMatmulSpec cpuRange;
        const bool rangeMatched = isCuda ? planCudaSerialMatmulRange(members, plan, stages, cudaRange)
                                         : planCpuSerialMatmulRange(members, plan, stages, cpuRange);
        if (!rangeMatched) {
          return isCuda ? "matmul uses dedicated coalesced shared-memory PTX lowering"
                        : "matmul uses dedicated vectorized CPU SERIAL_FMA lowering";
        }
      }
    }
  }
  (void)segmentOutputs;
  return "";
}

std::string emitTritonStages(const std::vector<kernelspec::RowDispatch>& members, const std::vector<int>& memberSlots,
                             const std::vector<LongType>& segmentOutputs, const std::string& kernelPrefix,
                             TritonStagedDispatch& out) {
  out = TritonStagedDispatch();
  if (members.empty() || members.size() != memberSlots.size()) return "the range names no members";
  const kernelspec::KernelLane<TritonExprLane>& tables = tritonKernelLane();
  const bool single = members.size() == 1;
  kernelspec::DispatchKernel kernel;
  kernelspec::KernelStages stages;
  kernelspec::DispatchRangePlan rangePlan;
  if (single) {
    kernel = kernelspec::dispatchKernelOf(members.front());
    stages = kernelspec::dispatchStages(members.front(), tables.traits);
  } else {
    rangePlan = kernelspec::planDispatchRange(members, segmentOutputs);
    if (!rangePlan.ok()) return rangePlan.rejection;
    kernel = rangePlan.kernel;
    stages = kernelspec::dispatchRangeStages(members, rangePlan, tables.traits);
  }
  if (!stages.ok()) return stages.rejection;
  // Every RUNTIME_STATE input names one operand of one member
  // (DispatchKernel::runtimeStateSources), which tritonStageArguments binds.
  size_t runtimeInputs = 0;
  for (const kernelspec::SlotOperand& operand : kernel.inputs)
    if (operand.role == kernelspec::OperandRole::RUNTIME_STATE) ++runtimeInputs;
  if (runtimeInputs != kernel.runtimeStateSources.size())
    return "the dispatch kernel names " + std::to_string(kernel.runtimeStateSources.size()) +
           " runtime state sources for " + std::to_string(runtimeInputs) + " runtime state inputs";
  for (const kernelspec::DispatchKernel::RuntimeStateSource& source : kernel.runtimeStateSources) {
    if (source.rangeShapeTable()) continue;
    if (source.member < 0 || static_cast<size_t>(source.member) >= members.size() || source.state < 0 ||
        static_cast<size_t>(source.state) >= members[static_cast<size_t>(source.member)].runtimeState.size())
      return "a runtime state source names no operand of the range";
  }
  const std::string order = kernelspec::stageLaunchOrder(stages, out.launchOrder);
  if (!order.empty()) return order;
  out.scratch = stages.scratch;
  out.rangeKernel = kernel;
  out.randomDrawCount = single ? members.front().randomDrawCount : 0;

  if (stages.stages.size() == 1) {
    auto logDirectGenerated = [&]() {
      const char* laneName = tables.tensors.laneName();
      for (const kernelspec::RowDispatch& member : members) {
        kernelspec::row_dispatch::logGenerated(laneName, member);
      }
    };
    CudaSerialMatmulSpec matmulSpec;
    const bool matched = single ? planCudaSerialMatmulSingle(members.front(), kernel, stages, matmulSpec)
                                : planCudaSerialMatmulRange(members, rangePlan, stages, matmulSpec);
    if (matched) {
      out.stages.push_back(emitCudaSerialMatmulPtx(matmulSpec, kernel, stages, memberSlots, kernelPrefix, !single));
      logDirectGenerated();
      return "";
    }
    if (single) {
      CudaFlashAttentionSpec attnSpec;
      if (planCudaFlashAttentionSingle(members.front(), kernel, stages, attnSpec)) {
        out.stages.push_back(emitCudaFlashAttentionPtx(attnSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
      CudaRmsNormSpec rmsSpec;
      if (planCudaRmsNormSingle(members.front(), kernel, stages, rmsSpec)) {
        out.stages.push_back(emitCudaRmsNormPtx(rmsSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
#ifdef SD_CUDA
      CudaSmallReduceMeanSpec cudaRedMeanSpec;
      if (planCudaSmallReduceMeanSingle(members.front(), kernel, stages, cudaRedMeanSpec)) {
        out.stages.push_back(
            emitCudaSmallReduceMeanPtx(cudaRedMeanSpec, kernel, stages, memberSlots, kernelPrefix, false));
        logDirectGenerated();
        return "";
      }
      CudaDirectCastSpec cudaCastSpec;
      if (planCudaDirectCastSingle(members.front(), kernel, stages, cudaCastSpec)) {
        out.stages.push_back(emitCudaDirectCastPtx(cudaCastSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
      CudaDirectElemwiseSpec cudaEwSpec;
      if (planCudaDirectElemwiseSingle(members.front(), kernel, stages, cudaEwSpec)) {
        out.stages.push_back(emitCudaDirectElemwisePtx(cudaEwSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
#endif
    } else {
#ifdef SD_CUDA
      CudaSmallReduceMeanSpec cudaRedMeanRangeSpec;
      if (planCudaSmallReduceMeanRange(members, rangePlan, stages, cudaRedMeanRangeSpec)) {
        out.stages.push_back(
            emitCudaSmallReduceMeanPtx(cudaRedMeanRangeSpec, kernel, stages, memberSlots, kernelPrefix, true));
        logDirectGenerated();
        return "";
      }
      CudaDirectElemwiseChainSpec cudaChainSpec;
      if (planCudaDirectElemwiseChain(members, rangePlan, stages, cudaChainSpec)) {
        out.stages.push_back(emitCudaDirectElemwiseChainPtx(cudaChainSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
#endif
    }
    CpuSerialMatmulSpec cpuSpec;
    const bool cpuMatched = single ? planCpuSerialMatmulSingle(members.front(), kernel, stages, cpuSpec)
                                   : planCpuSerialMatmulRange(members, rangePlan, stages, cpuSpec);
    if (cpuMatched) {
      out.stages.push_back(emitCpuSerialMatmulMlir(cpuSpec, kernel, stages, memberSlots, kernelPrefix, !single));
      logDirectGenerated();
      return "";
    }
    if (single) {
      CpuDirectCastSpec castSpec;
      if (planCpuDirectCastSingle(members.front(), kernel, stages, castSpec)) {
        out.stages.push_back(emitCpuDirectCastMlir(castSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
      CpuDirectElemwiseSpec ewSpec;
      if (planCpuDirectElemwiseSingle(members.front(), kernel, stages, ewSpec)) {
        out.stages.push_back(emitCpuDirectElemwiseMlir(ewSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
    } else {
      CpuDirectElemwiseChainSpec chainSpec;
      if (planCpuDirectElemwiseChain(members, rangePlan, stages, chainSpec)) {
        out.stages.push_back(emitCpuDirectElemwiseChainMlir(chainSpec, kernel, stages, memberSlots, kernelPrefix));
        logDirectGenerated();
        return "";
      }
    }
  }

  for (size_t s = 0; s < stages.stages.size(); ++s) {
    auto* context = acquireTritonMlirContext_();
    mlir::OpBuilder builder(context);
    TritonExprLane lane;
    lane.builder = &builder;
    lane.loc = builder.getUnknownLoc();
    lane.kernelPrefix = kernelPrefix + "_s" + std::to_string(s);
    try {
      if (single)
        kernelspec::emitDispatchStage(lane, tables, members.front(), s);
      else
        kernelspec::emitDispatchRangeStage(lane, tables, members, segmentOutputs, s);
    } catch (const std::exception& error) {
      if (lane.module) lane.module.erase();
      releaseTritonMlirContext_(context);
      for (TritonIRModule& built : out.stages) releaseTritonIRModule(built);
      out.stages.clear();
      return std::string("stage ") + std::to_string(s) + " emission: " + error.what();
    }
    TritonIRModule stageModule;
    stageModule.mlirModule = new mlir::ModuleOp(lane.module);
    stageModule.mlirContext = context;
    stageModule.kernelName = lane.kernelName;
    stageModule.args = tritonStageArguments(kernel, stages.stages[s], stages.scratch, memberSlots);
    stageModule.numWarps = lane.numWarps;
    stageModule.numStages = 1;
    stageModule.gridX = static_cast<unsigned int>(lane.geometry.gridX);
    stageModule.gridY = 1;
    stageModule.gridZ = 1;
    stageModule.blockX = static_cast<unsigned int>(lane.numWarps * kTritonWarpInvocations);
    stageModule.blockY = 1;
    stageModule.blockZ = 1;
    stageModule.valid = true;
    stageModule.useIndirectArgs = true;
    stageModule.useWideIndex = lane.wideIndex;
    out.stages.push_back(stageModule);
  }
  return "";
}

void releaseTritonIRModule(TritonIRModule& module) {
  if (module.mlirModule != nullptr) {
    auto* owned = static_cast<mlir::ModuleOp*>(module.mlirModule);
    if (*owned) owned->erase();
    delete owned;
    module.mlirModule = nullptr;
  }
  if (module.mlirContext != nullptr) {
    releaseTritonMlirContext_(static_cast<mlir::MLIRContext*>(module.mlirContext));
    module.mlirContext = nullptr;
  }
}

#ifdef SD_CUDA
namespace {

bool cudaFusedSupportedStorage(DataType dt, int smVersion) {
  if (dt == DataType::FLOAT32 || dt == DataType::HALF) return true;
  if (dt == DataType::BFLOAT16) return smVersion >= 80;
  return false;
}

}  // namespace

bool emitCudaGroupedRmsNormFusedPtx(const CudaGroupedRmsNormFusedSpec& spec,
                                    const std::string& kernelPrefix,
                                    TritonIRModule& out) {
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  if (smVersion < 70) return false;
  const char* ptxIsa = cudaSerialMatmulPtxIsa(smVersion);
  if (ptxIsa == nullptr) return false;
  if (spec.rows < 1 || spec.rows > 2147483647LL || spec.cols < 1 || spec.cols > 8192) return false;
  if (spec.blockThreads < 32 || spec.blockThreads > 256 || (spec.blockThreads & (spec.blockThreads - 1)) != 0) {
    return false;
  }
  if (!spec.writeFp32Out && !spec.writeCastOut) return false;
  if (!cudaFusedSupportedStorage(spec.xArg.dtype, smVersion)) return false;
  if (spec.hasGamma && !cudaFusedSupportedStorage(spec.gammaArg.dtype, smVersion)) return false;
  if (spec.hasScale && (spec.scaleRows < 1 || (spec.rows % spec.scaleRows) != 0 ||
                        !cudaFusedSupportedStorage(spec.scaleArg.dtype, smVersion))) {
    return false;
  }
  if (spec.writeFp32Out && spec.fp32OutArg.dtype != DataType::FLOAT32) return false;
  if (spec.writeCastOut && !cudaFusedSupportedStorage(spec.castOutArg.dtype, smVersion)) return false;

  std::vector<TritonKernelArg> args;
  const int xIdx = static_cast<int>(args.size());
  args.push_back(spec.xArg);
  int gIdx = -1;
  if (spec.hasGamma) {
    gIdx = static_cast<int>(args.size());
    args.push_back(spec.gammaArg);
  }
  int scIdx = -1;
  if (spec.hasScale) {
    scIdx = static_cast<int>(args.size());
    args.push_back(spec.scaleArg);
  }
  int oFp32Idx = -1;
  if (spec.writeFp32Out) {
    oFp32Idx = static_cast<int>(args.size());
    args.push_back(spec.fp32OutArg);
  }
  int oCastIdx = -1;
  if (spec.writeCastOut) {
    oCastIdx = static_cast<int>(args.size());
    args.push_back(spec.castOutArg);
  }

  const int xB = cudaSerialMatmulElemBytes(spec.xArg.dtype);
  const int gB = spec.hasGamma ? cudaSerialMatmulElemBytes(spec.gammaArg.dtype) : 4;
  const int scB = spec.hasScale ? cudaSerialMatmulElemBytes(spec.scaleArg.dtype) : 4;
  const int cB = spec.writeCastOut ? cudaSerialMatmulElemBytes(spec.castOutArg.dtype) : 4;
  const int numWarps = spec.blockThreads / 32;
  const int iters = static_cast<int>((spec.cols + spec.blockThreads - 1) / spec.blockThreads);
  const int fullIters = static_cast<int>(spec.cols / spec.blockThreads);
  const bool useWideIndex = (spec.rows * spec.cols) > 2147483647LL;
  const std::string kName = kernelPrefix + "_s0_hc_rms_norm";
  const std::string colsHex = formatPtxF32Hex(static_cast<float>(spec.cols));
  const std::string epsHex = formatPtxF32Hex(spec.epsilon);

  const auto emitLoadRaw = [](std::ostringstream& s, DataType dt, const char* dstRaw, const char* gAddr64, int immOff) {
    if (dt == DataType::FLOAT32) {
      s << "  ld.global.nc.f32 " << dstRaw << ", [" << gAddr64 << " + " << immOff << "];\n";
    } else {
      s << "  ld.global.nc.b16 " << dstRaw << ", [" << gAddr64 << " + " << immOff << "];\n";
    }
  };
  const auto emitUnpackRawToF32 = [](std::ostringstream& s, DataType dt, const char* dstF, const char* srcRaw) {
    if (dt == DataType::FLOAT32) {
      if (std::string(dstF) != std::string(srcRaw)) s << "  mov.f32 " << dstF << ", " << srcRaw << ";\n";
    } else if (dt == DataType::HALF) {
      s << "  cvt.f32.f16 " << dstF << ", " << srcRaw << ";\n";
    } else {
      s << "  cvt.u32.u16 %r_bf, " << srcRaw << ";\n"
        << "  shl.b32 %r_bf, %r_bf, 16;\n"
        << "  mov.b32 " << dstF << ", %r_bf;\n";
    }
  };
  const auto emitStoreOff = [](std::ostringstream& s, DataType dt, const char* gAddr64, int immOff, const char* srcF) {
    if (dt == DataType::HALF) {
      s << "  cvt.rn.f16.f32 %h_out, " << srcF << ";\n"
        << "  st.global.b16 [" << gAddr64 << " + " << immOff << "], %h_out;\n";
    } else if (dt == DataType::BFLOAT16) {
      s << "  cvt.rn.bf16.f32 %h_out, " << srcF << ";\n"
        << "  st.global.b16 [" << gAddr64 << " + " << immOff << "], %h_out;\n";
    } else {
      s << "  st.global.f32 [" << gAddr64 << " + " << immOff << "], " << srcF << ";\n";
    }
  };

  std::ostringstream os;
  os << ".version " << ptxIsa << "\n"
     << ".target sm_" << smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param ." << (useWideIndex ? "u64" : "u32") << " param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << spec.blockThreads << ", 1, 1\n"
     << "{\n";
  if (numWarps > 1) {
    os << "  .shared .align 16 .f32 sWarp[" << numWarps << "];\n";
  }
  os << "  .reg .pred %p_in, %p_l0;\n"
     << "  .reg .b16 %h_tmp, %h_out;\n"
     << "  .reg .b32 %r_tid, %r_row, %r_warp, %r_lane, %r_col, %r_bf, %r_s, %r_scRow;\n"
     << "  .reg .u64 %rd_tbl, %rd_X, %rd_xRow, %rd_tmp;\n";
  if (spec.hasGamma) os << "  .reg .u64 %rd_G;\n";
  if (spec.hasScale) os << "  .reg .u64 %rd_SC, %rd_scRow;\n";
  if (spec.writeFp32Out) os << "  .reg .u64 %rd_OF, %rd_ofRow;\n";
  if (spec.writeCastOut) os << "  .reg .u64 %rd_OC, %rd_ocRow;\n";
  os << "  .reg .f32 %f_sum, %f_sq, %f_shfl, %f_tot, %f_inv, %f_tmp, %f_mul;\n"
     << "  .reg .f32 %v<" << iters << ">;\n";
  if (fullIters > 0 && spec.xArg.dtype != DataType::FLOAT32) {
    os << "  .reg .b16 %hx<" << fullIters << ">;\n";
  }
  if (numWarps > 1) {
    os << "  .reg .f32 %w<" << numWarps << ">;\n";
  }

  os << "\n"
     << "  mov.u32 %r_row, %ctaid.x;\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_X, [%rd_tbl + " << (xIdx * 8) << "];\n";
  if (spec.hasGamma) os << "  ld.global.u64 %rd_G, [%rd_tbl + " << (gIdx * 8) << "];\n";
  if (spec.hasScale) os << "  ld.global.u64 %rd_SC, [%rd_tbl + " << (scIdx * 8) << "];\n";
  if (spec.writeFp32Out) os << "  ld.global.u64 %rd_OF, [%rd_tbl + " << (oFp32Idx * 8) << "];\n";
  if (spec.writeCastOut) os << "  ld.global.u64 %rd_OC, [%rd_tbl + " << (oCastIdx * 8) << "];\n";

  os << "  cvt.u64.u32 %rd_tmp, %r_row;\n"
     << "  mad.lo.u64 %rd_xRow, %rd_tmp, " << (spec.cols * xB) << ", %rd_X;\n";
  if (spec.writeFp32Out) {
    os << "  mad.lo.u64 %rd_ofRow, %rd_tmp, " << (spec.cols * 4) << ", %rd_OF;\n";
  }
  if (spec.writeCastOut) {
    os << "  mad.lo.u64 %rd_ocRow, %rd_tmp, " << (spec.cols * cB) << ", %rd_OC;\n";
  }
  if (spec.hasScale) {
    int pow2Shift = 0;
    if (spec.scaleRows == 1) {
      os << "  mov.u64 %rd_scRow, %rd_SC;\n";
    } else if (isPowerOfTwoPositive(spec.scaleRows, pow2Shift)) {
      os << "  and.b32 %r_scRow, %r_row, " << (spec.scaleRows - 1) << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_scRow;\n"
         << "  mad.lo.u64 %rd_scRow, %rd_tmp, " << (spec.cols * scB) << ", %rd_SC;\n";
    } else {
      os << "  rem.u32 %r_scRow, %r_row, " << spec.scaleRows << ";\n"
         << "  cvt.u64.u32 %rd_tmp, %r_scRow;\n"
         << "  mad.lo.u64 %rd_scRow, %rd_tmp, " << (spec.cols * scB) << ", %rd_SC;\n";
    }
  }

  os << "  cvt.u64.u32 %rd_tmp, %r_tid;\n"
     << "  mad.lo.u64 %rd_xRow, %rd_tmp, " << xB << ", %rd_xRow;\n";
  if (spec.hasGamma) os << "  mad.lo.u64 %rd_G, %rd_tmp, " << gB << ", %rd_G;\n";
  if (spec.hasScale) os << "  mad.lo.u64 %rd_scRow, %rd_tmp, " << scB << ", %rd_scRow;\n";
  if (spec.writeFp32Out) os << "  mad.lo.u64 %rd_ofRow, %rd_tmp, 4, %rd_ofRow;\n";
  if (spec.writeCastOut) os << "  mad.lo.u64 %rd_ocRow, %rd_tmp, " << cB << ", %rd_ocRow;\n";

  os << "  mov.f32 %f_sum, 0f00000000;\n";
  for (int k = 0; k < fullIters; ++k) {
    const int kBase = k * spec.blockThreads;
    const std::string xDst = (spec.xArg.dtype == DataType::FLOAT32) ? ("%v" + std::to_string(k)) : ("%hx" + std::to_string(k));
    emitLoadRaw(os, spec.xArg.dtype, xDst.c_str(), "%rd_xRow", kBase * xB);
  }
  for (int k = 0; k < fullIters; ++k) {
    const std::string vReg = "%v" + std::to_string(k);
    if (spec.xArg.dtype != DataType::FLOAT32) {
      const std::string xSrc = "%hx" + std::to_string(k);
      emitUnpackRawToF32(os, spec.xArg.dtype, vReg.c_str(), xSrc.c_str());
    }
    os << "  mul.rn.f32 %f_sq, " << vReg << ", " << vReg << ";\n"
       << "  add.rn.f32 %f_sum, %f_sum, %f_sq;\n";
  }
  for (int k = fullIters; k < iters; ++k) {
    const std::string vReg = "%v" + std::to_string(k);
    const int kBase = k * spec.blockThreads;
    os << "  add.u32 %r_col, %r_tid, " << kBase << ";\n"
       << "  setp.lt.u32 %p_in, %r_col, " << spec.cols << ";\n"
       << "  mov.f32 " << vReg << ", 0f00000000;\n"
       << "  @!%p_in bra L_HC_LOAD_END_" << k << ";\n";
    emitPtxLoadGlobalToF32(os, spec.xArg.dtype, vReg.c_str(), "%rd_xRow", kBase * xB);
    os << "  mul.rn.f32 %f_sq, " << vReg << ", " << vReg << ";\n"
       << "  add.rn.f32 %f_sum, %f_sum, %f_sq;\n"
       << "L_HC_LOAD_END_" << k << ":\n";
  }

  for (int off = 16; off >= 1; off >>= 1) {
    os << "  shfl.sync.down.b32 %f_shfl, %f_sum, " << off << ", 31, 0xffffffff;\n"
       << "  add.rn.f32 %f_sum, %f_sum, %f_shfl;\n";
  }
  if (numWarps == 1) {
    os << "  shfl.sync.idx.b32 %f_tot, %f_sum, 0, 31, 0xffffffff;\n";
  } else {
    os << "  shr.u32 %r_warp, %r_tid, 5;\n"
       << "  and.b32 %r_lane, %r_tid, 31;\n"
       << "  setp.eq.u32 %p_l0, %r_lane, 0;\n"
       << "  mov.u32 %r_s, sWarp;\n"
       << "  @!%p_l0 bra L_HC_SKIP_STORE;\n"
       << "  mad.lo.u32 %r_col, %r_warp, 4, %r_s;\n"
       << "  st.shared.f32 [%r_col], %f_sum;\n"
       << "L_HC_SKIP_STORE:\n"
       << "  bar.sync 0;\n";
    for (int w = 0; w < numWarps; ++w) {
      os << "  ld.shared.f32 %w" << w << ", [%r_s + " << (w * 4) << "];\n";
    }
    for (int off = numWarps / 2; off >= 1; off >>= 1) {
      for (int w = 0; w < off; ++w) {
        os << "  add.rn.f32 %w" << w << ", %w" << w << ", %w" << (w + off) << ";\n";
      }
    }
    os << "  mov.f32 %f_tot, %w0;\n";
  }

  os << "  div.rn.f32 %f_tmp, %f_tot, " << colsHex << ";\n"
     << "  add.rn.f32 %f_tmp, %f_tmp, " << epsHex << ";\n"
     << "  sqrt.rn.f32 %f_tmp, %f_tmp;\n"
     << "  div.rn.f32 %f_inv, 0f3F800000, %f_tmp;\n";

  for (int k = 0; k < iters; ++k) {
    const std::string vReg = "%v" + std::to_string(k);
    const int kBase = k * spec.blockThreads;
    const bool isTail = (k >= fullIters);
    if (isTail) {
      os << "  add.u32 %r_col, %r_tid, " << kBase << ";\n"
         << "  setp.lt.u32 %p_in, %r_col, " << spec.cols << ";\n"
         << "  @!%p_in bra L_HC_STORE_END_" << k << ";\n";
    }
    os << "  mul.rn.f32 %f_tmp, " << vReg << ", %f_inv;\n";
    if (spec.hasGamma) {
      emitPtxLoadGlobalToF32(os, spec.gammaArg.dtype, "%f_mul", "%rd_G", kBase * gB);
      os << "  mul.rn.f32 %f_tmp, %f_tmp, %f_mul;\n";
    }
    if (spec.hasScale) {
      emitPtxLoadGlobalToF32(os, spec.scaleArg.dtype, "%f_mul", "%rd_scRow", kBase * scB);
      os << "  mul.rn.f32 %f_tmp, %f_tmp, %f_mul;\n";
    }
    if (spec.writeFp32Out) {
      emitStoreOff(os, DataType::FLOAT32, "%rd_ofRow", kBase * 4, "%f_tmp");
    }
    if (spec.writeCastOut) {
      emitStoreOff(os, spec.castOutArg.dtype, "%rd_ocRow", kBase * cB, "%f_tmp");
    }
    if (isTail) {
      os << "L_HC_STORE_END_" << k << ":\n";
    }
  }
  os << "  ret;\n"
     << "}\n";

  out = TritonIRModule{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = std::move(args);
  out.numWarps = numWarps;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(spec.rows);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(spec.blockThreads);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = useWideIndex;
  out.sharedMemBytes = 0;
  return true;
}

bool emitCudaHcMixReduceMeanPtx(const CudaHcMixReduceMeanSpec& spec,
                                const std::string& kernelPrefix,
                                TritonIRModule& out) {
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;
  if (spec.outerN < 1 || spec.redCols < 2 || spec.redCols > 32 || spec.innerStride < 1) return false;
  const int64_t rows = spec.outerN * spec.innerStride;
  if (rows < 1 || rows > 2147483647LL) return false;
  if (!cudaFusedSupportedStorage(spec.xArg.dtype, smVersion) ||
      !cudaFusedSupportedStorage(spec.gateArg.dtype, smVersion) ||
      !cudaFusedSupportedStorage(spec.outArg.dtype, smVersion)) {
    return false;
  }

  const int xB = cudaDirectElemBytes(spec.xArg.dtype);
  const int gB = cudaDirectElemBytes(spec.gateArg.dtype);
  const int oB = cudaDirectElemBytes(spec.outArg.dtype);
  const int blockX = (rows >= 256) ? 256 : ((rows >= 128) ? 128 : 64);
  const int64_t gridX = (rows + blockX - 1) / blockX;
  if (gridX < 1 || gridX > 2147483647LL) return false;

  const int64_t xRedStepBytes = spec.innerStride * xB;
  const int64_t gRedStepBytes = spec.innerStride * gB;
  const bool unrollDirect = spec.redCols <= 16 &&
                            (xRedStepBytes * (spec.redCols - 1)) <= 32767LL &&
                            (gRedStepBytes * (spec.redCols - 1)) <= 32767LL;

  std::vector<const PtxLibmFunction*> libmFns;
  libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::EXP, false));
  const std::string libmPtx = ptxLibmBundleOrThrow(smVersion, ptxIsa, libmFns);
  const std::string kName = kernelPrefix + "_s0_hc_mix_mean";

  std::ostringstream os;
  os << ".version " << ptxIsa << "\n"
     << ".target sm_" << smVersion << "\n"
     << ".address_size 64\n\n"
     << libmPtx << "\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param .u32 nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_loop, %p_c;\n"
     << "  .reg .b16 %h_tmp, %h_out;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %r_k;\n"
     << "  .reg .u64 %rd_tbl, %rd_X, %rd_G, %rd_O, %rd_idx, %rd_outer, %rd_inner, %rd_base, %rd_xp, %rd_gp, %rd_op, %rd_tmp;\n"
     << "  .reg .f32 %f_acc, %f_x, %f_g, %f_t0, %f_t1, %f_sig, %f_prod;\n"
     << "  ld.param.u64 %rd_tbl, [argTable];\n"
     << "  ld.global.u64 %rd_X, [%rd_tbl + 0];\n"
     << "  ld.global.u64 %rd_G, [%rd_tbl + 8];\n"
     << "  ld.global.u64 %rd_O, [%rd_tbl + 16];\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << blockX << ", %rd_idx;\n"
     << "  setp.ge.u64 %p_oob, %rd_idx, " << rows << ";\n"
     << "  @%p_oob bra EXIT;\n";

  int innerShift = 0;
  if (spec.innerStride == 1) {
    os << "  mul.lo.u64 %rd_base, %rd_idx, " << spec.redCols << ";\n";
  } else if (isPowerOfTwoPositive(spec.innerStride, innerShift)) {
    os << "  shr.u64 %rd_outer, %rd_idx, " << innerShift << ";\n"
       << "  and.b64 %rd_inner, %rd_idx, " << (spec.innerStride - 1) << ";\n"
       << "  mad.lo.u64 %rd_base, %rd_outer, " << (spec.redCols * spec.innerStride) << ", %rd_inner;\n";
  } else {
    os << "  div.u64 %rd_outer, %rd_idx, " << spec.innerStride << ";\n"
       << "  rem.u64 %rd_inner, %rd_idx, " << spec.innerStride << ";\n"
       << "  mad.lo.u64 %rd_base, %rd_outer, " << (spec.redCols * spec.innerStride) << ", %rd_inner;\n";
  }
  os << "  mad.lo.u64 %rd_xp, %rd_base, " << xB << ", %rd_X;\n"
     << "  mad.lo.u64 %rd_gp, %rd_base, " << gB << ", %rd_G;\n"
     << "  mad.lo.u64 %rd_op, %rd_idx, " << oB << ", %rd_O;\n"
     << "  mov.f32 %f_acc, 0f00000000;\n";

  auto emitStep = [&](int xOff, int gOff) {
    emitPtxLoadGlobalToF32(os, spec.xArg.dtype, "%f_x", "%rd_xp", xOff);
    emitPtxLoadGlobalToF32(os, spec.gateArg.dtype, "%f_g", "%rd_gp", gOff);
    os << "  neg.f32 %f_t0, %f_g;\n";
    emitPtxClampNeg88Pos88(os, false, "%f_t0", "%f_t0");
    emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, false, "%f_t0", "%f_t1");
    os << "  add.rn.f32 %f_t1, 0f3f800000, %f_t1;\n"
       << "  div.rn.f32 %f_sig, 0f3f800000, %f_t1;\n"
       << "  mul.rn.f32 %f_prod, %f_x, %f_sig;\n"
       << "  add.rn.f32 %f_acc, %f_acc, %f_prod;\n";
  };

  if (unrollDirect) {
    for (int64_t k = 0; k < spec.redCols; ++k) {
      emitStep(static_cast<int>(k * xRedStepBytes), static_cast<int>(k * gRedStepBytes));
    }
  } else {
    os << "  mov.u32 %r_k, 0;\n"
       << "RED_LOOP:\n";
    emitStep(0, 0);
    os << "  add.u64 %rd_xp, %rd_xp, " << xRedStepBytes << ";\n"
       << "  add.u64 %rd_gp, %rd_gp, " << gRedStepBytes << ";\n"
       << "  add.u32 %r_k, %r_k, 1;\n"
       << "  setp.lt.u32 %p_loop, %r_k, " << spec.redCols << ";\n"
       << "  @%p_loop bra RED_LOOP;\n";
  }

  int pow2Shift = 0;
  if (isPowerOfTwoPositive(spec.redCols, pow2Shift)) {
    os << "  mul.rn.f32 %f_acc, %f_acc, " << formatPtxF32Hex(1.0f / static_cast<float>(spec.redCols)) << ";\n";
  } else {
    os << "  div.rn.f32 %f_acc, %f_acc, " << formatPtxF32Hex(static_cast<float>(spec.redCols)) << ";\n";
  }
  emitPtxStoreGlobalFromF32(os, spec.outArg.dtype, "%rd_op", "%f_acc");
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  out = TritonIRModule{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = {spec.xArg, spec.gateArg, spec.outArg};
  out.numWarps = blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = false;
  out.sharedMemBytes = 0;
  return true;
}

bool emitCudaHcCombinePtx(const CudaHcCombineSpec& spec,
                          const std::string& kernelPrefix,
                          TritonIRModule& out) {
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  const char* ptxIsa = jitPtxIsaForSm(smVersion);
  if (smVersion < 70 || ptxIsa == nullptr) return false;
  if (spec.outerN < 1 || spec.hc < 1 || spec.innerD < 1) return false;
  const int64_t totalElems = spec.outerN * spec.hc * spec.innerD;
  if (totalElems < 1 || totalElems > 2147483647LL) return false;
  if (!cudaFusedSupportedStorage(spec.resArg.dtype, smVersion) ||
      !cudaFusedSupportedStorage(spec.blkArg.dtype, smVersion) ||
      !cudaFusedSupportedStorage(spec.outArg.dtype, smVersion)) {
    return false;
  }
  if (spec.hasInject && !cudaFusedSupportedStorage(spec.injArg.dtype, smVersion)) return false;

  const int rB = cudaDirectElemBytes(spec.resArg.dtype);
  const int bB = cudaDirectElemBytes(spec.blkArg.dtype);
  const int iB = spec.hasInject ? cudaDirectElemBytes(spec.injArg.dtype) : 4;
  const int oB = cudaDirectElemBytes(spec.outArg.dtype);

  const bool useVec4 = ((spec.innerD % 4) == 0);
  const int64_t dUnits = useVec4 ? (spec.innerD / 4) : spec.innerD;
  const int64_t totalUnits = spec.outerN * spec.hc * dUnits;
  const int blockX = (totalUnits >= 128) ? 64 : 32;
  const int64_t gridX = (totalUnits + blockX - 1) / blockX;
  if (gridX < 1 || gridX > 2147483647LL) return false;

  std::vector<TritonKernelArg> args;
  args.push_back(spec.resArg);
  args.push_back(spec.blkArg);
  int injIdx = -1;
  if (spec.hasInject) {
    injIdx = static_cast<int>(args.size());
    args.push_back(spec.injArg);
  }
  const int outIdx = static_cast<int>(args.size());
  args.push_back(spec.outArg);

  std::string libmPtx;
  if (spec.hasInject && !spec.injectPreScaled) {
    std::vector<const PtxLibmFunction*> libmFns;
    libmFns.push_back(&ptxLibmFunctionFor(sd::kernelspec::ExprOp::EXP, false));
    libmPtx = ptxLibmBundleOrThrow(smVersion, ptxIsa, libmFns);
  }
  const std::string kName = kernelPrefix + "_s0_hc_combine";

  std::ostringstream os;
  os << ".version " << ptxIsa << "\n"
     << ".target sm_" << smVersion << "\n"
     << ".address_size 64\n\n";
  if (!libmPtx.empty()) {
    os << libmPtx << "\n";
  }
  os << ".visible .entry " << kName << "(\n"
     << "  .param .u64 argTable,\n"
     << "  .param .u32 nElements,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << blockX << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_oob, %p_vec, %p_c;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_lo, %h_hi;\n"
     << "  .reg .u32 %r_tid, %r_ctaid, %r_bf, %vu0, %vu1;\n"
     << "  .reg .u64 %rd_tbl, %rd_R, %rd_B, %rd_O, %rd_idx, %rd_row, %rd_d, %rd_outer, %rd_blkIdx, %rd_rp, %rd_bp, %rd_op, %rd_tmp;\n";
  if (spec.hasInject) {
    os << "  .reg .u64 %rd_I, %rd_ip;\n";
  }
  os << "  .reg .f32 %fr0, %fr1, %fr2, %fr3, %fb0, %fb1, %fb2, %fb3, %fo0, %fo1, %fo2, %fo3, %f_w, %f_t0, %f_t1;\n"
     << "  ld.param.u64 %rd_tbl, [argTable];\n"
     << "  ld.global.u64 %rd_R, [%rd_tbl + 0];\n"
     << "  ld.global.u64 %rd_B, [%rd_tbl + 8];\n";
  if (spec.hasInject) {
    os << "  ld.global.u64 %rd_I, [%rd_tbl + " << (injIdx * 8) << "];\n";
  }
  os << "  ld.global.u64 %rd_O, [%rd_tbl + " << (outIdx * 8) << "];\n"
     << "  mov.u32 %r_tid, %tid.x;\n"
     << "  mov.u32 %r_ctaid, %ctaid.x;\n"
     << "  cvt.u64.u32 %rd_idx, %r_tid;\n"
     << "  mad.wide.u32 %rd_idx, %r_ctaid, " << blockX << ", %rd_idx;\n"
     << "  setp.ge.u64 %p_oob, %rd_idx, " << totalUnits << ";\n"
     << "  @%p_oob bra EXIT;\n";

  int dShift = 0;
  if (dUnits == 1) {
    os << "  mov.u64 %rd_row, %rd_idx;\n"
       << "  mov.u64 %rd_d, 0;\n";
  } else if (isPowerOfTwoPositive(dUnits, dShift)) {
    os << "  shr.u64 %rd_row, %rd_idx, " << dShift << ";\n"
       << "  and.b64 %rd_d, %rd_idx, " << (dUnits - 1) << ";\n";
  } else {
    os << "  div.u64 %rd_row, %rd_idx, " << dUnits << ";\n"
       << "  rem.u64 %rd_d, %rd_idx, " << dUnits << ";\n";
  }

  int hcShift = 0;
  if (spec.hc == 1) {
    os << "  mov.u64 %rd_outer, %rd_row;\n";
  } else if (isPowerOfTwoPositive(spec.hc, hcShift)) {
    os << "  shr.u64 %rd_outer, %rd_row, " << hcShift << ";\n";
  } else {
    os << "  div.u64 %rd_outer, %rd_row, " << spec.hc << ";\n";
  }
  os << "  mad.lo.u64 %rd_blkIdx, %rd_outer, " << dUnits << ", %rd_d;\n";

  if (spec.hasInject) {
    os << "  mad.lo.u64 %rd_ip, %rd_row, " << iB << ", %rd_I;\n";
    emitPtxLoadGlobalToF32(os, spec.injArg.dtype, "%f_w", "%rd_ip", 0);
    if (!spec.injectPreScaled) {
      os << "  neg.f32 %f_t0, %f_w;\n";
      emitPtxClampNeg88Pos88(os, false, "%f_t0", "%f_t0");
      emitPtxLibmUnaryCall(os, sd::kernelspec::ExprOp::EXP, false, "%f_t0", "%f_t1");
      os << "  add.rn.f32 %f_t1, 0f3f800000, %f_t1;\n"
         << "  div.rn.f32 %f_w, 0f3f800000, %f_t1;\n";
      if (spec.injScale != 1.0f) {
        os << "  mul.rn.f32 %f_w, %f_w, " << ptxHexF32(spec.injScale) << ";\n";
      }
    }
  }

  if (useVec4) {
    os << "  mad.lo.u64 %rd_rp, %rd_idx, " << (4 * rB) << ", %rd_R;\n"
       << "  mad.lo.u64 %rd_bp, %rd_blkIdx, " << (4 * bB) << ", %rd_B;\n"
       << "  mad.lo.u64 %rd_op, %rd_idx, " << (4 * oB) << ", %rd_O;\n"
       << "  and.b64 %rd_tmp, %rd_rp, " << (4 * rB - 1) << ";\n"
       << "  setp.eq.u64 %p_vec, %rd_tmp, 0;\n"
       << "  and.b64 %rd_tmp, %rd_bp, " << (4 * bB - 1) << ";\n"
       << "  setp.eq.and.u64 %p_vec, %rd_tmp, 0, %p_vec;\n"
       << "  and.b64 %rd_tmp, %rd_op, " << (4 * oB - 1) << ";\n"
       << "  setp.eq.and.u64 %p_vec, %rd_tmp, 0, %p_vec;\n"
       << "  @!%p_vec bra SCALAR_VEC4;\n";
    emitPtxElemLoadVec4F32(os, spec.resArg.dtype, "%rd_rp", "%fr0", "%fr1", "%fr2", "%fr3");
    emitPtxElemLoadVec4F32(os, spec.blkArg.dtype, "%rd_bp", "%fb0", "%fb1", "%fb2", "%fb3");
    for (int j = 0; j < 4; ++j) {
      if (spec.hasInject) {
        os << "  mul.rn.f32 %f_t0, %fb" << j << ", %f_w;\n"
           << "  add.rn.f32 %fo" << j << ", %fr" << j << ", %f_t0;\n";
      } else {
        os << "  add.rn.f32 %fo" << j << ", %fr" << j << ", %fb" << j << ";\n";
      }
    }
    emitPtxElemStoreVec4F32(os, spec.outArg.dtype, "%rd_op", "%fo0", "%fo1", "%fo2", "%fo3");
    os << "  bra EXIT;\n"
       << "SCALAR_VEC4:\n";
    for (int j = 0; j < 4; ++j) {
      emitPtxLoadGlobalToF32(os, spec.resArg.dtype, "%fr0", "%rd_rp", j * rB);
      emitPtxLoadGlobalToF32(os, spec.blkArg.dtype, "%fb0", "%rd_bp", j * bB);
      if (spec.hasInject) {
        os << "  mul.rn.f32 %f_t0, %fb0, %f_w;\n"
           << "  add.rn.f32 %fo0, %fr0, %f_t0;\n";
      } else {
        os << "  add.rn.f32 %fo0, %fr0, %fb0;\n";
      }
      if (j > 0) {
        os << "  add.u64 %rd_tmp, %rd_op, " << (j * oB) << ";\n";
        emitPtxStoreGlobalFromF32(os, spec.outArg.dtype, "%rd_tmp", "%fo0");
      } else {
        emitPtxStoreGlobalFromF32(os, spec.outArg.dtype, "%rd_op", "%fo0");
      }
    }
  } else {
    os << "  mad.lo.u64 %rd_rp, %rd_idx, " << rB << ", %rd_R;\n"
       << "  mad.lo.u64 %rd_bp, %rd_blkIdx, " << bB << ", %rd_B;\n"
       << "  mad.lo.u64 %rd_op, %rd_idx, " << oB << ", %rd_O;\n";
    emitPtxLoadGlobalToF32(os, spec.resArg.dtype, "%fr0", "%rd_rp", 0);
    emitPtxLoadGlobalToF32(os, spec.blkArg.dtype, "%fb0", "%rd_bp", 0);
    if (spec.hasInject) {
      os << "  mul.rn.f32 %f_t0, %fb0, %f_w;\n"
         << "  add.rn.f32 %fo0, %fr0, %f_t0;\n";
    } else {
      os << "  add.rn.f32 %fo0, %fr0, %fb0;\n";
    }
    emitPtxStoreGlobalFromF32(os, spec.outArg.dtype, "%rd_op", "%fo0");
  }
  os << "EXIT:\n"
     << "  ret;\n"
     << "}\n";

  out = TritonIRModule{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = std::move(args);
  out.numWarps = blockX / 32;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(blockX);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = false;
  out.sharedMemBytes = 0;
  return true;
}

bool emitCudaQsaPoolRmsNormPtx(const CudaQsaPoolRmsNormSpec& spec,
                               const std::string& kernelPrefix,
                               TritonIRModule& out) {
  if (TritonTargetTraits::currentTarget() != TritonGpuTarget::NVIDIA) return false;
  const int smVersion = parseCudaSmVersion(TritonTargetTraits::currentArch());
  if (smVersion < 70) return false;
  const char* ptxIsa = cudaSerialMatmulPtxIsa(smVersion);
  if (ptxIsa == nullptr) return false;
  if (spec.batch < 1 || spec.kvLen < 1 || spec.nBlocks < 1 ||
      spec.compressRatio < 1 || spec.compressRatio > 16 ||
      spec.cols < 1 || spec.cols > 512) {
    return false;
  }
  const int64_t totalBlocks = spec.batch * spec.nBlocks;
  if (totalBlocks < 1 || totalBlocks > 2147483647LL) return false;
  if (!cudaFusedSupportedStorage(spec.cacheInArg.dtype, smVersion)) return false;
  if (!cudaFusedSupportedStorage(spec.outArg.dtype, smVersion)) return false;
  if (spec.hasGamma && !cudaFusedSupportedStorage(spec.gammaArg.dtype, smVersion)) return false;
  if (spec.hasCacheUpdate) {
    if (spec.sq < 1) return false;
    if (!cudaFusedSupportedStorage(spec.kRawArg.dtype, smVersion)) return false;
    if (spec.cacheOutArg.dtype != spec.cacheInArg.dtype) return false;
    if (spec.relIdxArg.dtype != DataType::INT64 && spec.relIdxArg.dtype != DataType::INT32) return false;
    if (spec.isNewArg.dtype != DataType::BOOL) return false;
  }

  std::vector<TritonKernelArg> args;
  const int cacheInIdx = static_cast<int>(args.size());
  args.push_back(spec.cacheInArg);
  int kRawIdx = -1, relIdx = -1, isNewIdx = -1, cacheOutIdx = -1;
  if (spec.hasCacheUpdate) {
    kRawIdx = static_cast<int>(args.size());
    args.push_back(spec.kRawArg);
    relIdx = static_cast<int>(args.size());
    args.push_back(spec.relIdxArg);
    isNewIdx = static_cast<int>(args.size());
    args.push_back(spec.isNewArg);
    cacheOutIdx = static_cast<int>(args.size());
    args.push_back(spec.cacheOutArg);
  }
  int gammaIdx = -1;
  if (spec.hasGamma) {
    gammaIdx = static_cast<int>(args.size());
    args.push_back(spec.gammaArg);
  }
  const int outIdx = static_cast<int>(args.size());
  args.push_back(spec.outArg);

  const int cB = cudaSerialMatmulElemBytes(spec.cacheInArg.dtype);
  const int kB = spec.hasCacheUpdate ? cudaSerialMatmulElemBytes(spec.kRawArg.dtype) : cB;
  const int gB = spec.hasGamma ? cudaSerialMatmulElemBytes(spec.gammaArg.dtype) : 4;
  const int oB = cudaSerialMatmulElemBytes(spec.outArg.dtype);
  const int warpsPerCta = (totalBlocks >= 4) ? 4 : 1;
  const int blockThreads = warpsPerCta * 32;
  const int64_t gridX = (totalBlocks + warpsPerCta - 1) / warpsPerCta;
  if (gridX < 1 || gridX > 2147483647LL) return false;

  const bool useVec2Bf16 =
      (spec.cacheInArg.dtype == DataType::BFLOAT16) &&
      (!spec.hasCacheUpdate || spec.kRawArg.dtype == DataType::BFLOAT16) &&
      ((spec.cols % 2) == 0);
  const int laneCols = useVec2Bf16 ? static_cast<int>(spec.cols / 2) : static_cast<int>(spec.cols);
  const int iters = (laneCols + 31) / 32;
  const int fullIters = laneCols / 32;
  const std::string kName =
      kernelPrefix + (spec.hasCacheUpdate ? "_s0_qsa_k_update_pool_rms_norm" : "_s0_qsa_pool_rms_norm");
  const std::string cHex = formatPtxF32Hex(static_cast<float>(spec.compressRatio));
  const std::string colsHex = formatPtxF32Hex(static_cast<float>(spec.cols));
  const std::string epsHex = formatPtxF32Hex(spec.epsilon);

  std::ostringstream os;
  os << ".version " << ptxIsa << "\n"
     << ".target sm_" << smVersion << "\n"
     << ".address_size 64\n\n"
     << ".visible .entry " << kName << "(\n"
     << "  .param .u64 param_argTable,\n"
     << "  .param .u32 param_nElem,\n"
     << "  .param .u64 param_scratch,\n"
     << "  .param .u64 param_profile\n"
     << ")\n"
     << ".reqntid " << blockThreads << ", 1, 1\n"
     << "{\n"
     << "  .reg .pred %p_ok, %p_pos, %p_new, %p_col, %p_neg, %p_hi;\n"
     << "  .reg .b16 %h_tmp, %h_out, %h_raw;\n"
     << "  .reg .b32 %r_cta, %r_tid, %r_warp, %r_lane, %r_gblk, %r_b, %r_blk, %r_pos, %r_col, %r_new, %r_bf, %r_pair, %r_t0, %r_t1;\n"
     << "  .reg .s64 %rd_idx;\n"
     << "  .reg .u64 %rd_tbl, %rd_CI, %rd_CO, %rd_KR, %rd_RI, %rd_IN, %rd_G, %rd_O;\n"
     << "  .reg .u64 %rd_ciBatch, %rd_coBatch, %rd_krBatch, %rd_srcRow, %rd_dstRow, %rd_oRow, %rd_tmp, %rd_laneOff;\n"
     << "  .reg .f32 %f_sq, %f_shfl, %f_tot, %f_tmp, %f_inv, %f_v0, %f_v1, %f_g0, %f_g1;\n";
  if (useVec2Bf16) {
    os << "  .reg .f32 %sLo<" << iters << ">;\n"
       << "  .reg .f32 %sHi<" << iters << ">;\n";
  } else {
    os << "  .reg .f32 %sVal<" << iters << ">;\n";
  }

  os << "\n"
     << "  mov.u32 %r_cta, %ctaid.x;\n"
     << "  mov.u32 %r_tid, %tid.x;\n";
  if (warpsPerCta == 1) {
    os << "  mov.u32 %r_gblk, %r_cta;\n"
       << "  mov.u32 %r_lane, %r_tid;\n";
  } else {
    os << "  shr.u32 %r_warp, %r_tid, 5;\n"
       << "  and.b32 %r_lane, %r_tid, 31;\n"
       << "  mad.lo.u32 %r_gblk, %r_cta, " << warpsPerCta << ", %r_warp;\n";
  }
  os << "  setp.ge.u32 %p_ok, %r_gblk, " << totalBlocks << ";\n"
     << "  @%p_ok bra L_QSA_EXIT;\n";

  if (spec.batch == 1) {
    os << "  mov.u32 %r_b, 0;\n"
       << "  mov.u32 %r_blk, %r_gblk;\n";
  } else {
    os << "  div.u32 %r_b, %r_gblk, " << spec.nBlocks << ";\n"
       << "  rem.u32 %r_blk, %r_gblk, " << spec.nBlocks << ";\n";
  }

  os << "  ld.param.u64 %rd_tbl, [param_argTable];\n"
     << "  ld.global.u64 %rd_CI, [%rd_tbl + " << (cacheInIdx * 8) << "];\n";
  if (spec.hasCacheUpdate) {
    os << "  ld.global.u64 %rd_KR, [%rd_tbl + " << (kRawIdx * 8) << "];\n"
       << "  ld.global.u64 %rd_RI, [%rd_tbl + " << (relIdx * 8) << "];\n"
       << "  ld.global.u64 %rd_IN, [%rd_tbl + " << (isNewIdx * 8) << "];\n"
       << "  ld.global.u64 %rd_CO, [%rd_tbl + " << (cacheOutIdx * 8) << "];\n";
  }
  if (spec.hasGamma) {
    os << "  ld.global.u64 %rd_G, [%rd_tbl + " << (gammaIdx * 8) << "];\n";
  }
  os << "  ld.global.u64 %rd_O, [%rd_tbl + " << (outIdx * 8) << "];\n";

  // Batch base pointers + output row pointer
  if (spec.batch == 1) {
    os << "  mov.u64 %rd_ciBatch, %rd_CI;\n";
    if (spec.hasCacheUpdate) {
      os << "  mov.u64 %rd_coBatch, %rd_CO;\n"
         << "  mov.u64 %rd_krBatch, %rd_KR;\n";
    }
  } else {
    os << "  cvt.u64.u32 %rd_tmp, %r_b;\n"
       << "  mad.lo.u64 %rd_ciBatch, %rd_tmp, " << (spec.kvLen * spec.cols * cB) << ", %rd_CI;\n";
    if (spec.hasCacheUpdate) {
      os << "  mad.lo.u64 %rd_coBatch, %rd_tmp, " << (spec.kvLen * spec.cols * cB) << ", %rd_CO;\n"
         << "  mad.lo.u64 %rd_krBatch, %rd_tmp, " << (spec.sq * spec.cols * kB) << ", %rd_KR;\n";
    }
  }
  os << "  cvt.u64.u32 %rd_tmp, %r_gblk;\n"
     << "  mad.lo.u64 %rd_oRow, %rd_tmp, " << (spec.cols * oB) << ", %rd_O;\n";

  // Zero accumulators
  for (int k = 0; k < iters; ++k) {
    if (useVec2Bf16) {
      os << "  mov.f32 %sLo" << k << ", 0f00000000;\n"
         << "  mov.f32 %sHi" << k << ", 0f00000000;\n";
    } else {
      os << "  mov.f32 %sVal" << k << ", 0f00000000;\n";
    }
  }

  const int rowStrideC = static_cast<int>(spec.cols * cB);
  const int rowStrideK = static_cast<int>(spec.cols * kB);

  // Pool compressRatio consecutive rows [blk * C .. blk * C + C - 1]
  for (int r = 0; r < static_cast<int>(spec.compressRatio); ++r) {
    os << "  mad.lo.u32 %r_pos, %r_blk, " << spec.compressRatio << ", " << r << ";\n"
       << "  setp.ge.u32 %p_pos, %r_pos, " << spec.kvLen << ";\n"
       << "  @%p_pos bra L_ROW_DONE_" << r << ";\n"
       << "  cvt.u64.u32 %rd_tmp, %r_pos;\n";

    if (spec.hasCacheUpdate) {
      os << "  mad.lo.u64 %rd_dstRow, %rd_tmp, " << rowStrideC << ", %rd_coBatch;\n"
         << "  add.u64 %rd_srcRow, %rd_IN, %rd_tmp;\n"
         << "  ld.global.nc.u8 %r_new, [%rd_srcRow];\n"
         << "  setp.ne.u32 %p_new, %r_new, 0;\n"
         << "  @%p_new bra L_ROW_NEW_" << r << ";\n"
         << "  mad.lo.u64 %rd_srcRow, %rd_tmp, " << rowStrideC << ", %rd_ciBatch;\n";
      // Hot path (!isNew): exact raw copy cacheIn -> cacheOut and accumulate
      for (int k = 0; k < iters; ++k) {
        const int kBase = k * 32;
        const bool isTail = (k >= fullIters);
        if (isTail) {
          os << "  add.u32 %r_col, %r_lane, " << kBase << ";\n"
             << "  setp.ge.u32 %p_col, %r_col, " << laneCols << ";\n"
             << "  @%p_col bra L_OLD_SKIP_" << r << "_" << k << ";\n";
        }
        if (useVec2Bf16) {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  shl.b64 %rd_laneOff, %rd_laneOff, 2;\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_laneOff;\n"
             << "  ld.global.nc.u32 %r_pair, [%rd_tmp + " << (kBase * 4) << "];\n"
             << "  add.u64 %rd_tmp, %rd_dstRow, %rd_laneOff;\n"
             << "  st.global.u32 [%rd_tmp + " << (kBase * 4) << "], %r_pair;\n"
             << "  shl.b32 %r_t0, %r_pair, 16;\n"
             << "  mov.b32 %f_v0, %r_t0;\n"
             << "  and.b32 %r_t1, %r_pair, 0xFFFF0000;\n"
             << "  mov.b32 %f_v1, %r_t1;\n"
             << "  add.rn.f32 %sLo" << k << ", %sLo" << k << ", %f_v0;\n"
             << "  add.rn.f32 %sHi" << k << ", %sHi" << k << ", %f_v1;\n";
        } else {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  mul.lo.u64 %rd_laneOff, %rd_laneOff, " << cB << ";\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_laneOff;\n";
          if (spec.cacheInArg.dtype == DataType::FLOAT32) {
            os << "  ld.global.nc.f32 %f_v0, [%rd_tmp + " << (kBase * 4) << "];\n"
               << "  add.u64 %rd_tmp, %rd_dstRow, %rd_laneOff;\n"
               << "  st.global.f32 [%rd_tmp + " << (kBase * 4) << "], %f_v0;\n";
          } else {
            os << "  ld.global.nc.b16 %h_raw, [%rd_tmp + " << (kBase * 2) << "];\n"
               << "  add.u64 %rd_tmp, %rd_dstRow, %rd_laneOff;\n"
               << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_raw;\n";
            if (spec.cacheInArg.dtype == DataType::HALF) {
              os << "  cvt.f32.f16 %f_v0, %h_raw;\n";
            } else {
              os << "  cvt.u32.u16 %r_bf, %h_raw;\n"
                 << "  shl.b32 %r_bf, %r_bf, 16;\n"
                 << "  mov.b32 %f_v0, %r_bf;\n";
            }
          }
          os << "  add.rn.f32 %sVal" << k << ", %sVal" << k << ", %f_v0;\n";
        }
        if (isTail) os << "L_OLD_SKIP_" << r << "_" << k << ":\n";
      }
      os << "  bra L_ROW_DONE_" << r << ";\n"
         << "L_ROW_NEW_" << r << ":\n";
      // New-token path (isNew): gather from kRaw[b, clamp/wrap(relIdx[pos]), d], cast to cacheOut dtype, store, accumulate
      if (spec.relIdxArg.dtype == DataType::INT64) {
        os << "  mad.lo.u64 %rd_srcRow, %rd_tmp, 8, %rd_RI;\n"
           << "  ld.global.nc.s64 %rd_idx, [%rd_srcRow];\n";
      } else {
        os << "  mad.lo.u64 %rd_srcRow, %rd_tmp, 4, %rd_RI;\n"
           << "  ld.global.nc.s32 %r_t0, [%rd_srcRow];\n"
           << "  cvt.s64.s32 %rd_idx, %r_t0;\n";
      }
      os << "  setp.lt.s64 %p_neg, %rd_idx, 0;\n"
         << "  @%p_neg add.s64 %rd_idx, %rd_idx, " << spec.sq << ";\n"
         << "  setp.lt.s64 %p_neg, %rd_idx, 0;\n"
         << "  @%p_neg mov.s64 %rd_idx, 0;\n"
         << "  setp.ge.s64 %p_hi, %rd_idx, " << spec.sq << ";\n"
         << "  @%p_hi mov.s64 %rd_idx, " << (spec.sq - 1) << ";\n"
         << "  mad.lo.u64 %rd_srcRow, %rd_idx, " << rowStrideK << ", %rd_krBatch;\n";
      for (int k = 0; k < iters; ++k) {
        const int kBase = k * 32;
        const bool isTail = (k >= fullIters);
        if (isTail) {
          os << "  add.u32 %r_col, %r_lane, " << kBase << ";\n"
             << "  setp.ge.u32 %p_col, %r_col, " << laneCols << ";\n"
             << "  @%p_col bra L_NEW_SKIP_" << r << "_" << k << ";\n";
        }
        if (useVec2Bf16) {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  shl.b64 %rd_laneOff, %rd_laneOff, 2;\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_laneOff;\n"
             << "  ld.global.nc.u32 %r_pair, [%rd_tmp + " << (kBase * 4) << "];\n"
             << "  add.u64 %rd_tmp, %rd_dstRow, %rd_laneOff;\n"
             << "  st.global.u32 [%rd_tmp + " << (kBase * 4) << "], %r_pair;\n"
             << "  shl.b32 %r_t0, %r_pair, 16;\n"
             << "  mov.b32 %f_v0, %r_t0;\n"
             << "  and.b32 %r_t1, %r_pair, 0xFFFF0000;\n"
             << "  mov.b32 %f_v1, %r_t1;\n"
             << "  add.rn.f32 %sLo" << k << ", %sLo" << k << ", %f_v0;\n"
             << "  add.rn.f32 %sHi" << k << ", %sHi" << k << ", %f_v1;\n";
        } else {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << kB << ";\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_tmp;\n";
          if (spec.kRawArg.dtype == spec.cacheOutArg.dtype) {
            if (spec.cacheOutArg.dtype == DataType::FLOAT32) {
              os << "  ld.global.nc.f32 %f_v0, [%rd_tmp + " << (kBase * 4) << "];\n"
                 << "  mul.lo.u64 %rd_tmp, %rd_laneOff, 4;\n"
                 << "  add.u64 %rd_tmp, %rd_dstRow, %rd_tmp;\n"
                 << "  st.global.f32 [%rd_tmp + " << (kBase * 4) << "], %f_v0;\n";
            } else {
              os << "  ld.global.nc.b16 %h_raw, [%rd_tmp + " << (kBase * 2) << "];\n"
                 << "  mul.lo.u64 %rd_tmp, %rd_laneOff, 2;\n"
                 << "  add.u64 %rd_tmp, %rd_dstRow, %rd_tmp;\n"
                 << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_raw;\n";
              if (spec.cacheOutArg.dtype == DataType::HALF) {
                os << "  cvt.f32.f16 %f_v0, %h_raw;\n";
              } else {
                os << "  cvt.u32.u16 %r_bf, %h_raw;\n"
                   << "  shl.b32 %r_bf, %r_bf, 16;\n"
                   << "  mov.b32 %f_v0, %r_bf;\n";
              }
            }
          } else {
            // Load kRaw -> FP32, convert to cacheOutArg.dtype, store, and unpack stored value for exact parity
            if (spec.kRawArg.dtype == DataType::FLOAT32) {
              os << "  ld.global.nc.f32 %f_v0, [%rd_tmp + " << (kBase * 4) << "];\n";
            } else if (spec.kRawArg.dtype == DataType::HALF) {
              os << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 2) << "];\n"
                 << "  cvt.f32.f16 %f_v0, %h_tmp;\n";
            } else {
              os << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 2) << "];\n"
                 << "  cvt.u32.u16 %r_bf, %h_tmp;\n"
                 << "  shl.b32 %r_bf, %r_bf, 16;\n"
                 << "  mov.b32 %f_v0, %r_bf;\n";
            }
            os << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << cB << ";\n"
               << "  add.u64 %rd_tmp, %rd_dstRow, %rd_tmp;\n";
            if (spec.cacheOutArg.dtype == DataType::FLOAT32) {
              os << "  st.global.f32 [%rd_tmp + " << (kBase * 4) << "], %f_v0;\n";
            } else if (spec.cacheOutArg.dtype == DataType::HALF) {
              os << "  cvt.rn.f16.f32 %h_raw, %f_v0;\n"
                 << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_raw;\n"
                 << "  cvt.f32.f16 %f_v0, %h_raw;\n";
            } else {
              os << "  cvt.rn.bf16.f32 %h_raw, %f_v0;\n"
                 << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_raw;\n"
                 << "  cvt.u32.u16 %r_bf, %h_raw;\n"
                 << "  shl.b32 %r_bf, %r_bf, 16;\n"
                 << "  mov.b32 %f_v0, %r_bf;\n";
            }
          }
          os << "  add.rn.f32 %sVal" << k << ", %sVal" << k << ", %f_v0;\n";
        }
        if (isTail) os << "L_NEW_SKIP_" << r << "_" << k << ":\n";
      }
    } else {
      // Standalone pool + rms_norm (reads cacheIn only)
      os << "  mad.lo.u64 %rd_srcRow, %rd_tmp, " << rowStrideC << ", %rd_ciBatch;\n";
      for (int k = 0; k < iters; ++k) {
        const int kBase = k * 32;
        const bool isTail = (k >= fullIters);
        if (isTail) {
          os << "  add.u32 %r_col, %r_lane, " << kBase << ";\n"
             << "  setp.ge.u32 %p_col, %r_col, " << laneCols << ";\n"
             << "  @%p_col bra L_POOL_SKIP_" << r << "_" << k << ";\n";
        }
        if (useVec2Bf16) {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  shl.b64 %rd_laneOff, %rd_laneOff, 2;\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_laneOff;\n"
             << "  ld.global.nc.u32 %r_pair, [%rd_tmp + " << (kBase * 4) << "];\n"
             << "  shl.b32 %r_t0, %r_pair, 16;\n"
             << "  mov.b32 %f_v0, %r_t0;\n"
             << "  and.b32 %r_t1, %r_pair, 0xFFFF0000;\n"
             << "  mov.b32 %f_v1, %r_t1;\n"
             << "  add.rn.f32 %sLo" << k << ", %sLo" << k << ", %f_v0;\n"
             << "  add.rn.f32 %sHi" << k << ", %sHi" << k << ", %f_v1;\n";
        } else {
          os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
             << "  mul.lo.u64 %rd_laneOff, %rd_laneOff, " << cB << ";\n"
             << "  add.u64 %rd_tmp, %rd_srcRow, %rd_laneOff;\n";
          if (spec.cacheInArg.dtype == DataType::FLOAT32) {
            os << "  ld.global.nc.f32 %f_v0, [%rd_tmp + " << (kBase * 4) << "];\n";
          } else if (spec.cacheInArg.dtype == DataType::HALF) {
            os << "  ld.global.nc.b16 %h_raw, [%rd_tmp + " << (kBase * 2) << "];\n"
               << "  cvt.f32.f16 %f_v0, %h_raw;\n";
          } else {
            os << "  ld.global.nc.b16 %h_raw, [%rd_tmp + " << (kBase * 2) << "];\n"
               << "  cvt.u32.u16 %r_bf, %h_raw;\n"
               << "  shl.b32 %r_bf, %r_bf, 16;\n"
               << "  mov.b32 %f_v0, %r_bf;\n";
          }
          os << "  add.rn.f32 %sVal" << k << ", %sVal" << k << ", %f_v0;\n";
        }
        if (isTail) os << "L_POOL_SKIP_" << r << "_" << k << ":\n";
      }
    }
    os << "L_ROW_DONE_" << r << ":\n";
  }

  // Divide by compressRatio (mean) and accumulate sum-of-squares across warp
  os << "  mov.f32 %f_sq, 0f00000000;\n";
  for (int k = 0; k < iters; ++k) {
    if (useVec2Bf16) {
      if (spec.compressRatio > 1) {
        os << "  div.rn.f32 %sLo" << k << ", %sLo" << k << ", " << cHex << ";\n"
           << "  div.rn.f32 %sHi" << k << ", %sHi" << k << ", " << cHex << ";\n";
      }
      os << "  fma.rn.f32 %f_sq, %sLo" << k << ", %sLo" << k << ", %f_sq;\n"
         << "  fma.rn.f32 %f_sq, %sHi" << k << ", %sHi" << k << ", %f_sq;\n";
    } else {
      if (spec.compressRatio > 1) {
        os << "  div.rn.f32 %sVal" << k << ", %sVal" << k << ", " << cHex << ";\n";
      }
      os << "  fma.rn.f32 %f_sq, %sVal" << k << ", %sVal" << k << ", %f_sq;\n";
    }
  }
  for (int off = 16; off >= 1; off >>= 1) {
    os << "  shfl.sync.down.b32 %f_shfl, %f_sq, " << off << ", 31, 0xffffffff;\n"
       << "  add.rn.f32 %f_sq, %f_sq, %f_shfl;\n";
  }
  os << "  shfl.sync.idx.b32 %f_tot, %f_sq, 0, 31, 0xffffffff;\n"
     << "  div.rn.f32 %f_tmp, %f_tot, " << colsHex << ";\n"
     << "  add.rn.f32 %f_tmp, %f_tmp, " << epsHex << ";\n"
     << "  sqrt.rn.f32 %f_tmp, %f_tmp;\n"
     << "  div.rn.f32 %f_inv, 0f3F800000, %f_tmp;\n";

  // Normalize, multiply by optional gamma, and store to outArg
  for (int k = 0; k < iters; ++k) {
    const int kBase = k * 32;
    const bool isTail = (k >= fullIters);
    if (isTail) {
      os << "  add.u32 %r_col, %r_lane, " << kBase << ";\n"
         << "  setp.ge.u32 %p_col, %r_col, " << laneCols << ";\n"
         << "  @%p_col bra L_OUT_SKIP_" << k << ";\n";
    }
    if (useVec2Bf16) {
      os << "  mul.rn.f32 %f_v0, %sLo" << k << ", %f_inv;\n"
         << "  mul.rn.f32 %f_v1, %sHi" << k << ", %f_inv;\n";
      if (spec.hasGamma) {
        os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
           << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << (2 * gB) << ";\n"
           << "  add.u64 %rd_tmp, %rd_G, %rd_tmp;\n";
        if (spec.gammaArg.dtype == DataType::FLOAT32) {
          os << "  ld.global.nc.v2.f32 {%f_g0, %f_g1}, [%rd_tmp + " << (kBase * 8) << "];\n";
        } else if (spec.gammaArg.dtype == DataType::HALF) {
          os << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 4) << "];\n"
             << "  cvt.f32.f16 %f_g0, %h_tmp;\n"
             << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 4 + 2) << "];\n"
             << "  cvt.f32.f16 %f_g1, %h_tmp;\n";
        } else {
          os << "  ld.global.nc.u32 %r_pair, [%rd_tmp + " << (kBase * 4) << "];\n"
             << "  shl.b32 %r_t0, %r_pair, 16;\n"
             << "  mov.b32 %f_g0, %r_t0;\n"
             << "  and.b32 %r_t1, %r_pair, 0xFFFF0000;\n"
             << "  mov.b32 %f_g1, %r_t1;\n";
        }
        os << "  mul.rn.f32 %f_v0, %f_v0, %f_g0;\n"
           << "  mul.rn.f32 %f_v1, %f_v1, %f_g1;\n";
      }
      os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
         << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << (2 * oB) << ";\n"
         << "  add.u64 %rd_tmp, %rd_oRow, %rd_tmp;\n";
      if (spec.outArg.dtype == DataType::FLOAT32) {
        os << "  st.global.v2.f32 [%rd_tmp + " << (kBase * 8) << "], {%f_v0, %f_v1};\n";
      } else if (spec.outArg.dtype == DataType::HALF) {
        os << "  cvt.rn.f16.f32 %h_out, %f_v0;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 4) << "], %h_out;\n"
           << "  cvt.rn.f16.f32 %h_out, %f_v1;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 4 + 2) << "], %h_out;\n";
      } else {
        os << "  cvt.rn.bf16.f32 %h_out, %f_v0;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 4) << "], %h_out;\n"
           << "  cvt.rn.bf16.f32 %h_out, %f_v1;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 4 + 2) << "], %h_out;\n";
      }
    } else {
      os << "  mul.rn.f32 %f_v0, %sVal" << k << ", %f_inv;\n";
      if (spec.hasGamma) {
        os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
           << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << gB << ";\n"
           << "  add.u64 %rd_tmp, %rd_G, %rd_tmp;\n";
        if (spec.gammaArg.dtype == DataType::FLOAT32) {
          os << "  ld.global.nc.f32 %f_g0, [%rd_tmp + " << (kBase * 4) << "];\n";
        } else if (spec.gammaArg.dtype == DataType::HALF) {
          os << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 2) << "];\n"
             << "  cvt.f32.f16 %f_g0, %h_tmp;\n";
        } else {
          os << "  ld.global.nc.b16 %h_tmp, [%rd_tmp + " << (kBase * 2) << "];\n"
             << "  cvt.u32.u16 %r_bf, %h_tmp;\n"
             << "  shl.b32 %r_bf, %r_bf, 16;\n"
             << "  mov.b32 %f_g0, %r_bf;\n";
        }
        os << "  mul.rn.f32 %f_v0, %f_v0, %f_g0;\n";
      }
      os << "  cvt.u64.u32 %rd_laneOff, %r_lane;\n"
         << "  mul.lo.u64 %rd_tmp, %rd_laneOff, " << oB << ";\n"
         << "  add.u64 %rd_tmp, %rd_oRow, %rd_tmp;\n";
      if (spec.outArg.dtype == DataType::FLOAT32) {
        os << "  st.global.f32 [%rd_tmp + " << (kBase * 4) << "], %f_v0;\n";
      } else if (spec.outArg.dtype == DataType::HALF) {
        os << "  cvt.rn.f16.f32 %h_out, %f_v0;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_out;\n";
      } else {
        os << "  cvt.rn.bf16.f32 %h_out, %f_v0;\n"
           << "  st.global.b16 [%rd_tmp + " << (kBase * 2) << "], %h_out;\n";
      }
    }
    if (isTail) os << "L_OUT_SKIP_" << k << ":\n";
  }

  os << "L_QSA_EXIT:\n"
     << "  ret;\n"
     << "}\n";

  out = TritonIRModule{};
  out.mlirModule = nullptr;
  out.mlirContext = nullptr;
  out.directPtx = os.str();
  out.kernelName = kName;
  out.args = std::move(args);
  out.numWarps = warpsPerCta;
  out.numStages = 1;
  out.gridX = static_cast<unsigned int>(gridX);
  out.gridY = 1;
  out.gridZ = 1;
  out.blockX = static_cast<unsigned int>(blockThreads);
  out.blockY = 1;
  out.blockZ = 1;
  out.valid = true;
  out.useIndirectArgs = true;
  out.useWideIndex = false;
  out.sharedMemBytes = 0;
  return true;
}
#endif

}  // namespace graph
}  // namespace sd


#endif  // HAVE_TRITON
