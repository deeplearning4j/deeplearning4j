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

#ifndef LIBND4J_KERNELSPEC_SPIRVSIMTLANE_H
#define LIBND4J_KERNELSPEC_SPIRVSIMTLANE_H

// The ONE SPIR-V SIMT emission lane and admission-metadata lane, shared by
// every backend that lowers a KernelSpec stage through MLIR's GPU dialect on
// its way to SPIR-V -- Vulkan (SpirvFlavor::SHADER) and Level Zero
// (SpirvFlavor::KERNEL, ADR-0160). Moved out of VulkanOpLowerings.cpp /
// VulkanLaneMetadata.h (ADR-0141/0154/0160 lane-sharing cleanup): nothing in
// either class calls a Vulkan or Level Zero API -- every member is a plain
// kernelspec::SpirvExprLane / kernelspec::SpirvSimtPrimitives / MLIR GPU
// dialect construction, driven only by the already-flavor-neutral
// kernelspec::LaneTableTraits each backend's own table-builder binds via
// kernelspec::spirvLaneTableTraits(flavor, ...). `Flavor` therefore appears
// on the CLASS (so Vulkan's `SpirvSimtLane<SHADER>` and a future flavor's
// `SpirvSimtLane<KERNEL>` are distinct C++ types, each owning its own static
// kEngine* registration and process-lifetime tables) but is never consulted
// inside the class body -- flavor reaches these lanes only through the
// lane-table traits each flavor's own vulkanKernelLane()-shaped function
// passes to kernelspec::spirvLaneTableTraits(), exactly as
// SpirvFlavor.h's own doc describes.
//
// The free functions below (the MAP/EMIT/ADMIT/DIRECT targets
// SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS name,
// VulkanLaneMetadata.h) stay Vulkan-named per the lead's C3 scoping (the same
// convention graph/vulkan/VulkanRowSchedule.h already documents for
// vulkanStageSchedule; vulkanAdmissionBuilder lives in this header, moved
// verbatim from VulkanOpLowerings.cpp): a future flavor calls the
// identical functions instead of a per-backend copy. Each now takes its lane
// type as a deduced template parameter (`Lane`) instead of the concrete
// `VulkanSimtLane`, so Vulkan's own table-builder (instantiating with
// `VulkanSimtLane = SpirvSimtLane<SHADER>`) and a future flavor's
// table-builder (instantiating with its own `SpirvSimtLane<OtherFlavor>`)
// share one definition apiece -- never a backend-only one-off.
//
// Include only from translation units already compiled against MLIR
// (HAVE_MLIR), same contract as KernelExprMlirEmitter.h.

#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/MlirContextSetup.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprIeeeMlir.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelExprMlirEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MlirValueHolding.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/SpirvExprLane.h>
#include <graph/kernelspec/SpirvFlavor.h>
#include <graph/kernelspec/SpirvIndexRange.h>
#include <graph/kernelspec/SpirvLaneTypeState.h>
#include <graph/kernelspec/SpirvNumericPrimitives.h>
#include <graph/kernelspec/SpirvSimtPrimitives.h>
#include <types/saturating_cast.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Block.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/ValueRange.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Support/LogicalResult.h>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/Casting.h>

namespace sd {
namespace kernelspec {

// ─────────────────────────────────────────────────────────────────────────────
//  SpirvSimtLane<Flavor>: the ONE SPIR-V SIMT lane (kernelspec/RowDispatch.h
//  section 5)
//
//  kernelspec::SimtLane<SpirvExprLane> carries the scalar statement state and
//  the SimtValue shape bookkeeping of a walk's INPUT values;
//  kernelspec::SpirvSimtPrimitives realizes the tensor tokens. Every stage
//  kernel is one gpu.launch of vulkanStageSchedule(stage.rows, stage.lanes,
//  device):
//    stage.lanes > 0   one workgroup of stage.lanes invocations per row; row()
//                      is the row (a workgroup-uniform grid-stride loop walks
//                      the rows past the portable grid);
//    stage.lanes == 0  one invocation per position; row() IS the position,
//                      and the body runs under row() < stage.rows.
//  The kernel's arguments are the carrier func's arguments in DispatchKernel
//  order: inputs, outputs, then the stage's scratch.
// ─────────────────────────────────────────────────────────────────────────────

// The value static_cast<T> leaves, held in T (`to`). The operand is held in
// `from`, or in the compute type when `from` is UNKNOWN. Moved verbatim from
// VulkanOpLowerings.cpp (ADR-0141/0154/0160 lane-sharing cleanup): it takes
// no lane at all (only the lane-independent SpirvExprLane scalar state), so
// it was never Vulkan-specific; kept Vulkan-named per the lead's C3 scoping,
// same convention as the rest of this file. A float narrows on the bits
// (roundToStoragePrecision), so a driver folding the FConvert pair of a
// NARROW and its WIDEN cannot drop the rounding; an integer the compute type
// holds exactly rounds once through it, likewise on the bits, and bfloat16
// keeps convertScalar's one rounding. A real source into an integer
// destination runs the saturating rule (vulkanSaturatingFloatToInt). A BOOL
// destination is ConversionRule::TO_BOOL (composeTruth): native's
// static_cast<bool>, x != 0, NaN true, decided on the operand's bit pattern
// (BITCAST, never a float compare) so a driver without
// DenormPreserve/SignedZeroInfNanPreserve cannot flush a subnormal/-0 operand
// into the wrong truth value.
//
// FLOAT8 / FLOAT8_E5M2, on either side, is a UINT8 code (`target`/`value`'s
// i8 MLIR type, indistinguishable from a plain byte): routed through the
// central byte-held FP8 compositions (ConversionCompositions.h's
// composeToFp8Bits / composeFromFp8Bits / composeFp8Truth, ADR-0154) over
// MlirConversionLane, the same arith-dialect lane Triton and CPU-MLIR use for
// the identical pair, before any of the BOOL/float-storage/plain-cast
// branches below (which all assume a real float or two's-complement integer)
// ever see it. A BOOL operand is relabeled UINT8 first (its own 0/1 storage
// byte): composeToFp8Bits only accepts an FP8_NARROW pair (ConversionRule),
// and BOOL -> FP8 is FROM_BOOL -- but a BOOL value is always exactly 0 or 1,
// identical either way.
inline mlir::Value vulkanNarrowScalar(SpirvExprLane& lane, mlir::Value value, sd::DataType to, sd::DataType from) {
  mlir::OpBuilder& b = lane.b;
  const mlir::Location l = lane.loc;
  const mlir::Type target = kspecElementType(b, to, /*asStorage=*/true);
  if (!target) {
    const std::string message = "Vulkan NARROW has no storage type for " + DataTypeUtils::asString(to);
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  const bool targetFp8 = to == sd::DataType::FLOAT8 || to == sd::DataType::FLOAT8_E5M2;
  const bool sourceFp8 = from == sd::DataType::FLOAT8 || from == sd::DataType::FLOAT8_E5M2;
  if (targetFp8 || sourceFp8) {
    MlirConversionLane conv{b, l, value.getType()};
    if (to == sd::DataType::BOOL) {
      const mlir::Value truth = composeFp8Truth(conv, value);
      return convertScalar(b, l, truth, target, /*sourceUnsigned=*/true, kernelExprUnsigned(to));
    }
    const bool fromUnsignedFp8 = from == sd::DataType::UNKNOWN ? !lane.computeSigned : kernelExprUnsigned(from);
    const sd::DataType sourceType = sourceFp8 ? from
                                     : from == sd::DataType::BOOL
                                         ? sd::DataType::UINT8
                                         : kexprOperandDataType(value, from, !fromUnsignedFp8);
    if (targetFp8) return composeToFp8Bits(conv, value, sourceType, to);
    return composeFromFp8Bits(conv, value, sourceType, to);
  }
  const bool fromUnsigned = from == sd::DataType::UNKNOWN ? !lane.computeSigned : kernelExprUnsigned(from);
  if (to == sd::DataType::BOOL) {
    const sd::DataType sourceType = kexprOperandDataType(value, from, !fromUnsigned);
    MlirConversionLane conv{b, l, value.getType()};
    const mlir::Value truth = composeTruth(conv, value, sourceType);
    return convertScalar(b, l, truth, target, /*sourceUnsigned=*/true, kernelExprUnsigned(to));
  }
  auto storage = llvm::dyn_cast<mlir::FloatType>(target);
  if (!storage) {
    if (llvm::isa<mlir::FloatType>(value.getType())) return vulkanSaturatingFloatToInt(b, l, value, target, to);
    return convertScalar(b, l, value, target, fromUnsigned, kernelExprUnsigned(to));
  }
  const sd::DataType sourceType = kexprOperandDataType(value, from, !fromUnsigned);
  const ConversionRule rule = conversionRuleOf(sourceType, to);
  VulkanNarrowConversionLane conv{b, l, lane.compute, value.getType()};
  switch (rule) {
    case ConversionRule::FLOAT_WIDEN:
    case ConversionRule::IDENTITY:
      // composeNarrowFloat's own contract excludes widening (a single,
      // always-exact ExtFOp); matches this NARROW's old shortcut exactly.
      return convertFloat(b, l, value, storage);
    case ConversionRule::FLOAT_NARROW:
      return composeNarrowFloat(conv, value, sourceType, to);
    case ConversionRule::INTEGER_TO_FLOAT:
      return composeIntegerToFloat(conv, value, sourceType, to);
    default:
      // FROM_BOOL and any other pair this NARROW's float-storage branch has
      // always taken the plain conversion for.
      return convertScalar(b, l, value, storage, fromUnsigned, false);
  }
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): the one explicit dtype
// transition node. `from` is this node's real operand type (its own
// computeType scope, or another CONVERT's target -- composeIntegralFloatReturn's
// two shapes, KernelExprMath.cpp), read via SpirvExprLane::exprValueType
// exactly like kexprTruth above. Dispatched straight to vulkanNarrowScalar --
// the same conversionRuleOf-driven, saturating-aware composition this lane's
// own storage-boundary NARROW already uses (BOOL / FP8 / SATURATING_FLOAT_TO_INT
// all included) -- so CONVERT never grows a second, lane-local conversion
// path. Level Zero gets this for free: both flavors instantiate
// SpirvSimtLane<Flavor> over this one definition.
inline mlir::Value kexprConvert(SpirvExprLane& lane, const SpirvExprArgs& args) {
  const mlir::Value value = *args.a;
  const sd::DataType from = lane.exprValueType(value);
  const sd::DataType to = exprConvertTarget(args.node);
  if (from == to) return value;
  return vulkanNarrowScalar(lane, value, to, from);
}

// The type context of the admission lane (section 5 (b)): a default-built
// SpirvSimtLane binds its compute/storage types here and never creates an
// operation, so admission needs no pass, no module and no device. Shared by
// every flavor (SHADER and KERNEL alike): a process-lifetime context over the
// shared libnd4j registry (graph/MlirContextSetup.h), like every other
// libnd4j MLIR context.
// It is declared ahead of SpirvSimtLane on purpose: that class's default
// constructor calls it with no template-dependent argument, so the name must
// be visible at the template's own definition point (strict two-phase lookup;
// a later definition is accepted only under -fpermissive).
inline mlir::OpBuilder& vulkanAdmissionBuilder() {
  static mlir::MLIRContext* context = sd::graph::newSharedMlirContext(mlir::MLIRContext::Threading::ENABLED);
  static mlir::OpBuilder builder(context);
  return builder;
}

template <SpirvFlavor Flavor>
class SpirvSimtLane : public SimtLane<SpirvExprLane>, public SpirvSimtPrimitives {
 public:
  using Index = mlir::Value;
  // KernelTemplates.h's LaneFoldsChunksInProgram: this header's own beginKernel
  // table above says stage.lanes > 0 runs one workgroup of stage.lanes
  // invocations per row (row() is the row), so order.lanes == 1
  // (nativeNormParamOrder's chunked case) already gets every bit of
  // contiguousChunkedPass's cross-output parallelism from the grid over
  // rows -- folding the chunks sequentially inside that one workgroup is a
  // plain in-program loop, not a grid-serializing change.
  static constexpr bool kFoldsChunksInProgram = true;

  // KernelTemplates.h's reduce passes run on this lane (the dispatch lane), not on the scalar
  // SpirvExprLane state: foldStep binds reduceFoldPosition to e.positions() for the duration of a
  // REDUCE pass's step .map() call (read by vulkanReduceOrdinal, ExprOp::REDUCE_POSITION), and
  // emittedPass binds reduceFoldShape/Axes/Bound for the GEMM-scheduled CONVOLUTION/MATMUL
  // accumulation emitStreamedContract reaches.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  std::optional<SimtValue<mlir::Value>> reduceFoldPosition;

  // The admission lane: no builder of a pass, no IR, no device.
  SpirvSimtLane()
      : SpirvSimtLane(vulkanAdmissionBuilder(), mlir::UnknownLoc::get(vulkanAdmissionBuilder().getContext()), {},
                      DeviceProfile{}, false) {}

  // The emission lane of one carrier: `arguments` are the carrier func's
  // arguments, `device` the slot's device profile (the descriptor's).
  SpirvSimtLane(mlir::OpBuilder& builder, mlir::Location loc, std::vector<mlir::Value> arguments,
                const DeviceProfile& device)
      : SpirvSimtLane(builder, loc, std::move(arguments), device, true) {}

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatchStage,
  // once per stage, for one already-admitted row -- the SAME generic entry
  // RowDispatchToSpirv::matchAndRewrite calls for a real carrier stage,
  // never a parallel hand-written imitation of it. Each stage gets a fresh
  // scratch mlir::ModuleOp holding a probe-only func::FuncOp whose arguments
  // are flat memrefs shaped exactly like a real carrier's (kernel.inputs,
  // kernel.outputs, the stage's own scratch, then the trailing per-argument
  // element-offset table VulkanSegmentRecorder::recordOp always appends) --
  // never a real NDArray/VkBuffer, never a device. The scratch module is
  // mlir::verify()'d, then discarded either way. This member is the ONLY
  // probe-specific code on this lane; defined out of line below.
  ProbeResult probeEmission(const KernelLane<SpirvSimtLane>& tables, const RowDispatch& dispatch);

  int computeWidth() const { return simtInner().computeWidth(); }
  bool registerTiles() const { return stageLanes_ == 0; }

  // The lane concept the emitter's post-emission cross-check reads (KernelExprEmitter.h's
  // LaneHeldValueTypes): the DataType `value`'s register holds as its mlir element type tells it
  // (MlirValueHolding.h's kspecValueType: a signless iN is the signed integer of its width, i1 is BOOL, a float
  // is the float type it names, and an element no DataType names -- an index -- is UNKNOWN). A register tile (a
  // native short vector) is typed by its element. KernelExprEmitter.h's exprValueHoldsType states which plan
  // types each answer holds.
  sd::DataType exprValueType(const SimtValue<mlir::Value>& value) const { return kspecValueType(value.reg); }

  // The widest SPIR-V vector a CONTRACT token may fold into one register op
  // (SpirvFlavor.h's spirvLaneTableTraits doc). SHADER keeps Vulkan's proven,
  // unchanged value (the former VulkanLaneMetadata.h kVulkanContractVectorWidth
  // literal, 4) so this refactor is byte-identical for Vulkan. KERNEL has no
  // end-to-end proof yet that the vector-dot CONTRACT lowering is admitted and
  // verified for a Kernel-flavor target, so it folds scalar-at-a-time (1) until
  // a KERNEL-flavor self-check actually serializes a CONTRACT-bearing module.
  static constexpr int64_t kContractVectorWidth = (Flavor == SpirvFlavor::SHADER) ? 4 : 1;
  int64_t contractVectorWidth() const { return kContractVectorWidth; }
  int deviceSubgroupSize() const { return device_.subgroupSize; }
  bool canSubgroupShuffle(int64_t unit, int64_t width) const {
    return Flavor == SpirvFlavor::SHADER && device_.subgroups && device_.subgroupSize == 32 &&
           unit == 1 && width >= 2 && width <= static_cast<int64_t>(device_.subgroupSize);
  }

  // beginKernel's launch-geometry ceiling: kernelspec::
  // spirvDeviceScheduleLimits(device_) (StageSchedule.h), the ONE
  // device-queried ScheduleLimits builder every SPIR-V SIMT flavor shares
  // (ADR-0141/0154/0160 lane-sharing cleanup) -- no per-lane literal here,
  // no graph/vulkan include needed. It reads device_.maxGroupCountX when
  // the device reports one (Vulkan's VulkanDeviceContext.cpp now queries
  // VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0] into exactly that
  // field) and falls back to the Vulkan 1.0 spec-guaranteed minimum only
  // when it reads 0 (not queried) -- the state every DeviceProfile
  // constructed before this field existed, and still the state Level
  // Zero's own DeviceProfile is in until LevelZeroDeviceProfile.cpp is
  // extended to query ze_device_compute_properties_t::maxGroupCountX the
  // same way LevelZeroReplayHandle::recordSlotProgram already queries its
  // own maxGroupCountX_/maxTotalGroupSize_ for the REPLAY path.

  // (d) The one type binding: kernelspec::SpirvLaneTypeState::bindTypes, the
  // decision the admission lane makes, then the mlir types of that state.
  std::string bindTypes(const LaneTypes& types) {
    SpirvExprLane& inner = simtInner();
    device_ = types.device;
    const std::string why = inner.bindTypes(types);
    inner.syncTypes();
    return why;
  }

  // Attach this lane to an already-open gpu.launch at a single scalar `row`
  // (used by collapsed direct ggml_qmatmul to evaluate a fused MAP epilogue
  // inline on lane 0 without opening a second gpu.launch or scratch buffer).
  void attachInlineRowKernel(const DispatchKernel& kernel, const KernelStage& stage, mlir::Value row) {
    resetKernel();
    bindArguments(kernel);
    simtInner().outputShape = stageOutputShape(kernel, stage);
    simtInner().gatherMemrefs = inputs_;
    simtInner().gatherOperands = inputOperands_;
    simtInner().gatherOffsets = offsetsArg_;
    stageLanes_ = 0;
    ctx_.row = row;
    mlir::OpBuilder& b = builder();
    ctx_.rowValid = b.create<mlir::arith::ConstantIntOp>(loc(), 1, 1);
    simtInner().index = ctx_.row;
    shapeTable_ = KernelShapeTable<Index>{};
    simtInner().gatherShapeTable = nullptr;
    KernelShapeTable<Index> table = readKernelShapeTable(*this, kernel);
    shapeTable_ = std::move(table);
    simtInner().gatherShapeTable = &shapeTable_;
    stateShapeTableExtentRanges(kernel);
  }

  // (e) Opens the stage's gpu.launch. The arguments are kernel.inputs,
  // kernel.outputs, the stage's scratch, then (always last) the trailing
  // per-argument element-offset table.
  std::string beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                          const std::vector<KernelScratch>& scratch) {
    if (stage.rows < 1) return "a stage of " + std::to_string(stage.rows) + " rows opens no Vulkan kernel";
    if (stage.lanes > 0 && device_.maxWorkgroupSize > 0 && stage.lanes > device_.maxWorkgroupSize)
      return "the stage folds each row across " + std::to_string(stage.lanes) + " invocations; Vulkan device " +
             device_.deviceId + " runs at most " + std::to_string(device_.maxWorkgroupSize) + " per workgroup";
    for (int buffer : stage.scratch)
      if (buffer < 0 || static_cast<size_t>(buffer) >= scratch.size())
        return "the stage binds scratch " + std::to_string(buffer) + " of " + std::to_string(scratch.size());
    if (!emitting_) return "";
    // +1: VulkanSegmentRecorder::recordOp always appends one trailing
    // element-offset table argument after this stage's own scratch (see
    // SpirvSimtLane::argumentBase).
    const size_t expected = kernel.inputs.size() + kernel.outputs.size() + stage.scratch.size() + 1;
    if (arguments_.size() != expected)
      return "the Vulkan carrier binds " + std::to_string(arguments_.size()) + " arguments; the stage's kernel takes " +
             std::to_string(expected);
    if (launch_) THROW_EXCEPTION("Vulkan SIMT lane: beginKernel while a kernel is open");

    resetKernel();
    bindArguments(kernel);
    // ExprOp::OUTPUT_COORD's one piece of state (ADR-0134): output 0's own shape, bound before any
    // statement in this stage runs, mirroring CpuExprLane::kernelOutputs.
    simtInner().outputShape = stageOutputShape(kernel, stage);
    // ExprOp::INPUT_GATHER's state (ADR-0134/0141): the same memrefs/operands bindArguments
    // just bound onto this (outer) lane's own inputs_/inputOperands_, copied onto the inner
    // scalar lane too -- SpirvExprLane::loadTensor has no other way to reach them.
    simtInner().gatherMemrefs = inputs_;
    simtInner().gatherOperands = inputOperands_;
    // ...and the offsets table, so a gathered read of a view adds the view's offset exactly as
    // loadTensor below does (bindArguments set offsetsArg_ just above).
    simtInner().gatherOffsets = offsetsArg_;
    stageLanes_ = stage.lanes;
    mlir::OpBuilder& b = builder();
    const mlir::Location l = loc();
    ctx_.schedule = spirvStageSchedule(stage.rows, stage.lanes, !stage.rowExtents.empty(), device_);
    // ADR-0194: when a stage counts its rows dynamically from SHAPE_TABLE,
    // stage.rows is canonicalized (often <= 4 -> schedule.gridX == 1). Passing a
    // constant gridX to gpu.launch lets MLIR FoldLaunchArguments fold
    // launch_.getBlockIds().x to 0 (when gridX == 1) and launch_.getGridSize().x
    // to the constant before gpu-kernel-outlining runs, truncating every dynamic
    // launch to the first workgroup. Feed a non-constant index value on the host
    // launch operand so outlining emits live gpu.block_id x / gpu.grid_dim x
    // matching the runtime vkCmdDispatch grid (the host wrapper is discarded).
    mlir::Value launchGridX = spirvIdxConst(b, l, ctx_.schedule.gridX);
    if (!stage.rowExtents.empty() && offsetsArg_) {
      const mlir::Value rawGrid = b.create<mlir::memref::LoadOp>(l, offsetsArg_, mlir::ValueRange{spirvIdxConst(b, l, 0)});
      launchGridX = b.create<mlir::arith::IndexCastOp>(l, b.getIndexType(), rawGrid);
    }
    launch_ = spirvCreateGpuLaunch(b, l, launchGridX, ctx_.schedule.blockSize);
    afterLaunch_ = b.saveInsertionPoint();
    ctx_.entry = &launch_.getBody().front();
    b.setInsertionPointToEnd(ctx_.entry);
    ctx_.threadId = launch_.getThreadIds().x;
    ctx_.lanes = spirvIdxConst(b, l, ctx_.schedule.lanesPerRow);
    ctx_.lane = b.create<mlir::arith::RemUIOp>(l, ctx_.threadId, ctx_.lanes);
    const mlir::Value segment = b.create<mlir::arith::DivUIOp>(l, ctx_.threadId, ctx_.lanes);
    mlir::Value group = launch_.getBlockIds().x;
    // ADR-0194: the SHAPE_TABLE's records, read with none held (so the table's
    // own read is addressed by its literal stride) in the launch's entry
    // block, ahead of the row bound (section 5: a stage may count its rows
    // from them) and so ahead of every later use. The inner scalar lane's
    // INPUT_GATHER reads address through the same records.
    shapeTable_ = KernelShapeTable<Index>{};
    simtInner().gatherShapeTable = nullptr;
    KernelShapeTable<Index> table = readKernelShapeTable(*this, kernel);
    shapeTable_ = std::move(table);
    simtInner().gatherShapeTable = &shapeTable_;
    stateShapeTableExtentRanges(kernel);
    // ADR-0194 section 5: a stage naming rowExtents counts its rows as a value
    // of the call (stageRowCount over the records above), so its row-group
    // count is a value too: always the workgroup-uniform walk, from this
    // workgroup over ceil(rows / rowsPerGroup) groups by the launched grid's
    // own width. The host sizes that grid from the same live rows (the
    // recorder's groupCountX, Level Zero's stageSchedule); rowsPerGroup,
    // lanesPerRow and blockSize depend on the stage's lanes and the device
    // limits only (StageSchedule.h), never on its rows.
    mlir::Value liveRows;
    if (!stage.rowExtents.empty()) {
      liveRows = stageRowCount(*this, stage);
      const mlir::Value rowsPerGroup = spirvIdxConst(b, l, ctx_.schedule.rowsPerGroup);
      const mlir::Value rowGroups = b.create<mlir::arith::DivUIOp>(
          l,
          b.create<mlir::arith::AddIOp>(
              l, liveRows, b.create<mlir::arith::SubIOp>(l, rowsPerGroup, spirvIdxConst(b, l, 1))),
          rowsPerGroup);
      auto groups = b.create<mlir::scf::ForOp>(l, group, rowGroups, launch_.getGridSize().x);
      b.setInsertionPoint(groups.getBody()->getTerminator());
      group = groups.getInductionVar();
    } else if (ctx_.schedule.gridStrides()) {
      // Workgroup-uniform walk over the row groups past the portable grid, so
      // every barrier stays uniform.
      auto groups = b.create<mlir::scf::ForOp>(l, group, spirvIdxConst(b, l, ctx_.schedule.rowGroups),
                                               spirvIdxConst(b, l, ctx_.schedule.gridX));
      b.setInsertionPoint(groups.getBody()->getTerminator());
      group = groups.getInductionVar();
    }
    ctx_.row = b.create<mlir::arith::AddIOp>(
        l, b.create<mlir::arith::MulIOp>(l, group, spirvIdxConst(b, l, ctx_.schedule.rowsPerGroup)), segment);
    ctx_.rowValid = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ult, ctx_.row,
                                                  liveRows ? liveRows : spirvIdxConst(b, l, stage.rows));
    if (stage.lanes == 0) {
      // One invocation per position: positions past the stage's rows (the
      // last workgroup's tail) do nothing. A positions stage has no barrier.
      auto valid = b.create<mlir::scf::IfOp>(l, ctx_.rowValid, /*withElseRegion=*/false);
      b.setInsertionPoint(valid.thenBlock()->getTerminator());
    }
    simtInner().index = ctx_.row;
    // KernelTemplates.h's GRID hook: a publishing stage writes pass
    // stage.gridPass's block partials (one scratch per pass); the merge stage
    // reads every pass's. Each row of a GRID stage is one block.
    // appendFoldStages places the `stage.gridPartials` GRID partial buffers at
    // `stage.gridPartialsOffset` (0 uncomposed, where a family like
    // LossStageHooks may append trailing `finished` scratch after them;
    // `touched.size()` when appendPartStages prepends composed scratch).
    gridPartials_.clear();
    if (stage.gridPartials > 0 && stage.gridPartialsOffset >= 0 &&
        static_cast<size_t>(stage.gridPartialsOffset + stage.gridPartials) <= scratchArgs_.size()) {
      gridPartials_.assign(scratchArgs_.begin() + stage.gridPartialsOffset,
                           scratchArgs_.begin() + stage.gridPartialsOffset + stage.gridPartials);
      gridStage_ = stage.publishes() ? stage.gridPass
                                     : (stage.gridPass == stage.gridPartials ? stage.gridPartials : -1);
    } else {
      gridStage_ = -1;
    }
    gridPassIndex_ = 0;
    gridProgram_ = ctx_.row;
    return "";
  }

  void endKernel() {
    if (!emitting_) return;
    if (!launch_) THROW_EXCEPTION("Vulkan SIMT lane: endKernel with no open kernel");
    mlir::OpBuilder& b = builder();
    b.setInsertionPointToEnd(ctx_.entry);
    b.create<mlir::gpu::TerminatorOp>(loc());
    b.restoreInsertionPoint(afterLaunch_);
    launch_ = {};
    resetKernel();
    shapeTable_ = KernelShapeTable<Index>{};
    simtInner().gatherShapeTable = nullptr;
    inputs_.clear();
    outputs_.clear();
    scratchArgs_.clear();
    gridPartials_.clear();
    gridStage_ = -1;
  }

  // (f) The open kernel's arguments.
  void bindSlot(const DispatchKernel& kernel) {
    if (emitting_) bindArguments(kernel);
  }

  // Every tensor argument is bound as a flat, fully-static memref over its
  // WHOLE backing allocation (VulkanSegmentRecorder::mlirMemrefBody): never
  // this operand's own shape/strides/offset, so the compiled pipeline is
  // identical for every view of one DataBuffer regardless of offset. The
  // stride dot-product over `coords` is the kernelspec::stridedElementOffset
  // (RowDispatch.h section 5a) axis-term loop, reading each axis's stride
  // through argumentStride below: the SHAPE_TABLE's run-time stride for an
  // argument the open kernel's table holds (ADR-0194), else the operand's
  // own baked literal. The argumentBase hook below
  // supplies the other half: this operand's CURRENT element offset, read
  // fresh from the stage's trailing offsets table on every invocation of the
  // compiled kernel -- never baked into the pipeline, so a strided/offset
  // view addresses correctly regardless of which offset it had when this
  // kernel was compiled.
  //
  // The argumentBase hook stridedElementOffset detects (HasArgumentBase,
  // RowDispatch.h section 5a). `argument` is the flat kernel-argument
  // ordinal (kernel.inputs then kernel.outputs); it is also this operand's
  // position in VulkanSegmentRecorder::recordOp's `arguments` (and so in the
  // offsets table): inputs then RUNTIME_STATE then outputs, in order.
  // dispatchKernelOf (RowDispatchStages.cpp) appends RUNTIME_STATE to
  // kernel.inputs, so the two orderings already agree -- no slot remap here.
  Index argumentBase(int argument) { return spirvArgumentElementOffset(builder(), loc(), offsetsArg_, argument); }

  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent / HasArgumentStride):
  // the open kernel's SHAPE_TABLE records, read once at the top of its row body
  // (beginKernel, kernelspec::readKernelShapeTable). An argument the table holds
  // is bounded by its run-time extents and addressed through its run-time
  // strides instead of baked operand literals; any other argument keeps the
  // operand's own literal stride.
  // ADR-0194 section 4: every extent word of a NARROW table (an INT32 SHAPE_TABLE) lies in [0, kNarrowIndexLimit]
  // (runtimeShapeTableExtentRange, SpirvIndexRange.h). That range is stated on each extent's defining operation as
  // kSpirvIndexRangeAttribute, and the SPIR-V legalization's range prover (VulkanIndexRangeProver) intersects it with
  // what it infers. So a row bounded by a run-time extent widens unsigned and divides in 32 bits wherever that is
  // proven. A product of extents gets no statement: the classification does not bound it. Strides and offsets keep the
  // signed 32-bit range their own load already gives.
  void stateShapeTableExtentRanges(const DispatchKernel& kernel) {
    if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size()) return;
    const IndexWidthClass width = kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type == DataType::INT32
                                      ? IndexWidthClass::NARROW
                                      : IndexWidthClass::WIDE;
    int64_t low = 0;
    int64_t high = 0;
    if (!runtimeShapeTableExtentRange(width, low, high)) return;
    const mlir::DenseI64ArrayAttr range = builder().getDenseI64ArrayAttr({low, high});
    for (const auto& extents : shapeTable_.extents)
      for (const Index& extent : extents)
        if (mlir::Operation* producer = extent.getDefiningOp()) producer->setAttr(kSpirvIndexRangeAttribute, range);
  }

  bool runtimeExtents(int argument) const { return shapeTable_.holds(argument); }
  // HasRuntimeStrides: an argument the table does not hold is addressed with
  // the bound operand's literal strides, so its zero-stride axes drop out of
  // the text exactly as before argumentStride existed.
  bool runtimeStrides(int argument) const { return shapeTable_.holds(argument); }
  Index argumentExtent(int argument, int axis) {
    if (!shapeTable_.holds(argument))
      THROW_EXCEPTION("Vulkan SIMT lane: argumentExtent of an argument the kernel's shape table does not hold");
    const auto& extents = shapeTable_.extents.at(static_cast<size_t>(argument));
    if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
      THROW_EXCEPTION("Vulkan SIMT lane: argumentExtent axis out of range");
    return extents[static_cast<size_t>(axis)];
  }
  Index argumentStride(int argument, int axis) {
    if (shapeTable_.holds(argument)) {
      const auto& strides = shapeTable_.strides.at(static_cast<size_t>(argument));
      if (axis < 0 || static_cast<size_t>(axis) >= strides.size())
        THROW_EXCEPTION("Vulkan SIMT lane: argumentStride axis out of range");
      return strides[static_cast<size_t>(axis)];
    }
    const SlotOperand& operand = argumentOperand(argument);
    if (axis < 0 || static_cast<size_t>(axis) >= operand.strides.size())
      THROW_EXCEPTION("Vulkan SIMT lane: argumentStride axis out of range");
    return constant(operand.strides[static_cast<size_t>(axis)]);
  }

  // (g) The one load: kernel.inputs[input] at logical `coords`, through the
  // argument's own strides and current offset, in its storage type.
  Value loadTensor(int input, const std::vector<Index>& coords) {
    const mlir::Value memref = argument(inputs_, input, "loadTensor input");
    const SlotOperand& operand = inputOperands_.at(static_cast<size_t>(input));
    const mlir::Value address = stridedElementOffset(*this, operand, input, coords);
    const mlir::Value loaded = builder().template create<mlir::memref::LoadOp>(loc(), memref, mlir::ValueRange{address});
    return Value{loaded, 1, 1, 1, false};
  }

  // The one store: kernel.outputs[output] at logical `coords`, only inside the
  // output's own shape (its elements, never a data operand's count), guarded
  // per-axis through kernelspec::coordinatesInside (RowDispatch.h section
  // 5a) -- a flat bound alone would accept an out-of-range coordinate whose
  // flat index still fits.
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    const mlir::Value memref = argument(outputs_, output, "storeTensor output");
    const SlotOperand& operand = outputOperands_.at(static_cast<size_t>(output));
    storeArgument(memref, operand, static_cast<int>(inputs_.size()) + output, coords, value);
  }

  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Value& ordinal,
                        const Value& value) {
    const mlir::Value memref = argument(outputs_, output, "storeTensorSlice output");
    const SlotOperand& operand = outputOperands_.at(static_cast<size_t>(output));
    const std::vector<Index> fullCoords =
        spliceSliceCoordinate(coords, operand.shape.size(), axis, indexFromValue(ordinal), "Vulkan SIMT lane");
    storeArgument(memref, operand, static_cast<int>(inputs_.size()) + output, fullCoords, value);
  }

  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
    storeArgument(argument(inputs_, input, "mutable input"), inputOperands_.at(static_cast<size_t>(input)),
                  input, coords, value);
  }

  Value loadOutputTensor(int output, const std::vector<Index>& coords) {
    const auto memref = argument(outputs_, output, "readable output");
    const auto& operand = outputOperands_.at(static_cast<size_t>(output));
    const auto address = stridedElementOffset(*this, operand, static_cast<int>(inputs_.size()) + output, coords);
    return Value{builder().template create<mlir::memref::LoadOp>(loc(), memref, mlir::ValueRange{address}), 1, 1, 1, false};
  }

  void storeArgument(mlir::Value memref, const SlotOperand& operand, int ordinal,
                     const std::vector<Index>& coords, const Value& value) {
    mlir::OpBuilder& b = builder();
    const mlir::Location l = loc();
    const mlir::Value insideIndex = coordinatesInside(*this, operand, ordinal, coords);
    const mlir::Value inside =
        b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, insideIndex, spirvIdxConst(b, l, 0));
    const mlir::Value address =
        stridedElementOffset(*this, operand, ordinal, coords);
    const bool isUnsigned = kernelExprUnsigned(operand.type);
    auto store = [&]() {
      if (!storeScalar(b, l, value.reg, memref, mlir::ValueRange{address}, isUnsigned, isUnsigned))
        THROW_EXCEPTION("Vulkan SIMT lane: storeTensor's value is not representable in the output's storage");
    };
    auto branch = b.create<mlir::scf::IfOp>(l, inside, /*withElseRegion=*/false);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(branch.thenBlock()->getTerminator());
    store();
  }

  // (h) The stream every READ / TAKE / CHUNK statement loads through.
  void bindStream(int stream, std::function<Value(Index position, char order)> load) {
    bindStreamLoad(stream, std::move(load));
  }

  // Exact representation bridge for centrally carried scalar positions.
  // No arithmetic, narrowing policy, buffer access or op classification.
  // `value.width` is SimtValue's fold-tree bookkeeping (SimtTokens.h:226:
  // "one scalar per invocation in reg"), not a count of elements packed
  // into this invocation's own SSA value -- every VulkanSimtValue, at any
  // width, already carries exactly one scalar per invocation in `reg`, so
  // bridging it to addressing SSA only needs the register to exist and be
  // integral (see JitSimtLane.h's indexFromValue for the NVRTC/PTX analogue
  // of this same bridge and its matching preconditions).
  Value valueFromIndex(const Index& index) {
    if (!index.getType().isIndex()) THROW_EXCEPTION("Vulkan index bridge requires addressing SSA");
    return Value{idxToReg(index), 1, 1, 1, false};
  }
  Index indexFromValue(const Value& value) {
    if (!value.reg ||
        (!value.reg.getType().isIndex() && !llvm::isa<mlir::IntegerType>(value.reg.getType())))
      THROW_EXCEPTION("Vulkan index bridge requires an integral value");
    if (value.reg.getType().isIndex()) return value.reg;
    return builder().template create<mlir::arith::IndexCastOp>(loc(), builder().getIndexType(), value.reg);
  }

  // (i) Index arithmetic. Coordinate programs compute in signed index values.
  Index row() { return ctx_.row; }
  Index constant(LongType v) { return spirvIdxConst(builder(), loc(), v); }
  Index add(Index a, Index b) { return builder().template create<mlir::arith::AddIOp>(loc(), a, b); }
  Index subtract(Index a, Index b) { return builder().template create<mlir::arith::SubIOp>(loc(), a, b); }
  Index multiply(Index a, Index b) { return builder().template create<mlir::arith::MulIOp>(loc(), a, b); }
  Index divide(Index a, Index b) { return builder().template create<mlir::arith::DivSIOp>(loc(), a, b); }
  Index remainder(Index a, Index b) { return builder().template create<mlir::arith::RemSIOp>(loc(), a, b); }
  // 1 when a < b, else 0, as an index (zero-extended, never -1) -- so
  // kernelspec::coordinatesInside's lane.multiply(inside, lane.less(...))
  // chain (RowDispatch.h section 5a) type-checks against lane.constant(1)'s
  // index type, the same contract CpuKernelExprLane::less keeps. Selected, not
  // arith.index_castui: the SPIR-V conversion has no legal i1 -> index cast.
  Index less(Index a, Index b) {
    const mlir::Value below = builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::slt, a, b);
    return builder().template create<mlir::arith::SelectOp>(loc(), below, constant(1), constant(0));
  }
  // arith.select's first operand must be genuine i1 ("bool-like" to the
  // verifier) regardless of how `condition` is represented -- and
  // `condition` here is routinely `less()`'s own INDEX-typed 0/1 result
  // (coordinatesInside's multiply-of-less chain, RowDispatch.h section 5a,
  // and any shared fold template that selects between a value and an
  // identity based on an index-typed "in range" flag), never a real i1
  // unless the caller already compared it. Coerce non-i1 conditions with an
  // explicit != 0 compare first -- the same contract CpuKernelExprLane's own
  // Index select() keeps (CpuKernelExprLane.cpp) -- instead of trusting the
  // operand is already bool-like.
  Index select(Index condition, Index a, Index b) {
    mlir::Value predicate = condition;
    if (!condition.getType().isInteger(1))
      predicate = builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::ne, condition, constant(0));
    return builder().template create<mlir::arith::SelectOp>(loc(), predicate, a, b);
  }
  // 1 when a <= b, else 0, as an index -- less()'s own sibling, identical
  // "select, never index_castui" reasoning (no legal SPIR-V i1 -> index cast).
  Index lessEqual(Index a, Index b) {
    const mlir::Value atMost = builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::sle, a, b);
    return builder().template create<mlir::arith::SelectOp>(loc(), atMost, constant(1), constant(0));
  }
  // AND/OR of two predicates, routinely less()/lessEqual()'s own INDEX-typed
  // 0/1 results: normalize each operand to genuine i1 the same "!= 0 unless
  // already i1" way select()'s condition does, bitwise-combine, then select
  // back to index (never index_castui, same SPIR-V restriction as less()).
  Index logicalAnd(Index a, Index b) {
    auto asBool = [&](Index v) -> mlir::Value {
      if (v.getType().isInteger(1)) return v;
      return builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::ne, v, constant(0));
    };
    const mlir::Value anded = builder().template create<mlir::arith::AndIOp>(loc(), asBool(a), asBool(b));
    return builder().template create<mlir::arith::SelectOp>(loc(), anded, constant(1), constant(0));
  }
  Index logicalOr(Index a, Index b) {
    auto asBool = [&](Index v) -> mlir::Value {
      if (v.getType().isInteger(1)) return v;
      return builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::ne, v, constant(0));
    };
    const mlir::Value ored = builder().template create<mlir::arith::OrIOp>(loc(), asBool(a), asBool(b));
    return builder().template create<mlir::arith::SelectOp>(loc(), ored, constant(1), constant(0));
  }
  // The row program's masked-score sentinel (OnlineSoftmaxTemplates.h
  // softmaxMaskedScore): the same compute-or-storage float type and
  // ConstantOp/getFloatAttr pair the FILL statement below already uses for a
  // caller-supplied literal, just fixed to -inf.
  Index negativeInfinity() {
    SpirvExprLane& inner = simtInner();
    mlir::FloatType type = inner.compute ? inner.compute : inner.storage;
    if (!type)
      THROW_EXCEPTION("Vulkan SIMT lane: negativeInfinity with neither a compute nor a storage float type bound");
    return builder().template create<mlir::arith::ConstantOp>(
        loc(), builder().getFloatAttr(type, -std::numeric_limits<double>::infinity()));
  }

  // (j) [0, extent) within the current row: across the row's lanes, or (a
  // positions stage) the one position this invocation already is. The MAP
  // position is the innermost body's `at`.
  void positions(LongType extent, const std::function<void(Index)>& body) {
    SpirvExprLane& inner = simtInner();
    if (stageLanes_ == 0) {
      body(ctx_.row);
      return;
    }
    // A sweep spread over the row's invocations loses the shares of the
    // invocations a per-lane predicate turned off.
    if (stageLanes_ > 1) predicateRegions().requireRowUniform("Vulkan SIMT lane", "a positions sweep across the row");
    mlir::OpBuilder& b = builder();
    auto loop = b.create<mlir::scf::ForOp>(loc(), ctx_.lane, spirvIdxConst(b, loc(), extent), ctx_.lanes);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(loop.getBody()->getTerminator());
    const mlir::Value saved = inner.index;
    inner.index = loop.getInductionVar();
    body(loop.getInductionVar());
    inner.index = saved;
  }

  // Exactly one lane of the row; with more than one lane, a row barrier
  // after the region publishes its stores and scratch writes to the row.
  // Re-entrant: a region nested in an open leader region (a range epilogue
  // member stored inside its producer's region) already runs on lane 0 only,
  // and the outer region's barrier publishes it; a second branch would put a
  // barrier inside lane 0's divergent then-block.
  void leader(const std::function<void()>& body) {
    if (stageLanes_ <= 1 || leaderDepth_ > 0) {
      body();
      return;
    }
    predicateRegions().requireRowUniform("Vulkan SIMT lane", "a leader-only region");
    mlir::OpBuilder& b = builder();
    const mlir::Value first =
        b.create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::eq, ctx_.lane, spirvIdxConst(b, loc(), 0));
    auto branch = b.create<mlir::scf::IfOp>(loc(), first, /*withElseRegion=*/false);
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(branch.thenBlock()->getTerminator());
      struct LeaderScope {
        int& depth;
        explicit LeaderScope(int& d) : depth(d) { ++depth; }
        ~LeaderScope() { --depth; }
      } scope(leaderDepth_);
      body();
    }
    barrier();
  }

  // (k) The stage's bound scratch, by its place in stage.scratch.
  Value loadScratch(int scratch, Index element) {
    const mlir::Value memref = argument(scratchArgs_, scratch, "loadScratch scratch");
    return Value{builder().template create<mlir::memref::LoadOp>(loc(), memref, mlir::ValueRange{element}), 1, 1, 1, false};
  }
  void storeScratch(int scratch, Index element, const Value& value) {
    const mlir::Value memref = argument(scratchArgs_, scratch, "storeScratch scratch");
    const SpirvExprLane& inner = simtInner();
    const bool isUnsigned = inner.integral && !inner.computeSigned;
    if (!storeScalar(builder(), loc(), value.reg, memref, mlir::ValueRange{element}, isUnsigned, isUnsigned))
      THROW_EXCEPTION("Vulkan SIMT lane: storeScratch's value is not representable in the scratch type");
  }
  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge): a scratch value is held
  // at its memref's storage element (kspecElementType asStorage: BOOL and an FP8 code are i8, so FP8 <-> INT8 is the
  // identity), reinterpreted at the storage element of `to`. A 1-bit truth is zero-extended to its storage byte first.
  // Two elements of one width bitcast; a width change is never a retype (stagedScratchRetypeRejection refuses it).
  Value retypeScratch(const Value& value, DataType to) {
    mlir::OpBuilder& b = builder();
    const mlir::Type element = kspecElementType(b, to, /*asStorage=*/true);
    if (!element || !element.isIntOrFloat())
      THROW_EXCEPTION("Vulkan SIMT lane: a scratch storage retype names a type with no storage element");
    mlir::Value held = value.reg;
    if (held.getType().isInteger(1)) held = b.create<mlir::arith::ExtUIOp>(loc(), b.getIntegerType(8), held);
    Value result = value;
    if (held.getType() == element) {
      result.reg = held;
      return result;
    }
    if (!held.getType().isIntOrFloat() || held.getType().getIntOrFloatBitWidth() != element.getIntOrFloatBitWidth())
      THROW_EXCEPTION("Vulkan SIMT lane: a scratch storage retype changes the element width");
    result.reg = b.create<mlir::arith::BitcastOp>(loc(), element, held);
    return result;
  }

  // (l) The kernel status record (RowDispatch.h lane ABI (l), LaneKernelStatus): every live invocation whose
  // `refuse` holds claims the record bound at DispatchKernel::statusRecordInput. SPIR-V reached through MLIR's
  // MemRefToSPIRV has no compare-exchange (memref.atomic_rmw add/and/or/min/max only), so the claim is an atomic OR
  // of KERNEL_STATUS_CLAIM_BIT into word 0: the one claimer that reads KERNEL_STATUS_OK stores words 1-4 and ORs its
  // code in; a later claimer's OR leaves word 0 as it is (execution/KernelStatusRecord.h). The host reads the record
  // only after the queue completed the dispatch (the stream-ordered publication of execution/vulkan/LaunchContext.cpp).
  // Upstream scopes the atomic of a StorageBuffer or Workgroup memref only (MemRefToSPIRV getAtomicOpScope), so the
  // statement exists for SHADER; a KERNEL-flavor (CrossWorkgroup) lane has none, and the catalog gate reports its
  // KERNEL_STATUS_GAP until that scope lands.
  template <SpirvFlavor F = Flavor, std::enable_if_t<F == SpirvFlavor::SHADER, int> = 0>
  void recordKernelStatus(const Value& refuse, int32_t code, const Value& position, const Value& limit) {
    if (!emitting_) return;
    if (!launch_) THROW_EXCEPTION("Vulkan SIMT lane: recordKernelStatus outside an open kernel");
    if (code <= KERNEL_STATUS_OK || code >= KERNEL_STATUS_CLAIM_BIT)
      THROW_EXCEPTION("Vulkan SIMT lane: recordKernelStatus records a positive status code below the claim bit");
    if (statusRecordInput_ < 0)
      THROW_EXCEPTION("Vulkan SIMT lane: recordKernelStatus in a kernel that binds no status record");
    const SlotOperand& record = inputOperands_.at(static_cast<size_t>(statusRecordInput_));
    if (record.role != OperandRole::STATUS_RECORD || record.type != DataType::INT32 ||
        record.shape != std::vector<LongType>{static_cast<LongType>(KERNEL_STATUS_WORDS)})
      THROW_EXCEPTION("Vulkan SIMT lane: the status record input is not an INT32 [KERNEL_STATUS_WORDS] STATUS_RECORD");
    const mlir::Value words = argument(inputs_, statusRecordInput_, "status record");
    mlir::OpBuilder& b = builder();
    const mlir::Location l = loc();
    const mlir::Type word = b.getI32Type();
    auto wordConstant = [&](int32_t value) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(l, b.getI32IntegerAttr(value));
    };
    // A stage of row folds runs every lane past the last row too: only a live row claims.
    const mlir::Value claims = b.create<mlir::arith::AndIOp>(l, statusTruth(b, l, refuse.reg), ctx_.rowValid);
    auto claim = b.create<mlir::scf::IfOp>(l, claims, /*withElseRegion=*/false);
    mlir::OpBuilder::InsertionGuard restore(b);
    b.setInsertionPoint(claim.thenBlock()->getTerminator());
    const mlir::Value first = spirvIdxConst(b, l, 0);
    const mlir::Value previous = b.create<mlir::memref::AtomicRMWOp>(
        l, word, mlir::arith::AtomicRMWKind::ori, wordConstant(KERNEL_STATUS_CLAIM_BIT), words, mlir::ValueRange{first});
    const mlir::Value won =
        b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::eq, previous, wordConstant(KERNEL_STATUS_OK));
    auto fill = b.create<mlir::scf::IfOp>(l, won, /*withElseRegion=*/false);
    b.setInsertionPoint(fill.thenBlock()->getTerminator());
    const auto positionWords = statusWords(b, l, position.reg);
    const auto limitWords = statusWords(b, l, limit.reg);
    const mlir::Value payload[4] = {positionWords.first, positionWords.second, limitWords.first, limitWords.second};
    for (int at = 0; at < 4; ++at)
      b.create<mlir::memref::StoreOp>(l, payload[at], words, mlir::ValueRange{spirvIdxConst(b, l, at + 1)});
    b.create<mlir::memref::AtomicRMWOp>(l, word, mlir::arith::AtomicRMWKind::ori, wordConstant(code), words,
                                        mlir::ValueRange{first});
  }

  // The MAP position READ / OFFSET / POSITION_WORD address from.
  Index mapPosition() const { return simtInner().index; }

  // KernelTemplates.h's GRID hook (LaneHasGridPrograms): ADR-0146's portable
  // GPUs run ordered dispatches rather than a spinning device-wide barrier.
  // The stage publishing pass p stores its blocks' tuples; the merge stage
  // reads only the completed tuples of earlier passes. All arithmetic stays in
  // KernelTemplates.h.
  bool gridProgramsAvailable() const { return gridStage_ >= 0; }
  Value gridPrograms(LongType blocks, int width, const std::function<std::vector<Value>(const Value&)>& foldBlock,
                     const kernel_templates::GridFinish<Value>& finish,
                     const std::vector<Value>& identity) {
    const int pass = gridPassIndex_++;
    if (pass >= static_cast<int>(gridPartials_.size()))
      THROW_EXCEPTION("Vulkan GRID pass has no admitted partial buffer");
    mlir::OpBuilder& b = builder();
    const mlir::Location l = loc();
    const mlir::Value scratch = gridPartials_[static_cast<size_t>(pass)];
    const bool computeUnsigned = !simtInner().computeSigned;
    if (pass == gridStage_) {
      // foldBlock consumes a coordinate: the block id stays in index type.
      const auto folded = foldBlock(Value{gridProgram_, 1, 1, 1});
      const auto first = below(laneId(), 1);
      b.create<mlir::scf::IfOp>(l, first, [&](mlir::OpBuilder& nested, mlir::Location nl) {
        for (int s = 0; s < width; ++s) {
          auto at = addIdx(mulIdx(gridProgram_, width), constantIdx(s));
          if (!storeScalar(nested, nl, folded[static_cast<size_t>(s)].reg, scratch, mlir::ValueRange{at}, false,
                           computeUnsigned))
            THROW_EXCEPTION("Vulkan GRID partial is not representable in AccT");
        }
        nested.create<mlir::scf::YieldOp>(nl);
      });
    }
    return finish([&](LongType base) -> std::vector<Value> {
      std::vector<Value> result = identity;
      // This stage reads only EARLIER passes, whose producer dispatches precede
      // it in the command buffer behind a storage-buffer barrier.
      if (pass >= gridStage_) return result;
      auto position = addIdx(laneId(), constantIdx(base));
      auto valid = below(position, blocks);
      for (int s = 0; s < width; ++s) {
        auto at = addIdx(mulIdx(position, width), constantIdx(s));
        auto load = b.create<mlir::scf::IfOp>(l, mlir::TypeRange{identity[s].reg.getType()}, valid, true);
        {
          mlir::OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(load.thenBlock());
          auto value = loadAsScalar(b, l, scratch, mlir::ValueRange{at}, identity[s].reg.getType(), computeUnsigned,
                                    computeUnsigned);
          b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{value});
          b.setInsertionPointToStart(load.elseBlock());
          b.create<mlir::scf::YieldOp>(l, mlir::ValueRange{identity[s].reg});
        }
        result[s].reg = load.getResult(0);
      }
      return result;
    });
  }

  // WIDEN's leaf: `value`, held in storage `from`, in the compute type.
  Reg widenReg(Reg value, DataType from) const {
    SpirvExprLane& inner = simtInner();
    const mlir::Type compute = inner.integral ? mlir::Type(inner.computeInt) : mlir::Type(inner.compute);
    if (!compute) return value;
    // FLOAT8 / FLOAT8_E5M2: a UINT8 code, decoded through the central FP8
    // composition (composeFromFp8Bits, ADR-0154) -- its i8 MLIR type would
    // otherwise be indistinguishable from a plain byte to convertScalar
    // below, which has no FP8 decode of its own.
    if (from == DataType::FLOAT8 || from == DataType::FLOAT8_E5M2) {
      MlirConversionLane conv{builder(), loc(), value.getType()};
      if (inner.integral) {
        const mlir::Value truth = composeFp8Truth(conv, value);
        return convertScalar(builder(), loc(), truth, compute, /*sourceUnsigned=*/true, !inner.computeSigned);
      }
      return composeFromFp8Bits(conv, value, from, kspecFloatDataType(inner.compute));
    }
    if (llvm::isa<mlir::FloatType>(value.getType()) && inner.compute)
      return convertFloat(builder(), loc(), value, inner.compute);
    // A float storage value (FLOAT32/DOUBLE/HALF/BFLOAT16) widened under
    // INTEGRAL compute (reduce_long/CountNonZero counting nonzero elements
    // of a float dtype): the storage's own nonzero test (composeTruth,
    // which decides on the bit pattern so no comparison can flush a
    // subnormal/-0 operand), never a numeric truncating float->int cast --
    // the generic convertScalar below would otherwise FPToSI/FPToUI the
    // value (0.5 -> 0, wrong). The same convention NvrtcExprLane::nvWiden /
    // PtxExprLane::ptxWiden apply for this exact storage/compute pairing.
    if (inner.integral && llvm::isa<mlir::FloatType>(value.getType())) {
      MlirConversionLane conv{builder(), loc(), value.getType()};
      const mlir::Value truth = composeTruth(conv, value, from);
      return convertScalar(builder(), loc(), truth, compute, /*sourceUnsigned=*/true, !inner.computeSigned);
    }
    return convertScalar(builder(), loc(), value, compute, kernelExprUnsigned(from), !inner.computeSigned);
  }
  // NARROW's leaf: compute (or a value held in `from`) -> storage `to`,
  // rounded once.
  Reg narrowReg(Reg value, DataType to, DataType from) const {
    return vulkanNarrowScalar(simtInner(), value, to, from);
  }
  // FILL's leaf: the resolved constant (an integer's bits, or a float at
  // compute precision -- the storage float when no compute is bound).
  Reg fillConst(const ExprLiteral& literal) const {
    SpirvExprLane& inner = simtInner();
    if (literal.integral) return literalValue(inner, literal);
    mlir::FloatType type = inner.compute ? inner.compute : inner.storage;
    if (!type) {
      THROW_EXCEPTION("Vulkan SIMT lane: FILL with neither a compute nor a storage float type bound");
      return {};
    }
    return builder().template create<mlir::arith::ConstantOp>(loc(), builder().getFloatAttr(type, literal.value));
  }
  // PRECEDES's leaf: position a < b, both i64 position registers, signed.
  Reg precedesReg(Reg a, Reg b) const {
    return builder().template create<mlir::arith::CmpIOp>(loc(), mlir::arith::CmpIPredicate::slt, a, b);
  }

 private:
  SpirvSimtLane(mlir::OpBuilder& builder, mlir::Location loc, std::vector<mlir::Value> arguments,
                const DeviceProfile& device, bool emitting)
      : SimtLane<SpirvExprLane>(SpirvExprLane{builder, loc}),
        SpirvSimtPrimitives(builder, loc),
        emitting_(emitting),
        arguments_(std::move(arguments)),
        device_(device) {}

  void bindArguments(const DispatchKernel& kernel) {
    const size_t inputs = kernel.inputs.size();
    const size_t outputs = kernel.outputs.size();
    // +1: VulkanSegmentRecorder::recordOp always appends one trailing
    // element-offset table argument after every stage's own scratch (see
    // argumentBase above), so every carrier has at least inputs +
    // outputs + 1 arguments regardless of how much scratch it binds.
    if (arguments_.size() < inputs + outputs + 1)
      THROW_EXCEPTION("Vulkan SIMT lane: the carrier binds fewer arguments than the kernel's operands");
    inputs_.assign(arguments_.begin(), arguments_.begin() + static_cast<std::ptrdiff_t>(inputs));
    outputs_.assign(arguments_.begin() + static_cast<std::ptrdiff_t>(inputs),
                    arguments_.begin() + static_cast<std::ptrdiff_t>(inputs + outputs));
    scratchArgs_.assign(arguments_.begin() + static_cast<std::ptrdiff_t>(inputs + outputs), arguments_.end() - 1);
    offsetsArg_ = arguments_.back();
    inputOperands_ = kernel.inputs;
    outputOperands_ = kernel.outputs;
    statusRecordInput_ = kernel.statusRecordInput;
  }

  // recordKernelStatus's refusal as an i1: a boolean as it is, an integer or float against zero.
  static mlir::Value statusTruth(mlir::OpBuilder& b, mlir::Location l, mlir::Value value) {
    const mlir::Type type = value.getType();
    if (type.isInteger(1)) return value;
    if (llvm::isa<mlir::IndexType>(type))
      return b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, value, spirvIdxConst(b, l, 0));
    if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
      return b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, value,
                                           b.create<mlir::arith::ConstantOp>(l, b.getIntegerAttr(integer, 0)));
    if (auto real = llvm::dyn_cast<mlir::FloatType>(type))
      return b.create<mlir::arith::CmpFOp>(l, mlir::arith::CmpFPredicate::UNE, value,
                                           b.create<mlir::arith::ConstantOp>(l, b.getFloatAttr(real, 0.0)));
    THROW_EXCEPTION("Vulkan SIMT lane: recordKernelStatus's refusal is not one scalar per invocation");
    return value;
  }

  // recordKernelStatus's position / limit as the record's (low, high) INT32 words, the value read as signed. A
  // value of at most 32 bits never needs Int64: its high word is its sign.
  static std::pair<mlir::Value, mlir::Value> statusWords(mlir::OpBuilder& b, mlir::Location l, mlir::Value value) {
    const mlir::Type i32 = b.getI32Type();
    mlir::Type type = value.getType();
    if (llvm::isa<mlir::IndexType>(type)) {
      value = b.create<mlir::arith::IndexCastOp>(l, b.getI64Type(), value);
      type = value.getType();
    } else if (auto real = llvm::dyn_cast<mlir::FloatType>(type)) {
      value = b.create<mlir::arith::FPToSIOp>(l, real.getWidth() > 32 ? b.getI64Type() : i32, value);
      type = value.getType();
    }
    auto integer = llvm::dyn_cast<mlir::IntegerType>(type);
    if (!integer) THROW_EXCEPTION("Vulkan SIMT lane: recordKernelStatus's position or limit is not one scalar");
    const unsigned width = integer.getWidth();
    if (width > 32) {
      const mlir::Value wide =
          width == 64 ? value : b.create<mlir::arith::TruncIOp>(l, b.getI64Type(), value).getResult();
      const mlir::Value high = b.create<mlir::arith::ShRUIOp>(
          l, wide, b.create<mlir::arith::ConstantOp>(l, b.getI64IntegerAttr(32)));
      return {b.create<mlir::arith::TruncIOp>(l, i32, wide), b.create<mlir::arith::TruncIOp>(l, i32, high)};
    }
    const mlir::Value low = width == 32 ? value : b.create<mlir::arith::ExtSIOp>(l, i32, value).getResult();
    const mlir::Value sign =
        b.create<mlir::arith::ShRSIOp>(l, low, b.create<mlir::arith::ConstantOp>(l, b.getI32IntegerAttr(31)));
    return {low, sign};
  }

  // Flat kernel argument `argument`'s operand: kernel.inputs then kernel.outputs.
  const SlotOperand& argumentOperand(int argument) const {
    if (argument < 0) THROW_EXCEPTION("Vulkan SIMT lane: negative kernel argument");
    const size_t flat = static_cast<size_t>(argument);
    if (flat < inputOperands_.size()) return inputOperands_[flat];
    if (flat - inputOperands_.size() < outputOperands_.size()) return outputOperands_[flat - inputOperands_.size()];
    THROW_EXCEPTION("Vulkan SIMT lane: kernel argument out of range");
    return inputOperands_.front();
  }

  static mlir::Value argument(const std::vector<mlir::Value>& arguments, int index, const char* what) {
    if (index < 0 || static_cast<size_t>(index) >= arguments.size()) {
      const std::string message = std::string("Vulkan SIMT lane: ") + what + " " + std::to_string(index) +
                                  " is not an argument of the open kernel (" + std::to_string(arguments.size()) +
                                  " bound)";
      THROW_EXCEPTION(message.c_str());
      return {};
    }
    return arguments[static_cast<size_t>(index)];
  }

  bool emitting_;
  std::vector<mlir::Value> arguments_;
  DeviceProfile device_;
  int stageLanes_ = 0;
  int leaderDepth_ = 0;  // open leader() regions; > 0 means the code runs on lane 0 only
  mlir::gpu::LaunchOp launch_;
  mlir::OpBuilder::InsertPoint afterLaunch_;
  std::vector<mlir::Value> inputs_;
  std::vector<mlir::Value> outputs_;
  std::vector<mlir::Value> scratchArgs_;
  std::vector<SlotOperand> inputOperands_;
  std::vector<SlotOperand> outputOperands_;
  // The open kernel's DispatchKernel::statusRecordInput (-1: it binds no kernel status record).
  int statusRecordInput_ = -1;
  // The trailing per-argument element-offset table (one i64 per tensor
  // argument, inputs then outputs) VulkanSegmentRecorder::recordOp always
  // appends after a stage's own scratch. argumentBase() reads this instead
  // of any baked offset, so this operand's view offset is current on every
  // invocation of the compiled kernel, never fixed at compile time.
  mlir::Value offsetsArg_;
  // ADR-0194: the open kernel's SHAPE_TABLE records (empty when it has none).
  KernelShapeTable<Index> shapeTable_;
  int gridStage_ = -1;
  int gridPassIndex_ = 0;
  mlir::Value gridProgram_;
  std::vector<mlir::Value> gridPartials_;
};

// A native short vector is a register tile owned by ONE invocation, not a
// row of peer invocations. Scalar node policies still run component-wise,
// preserving every precision/rounding annotation and the shared ExprGraph.
inline int64_t vulkanRegisterWidth(mlir::Value value) {
  if (!value) return 1;
  const auto vector = llvm::dyn_cast<mlir::VectorType>(value.getType());
  return vector ? vector.getNumElements() : 1;
}

template <typename Lane>
mlir::Value vulkanRegisterComponent(Lane& lane, mlir::Value value, int32_t at) {
  if (!value || vulkanRegisterWidth(value) == 1) return value;
  if (auto packed = value.getDefiningOp<mlir::spirv::CompositeConstructOp>())
    return packed.getConstituents()[at];
  return lane.builder().template create<mlir::spirv::CompositeExtractOp>(lane.loc(), value, llvm::ArrayRef<int32_t>{at});
}

template <typename Lane>
mlir::Value vulkanRegisterPack(Lane& lane, const std::vector<mlir::Value>& values) {
  if (values.empty() || values.size() > static_cast<size_t>(lane.contractVectorWidth()))
    THROW_EXCEPTION("Vulkan register tile exceeds the Shader vector type's component count");
  if (values.size() == 1) return values.front();
  const auto type = mlir::VectorType::get({static_cast<int64_t>(values.size())}, values.front().getType());
  return lane.builder().template create<mlir::spirv::CompositeConstructOp>(lane.loc(), type, mlir::ValueRange(values));
}

template <typename Lane, typename Fn>
mlir::Value vulkanMapRegisters(Lane& lane, const std::vector<mlir::Value>& inputs, Fn&& statement) {
  int64_t width = 1;
  for (const auto input : inputs) {
    const int64_t count = vulkanRegisterWidth(input);
    if (count > 1 && width > 1 && count != width)
      THROW_EXCEPTION("Vulkan register tile operands have different component counts");
    width = std::max(width, count);
  }
  std::vector<mlir::Value> result;
  for (int32_t at = 0; at < width; ++at) {
    std::vector<mlir::Value> components;
    for (const auto input : inputs) components.push_back(vulkanRegisterComponent(lane, input, at));
    result.push_back(statement(components, at));
  }
  return vulkanRegisterPack(lane, result);
}

// SpirvNodeScope: scopes the scalar state to a node's annotated precision for
// one statement (spirvScopedNodeTypes, SpirvLaneTypeState.h, the rule
// admission scopes by) and restores it after. Lane-independent: it operates
// on SpirvExprLane directly. Renamed from VulkanNodeScope (ADR-0141/0154/0160
// lane-sharing cleanup): it is not a template, so SpirvNodeTypes and the
// spirvNodeTypesOf/spirvApplyNodeTypes/spirvScopedNodeTypes functions it
// calls must be declared in THIS file's own kernelspec layer (not a
// graph/vulkan header this file never includes) -- same reasoning as
// contractVectorWidth() above.
class SpirvNodeScope {
 public:
  SpirvNodeScope(SpirvExprLane& lane, const ExprNode& node, bool emitting)
      : lane_(lane), outer_(spirvNodeTypesOf(lane)), loc_(lane.loc) {
    spirvApplyNodeTypes(lane, spirvScopedNodeTypes(lane, node));
    lane.syncTypes();
    if (emitting && node.noContraction) lane.loc = spirvSeparatelyRoundedLoc(lane.loc);
  }
  ~SpirvNodeScope() {
    spirvApplyNodeTypes(lane_, outer_);
    lane_.syncTypes();
    lane_.loc = loc_;
  }
  SpirvNodeScope(const SpirvNodeScope&) = delete;
  SpirvNodeScope& operator=(const SpirvNodeScope&) = delete;

 private:
  SpirvExprLane& lane_;
  SpirvNodeTypes outer_;
  mlir::Location loc_;
};

// ─────────────────────────────────────────────────────────────────────────────
//  SpirvSimtLane<Flavor>::probeEmission -- out of line (ADR-0141).
//
//  mlir::MLIRContext interns Types/Attributes/Locations in a bump allocator
//  that is reclaimed only when the context itself is destroyed -- erasing a
//  probe's own module/ops frees the operations, never the interned storage
//  they referenced. A full catalog probe sweep (every row x every lane x
//  every admitted dtype, KernelLaneCoverage.cpp's COVERAGE_NATIVE_LANE loop)
//  drives tens of thousands of distinct probes in one process, so pooling
//  this context FOREVER grows it without bound over the sweep's lifetime.
//  Recycling every kVulkanProbeRecycleInterval probes amortizes the
//  dialect-reload cost over many probes while bounding one context's
//  accumulated interned storage to a fixed multiple of one probe's own
//  footprint, independent of how many probes the whole sweep runs. Each
//  flavor's own translation unit gets its own file-static mutex/context (one
//  per flavor, never shared across flavors, never a cross-flavor race).
// ─────────────────────────────────────────────────────────────────────────────

namespace detail_spirv_probe {
inline std::mutex& vulkanProbeMutex() {
  static std::mutex m;
  return m;
}
inline mlir::MLIRContext* newVulkanProbeContext() {
  auto* ctx = sd::graph::newSharedMlirContext(mlir::MLIRContext::Threading::DISABLED);
  ctx->loadDialect<mlir::arith::ArithDialect>();
  ctx->loadDialect<mlir::func::FuncDialect>();
  ctx->loadDialect<mlir::memref::MemRefDialect>();
  ctx->loadDialect<mlir::scf::SCFDialect>();
  ctx->loadDialect<mlir::gpu::GPUDialect>();
  ctx->loadDialect<mlir::spirv::SPIRVDialect>();
  ctx->loadDialect<mlir::vector::VectorDialect>();
  // The lane's own statements create mlir::math ops (kexprSum's contracted
  // math::FmaOp, KernelExprIeeeMlir.h's Kahan residual, SpirvNumericPrimitives'
  // f64 forms), and MLIR aborts the process when an op's dialect is not loaded
  // -- the probe context must load math exactly like CPU-MLIR's own probe
  // context (CpuKernelExprLane.cpp) and SpirvModuleCompiler's parse context do.
  ctx->loadDialect<mlir::math::MathDialect>();
  return ctx;
}
constexpr unsigned int kVulkanProbeRecycleInterval = 256;
inline mlir::MLIRContext& vulkanProbeContext() {
  static mlir::MLIRContext* context = newVulkanProbeContext();
  static unsigned int probesSinceRecycle = 0;
  if (probesSinceRecycle >= kVulkanProbeRecycleInterval) {
    delete context;
    context = newVulkanProbeContext();
    probesSinceRecycle = 0;
  }
  ++probesSinceRecycle;
  return *context;
}
}  // namespace detail_spirv_probe

template <SpirvFlavor Flavor>
ProbeResult SpirvSimtLane<Flavor>::probeEmission(const KernelLane<SpirvSimtLane<Flavor>>& tables,
                                                  const RowDispatch& dispatch) {
  ProbeResult result;
  result.available = true;
  std::lock_guard<std::mutex> guard(detail_spirv_probe::vulkanProbeMutex());
  mlir::MLIRContext& context = detail_spirv_probe::vulkanProbeContext();
  try {
    const KernelStages stages = dispatchStages(dispatch, tables.traits);
    if (!stages.ok()) {
      result.rejection = stages.rejection;
      return result;
    }
    const DispatchKernel kernel = dispatchKernelOf(dispatch, tables);
    const size_t tensorArgCount = kernel.inputs.size() + kernel.outputs.size();

    const auto elementTypeOf = [](mlir::OpBuilder& b, sd::DataType type) -> mlir::Type {
      mlir::Type element = kspecElementType(b, type, /*asStorage=*/true);
      if (!element) {
        const std::string message =
            "Vulkan probe: " + DataTypeUtils::asString(type) + " has no storage element type";
        THROW_EXCEPTION(message.c_str());
      }
      return element;
    };

    // One fresh module per stage, exactly like TritonKernelExprLane.cpp's
    // own probe -- a SPIR-V stage is its own gpu.launch carrier, never a
    // FuncOp sharing one module the way CPU-MLIR's stages do.
    for (size_t s = 0; s < stages.stages.size() && result.rejection.empty(); ++s) {
      const KernelStage& stage = stages.stages[s];
      if (stage.rows == 0) continue;
      mlir::OpBuilder builder(&context);
      const mlir::Location loc = builder.getUnknownLoc();
      mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(loc));
      builder.setInsertionPointToEnd(module->getBody());

      // Flat, fully-static memrefs shaped exactly like a real carrier's
      // (VulkanSegmentRecorder::mlirMemrefBody): kernel.inputs, then
      // kernel.outputs, then this stage's own scratch, then (always last)
      // the trailing per-argument element-offset table SpirvSimtLane's
      // bindArguments() always expects (the beginKernel "+1" check above).
      auto unreadMetadataInput = [&](size_t idx) -> bool {
        if (idx >= dispatch.slot.inputs.size()) return false;
        switch (dispatch.kind) {
          case RowProgramKind::SHAPE_METADATA:
          case RowProgramKind::FILL:
          case RowProgramKind::BROADCAST_SHAPE:
          case RowProgramKind::REDUCTION_SHAPE:
          case RowProgramKind::DTYPE_LIMIT:
          case RowProgramKind::EYE:
            return true;
          case RowProgramKind::SCALAR_FILL:
            return static_cast<int>(idx) != dispatch.scalarFill.tensorValueInput;
          default:
            return false;
        }
      };
      llvm::SmallVector<mlir::Type, 8> argTypes;
      for (size_t i = 0; i < kernel.inputs.size(); ++i) {
        const auto& input = kernel.inputs[i];
        mlir::Type elem = kspecElementType(builder, input.type, /*asStorage=*/true);
        if (!elem && unreadMetadataInput(i)) elem = builder.getI32Type();
        if (!elem) elem = elementTypeOf(builder, input.type);
        argTypes.push_back(mlir::MemRefType::get({1}, elem));
      }
      for (const auto& output : kernel.outputs)
        argTypes.push_back(mlir::MemRefType::get({1}, elementTypeOf(builder, output.type)));
      bool badScratch = false;
      for (int buffer : stage.scratch) {
        if (buffer < 0 || static_cast<size_t>(buffer) >= stages.scratch.size()) {
          result.rejection = "stage " + std::to_string(s) + " binds scratch " + std::to_string(buffer) + " of " +
                             std::to_string(stages.scratch.size());
          badScratch = true;
          break;
        }
        const KernelScratch& scratch = stages.scratch[static_cast<size_t>(buffer)];
        const int64_t elements = std::max<int64_t>(1, scratch.elements);
        argTypes.push_back(mlir::MemRefType::get({elements}, elementTypeOf(builder, scratch.type)));
      }
      if (badScratch) break;
      argTypes.push_back(
          mlir::MemRefType::get({static_cast<int64_t>(std::max<size_t>(1, tensorArgCount))}, builder.getI64Type()));

      auto func = builder.create<mlir::func::FuncOp>(loc, "adr0141_probe_kernel", builder.getFunctionType(argTypes, {}));
      func.setVisibility(mlir::SymbolTable::Visibility::Private);
      mlir::Block* entry = func.addEntryBlock();
      builder.setInsertionPointToStart(entry);
      std::vector<mlir::Value> arguments(entry->getArguments().begin(), entry->getArguments().end());

      try {
        // The SAME generic entry RowDispatchToSpirv::matchAndRewrite calls
        // above for a real carrier stage -- every statement this row's
        // admitted graph reaches runs exactly as it would for a real
        // compiled stage.
        SpirvSimtLane<Flavor> lane(builder, loc, arguments, dispatch.slot.device);
        emitDispatchStage(lane, tables, dispatch, s);
        builder.setInsertionPointToEnd(entry);
        builder.create<mlir::func::ReturnOp>(loc);
        // The verifier's diagnostic and its "see current operation" note (the failing op
        // with its operand and result types) become the rejection's evidence, the same
        // capture TritonKernelExprLane's probe and SpirvModuleCompiler keep.
        std::string verifyDiag;
        bool capturing = true;
        mlir::ScopedDiagnosticHandler capture(builder.getContext(), [&](mlir::Diagnostic& diagnostic) {
          if (!capturing) return mlir::success();
          llvm::raw_string_ostream os(verifyDiag);
          if (!verifyDiag.empty()) os << "; ";
          os << diagnostic.str();
          for (const mlir::Diagnostic& note : diagnostic.getNotes()) os << " (note: " << note.str() << ")";
          os.flush();
          return mlir::success();
        });
        if (failed(mlir::verify(*module))) {
          // The failing op's operand producers, two levels up: which statement built the
          // mistyped value, not only the op that rejected it.
          capturing = false;
          std::string producers;
          llvm::raw_string_ostream ps(producers);
          const mlir::OpPrintingFlags flags = mlir::OpPrintingFlags().useLocalScope().skipRegions();
          mlir::Operation* failing = nullptr;
          func.walk([&](mlir::Operation* op) {
            if (failing == nullptr && op != func.getOperation() && failed(mlir::verify(op, /*verifyRecursively=*/false)))
              failing = op;
          });
          if (failing != nullptr) {
            for (mlir::Value operand : failing->getOperands()) {
              mlir::Operation* def = operand.getDefiningOp();
              ps << " [producer: ";
              if (def == nullptr) {
                ps << "block argument";
              } else {
                def->print(ps, flags);
                for (mlir::Value inner : def->getOperands())
                  if (mlir::Operation* innerDef = inner.getDefiningOp()) {
                    ps << " <- ";
                    innerDef->print(ps, flags);
                  }
              }
              ps << "]";
            }
          }
          ps.flush();
          result.rejection = "stage " + std::to_string(s) + "'s scratch module failed mlir::verify(): " +
                             (verifyDiag.empty() ? std::string("<no diagnostic text>") : verifyDiag) + producers;
        }
      } catch (const std::exception& e) {
        result.rejection = "stage " + std::to_string(s) + " real emission threw: " + e.what();
      }
      // Discard the scratch module/func either way -- never handed to the
      // real SPIR-V lowering pass, never compiled, never reaching a device.
      func.erase();
    }
  } catch (const std::exception& e) {
    result.rejection = std::string("real emission threw: ") + e.what();
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  return result;
}

// ─────────────────────────────────────────────────────────────────────────────
//  The ONE ExprLaneTable<Lane> statement set, shared by every SPIR-V flavor.
//
//  Every ExprOp statement, defined once over a Lane = SpirvSimtLane<Flavor>.
//  A statement emits on the lane's scalar state (simtInner()) and carries its
//  operands' SimtValue shape (a leaf: as the walk bound it). There is no
//  scalar table and no lifted copy.
// ─────────────────────────────────────────────────────────────────────────────

using VulkanSimtValue = SimtValue<mlir::Value>;
using VulkanSimtArgs = ExprStatementArgs<VulkanSimtValue>;
using VulkanScalarStatement = mlir::Value (*)(SpirvExprLane&, const SpirvExprArgs&);

// An index register (a LOOP round) enters an expression in the integral
// compute type, i64 under any other.
inline mlir::Value vulkanExpressionRegister(SpirvExprLane& lane, mlir::Value reg) {
  if (!reg || !reg.getType().isIndex()) return reg;
  const mlir::Type type = lane.integral ? mlir::Type(lane.computeInt) : mlir::Type(lane.b.getI64Type());
  return lane.b.create<mlir::arith::IndexCastOp>(lane.loc, type, reg);
}

template <VulkanScalarStatement Fn, typename Lane>
VulkanSimtValue vulkanStatement(Lane& lane, const VulkanSimtArgs& args) {
  SpirvExprLane& inner = lane.simtInner();
  const bool leaf = args.a == nullptr && args.b == nullptr && args.c == nullptr;
  const SimtShape shape =
      leaf ? lane.simtLeafShape(args.node) : detail::simtResolveShape<mlir::Value>(args.a, args.b, args.c);
  const bool uniform =
      leaf ? lane.simtLeafUniform(args.node) : detail::simtAllUniform<mlir::Value>(args.a, args.b, args.c);
  mlir::Value a, b, c;
  if (args.a) a = vulkanExpressionRegister(inner, args.a->reg);
  if (args.b) b = vulkanExpressionRegister(inner, args.b->reg);
  if (args.c) c = vulkanExpressionRegister(inner, args.c->reg);
  // Contraction policies read grandchildren: every ancestor precedes the
  // largest direct-child index (the graph is topological).
  std::vector<mlir::Value> values;
  if (args.values) {
    const size_t ancestors = static_cast<size_t>(std::max({args.node.a, args.node.b, args.node.c}) + 1);
    values.reserve(ancestors);
    for (size_t i = 0; i < ancestors; ++i) values.push_back(args.values[i].reg);
  }
  SpirvExprArgs scalar{args.node,          args.a ? &a : nullptr, args.b ? &b : nullptr, args.c ? &c : nullptr,
                        args.booleanResult, args.values ? values.data() : nullptr};
  // Every value-type-independent walk fact (raw truthiness, positions, the
  // resolved literal / compare domain) carries across.
  scalar.adoptWalkFacts(args);
  // INPUT_GATHER (ADR-0134/0141): axis coordinates arrive VulkanSimtValue-wrapped on the
  // outer side; unwrap each to its raw mlir::Value (.reg) exactly like `values` above, so the
  // inner SpirvExprLane's gather primitive (loadTensor) sees them bound instead of reading a
  // null gatherCoords.
  std::vector<mlir::Value> gatherCoords;
  if (args.gatherCoords) {
    gatherCoords.reserve(args.gatherCoords->size());
    for (const auto& coord : *args.gatherCoords) gatherCoords.push_back(coord.reg);
  }
  scalar.gatherCoords = args.gatherCoords ? &gatherCoords : nullptr;
  // A float CMP_* / TRUTH on a device whose comparisons flush is decided on
  // bit patterns by the central composition over the scalar state's
  // primitives (KernelExprEmitter.h's emitPredicateOnBits), exactly what a
  // lifted lane's inner ExprLaneTable::emitNode does (SimtTokens.h's
  // simtLiftedStatement). This table calls its scalar statements directly,
  // so the same central decision is taken here, on the scalar operands the
  // node policy already scoped (register tiles arrive component-wise).
  const mlir::Value result = detail::routesPredicateOnBits(inner, scalar)
                                 ? detail::emitPredicateOnBits(inner, scalar)
                                 : Fn(inner, scalar);
  return VulkanSimtValue{result, shape.width, shape.phaseWidth, shape.unit, uniform};
}

template <typename Lane>
VulkanSimtValue emitVulkanNodePolicy(Lane& lane, const VulkanSimtArgs& args,
                                     typename ExprLaneTable<Lane>::Statement statement) {
  SpirvExprLane& inner = lane.simtInner();
  std::vector<mlir::Value> registers{args.a ? args.a->reg : mlir::Value{},
                                      args.b ? args.b->reg : mlir::Value{},
                                      args.c ? args.c->reg : mlir::Value{}};
  if (args.node.op == ExprOp::INPUT) registers.push_back(inner.inputs.at(args.node.index));
  if (std::any_of(registers.begin(), registers.end(), [](mlir::Value v) { return vulkanRegisterWidth(v) > 1; })) {
    const auto bound = inner.inputs;
    VulkanSimtValue result;
    const auto packed = vulkanMapRegisters(lane, registers, [&](const std::vector<mlir::Value>& components, int32_t at) {
      const auto scalar = [&](const VulkanSimtValue* value, mlir::Value reg) {
        VulkanSimtValue v = value ? *value : VulkanSimtValue{};
        v.reg = reg;
        return v;
      };
      const auto a = scalar(args.a, components[0]), b = scalar(args.b, components[1]), c = scalar(args.c, components[2]);
      if (args.node.op == ExprOp::INPUT) inner.inputs[args.node.index] = components[3];
      // Indexed ancestors may hold vectors even when one direct child is a
      // scalar. Select the same component for FMA-policy grandchildren.
      std::vector<VulkanSimtValue> ancestors;
      if (args.values) {
        const int count = std::max({args.node.a, args.node.b, args.node.c}) + 1;
        for (int i = 0; i < count; ++i)
          ancestors.push_back(scalar(&args.values[i], vulkanRegisterComponent(lane, args.values[i].reg, at)));
      }
      // Copy the args whole (raw-truthiness and loop fields included) and
      // replace only the per-component operands.
      VulkanSimtArgs scalarArgs = args;
      scalarArgs.a = args.a ? &a : nullptr;
      scalarArgs.b = args.b ? &b : nullptr;
      scalarArgs.c = args.c ? &c : nullptr;
      scalarArgs.values = args.values ? ancestors.data() : nullptr;
      result = emitVulkanNodePolicy(lane, scalarArgs, statement);
      return result.reg;
    });
    inner.inputs = bound;
    result.reg = packed;
    return result;
  }
  const SpirvNodeScope scope(inner, args.node, /*emitting=*/true);
  // The node policy realizes the typed plan (ADR-0161; ExprStatementArgs::heldTypeOf and operandTypeOf):
  // operand `slot`, the child node `child`, reaches the statement in the type the plan reads it in, converted
  // exactly where the type the child holds differs from it. The conversion is vulkanNarrowScalar, the
  // composition CONVERT and the storage-boundary NARROW share. No node is exempted by its op: a raw predicate
  // (read in its storage type), a position (INT64), a BITCAST operand (read in its own type), an unscoped node
  // of an INTEGRAL walk, a SELECT's arms and a shift's count and value are read in the one type the plan states,
  // so they convert only when they hold another. A type the plan states none for is left as it is.
  auto operand = [&](const VulkanSimtValue* value, int32_t child, int slot) -> VulkanSimtValue {
    if (!value) return {};
    const sd::DataType from = args.heldTypeOf(child);
    const sd::DataType to = args.operandTypeOf(slot);
    if (from == sd::DataType::UNKNOWN || to == sd::DataType::UNKNOWN || from == to) return *value;
    VulkanSimtValue converted = *value;
    converted.reg = vulkanNarrowScalar(inner, vulkanExpressionRegister(inner, value->reg), to, from);
    return converted;
  };
  const VulkanSimtValue a = operand(args.a, args.node.a, 0);
  const VulkanSimtValue b = operand(args.b, args.node.b, 1);
  const VulkanSimtValue c = operand(args.c, args.node.c, 2);
  // Copy the args whole and replace only a/b/c: a brace rebuild would drop
  // the raw-truthiness and loop fields the wrapped statement reads.
  VulkanSimtArgs converted = args;
  converted.a = args.a ? &a : nullptr;
  converted.b = args.b ? &b : nullptr;
  converted.c = args.c ? &c : nullptr;
  // The statement returns the type the plan holds the node in (args.held): a BITCAST the same-width value of
  // the opposite kind, a CONVERT its target, a comparison its truth value, any other node the type its operands
  // were read in. The emitter's cross-check after this call (KernelExprEmitter.h's requireHeldValueType, through
  // exprValueType) names a statement that returns another; nothing converts the result here.
  VulkanSimtValue produced = statement(lane, converted);
  // The one leaf the plan holds in a type its statement does not produce: an INPUT the caller bound in its
  // own type, covered by a computeType scope. The plan holds it in the scope's type and a leaf has no operand
  // the plan converts, so it converts here, from the type its register holds.
  if (args.node.op == ExprOp::INPUT && args.node.computeType != sd::DataType::UNKNOWN &&
      args.held != sd::DataType::UNKNOWN) {
    const sd::DataType bound = kexprOperandDataType(produced.reg, sd::DataType::UNKNOWN, inner.computeSigned);
    if (bound != sd::DataType::UNKNOWN && bound != args.held)
      produced.reg = vulkanNarrowScalar(inner, vulkanExpressionRegister(inner, produced.reg), args.held, bound);
  }
  return produced;
}

// ExprOp::BOUNDED_LOOP: the bounded, data-dependent loop IGAMMA/IGAMMAC
// compose into (KernelExpr.h). An scf.while over a counter and the carried
// values; args.loopStep evaluates the loop body once per before-region pass,
// and select(within, next, current) keeps native's `for (i = 0; i < cap;
// i++)` bound when the cap is hit on a non-converged input. The walk calls
// this statement directly (never through the node policy), so it scopes the
// node's annotated precision itself around loopStep.
// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): the position foldStep bound on
// the SIMT lane for the current REDUCE pass step -- the same e.positions() value the index-pair
// fold consumes for ARGMAX/ARGMIN.
template <typename Lane>
VulkanSimtValue vulkanReduceOrdinal(Lane& lane, const VulkanSimtArgs&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("SpirvSimtLane: REDUCE_POSITION reached outside a REDUCE pass's own step");
  return *lane.reduceFoldPosition;
}

template <typename Lane>
VulkanSimtValue vulkanBoundedLoop(Lane& lane, const VulkanSimtArgs& args) {
  SpirvExprLane& inner = lane.simtInner();
  mlir::OpBuilder& b = inner.b;
  const mlir::Location loc = inner.loc;
  const std::vector<VulkanSimtValue>& initial = *args.loopInitial;
  const size_t k = initial.size();
  auto ci64 = [&](int64_t v) { return b.create<mlir::arith::ConstantOp>(loc, b.getI64IntegerAttr(v)); };

  std::vector<mlir::Value> init{ci64(0)};
  for (const VulkanSimtValue& value : initial) init.push_back(value.reg);
  std::vector<mlir::Type> types;
  types.reserve(init.size());
  for (mlir::Value v : init) types.push_back(v.getType());
  std::vector<mlir::Location> locs(init.size(), loc);
  auto shaped = [&](mlir::Value reg, size_t i) {
    return VulkanSimtValue{reg, initial[i].width, initial[i].phaseWidth, initial[i].unit, false};
  };

  auto loop = b.create<mlir::scf::WhileOp>(loc, types, init);
  auto* before = b.createBlock(&loop.getBefore(), {}, types, locs);
  b.setInsertionPointToStart(before);
  mlir::Value counter = before->getArgument(0);
  std::vector<VulkanSimtValue> carried;
  for (size_t i = 0; i < k; ++i) carried.push_back(shaped(before->getArgument(static_cast<unsigned>(i + 1)), i));
  mlir::Value within =
      b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ult, counter, ci64(args.loopCap));
  std::vector<VulkanSimtValue> next;
  {
    const SpirvNodeScope scope(inner, args.node, /*emitting=*/false);
    next = args.loopStep(carried);  // K next-carried + trailing continue flag
  }
  if (next.size() != k + 1) THROW_EXCEPTION("Vulkan BOUNDED_LOOP: the loop body returned another value count");
  mlir::Value more = b.create<mlir::arith::AndIOp>(loc, within, next.back().reg);
  std::vector<mlir::Value> forwarded{counter};
  for (size_t i = 0; i < k; ++i)
    forwarded.push_back(b.create<mlir::arith::SelectOp>(loc, within, next[i].reg, carried[i].reg));
  b.create<mlir::scf::ConditionOp>(loc, more, forwarded);

  auto* after = b.createBlock(&loop.getAfter(), {}, types, locs);
  b.setInsertionPointToStart(after);
  mlir::Value nextCounter = b.create<mlir::arith::AddIOp>(loc, after->getArgument(0), ci64(1));
  std::vector<mlir::Value> yields{nextCounter};
  for (size_t i = 1; i < after->getArguments().size(); ++i) yields.push_back(after->getArgument(static_cast<unsigned>(i)));
  b.create<mlir::scf::YieldOp>(loc, yields);

  b.setInsertionPointAfter(loop);
  args.loopOutputs->clear();
  for (size_t i = 0; i < k; ++i) args.loopOutputs->push_back(shaped(loop.getResult(static_cast<unsigned>(i + 1)), i));
  return VulkanSimtValue{};
}

// ─────────────────────────────────────────────────────────────────────────────
//  The ONE TensorLaneTable<Lane> statement set, shared by every SPIR-V flavor.
//
//  WIDEN/NARROW/FILL/BROADCAST/RESHAPE/HALVES/BELOW/SELECT/CHUNK/POSITIONS/
//  PRECEDES are SimtTokens.h's generic statements over the Primitives leaves
//  above. READ, TAKE and CHUNK load only through the dispatcher's bound
//  streams; OFFSET is a position of the MAP position. LOOP and WHEN are
//  scf.for/scf.if every invocation of the row runs. REDUCE expands through
//  shared fold trees. CONTRACT translates a short-vector inner product;
//  unsupported types and SERIAL_FMA retain the central ordered expansion.
// ─────────────────────────────────────────────────────────────────────────────

using VulkanTensorValue = SimtValue<mlir::Value>;
using VulkanTensorArgs = TensorTokenArgs<VulkanTensorValue>;

// A register as an index: an integer position (an OFFSET, a POSITIONS
// register) addresses through index arithmetic.
template <typename Lane>
mlir::Value vulkanAsIndex(Lane& lane, mlir::Value reg) {
  if (reg.getType().isIndex()) return reg;
  return lane.builder().template create<mlir::arith::IndexCastOp>(lane.loc(), lane.builder().getIndexType(), reg);
}

template <typename Lane>
std::vector<mlir::Value> vulkanAffineRounds(Lane& lane, const VulkanTensorArgs& args) {
  std::vector<mlir::Value> rounds;
  rounds.reserve(args.operands.size());
  for (const VulkanTensorValue& v : args.operands) rounds.push_back(vulkanAsIndex(lane, v.reg));
  return rounds;
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorWiden(Lane& lane, const VulkanTensorArgs& args) {
  VulkanTensorValue value = args.operands.at(0);
  value.reg = vulkanMapRegisters(lane, {value.reg}, [&](const std::vector<mlir::Value>& components, int32_t) {
    return lane.widenReg(components[0], args.type);
  });
  return {value};
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorNarrow(Lane& lane, const VulkanTensorArgs& args) {
  VulkanTensorValue value = args.operands.at(0);
  value.reg = vulkanMapRegisters(lane, {value.reg}, [&](const std::vector<mlir::Value>& components, int32_t) {
    return lane.narrowReg(components[0], args.type, args.from);
  });
  return {value};
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorFill(Lane& lane, const VulkanTensorArgs& args) {
  return {simtFill(lane, args.literal, args.shape, lane.orderLanes())};
}

// RESHAPE: width bookkeeping only -- the register travels unchanged.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorReshape(Lane& lane, const VulkanTensorArgs& args) {
  const VulkanTensorValue& value = args.operands.at(0);
  return {simtReshape(value.reg, args.shape, lane.orderLanes(), value.uniform)};
}

// BROADCAST: a fold's width-1 result held by the row's first invocation is
// published to the row first; a uniform value only changes its bookkeeping.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorBroadcast(Lane& lane, const VulkanTensorArgs& args) {
  const VulkanTensorValue& value = args.operands.at(0);
  // A positions stage packs independent one-lane rows into a workgroup;
  // publishing a scalar there would put a workgroup barrier under rowValid
  // (only the tail's live invocations enter it). No peer lane owns this row.
  if (lane.orderLanes() == 1)
    return {simtReshape(value.reg, args.shape, 1, value.uniform)};
  if (lane.canSubgroupShuffle(1, lane.orderLanes())) {
    const auto target = simtReshape(value.reg, args.shape, lane.orderLanes(), value.uniform);
    const mlir::Type t = value.reg.getType();
    if (value.width == 1 && target.width > 1 && !value.uniform &&
        (t.isF32() || t.isInteger(32) || t.isInteger(1))) {
      lane.predicateRegions().requireRowUniform("Vulkan SIMT lane", "a subgroup broadcast");
      mlir::OpBuilder& b = lane.builder();
      const mlir::Location l = lane.loc();
      mlir::Value in = value.reg;
      if (t.isInteger(1)) in = b.create<mlir::arith::ExtUIOp>(l, b.getI32Type(), in);
      const mlir::Value zeroI32 = b.create<mlir::arith::ConstantIntOp>(l, 0, 32);
      const mlir::Value widthI32 =
          b.create<mlir::arith::ConstantIntOp>(l, static_cast<int32_t>(lane.deviceSubgroupSize()), 32);
      mlir::Value shuffled =
          b.create<mlir::gpu::ShuffleOp>(l, in, zeroI32, widthI32, mlir::gpu::ShuffleMode::IDX).getShuffleResult();
      if (t.isInteger(1)) {
        shuffled = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, shuffled, zeroI32);
      }
      return {simtReshape(shuffled, args.shape, lane.orderLanes(), true)};
    }
  }
  return {simtBroadcast(lane, value, args.shape, lane.orderLanes())};
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorHalves(Lane& lane, const VulkanTensorArgs& args) {
  const VulkanTensorValue& value = args.operands.at(0);
  if (value.width >= 2 && lane.canSubgroupShuffle(value.unit, value.phaseWidth)) {
    const mlir::Type t = value.reg.getType();
    if (t.isF32() || t.isInteger(32) || t.isInteger(1)) {
      lane.predicateRegions().requireRowUniform("Vulkan SIMT lane", "a subgroup halving shuffle");
      mlir::OpBuilder& b = lane.builder();
      const mlir::Location l = lane.loc();
      mlir::Value in = value.reg;
      if (t.isInteger(1)) in = b.create<mlir::arith::ExtUIOp>(l, b.getI32Type(), in);
      const int64_t stride = value.width / 2;
      const mlir::Value strideI32 = b.create<mlir::arith::ConstantIntOp>(l, static_cast<int32_t>(stride), 32);
      const mlir::Value widthI32 =
          b.create<mlir::arith::ConstantIntOp>(l, static_cast<int32_t>(lane.deviceSubgroupSize()), 32);
      mlir::Value shuffled =
          b.create<mlir::gpu::ShuffleOp>(l, in, strideI32, widthI32, mlir::gpu::ShuffleMode::XOR).getShuffleResult();
      if (t.isInteger(1)) {
        shuffled = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, shuffled,
                                                 b.create<mlir::arith::ConstantIntOp>(l, 0, 32));
      }
      const VulkanTensorValue upper{shuffled, stride, value.phaseWidth, value.unit};
      const VulkanTensorValue lower{value.reg, stride, value.phaseWidth, value.unit};
      return {lower, upper};
    }
  }
  const VulkanTensorValue upper = exchangeHalf(lane, value);
  const VulkanTensorValue lower{value.reg, upper.width, upper.phaseWidth, upper.unit};
  return {lower, upper};
}

// The run's width along the token's last axis: a width-1 POSITIONS/CHUNK is
// one position, the same in every invocation.
inline int64_t vulkanRunWidth(const VulkanTensorArgs& args) {
  return args.shape.empty() ? 1 : static_cast<int64_t>(args.shape.back());
}

// A register-tile program holds a run no wider than the Shader vector type in
// ONE invocation, run position c as register component c; otherwise the run
// spreads over the row's lanes (SimtTokens.h's simtRunIndex, laneId). Every run
// token (BELOW, POSITIONS, CHUNK) takes this one rule, so a tile's mask, its
// positions and its loads always name the same components.
template <typename Lane>
bool vulkanRunInRegisters(Lane& lane, int64_t width) {
  return lane.registerTiles() && width > 1 && width <= lane.contractVectorWidth();
}

// The register tile whose component c is component(c), c = 0 .. width - 1.
template <typename Lane, typename Fn>
VulkanTensorValue vulkanRegisterRun(Lane& lane, const VulkanTensorArgs& args, int64_t width, Fn&& component) {
  std::vector<mlir::Value> values;
  for (int64_t at = 0; at < width; ++at) values.push_back(component(lane.constantIdx(at)));
  return simtReshape(vulkanRegisterPack(lane, values), args.shape, lane.orderLanes());
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorBelow(Lane& lane, const VulkanTensorArgs& args) {
  const std::vector<mlir::Value> rounds = vulkanAffineRounds(lane, args);
  const int64_t extent = vulkanRunWidth(args);
  if (vulkanRunInRegisters(lane, extent)) {
    const auto bound = simtAffineIndex(lane, rounds, args.scales, args.bound);
    return {vulkanRegisterRun(lane, args, extent, [&](mlir::Value at) { return lane.belowDynamic(at, bound); })};
  }
  const mlir::Value reg = simtBelow(lane, rounds, args.scales, args.bound, extent);
  return {simtReshape(reg, args.shape, lane.orderLanes())};
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorSelect(Lane& lane, const VulkanTensorArgs& args) {
  const auto& mask = args.operands.at(0);
  const auto& yes = args.operands.at(1);
  const auto& no = args.operands.at(2);
  const auto shape = detail::simtResolveShape(&mask, &yes, &no);
  const auto reg = vulkanMapRegisters(lane, {mask.reg, yes.reg, no.reg},
      [&](const std::vector<mlir::Value>& components, int32_t) {
        return lane.selectReg(components[0], components[1], components[2]);
      });
  return {VulkanTensorValue{reg, shape.width, shape.phaseWidth, shape.unit,
                            detail::simtAllUniform(&mask, &yes, &no)}};
}

// PAD: the operand extended along its last axis with the token's constant up to args.shape.back() -- the width an
// expanded REDUCE folds (KernelTemplates.h's runPasses PADs every operand once, before any pass reads it). An
// invocation of the row holds ONE position of the axis: the local index exchangeHalf reads, (laneId / unit) mod
// width under the PADDED shape's own simtReshape bookkeeping. The invocations whose position is at or past the
// operand's width take the constant and every other keeps its register, so the positions the operand had keep their
// place; no barrier and no scratch, so it runs wherever a SELECT does. A register tile holds the run in ONE
// invocation instead (vulkanRunInRegisters): its components past the operand's width are the constant.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorPad(Lane& lane, const VulkanTensorArgs& args) {
  const VulkanTensorValue& operand = args.operands.at(0);
  const int64_t padded = vulkanRunWidth(args);
  const mlir::Value constant = lane.fillConst(args.literal);
  const auto tile = llvm::dyn_cast<mlir::VectorType>(operand.reg.getType());
  if (constant.getType() != (tile ? tile.getElementType() : operand.reg.getType()))
    THROW_EXCEPTION("Vulkan PAD: the operand and the constant are held in different types");
  if (tile) {
    const int64_t held = vulkanRegisterWidth(operand.reg);
    if (held > padded) THROW_EXCEPTION("Vulkan PAD: the register tile is wider than the axis it is padded to");
    std::vector<mlir::Value> components;
    for (int64_t at = 0; at < padded; ++at)
      components.push_back(at < held ? vulkanRegisterComponent(lane, operand.reg, static_cast<int32_t>(at)) : constant);
    return {simtReshape(vulkanRegisterPack(lane, components), args.shape, lane.orderLanes())};
  }
  const int64_t held = operand.width;
  if (held > padded) THROW_EXCEPTION("Vulkan PAD: the operand is wider than the axis it is padded to");
  VulkanTensorValue result = simtReshape(operand.reg, args.shape, lane.orderLanes(), operand.uniform);
  if (held == padded) return {result};
  mlir::Value local = lane.laneId();
  if (result.unit > 1) local = lane.divIdx(local, result.unit);
  local = lane.modIdx(local, result.phaseWidth);
  result.reg = lane.selectReg(lane.below(local, held), operand.reg, constant);
  result.uniform = false;
  return {result};
}

// POSITIONS: start + c per run position c (vulkanRunInRegisters). Under a
// register tile the row's lane id would name ONE position for every component
// (a positions stage's single lane is 0), so a K tile's gather would fold only
// its first position each round.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorPositions(Lane& lane, const VulkanTensorArgs& args) {
  const std::vector<mlir::Value> rounds = vulkanAffineRounds(lane, args);
  const int64_t width = vulkanRunWidth(args);
  if (vulkanRunInRegisters(lane, width)) {
    const auto start = simtAffineIndex(lane, rounds, args.scales, args.bound);
    return {vulkanRegisterRun(lane, args, width, [&](mlir::Value at) { return lane.idxToReg(lane.addIdx(start, at)); })};
  }
  const mlir::Value reg = simtPositions(lane, rounds, args.scales, args.bound, width);
  return {simtReshape(reg, args.shape, lane.orderLanes(), width == 1)};
}

// CHUNK: this invocation's element of the run at the Affine's point, through
// stream args.stream's loader (a MAP fold's input through its ChunkRead).
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorChunk(Lane& lane, const VulkanTensorArgs& args) {
  const std::vector<mlir::Value> rounds = vulkanAffineRounds(lane, args);
  const int64_t width = vulkanRunWidth(args);
  if (vulkanRunInRegisters(lane, width) && !args.read.present()) {
    const auto start = simtAffineIndex(lane, rounds, args.scales, args.bound);
    return {vulkanRegisterRun(lane, args, width,
                              [&](mlir::Value at) { return lane.loadChunk(lane.addIdx(start, at), args.stream); })};
  }
  const mlir::Value reg =
      args.read.present()
          ? simtReadChunk(lane, rounds, args.scales, args.bound, width, args.stream, args.read)
          : simtChunk(lane, rounds, args.scales, args.bound, width, args.stream);
  return {simtReshape(reg, args.shape, lane.orderLanes(), width == 1)};
}

// `regs` in the shapes of `like` (a structured op's results or region
// arguments standing for the values it carries).
inline std::vector<VulkanTensorValue> vulkanCarriedAs(mlir::ValueRange regs, const std::vector<VulkanTensorValue>& like) {
  std::vector<VulkanTensorValue> values;
  for (size_t i = 0; i < like.size(); ++i)
    values.push_back(VulkanTensorValue{regs[i], like[i].width, like[i].phaseWidth, like[i].unit});
  return values;
}

inline std::vector<mlir::Value> vulkanRegsOf(const std::vector<VulkanTensorValue>& values) {
  std::vector<mlir::Value> regs;
  for (const VulkanTensorValue& value : values) regs.push_back(value.reg);
  return regs;
}

// The DataType `value`'s own (signless) mlir::Type holds, through this
// lane's scalar realization's exprValueType (SpirvExprLane.h): the
// TensorLaneTable::declareValueType registration, the LOOP/WHEN carry-type
// rule's (KernelTemplates.h's TensorLaneTable::apply/carryTypedBody) one
// lane-generic read of a carried slot's declared or produced type. Signless
// integers carry no sign of their own (ADR-0141/0154: "the operation, not
// the type, carries signedness"); every carried index/count this lane's
// LOOP/WHEN realizations build (round counters, tap/winning-tap indices,
// pooling/scan/random accumulators) is declared signed, exprValueType's own
// default when no `declared` type is already known.
template <typename Lane>
sd::DataType vulkanTensorValueType(const Lane& lane, const VulkanTensorValue& value) {
  return lane.simtInner().exprValueType(value.reg);
}

// The LOOP/WHEN carry-type rule (KernelTemplates.h's TensorLaneTable::apply/
// carryTypedBody) already converts a round/branch result up to its slot's
// declared type -- through this same table's WIDEN statement -- before
// vulkanTensorLoop/vulkanBranch below ever see it; a mismatch reaching here
// is therefore always a template bug (the carry type was declared too
// narrow), never a legitimate widen to authorize.
inline void vulkanRequireSameCarryType(mlir::Value value, mlir::Type declared, const char* who) {
  if (value.getType() != declared) THROW_EXCEPTION((std::string(who) + ": the body changed a carried value's type").c_str());
}

// LOOP: an scf.for over the rounds every invocation runs; its index induction
// variable is the round (uniform), carrying the operands' registers. The trip
// count is `bound`, or (ADR-0194) the run-time count args.rounds holds: one
// width-1 integral register -- a runtime shape-table word or index arithmetic
// over such words -- bridged to the upper bound through indexFromValue.
// SCF->SPIR-V compares the induction variable against the upper bound as an
// SSA value, so a run-time bound lowers through the same loop. The body may
// exchange across the workgroup (HALVES barriers), so every invocation must
// run the same number of rounds: a count not provably uniform is refused.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorLoop(Lane& lane, const VulkanTensorArgs& args) {
  mlir::OpBuilder& b = lane.builder();
  const mlir::Location l = lane.loc();
  const std::vector<mlir::Value> initial = vulkanRegsOf(args.operands);
  mlir::Value upper;
  if (args.rounds.empty()) {
    upper = spirvIdxConst(b, l, args.bound);
  } else {
    const VulkanTensorValue& count = args.rounds.front();
    if (count.width != 1)
      THROW_EXCEPTION("vulkanTensorLoop: a run-time LOOP trip count must be one element per invocation");
    if (!count.uniform)
      THROW_EXCEPTION("vulkanTensorLoop: a run-time LOOP trip count must be uniform across the workgroup");
    upper = lane.indexFromValue(count);
  }
  auto loop = b.create<mlir::scf::ForOp>(l, spirvIdxConst(b, l, 0), upper, spirvIdxConst(b, l, 1),
                                         mlir::ValueRange(initial));
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    // With nothing carried the body already ends in its own scf.yield.
    if (initial.empty())
      b.setInsertionPoint(loop.getBody()->getTerminator());
    else
      b.setInsertionPointToStart(loop.getBody());
    std::vector<mlir::Type> types;
    for (const mlir::Value& reg : initial) types.push_back(reg.getType());
    const VulkanTensorValue round{lane.idxToReg(loop.getInductionVar()), 1, 1, 1, true};
    const std::vector<VulkanTensorValue> next = args.body(vulkanCarriedAs(loop.getRegionIterArgs(), args.operands), round);
    if (next.size() != initial.size()) {
      THROW_EXCEPTION("vulkanTensorLoop: the body carried another count of values");
      return {};
    }
    std::vector<mlir::Value> yielded = vulkanRegsOf(next);
    for (size_t i = 0; i < yielded.size(); ++i) vulkanRequireSameCarryType(yielded[i], types[i], "vulkanTensorLoop");
    if (!initial.empty()) b.create<mlir::scf::YieldOp>(l, yielded);
  }
  return vulkanCarriedAs(loop.getResults(), args.operands);
}

// HALVING_LOOP: one scf.for over the tree's log2(n) levels, every invocation
// of the row running every level (the exchange's barriers stay row-uniform).
// Round r exchanges every operand at stride (n / 2) >> r (exchangeAtStride)
// and runs the merge body once over the full-width values, so the merge is
// emitted once instead of once per level. The operands must start their
// phase (width == phaseWidth == n, the last extent of the token's shape), as
// they do right after foldTrees' RESHAPE. The values carried out are the
// tree's results, held where the unrolled HALVES levels leave them and with
// their bookkeeping: width 1, the phase's (phaseWidth, unit).
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorHalvingLoop(Lane& lane, const VulkanTensorArgs& args) {
  if (args.operands.empty() || args.shape.empty()) THROW_EXCEPTION("vulkanTensorHalvingLoop: nothing to fold");
  const int64_t width = static_cast<int64_t>(args.shape.back());
  if (width < 2 || (width & (width - 1)) != 0)
    THROW_EXCEPTION("vulkanTensorHalvingLoop: the folded extent is not a power of two of at least 2");
  const int64_t unit = args.operands.front().unit;
  for (const VulkanTensorValue& value : args.operands)
    if (value.width != width || value.phaseWidth != width || value.unit != unit)
      THROW_EXCEPTION("vulkanTensorHalvingLoop: an operand does not start its phase at the folded extent");
  int64_t levels = 0;
  for (int64_t span = width; span > 1; span /= 2) ++levels;

  mlir::OpBuilder& b = lane.builder();
  const mlir::Location l = lane.loc();
  const std::vector<mlir::Value> initial = vulkanRegsOf(args.operands);
  auto loop = b.create<mlir::scf::ForOp>(l, spirvIdxConst(b, l, 0), spirvIdxConst(b, l, levels),
                                         spirvIdxConst(b, l, 1), mlir::ValueRange(initial));
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    std::vector<mlir::Type> types;
    for (const mlir::Value& reg : initial) types.push_back(reg.getType());
    const std::vector<VulkanTensorValue> carried = vulkanCarriedAs(loop.getRegionIterArgs(), args.operands);
    const mlir::Value round = loop.getInductionVar();
    const mlir::Value stride = b.create<mlir::arith::ShRUIOp>(l, lane.constantIdx(width / 2), round);
    const mlir::Value strideLanes = unit == 1 ? stride : lane.mulIdx(stride, unit);
    std::vector<VulkanTensorValue> halves = carried;
    const bool useSubgroupShuffle = lane.canSubgroupShuffle(unit, width);
    if (useSubgroupShuffle) {
      lane.predicateRegions().requireRowUniform("Vulkan SIMT lane", "a subgroup halving loop");
      const mlir::Value strideI32 = b.create<mlir::arith::IndexCastOp>(l, b.getI32Type(), stride);
      const mlir::Value widthI32 =
          b.create<mlir::arith::ConstantIntOp>(l, static_cast<int32_t>(lane.deviceSubgroupSize()), 32);
      const mlir::Value zeroI32 = b.create<mlir::arith::ConstantIntOp>(l, 0, 32);
      for (const VulkanTensorValue& value : carried) {
        const mlir::Type t = value.reg.getType();
        if (t.isF32() || t.isInteger(32) || t.isInteger(1)) {
          mlir::Value in = value.reg;
          if (t.isInteger(1)) in = b.create<mlir::arith::ExtUIOp>(l, b.getI32Type(), in);
          mlir::Value shuffled =
              b.create<mlir::gpu::ShuffleOp>(l, in, strideI32, widthI32, mlir::gpu::ShuffleMode::XOR)
                  .getShuffleResult();
          if (t.isInteger(1)) {
            shuffled = b.create<mlir::arith::CmpIOp>(l, mlir::arith::CmpIPredicate::ne, shuffled, zeroI32);
          }
          halves.push_back(VulkanTensorValue{shuffled, value.width, value.phaseWidth, value.unit});
        } else {
          halves.push_back(exchangeAtStride(lane, value, stride, strideLanes));
        }
      }
    } else if (carried.size() <= 1) {
      for (const VulkanTensorValue& value : carried) halves.push_back(exchangeAtStride(lane, value, stride, strideLanes));
    } else {
      const mlir::Value laneId = lane.laneId();
      const mlir::Value localIndex = lane.modIdx(lane.divIdx(laneId, unit), width);
      const mlir::Value participant = lane.below(lane.modIdx(laneId, unit), 1);
      const mlir::Value active = lane.belowDynamic(localIndex, stride);
      const mlir::Value partner = lane.addIdx(laneId, strideLanes);
      const auto storageTypeOf = [&](const mlir::Value& v) -> mlir::Type {
        return v.getType().isInteger(1) ? mlir::Type(b.getI32Type()) : v.getType();
      };
      // Batch contiguous same-storage-type carried values into bounded shared-memory
      // slices so they share one store guard, one load guard, and one barrier pair
      // instead of two workgroup barriers per carried operand.
      size_t cursor = 0;
      while (cursor < carried.size()) {
        const mlir::Type batchType = storageTypeOf(carried[cursor].reg);
        const size_t maxChunk = static_cast<size_t>(std::max<int64_t>(1, lane.maxScratchBatchSlots(carried[cursor].reg)));
        size_t end = cursor + 1;
        while (end < carried.size() && (end - cursor) < maxChunk && storageTypeOf(carried[end].reg) == batchType) ++end;
        const size_t chunk = end - cursor;
        if (chunk == 1) {
          halves.push_back(exchangeAtStride(lane, carried[cursor], stride, strideLanes));
        } else {
          std::vector<mlir::Value> regs;
          regs.reserve(chunk);
          for (size_t i = cursor; i < end; ++i) regs.push_back(carried[i].reg);
          mlir::Value scratch = lane.scratchForBatch(static_cast<int64_t>(chunk), carried[cursor].reg);
          lane.scratchStoreBatchGuarded(scratch, laneId, regs, participant);
          lane.barrier();
          const std::vector<mlir::Value> uppers = lane.scratchLoadBatchSelect(scratch, partner, active, regs);
          lane.barrier();
          for (size_t i = 0; i < chunk; ++i) {
            const VulkanTensorValue& src = carried[cursor + i];
            halves.push_back(VulkanTensorValue{uppers[i], src.width, src.phaseWidth, src.unit});
          }
        }
        cursor = end;
      }
    }
    const std::vector<VulkanTensorValue> next = args.body(halves, VulkanTensorValue{round, 1, 1, 1, true});
    if (next.size() != initial.size()) THROW_EXCEPTION("vulkanTensorHalvingLoop: the merge carried another count of values");
    std::vector<mlir::Value> yielded = vulkanRegsOf(next);
    for (size_t i = 0; i < yielded.size(); ++i) vulkanRequireSameCarryType(yielded[i], types[i], "vulkanTensorHalvingLoop");
    b.create<mlir::scf::YieldOp>(l, yielded);
  }
  std::vector<VulkanTensorValue> folded;
  for (size_t i = 0; i < args.operands.size(); ++i)
    folded.push_back(VulkanTensorValue{loop.getResult(static_cast<unsigned>(i)), 1, args.operands[i].phaseWidth,
                                       args.operands[i].unit});
  return folded;
}

// WHEN: the shared lowering (kernelspec::lowerWhen) over a per-invocation
// scf.if on operands[0] (SPIR-V OpSelectionMerge + OpBranchConditional). A
// ROW_UNIFORM condition is published from the row's first invocation unless it
// already is uniform, so a barrier inside the body is reached by the whole
// row. A PER_LANE condition is each invocation's own boolean
// (simtPerLaneCondition); its body may hold no barrier (PredicateRegions).
// Only the selected region evaluates the body's reads and writes.
//
// vulkanBranch is that per-invocation structured branch: the body's values
// where `condition` holds, the carried values elsewhere.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanBranch(Lane& lane, const VulkanTensorValue& condition,
                                            const std::vector<VulkanTensorValue>& carried,
                                            const VulkanTensorArgs::Body& body) {
  mlir::OpBuilder& b = lane.builder();
  const mlir::Location l = lane.loc();
  const std::vector<mlir::Value> initial = vulkanRegsOf(carried);
  if (initial.empty()) {
    // The result-less form ends its region in its own scf.yield.
    auto branch = b.create<mlir::scf::IfOp>(l, condition.reg, /*withElseRegion=*/false);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(branch.thenBlock()->getTerminator());
    if (!body(carried, condition).empty())
      THROW_EXCEPTION("vulkanTensorWhen: a body with nothing carried yielded values");
    return {};
  }
  std::vector<mlir::Type> types;
  for (const mlir::Value& reg : initial) types.push_back(reg.getType());
  auto branch = b.create<mlir::scf::IfOp>(l, mlir::TypeRange(types), condition.reg, /*withElseRegion=*/true);
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    const std::vector<VulkanTensorValue> next = body(carried, condition);
    if (next.size() != initial.size()) {
      THROW_EXCEPTION("vulkanTensorWhen: the body carried another count of values");
      return {};
    }
    std::vector<mlir::Value> yielded = vulkanRegsOf(next);
    for (size_t i = 0; i < yielded.size(); ++i) vulkanRequireSameCarryType(yielded[i], types[i], "vulkanTensorWhen");
    b.create<mlir::scf::YieldOp>(l, yielded);
    b.setInsertionPointToStart(branch.elseBlock());
    b.create<mlir::scf::YieldOp>(l, initial);
  }
  return vulkanCarriedAs(branch.getResults(), carried);
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorWhen(Lane& lane, const VulkanTensorArgs& args) {
  WhenPrimitives<VulkanTensorValue> when;
  when.rowUniform = [&](const VulkanTensorValue& c) {
    return simtRowUniformCondition(lane, c, lane.orderLanes());
  };
  when.perLane = [&](const VulkanTensorValue& c) {
    return simtPerLaneCondition(lane, c, lane.orderLanes());
  };
  when.branch = [&](const VulkanTensorValue& condition, const std::vector<VulkanTensorValue>& carried,
                    const VulkanTensorArgs::Body& body, PredicateScope) {
    return vulkanBranch(lane, condition, carried, body);
  };
  return lowerWhen(args, lane.predicateRegions(), when);
}

// READ: stream args.stream's element for the MAP position, through the
// input's own placement (kspecReadPosition over args.shape/args.scales) in
// args.order.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorRead(Lane& lane, const VulkanTensorArgs& args) {
  const mlir::Value loaded = lane.readAt(args.stream, lane.mapPosition(), args.shape, args.scales, args.order);
  return {simtReshape(loaded, args.shape, lane.orderLanes())};
}

// OFFSET: the MAP position's place bound + Σ_d c_d · scales[d], in the
// integral compute type.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorOffset(Lane& lane, const VulkanTensorArgs& args) {
  const SpirvExprLane& inner = lane.simtInner();
  if (!inner.integral) THROW_EXCEPTION("Vulkan OFFSET: a position is emitted under an integral compute type");
  mlir::OpBuilder& b = lane.builder();
  const mlir::Location l = lane.loc();
  mlir::Value position = kspecReadPosition(b, l, lane.mapPosition(), args.shape, args.scales);
  if (args.bound != 0) position = b.create<mlir::arith::AddIOp>(l, position, spirvIdxConst(b, l, args.bound));
  const mlir::Value reg = b.create<mlir::arith::IndexCastOp>(l, inner.computeInt, position);
  return {simtReshape(reg, args.shape, lane.orderLanes())};
}

// TAKE: stream args.stream's element at the position register operands[0];
// a uniform position reads one element every invocation shares. A register
// tile of positions takes one element per component, never one vector index.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorTake(Lane& lane, const VulkanTensorArgs& args) {
  const VulkanTensorValue& position = args.operands.at(0);
  const mlir::Value loaded = vulkanMapRegisters(lane, {position.reg},
      [&](const std::vector<mlir::Value>& components, int32_t) {
        return lane.streamAt(args.stream, vulkanAsIndex(lane, components[0]), args.order);
      });
  return {simtReshape(loaded, args.shape, lane.orderLanes(), position.uniform)};
}

template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorPrecedes(Lane& lane, const VulkanTensorArgs& args) {
  return {simtPrecedes(lane, args.operands.at(0), args.operands.at(1))};
}

// CONTRACT: Vulkan Shader's native short-vector dot. Native CUDA's own
// CONTRACT emitter (e.g. MatmulTritonLane) handles full K-tiling: shared
// addressing, tail masks, K rounds, accumulators and epilogue. This statement
// translates only the already-presented tile to Shader's native dot primitive.
template <typename Lane>
std::vector<VulkanTensorValue> vulkanTensorContract(Lane& lane, const VulkanTensorArgs& args) {
  if (args.operands.size() != 2 || args.axes != std::vector<int>{-1, -1} ||
      std::any_of(args.shape.begin(), args.shape.end(), [](LongType d) { return d != 1; }))
    THROW_EXCEPTION("Vulkan CONTRACT requires two K-last register tiles and one output position");
  const auto left = args.operands[0].reg, right = args.operands[1].reg;
  if (left.getType() != right.getType())
    THROW_EXCEPTION("Vulkan CONTRACT register tiles have different computation types");
  const auto vector = llvm::dyn_cast<mlir::VectorType>(left.getType());
  // A scalar register standing for a run wider than one element is that run
  // spread over the row's invocations (ContractGeometry::ROW_LANES): spirv.Dot
  // would fold only this invocation's element.
  if (!vector && (args.operands[0].width > 1 || args.operands[1].width > 1))
    THROW_EXCEPTION("Vulkan CONTRACT received K tiles spread across invocations; it dots one invocation's own K-vectors");
  const mlir::Type element = vector ? vector.getElementType() : left.getType();
  if (!element.isF32() || (vector && (vector.getRank() != 1 ||
                                     vector.getNumElements() > lane.contractVectorWidth())))
    THROW_EXCEPTION("Vulkan CONTRACT requires Shader short vectors in FLOAT32 computation");
  mlir::OpBuilder& b = lane.builder();
  const auto loc = lane.loc();
  const mlir::Value product = vector
      ? mlir::Value(b.create<mlir::spirv::DotOp>(loc, element, left, right))
      : mlir::Value(b.create<mlir::arith::MulFOp>(spirvSeparatelyRoundedLoc(loc), left, right));
  return {VulkanTensorValue{product, 1, 1, 1, false}};
}

// Each flavor's own .cpp (VulkanOpLowerings.cpp / LevelZeroOpLowerings.cpp)
// defines a full specialization returning its own real emission KernelLane --
// the one process-lifetime ExprLaneTable/TensorLaneTable instance that flavor
// built via SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS (its
// own vulkanKernelLane()-shaped function). SpirvMetadataLane::probeEmission
// (graph/vulkan/VulkanLaneMetadata.h -- pure C++ otherwise, so it stays out
// of this MLIR-only header and includes this one only under HAVE_MLIR) routes
// a probe through the correct flavor's real emitter via this specialization
// rather than a hardcoded Vulkan call. Declared, not defined, here.
template <SpirvFlavor Flavor>
const KernelLane<SpirvSimtLane<Flavor>>& spirvKernelLaneFor();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVSIMTLANE_H
