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

// ADR-0160 (Level Zero is a chip, not a helper): the
// Level Zero KERNEL-flavor producer's lane + tables. Level Zero is a
// CPU-family specialization (-DSD_CPU=ON -DSD_LEVEL_ZERO=ON), so this TU
// compiles alongside graph/cpu/CpuKernelExprLane.cpp on that one chip build.
// MainBuildFlow.cmake excludes graph/levelzero/*.cpp from GRAPH_SOURCES on
// every chip except SD_LEVEL_ZERO (cpu/cuda/tpu/hexagon/vulkan never compile
// this TU at all), and the #if guards below state the same at the
// preprocessor: on SD_CUDA/SD_VULKAN (co-built from the same graph/ sources
// in some configurations) this TU compiles to an empty translation unit
// without relying on the CMake exclusion.
//
// Every table entry below is the SAME SD_VULKAN_EXPR_TRANSLATIONS /
// SD_VULKAN_TENSOR_TRANSLATIONS macro expansion graph/vulkan/
// VulkanOpLowerings.cpp expands for Vulkan's SHADER flavor
// (VulkanLaneMetadata.h): one KernelSpec-derived translation table, read
// once and expanded per flavor, never a per-backend op list. The emission
// statements themselves (kexprSum, vulkanStatement, vulkanTensorContract,
// ...) are the identical kernelspec::SpirvSimtLane<Flavor> definitions
// Vulkan instantiates, now instantiated over LevelZeroSimtLane
// (SpirvSimtLane<SpirvFlavor::KERNEL>) instead -- not a per-backend copy, as
// VulkanOpLowerings.cpp's own comment on this table anticipated.

#include <system/common.h>

#if defined(SD_CUDA) || defined(SD_VULKAN)

#else

#include <config.h>
#include <graph/levelzero/LevelZeroOpLowerings.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO

#include <graph/vulkan/VulkanLaneMetadata.h>

#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/RowDispatch.h>
// registerLaneTables (ensureLevelZeroKernelLaneMetadata below) is declared here, not in RowDispatch.h; the MLIR block's
// SpirvRowDispatchLowering.h pulls this header in only on a build with MLIR, and the registration is outside that block.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SpirvFlavor.h>
#if defined(HAVE_MLIR) && HAVE_MLIR
#include <graph/kernelspec/SpirvRowDispatchLowering.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#ifdef SD_MLIR_HAS_MATH_DIALECT
#include <mlir/Dialect/Math/IR/Math.h>
#endif
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/DialectConversion.h>
#endif

#include <type_traits>

namespace sd {
namespace graph {

// The KERNEL-flavor analogue of vulkanLaneTableTraits() (VulkanLaneMetadata.h):
// one DEVICE_BLOCK-folding, CONTRACT_ONE_PRODUCT-fma lane, tiled to
// LevelZeroSimtLane::kContractVectorWidth (1 until a KERNEL-flavor
// self-check proves vectorized CONTRACT end-to-end, SpirvFlavor.h's own
// doc), with no data-dependent-extent sizing wired yet (G1, default false --
// Level Zero has no VulkanCompactionCountReader-equivalent host-blocking
// count readback). Shared by both halves below: the pure-C++ admission
// table (levelZeroMetadataTables, this section) and, under HAVE_MLIR, the
// real emission KernelLane (levelZeroKernelLane, further down).
inline kernelspec::LaneTableTraits levelZeroLaneTableTraits() {
#if defined(HAVE_MLIR) && HAVE_MLIR
  constexpr int64_t kContractVectorWidth = LevelZeroSimtLane::kContractVectorWidth;
#else
  // No MLIR in this build to name SpirvSimtLane<KERNEL>::kContractVectorWidth
  // through; the admission-only half needs no emission lane type, so this
  // mirrors that constant's value directly (SpirvFlavor.h: KERNEL folds
  // scalar-at-a-time until proven otherwise).
  constexpr int64_t kContractVectorWidth = 1;
#endif
  return kernelspec::spirvLaneTableTraits(kernelspec::SpirvFlavor::KERNEL, kContractVectorWidth,
                                          /*dataDependentExtents=*/false);
}

namespace {

using LevelZeroMetadataLane = SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>;

LevelZeroMetadataLane::Value levelZeroMetadataExprStatement(
    LevelZeroMetadataLane&, const kernelspec::ExprStatementArgs<LevelZeroMetadataLane::Value>&) {
  THROW_EXCEPTION("Level Zero admission metadata cannot emit IR; the MLIR emission lane emits");
  return {};
}

LevelZeroMetadataLane::Value levelZeroMetadataNodeStatement(
    LevelZeroMetadataLane&, const kernelspec::ExprStatementArgs<LevelZeroMetadataLane::Value>&,
    kernelspec::ExprLaneTable<LevelZeroMetadataLane>::Statement) {
  THROW_EXCEPTION("Level Zero admission metadata cannot emit a node policy; the MLIR emission lane emits");
  return {};
}

std::vector<LevelZeroMetadataLane::Value> levelZeroMetadataTensorStatement(
    LevelZeroMetadataLane&, const kernelspec::TensorTokenArgs<LevelZeroMetadataLane::Value>&) {
  THROW_EXCEPTION("Level Zero admission metadata cannot emit a tensor primitive; the MLIR emission lane emits");
  return {};
}

// The KERNEL-flavor expansion of the SAME macros VulkanOpLowerings.cpp's
// vulkanMetadataTables() expands for SHADER: identical entries, admission
// predicates and device requirements, sealed under kEngineLevelZero instead
// of kEngineVulkan.
const kernelspec::KernelLane<LevelZeroMetadataLane>& levelZeroMetadataTables() {
  static const kernelspec::ExprLaneTable<LevelZeroMetadataLane> exprs = [] {
    using kernelspec::ExprOp;
    kernelspec::ExprLaneTable<LevelZeroMetadataLane> lane;
#define SD_VULKAN_NODE_POLICY(STATEMENT, ADMISSION) \
    lane.nodePolicy(levelZeroMetadataNodeStatement, ADMISSION<LevelZeroMetadataLane>, true);
#define SD_VULKAN_MAP(OP, STATEMENT) lane.map(ExprOp::OP, levelZeroMetadataExprStatement);
#define SD_VULKAN_ADMIT(OP, STATEMENT, ADMISSION) \
    lane.map(ExprOp::OP, levelZeroMetadataExprStatement, ADMISSION<LevelZeroMetadataLane>);
#define SD_VULKAN_DIRECT(OP, STATEMENT) lane.map(ExprOp::OP, levelZeroMetadataExprStatement);
#define SD_VULKAN_COMPOSE(OP) lane.compose(ExprOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) lane.require(ExprOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_EXPR_TRANSLATIONS(SD_VULKAN_NODE_POLICY, SD_VULKAN_MAP, SD_VULKAN_ADMIT, SD_VULKAN_DIRECT,
                                SD_VULKAN_COMPOSE, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_NODE_POLICY
#undef SD_VULKAN_MAP
#undef SD_VULKAN_ADMIT
#undef SD_VULKAN_DIRECT
#undef SD_VULKAN_COMPOSE
#undef SD_VULKAN_REQUIRE
    lane.seal(kernelspec::kEngineLevelZero);
    return lane;
  }();
  static const kernelspec::TensorLaneTable<LevelZeroMetadataLane> tensors = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<LevelZeroMetadataLane> t;
#define SD_VULKAN_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, &levelZeroMetadataTensorStatement);
#define SD_VULKAN_EXPAND(OP) t.expand(TensorOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) t.require(TensorOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_TENSOR_TRANSLATIONS(SD_VULKAN_EMIT, SD_VULKAN_EXPAND, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_EMIT
#undef SD_VULKAN_EXPAND
#undef SD_VULKAN_REQUIRE
    SD_VULKAN_TENSOR_POSITIONAL_REJECTIONS(t)
    vulkanTensorTypeCoverage(t);
    // The admission table declares what levelZeroTensorTable() lowers (ADR-0194).
    t.runtimeLoopRounds();
    t.seal(kernelspec::kEngineLevelZero);
    return t;
  }();
  static const kernelspec::KernelLane<LevelZeroMetadataLane> tables{exprs, tensors, levelZeroLaneTableTraits()};
  return tables;
}

}  // namespace

void ensureLevelZeroKernelLaneMetadata() {
  // registerLaneTables stores `&levelZeroMetadataTables` (a function pointer)
  // only; it never calls it, so this static initializer can never trigger
  // seal() at library load (RowDispatch.h's lazy-accessor contract). The
  // engine's sole registration, exactly as ensureVulkanKernelLaneMetadata
  // registers kEngineVulkan.
  static const bool registered = kernelspec::registerLaneTables(kernelspec::kEngineLevelZero, &levelZeroMetadataTables);
  (void)registered;
  // Same reasoning as VulkanLaneMetadata.h's ensureVulkanKernelLaneMetadata:
  // Level Zero has no GraphBackend subclass either, so the display-name ->
  // lane-engine pairing is recorded here, once, rather than relying on
  // GraphBackend::laneSlotRejection/laneSegmentRejection's own
  // recordLaneBackendName call (which never runs for it). The display name is
  // the one the replay lane stamps on the segments it compiles
  // (NativeDynamicShapePlan's portable lane, LevelZeroReplayHandle::backendName()),
  // so resolveLedgerLane() maps those segments to this engine.
  static const bool backendNameRecorded = [] {
    kernelspec::recordLaneBackendName("Level Zero", kernelspec::kEngineLevelZero);
    return true;
  }();
  (void)backendNameRecorded;
}

namespace {
// Registered at load, so every kEngineLevelZero consumer (central coverage
// included) finds the tables, the same as VulkanOpLowerings.cpp's
// kVulkanLaneMetadataRegistered.
[[maybe_unused]] const bool kLevelZeroLaneMetadataRegistered = [] {
  ensureLevelZeroKernelLaneMetadata();
  return true;
}();

std::string registerLevelZeroExportLaneTables() {
  ensureLevelZeroKernelLaneMetadata();
  return "";
}

// A host exports Level Zero artifacts without Level Zero hardware (the
// catalog gate, getPlanSegmentsSummaryJson "exportTargets"), as Hexagon does.
[[maybe_unused]] const bool kLevelZeroExportLaneRegistered =
    kernelspec::registerArtifactExportLane(kernelspec::kEngineLevelZero, &registerLevelZeroExportLaneTables);
}  // namespace

}  // namespace graph
}  // namespace sd

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  The ONE emission KernelLane<LevelZeroSimtLane>
//
//  Every statement/helper is the shared graph/kernelspec/SpirvSimtLane.h
//  definition Vulkan's own vulkanExprTable()/vulkanTensorTable() instantiate
//  over VulkanSimtLane -- instantiated here over LevelZeroSimtLane instead,
//  through the same using-declarations VulkanOpLowerings.cpp brings into
//  scope (brought in again here since this is a separate TU).
// ─────────────────────────────────────────────────────────────────────────────

using kernelspec::emitVulkanNodePolicy;
using kernelspec::kexprArithmetic;
using kernelspec::kexprBitcast;
using kernelspec::kexprBitwise;
using kernelspec::kexprCompare;
using kernelspec::kexprConstant;
using kernelspec::kexprConvert;
using kernelspec::kexprFma;
using kernelspec::kexprFmodExact;
using kernelspec::kexprInput;
using kernelspec::kexprInputGather;
using kernelspec::kexprLogical;
using kernelspec::kexprMulHi;
using kernelspec::kexprOutputCoord;
using kernelspec::kexprPositionWord;
using kernelspec::kexprSelect;
using kernelspec::kexprShift;
using kernelspec::kexprStorageRound;
using kernelspec::kexprSum;
using kernelspec::kexprTruth;
using kernelspec::kexprUnary;
using kernelspec::vulkanBoundedLoop;
using kernelspec::vulkanReduceOrdinal;
using kernelspec::vulkanStatement;
using kernelspec::VulkanSimtArgs;
using kernelspec::VulkanTensorArgs;
using kernelspec::vulkanTensorBelow;
using kernelspec::vulkanTensorBroadcast;
using kernelspec::vulkanTensorChunk;
using kernelspec::vulkanTensorContract;
using kernelspec::vulkanTensorFill;
using kernelspec::vulkanTensorHalves;
using kernelspec::vulkanTensorHalvingLoop;
using kernelspec::vulkanTensorLoop;
using kernelspec::vulkanTensorNarrow;
using kernelspec::vulkanTensorOffset;
using kernelspec::vulkanTensorPad;
using kernelspec::vulkanTensorPositions;
using kernelspec::vulkanTensorPrecedes;
using kernelspec::vulkanTensorRead;
using kernelspec::vulkanTensorReshape;
using kernelspec::vulkanTensorSelect;
using kernelspec::vulkanTensorTake;
using kernelspec::vulkanTensorValueType;
using kernelspec::vulkanTensorWhen;
using kernelspec::vulkanTensorWiden;

namespace {

using kernelspec::ExprOp;

const kernelspec::ExprLaneTable<LevelZeroSimtLane>& levelZeroExprTable() {
  static const kernelspec::ExprLaneTable<LevelZeroSimtLane> table = [] {
    kernelspec::ExprLaneTable<LevelZeroSimtLane> lane;
#define SD_VULKAN_NODE_POLICY(STATEMENT, ADMISSION) \
    lane.nodePolicy(STATEMENT, ADMISSION<LevelZeroSimtLane>, true);
#define SD_VULKAN_MAP(OP, STATEMENT) lane.map(ExprOp::OP, vulkanStatement<STATEMENT>);
#define SD_VULKAN_ADMIT(OP, STATEMENT, ADMISSION) \
    lane.map(ExprOp::OP, vulkanStatement<STATEMENT>, ADMISSION<LevelZeroSimtLane>);
#define SD_VULKAN_DIRECT(OP, STATEMENT) lane.map(ExprOp::OP, STATEMENT);
#define SD_VULKAN_COMPOSE(OP) lane.compose(ExprOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) lane.require(ExprOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_EXPR_TRANSLATIONS(SD_VULKAN_NODE_POLICY, SD_VULKAN_MAP, SD_VULKAN_ADMIT, SD_VULKAN_DIRECT,
                                SD_VULKAN_COMPOSE, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_NODE_POLICY
#undef SD_VULKAN_MAP
#undef SD_VULKAN_ADMIT
#undef SD_VULKAN_DIRECT
#undef SD_VULKAN_COMPOSE
#undef SD_VULKAN_REQUIRE
    lane.seal(kernelspec::kEngineLevelZero);
    return lane;
  }();
  return table;
}

const kernelspec::TensorLaneTable<LevelZeroSimtLane>& levelZeroTensorTable() {
  static const kernelspec::TensorLaneTable<LevelZeroSimtLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<LevelZeroSimtLane> t;
#define SD_VULKAN_EMIT(OP, STATEMENT) t.emit(TensorOp::OP, &STATEMENT);
#define SD_VULKAN_EXPAND(OP) t.expand(TensorOp::OP);
#define SD_VULKAN_REQUIRE(OP, CAPABILITY) t.require(TensorOp::OP, kernelspec::DeviceCapability::CAPABILITY);
    SD_VULKAN_TENSOR_TRANSLATIONS(SD_VULKAN_EMIT, SD_VULKAN_EXPAND, SD_VULKAN_REQUIRE)
#undef SD_VULKAN_EMIT
#undef SD_VULKAN_EXPAND
#undef SD_VULKAN_REQUIRE
    SD_VULKAN_TENSOR_POSITIONAL_REJECTIONS(t)
    vulkanTensorTypeCoverage(t);
    // LOOP's run-time trip count (ADR-0194): vulkanTensorLoop's scf.for upper bound.
    t.runtimeLoopRounds();
    t.seal(kernelspec::kEngineLevelZero);
    return t;
  }();
  return table;
}

}  // namespace

const kernelspec::KernelLane<LevelZeroSimtLane>& levelZeroKernelLane() {
  static const kernelspec::KernelLane<LevelZeroSimtLane> lane{levelZeroExprTable(), levelZeroTensorTable(),
                                                               levelZeroLaneTableTraits()};
  return lane;
}

namespace {

class LevelZeroOpLoweringPass
    : public mlir::PassWrapper<LevelZeroOpLoweringPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  LevelZeroOpLoweringPass(kernelspec::RowDispatch dispatch, size_t stage)
      : dispatch_(std::move(dispatch)), stage_(stage) {}

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LevelZeroOpLoweringPass)

  llvm::StringRef getArgument() const override {
    return "levelzero-op-lowering";
  }

  llvm::StringRef getDescription() const override {
    return "Lower one central RowDispatch stage through the shared SPIR-V KERNEL lane";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                    mlir::gpu::GPUDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                    mlir::spirv::SPIRVDialect, mlir::vector::VectorDialect>();
#ifdef SD_MLIR_HAS_MATH_DIALECT
    registry.insert<mlir::math::MathDialect>();
#endif
  }

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::ModuleOp module = getOperation();
    mlir::ConversionTarget target(*context);
    target.addLegalDialect<mlir::arith::ArithDialect,
                           mlir::func::FuncDialect,
                           mlir::gpu::GPUDialect,
                           mlir::memref::MemRefDialect,
                           mlir::scf::SCFDialect,
                           mlir::spirv::SPIRVDialect,
                           mlir::vector::VectorDialect>();
#ifdef SD_MLIR_HAS_MATH_DIALECT
    target.addLegalDialect<mlir::math::MathDialect>();
#endif
    target.addDynamicallyLegalOp<mlir::scf::ExecuteRegionOp>(
        [](mlir::scf::ExecuteRegionOp op) {
          return !op->hasAttr(kernelspec::kSpirvRowDispatchAttr);
        });

    mlir::RewritePatternSet patterns(context);
    const kernelspec::RowDispatch dispatch = dispatch_;
    const size_t expectedStage = stage_;
    kernelspec::populateSpirvRowDispatchPattern(
        patterns, levelZeroKernelLane(),
        [dispatch, expectedStage](const std::string& encoded, int64_t encodedStage,
                   kernelspec::RowDispatch& resolved, std::string& why) {
          if (encoded != "levelzero") {
            why = "unexpected Level Zero row-dispatch marker";
            return false;
          }
          const kernelspec::KernelStages stages =
              kernelspec::dispatchStages(dispatch, levelZeroKernelLane());
          if (!stages.ok()) {
            why = stages.rejection;
            return false;
          }
          if (encodedStage < 0 ||
              static_cast<size_t>(encodedStage) >= stages.stages.size() ||
              static_cast<size_t>(encodedStage) != expectedStage) {
            why = "carrier stage does not exist in the central dispatch";
            return false;
          }
          resolved = dispatch;
          return true;
        },
        "Level Zero");
    if (mlir::failed(
            mlir::applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }

 private:
  kernelspec::RowDispatch dispatch_;
  size_t stage_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createLevelZeroOpLoweringPass(
    const kernelspec::RowDispatch& dispatch, size_t stage) {
  return std::make_unique<LevelZeroOpLoweringPass>(dispatch, stage);
}

namespace {
using LevelZeroMetadataLane = SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>;
}  // namespace

// The same cross-lane agreement VulkanOpLowerings.cpp's static_asserts check
// for Vulkan's SHADER pair, checked here for Level Zero's KERNEL pair.
static_assert(kernelspec::LaneWholeSpace<LevelZeroSimtLane>::value ==
                  kernelspec::LaneWholeSpace<LevelZeroMetadataLane>::value,
              "Level Zero admission and emission lanes disagree on whole-space values");
static_assert(std::is_same<LevelZeroSimtLane::Value, LevelZeroSimtLane::Index>::value ==
                  std::is_same<LevelZeroMetadataLane::Value, LevelZeroMetadataLane::Index>::value,
              "Level Zero admission and emission lanes disagree on whether a value is an index");
static_assert(kernelspec::LaneIndexBridge<LevelZeroSimtLane>::available ==
                  kernelspec::LaneIndexBridge<LevelZeroMetadataLane>::available,
              "Level Zero admission and emission lanes disagree on the exact index/value bridge");
static_assert(kernelspec::HasMappedProgramCall<LevelZeroSimtLane>::value ==
                  kernelspec::HasMappedProgramCall<LevelZeroMetadataLane>::value,
              "Level Zero admission and emission lanes disagree on mapped program calls");
static_assert(kernelspec::detail::LaneInnerBitPredicates<LevelZeroSimtLane>::value,
              "Level Zero's emission lane must offer the bit-pattern predicate primitives");
static_assert(kernelspec::detail::LaneInnerBitPredicates<LevelZeroSimtLane>::value ==
                  kernelspec::detail::LaneInnerBitPredicates<LevelZeroMetadataLane>::value,
              "Level Zero admission and emission lanes disagree on bit-pattern float predicates");
static_assert(kernelspec::HasProbeEmission<LevelZeroSimtLane>::value &&
                  kernelspec::HasProbeEmission<LevelZeroMetadataLane>::value,
              "Level Zero admission and emission lanes disagree on the emission probe");

}  // namespace graph

namespace kernelspec {

// spirvKernelLaneFor<KERNEL>(): SpirvMetadataLane<KERNEL>::probeEmission
// (VulkanLaneMetadata.h) delegates here under HAVE_MLIR, exactly the way the
// SHADER specialization (VulkanOpLowerings.cpp) delegates to
// sd::graph::vulkanKernelLane().
template <>
const KernelLane<SpirvSimtLane<SpirvFlavor::KERNEL>>& spirvKernelLaneFor<SpirvFlavor::KERNEL>() {
  return sd::graph::levelZeroKernelLane();
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR

#endif  // HAVE_LEVELZERO

#endif  // SD_CUDA || SD_VULKAN
