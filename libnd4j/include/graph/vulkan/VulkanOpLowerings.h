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

#ifndef LIBND4J_VULKAN_OP_LOWERINGS_H
#define LIBND4J_VULKAN_OP_LOWERINGS_H

#include <config.h>
#include <system/common.h>

#include <memory>

// Vulkan lowers exactly one thing: the recorder's RowDispatch carrier. Every
// recorded slot is one scf.execute_region per stage, stamped with the slot's
// kernelspec::SlotDescriptor; the pass rebuilds the descriptor, the central
// dispatcher (kernelspec/RowDispatch.h) decides the program, and
// emitDispatchStage drives it through Vulkan's one lane and its translation
// tables (VulkanOpLowerings.cpp). No per-op pattern, catalog or handler exists.
//
// The carrier contract below (vulkanCarrierDescriptor/vulkanCarrierRange/
// vulkanEncodeSlotDescriptor/vulkanDecodeSlotDescriptor/
// vulkanRowDispatchCarrier/vulkanRowDispatchRangeCarrier/
// vulkanStorageElementType) is pure SlotDescriptor text serialization: no
// Vulkan API call anywhere in it (confirmed by VulkanOpLowerings.cpp's own
// implementation). ADR-0160's Level Zero producer reuses it directly instead
// of a parallel copy, so the guard admits HAVE_LEVELZERO too -- stays
// Vulkan-named per the lead's C3 scoping (VulkanLaneMetadata.h's own
// SpirvMetadataLane precedent), not a sign this is Vulkan-only.

#if (defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)

#include <graph/kernelspec/RowDispatch.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  The carrier contract (recorder <-> pass)
// ─────────────────────────────────────────────────────────────────────────────

/// The carrier op's attributes: the encoded SlotDescriptor and the stage
/// index (into kernelspec::dispatchStages) the module lowers.
constexpr const char* kVulkanRowDispatchAttr = "nd4j.row_dispatch";
constexpr const char* kVulkanRowDispatchStageAttr = "nd4j.row_dispatch_stage";

/// The FUSED-RANGE carrier op's attributes: an array of encoded
/// SlotDescriptors (one per kernelspec::planDispatchRange() member, in range
/// order) and the externally-visible output slot ids (kernelspec::
/// dispatchRangeStages()'s segmentOutputs), alongside the shared stage-index
/// attribute above. Mutually exclusive with kVulkanRowDispatchAttr on one
/// carrier op: a range of exactly one member is recorded through the
/// single-dispatch carrier instead (recordOp()), never through this one.
constexpr const char* kVulkanRowDispatchRangeAttr = "nd4j.row_dispatch_range";
constexpr const char* kVulkanRowDispatchRangeOutputsAttr = "nd4j.row_dispatch_range_outputs";

/// `slot` as the carrier holds it: every operand's plan wiring id dropped
/// (kUnwiredOperand) and the device's ordinal cleared, so two slots that
/// differ only in placement share one compiled stage. The recorder dispatches
/// THIS descriptor, so the recorder and the pass decide on identical values.
kernelspec::SlotDescriptor vulkanCarrierDescriptor(const kernelspec::SlotDescriptor& slot);

/// A fused range as its carrier holds it: every member through
/// vulkanCarrierDescriptor, but with its plan wiring KEPT -- the edges between
/// members are the range's plan identity (kernelspec::planDispatchRange
/// matches producer outputs to consumer inputs by id), so stripping them would
/// leave the pass unable to re-plan the range. Each id is renumbered to its
/// first-appearance ordinal across the members (inputs, then outputs, in range
/// order), and `segmentOutputs` by the same map (an id no member names is
/// dropped): the plan is unchanged, and two ranges that differ only in
/// placement still share one compiled program.
void vulkanCarrierRange(const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>& segmentOutputs,
                        std::vector<kernelspec::SlotDescriptor>& carriedMembers, std::vector<LongType>& carriedOutputs);

/// The lossless text form of `slot` (every field, doubles by bit pattern).
std::string vulkanEncodeSlotDescriptor(const kernelspec::SlotDescriptor& slot);

/// Rebuilds a descriptor from vulkanEncodeSlotDescriptor's text. False with
/// `why` on any malformed or truncated text; `slot` is untouched then.
bool vulkanDecodeSlotDescriptor(const std::string& text, kernelspec::SlotDescriptor& slot, std::string& why);

/// The pre-lowering MLIR module of stage `stage` of `slot`: func @main over
/// one memref argument per kernel operand (`argumentTypes`: each memref body,
/// in DispatchKernel order -- inputs, outputs, then the stage's scratch),
/// holding the one carrier. Empty when an argument type is empty. The text is
/// the pipeline / SPIR-V cache key (ADR-0115).
std::string vulkanRowDispatchCarrier(const std::vector<std::string>& argumentTypes,
                                     const kernelspec::SlotDescriptor& slot, size_t stage);

/// The fused-range analogue of vulkanRowDispatchCarrier(): one func @main
/// over `argumentTypes` (the range's combined, externally-visible operand
/// list in kernelspec::planDispatchRange() order, plus that stage's scratch
/// and the trailing offset table -- exactly as VulkanSegmentRecorder::
/// recordRange() assembles them), holding one carrier whose
/// kVulkanRowDispatchRangeAttr lists every member's vulkanEncodeSlotDescriptor
/// text (range order preserved) and whose kVulkanRowDispatchRangeOutputsAttr
/// lists `segmentOutputs`. Empty when an argument type is empty or `members`
/// is empty. This text is the pipeline / SPIR-V cache key, same as the
/// single-dispatch carrier (ADR-0115).
std::string vulkanRowDispatchRangeCarrier(const std::vector<std::string>& argumentTypes,
                                          const std::vector<kernelspec::SlotDescriptor>& members,
                                          const std::vector<LongType>& segmentOutputs, size_t stage);

/// The MemRef element type of a tensor of storage `type` ("f16", "bf16",
/// "f32", "f64", "i8" (BOOL included), "i16", "i32", "i64"); empty for a type
/// Vulkan does not store. The recorder spells carrier arguments with it and
/// the lane reads the same mapping, so the two never disagree.
const char* vulkanStorageElementType(sd::DataType type);

#if defined(HAVE_VULKAN) && HAVE_VULKAN
/// Single source of truth for Vulkan's coalesced shared-memory matmul lowering
/// (`VulkanCoalescedMatmulToSpirv`). Both `VulkanSegmentRecorder` (which records
/// `vkCmdDispatch(gridX, 1, 1)`) and `VulkanCoalescedMatmulToSpirv` (which opens
/// `gpu.launch(gridX, blockSize)`) call `planVulkanCoalescedMatmul` on the same
/// descriptor and device profile so dispatch and kernel geometry never diverge.
struct VulkanCoalescedMatmulPlan {
  int64_t gridX = 0;
  int64_t blockSize = 0;
  int64_t colsPerWg = 0;
  int64_t rowsPerStep = 0;
  int64_t rowSteps = 0;
  int64_t kVec = 0;
  int64_t tileK = 0;
  int64_t bShStride = 0;
  int64_t kLanes = 1;
  int64_t mTile = 1;
  int64_t rowsPerSg = 1;
  LongType bStrideN = 0;
  LongType bStrideK = 1;
  LongType aStrideK = 0;
  LongType aStrideM = 0;
  LongType cStrideM = 0;
  LongType cStrideN = 1;
  bool kContiguous = true;
  bool singleRow = false;
  bool nExact = false;
};

bool planVulkanCoalescedMatmul(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                               size_t stageIndex, const kernelspec::DeviceProfile& device,
                               VulkanCoalescedMatmulPlan& plan);

bool planVulkanCoalescedMatmulRange(const std::vector<kernelspec::RowDispatch>& members,
                                    const kernelspec::DispatchRangePlan& rangePlan,
                                    const kernelspec::KernelStages& matmulStages,
                                    const kernelspec::DeviceProfile& device,
                                    VulkanCoalescedMatmulPlan& plan);

/// True when `stageIndex` of a `ggml_qmatmul` dispatch (standalone or producer
/// of a fused range) is the elided `ggml_dequantize` stage whose full [N, K]
/// FP32 scratch write is skipped in favor of direct on-the-fly dequantization
/// on the `matmul` stage, so `VulkanSegmentRecorder` launches a 1x1 sentinel
/// grid instead of 14k-16k empty workgroups.
bool isVulkanDirectGgmlQmatmulElidedDequantStage(const kernelspec::RowDispatch& d,
                                                 const kernelspec::KernelStages& stages,
                                                 size_t stageIndex);

/// Dedicated carrier stage codes for the collapsed zero-shmem/zero-barrier
/// 1-subgroup-per-row direct-dequant `ggml_qmatmul` dispatch:
/// - 1001: standalone (6->1 stages, 0 scratch) or 2-stage fused range producer
/// - 1002: single-dispatch fused range with inline MAP epilogue on lane 0 (6->1 stages, 0 scratch, 0 barrier)
constexpr size_t kVulkanGgmlQmatmulCollapsedStageCode = 1001u;
constexpr size_t kVulkanGgmlQmatmulFusedRangeStageCode = 1002u;

struct VulkanDirectGgmlQmatmulPlan {
  bool collapsed = false;
  bool subgroupPerRow = false;
  bool fusedRangeEpilogue = false;
  size_t matmulStageIdx = 0;
  int rangeOutScratchOrd = -1;
  int quantType = -1;
  int64_t k = 0;
  int64_t gridX = 0;
  int64_t blockSize = 0;
  int64_t colsPerWg = 1;
};

bool planVulkanDirectGgmlQmatmulCollapsed(const kernelspec::RowDispatch& d,
                                          const kernelspec::KernelStages& stages,
                                          const kernelspec::DeviceProfile& device,
                                          bool isRangeProducer,
                                          VulkanDirectGgmlQmatmulPlan& plan);

bool canFuseVulkanDirectGgmlRangeEpilogue(const std::vector<kernelspec::RowDispatch>& members,
                                          const kernelspec::DispatchRangePlan& rangePlan,
                                          const kernelspec::KernelStages& stages,
                                          const VulkanDirectGgmlQmatmulPlan& plan);

/// Dispatch geometry shared by `VulkanSegmentRecorder` and
/// `VulkanGatedDeltaRuleToSpirv`. When `splitR` is true (32-lane subgroups,
/// R >= 16 power-of-two, C divisible by 16), each 32-thread workgroup covers
/// 16 columns × 2 halves of R (doubling SM occupancy from 64 -> 128 workgroups
/// on 16-head Dv=128 GDN layers and eliminating shared-memory reduction).
struct VulkanGatedDeltaRulePlan {
  int64_t gridX = 0;
  int64_t blockSize = 32;
  int64_t colTile = 32;
  int64_t rHalf = 0;
  int64_t rSplits = 1;
  bool splitR = false;
};

bool planVulkanGatedDeltaRule(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                              size_t stageIndex, const kernelspec::DeviceProfile& device,
                              VulkanGatedDeltaRulePlan& plan);

/// Dispatch geometry shared by `VulkanSegmentRecorder` and `VulkanRmsNormToSpirv`:
/// 1-subgroup zero-barrier fast path for static `rms_norm` / `skip_rms_norm` when
/// `cols <= 128` and `(cols % subgroupSize) == 0` (eliminates 2 barriers, `sWarp`,
/// and idle half-workgroups across Qwen3.5's 54 head-wise norms/token).
bool planVulkanStaticRmsNorm(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                             size_t stageIndex, const kernelspec::DeviceProfile& device,
                             int64_t& outGridX, int64_t& outBlockSize);

/// Dispatch geometry shared by `VulkanSegmentRecorder` and
/// `VulkanCausalConv1dToSpirv`: collapses the multi-output stages of
/// `causal_conv1d` / `causal_conv1d_with_prefix` (data output, prefix
/// snapshots, retained state) into one single per-channel dispatch,
/// eliminating 2 dispatches + 2 full-GPU barriers per GDN layer while
/// preserving bit-exact lag-order rounding and in-place history aliasing.
struct VulkanCausalConv1dPlan {
  int64_t gridX = 0;
  int64_t blockSize = 256;
  int64_t batch = 0;
  int64_t steps = 0;
  int64_t channels = 0;
  int64_t kernel = 0;
  int64_t prefixSlots = 0;
};

bool planVulkanCausalConv1d(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                            const kernelspec::DeviceProfile& device, VulkanCausalConv1dPlan& plan);

/// Dispatch geometry shared by `VulkanSegmentRecorder` and
/// `VulkanFusedRopeToSpirv`: 1 workgroup per (batch, seq, head) with
/// `halfDims` pair-rotation threads (1 hardware-f64 sincos + invFreq per pair)
/// and `headDim - rotaryDims` passthrough copy threads (zero trig on tail).
struct VulkanFusedRopePlan {
  int64_t gridX = 0;
  int64_t blockSize = 0;
  int64_t batch = 0;
  int64_t seq = 0;
  int64_t heads = 0;
  int64_t headDim = 0;
  int64_t rotaryDims = 0;
  int64_t halfDims = 0;
  int64_t activeThreads = 0;
};

bool planVulkanFusedRope(const kernelspec::RowDispatch& d, const kernelspec::KernelStages& stages,
                         size_t stageIndex, const kernelspec::DeviceProfile& device,
                         VulkanFusedRopePlan& plan);
#endif  // HAVE_VULKAN

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN || HAVE_LEVELZERO

// The pass declarations below are the SPIR-V pipeline's shared legalizations: the Level Zero chip (ADR-0160) runs the
// f64 math expansion and the exact soft binary64 pass in its own pipeline too (ADR-0184, FP64_SOFT_EXACT), so the guard
// admits it like the carrier contract above.
#if ((defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)) && defined(HAVE_MLIR) && \
    HAVE_MLIR

#include <graph/kernelspec/SpirvTargetProfile.h>

#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Value.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>

#include <functional>

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  Registration entry-point
// ─────────────────────────────────────────────────────────────────────────────

/// The one Vulkan lowering pattern: the RowDispatch carrier.
SD_LIB_EXPORT void populateVulkanLoweringPatterns(mlir::RewritePatternSet& patterns);

/// The pass applying populateVulkanLoweringPatterns as one
/// OperationPass<mlir::ModuleOp>:
///   pm.addPass(sd::graph::createVulkanOpLoweringPass());
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanOpLoweringPass();

/// Create the pass that rewrites the math ops MathToSPIRV cannot lower for a Vulkan (Shader) target into arithmetic
/// SPIR-V defines (VulkanF64Math.cpp): exp, log, pow, sin, cos, tanh, cosh and atan on f64 (GLSL.std.450 defines them
/// for 16/32-bit floats only), erf and erfc on f16/f32/f64 and trunc on f16/f32/f64 (MathToSPIRV has no Shader
/// lowering for them). Runs after createVulkanOpLoweringPass and before MathToSPIRV.
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanF64MathExpansionPass();

/// Create the pass that computes IEEE-754 binary64 exactly on integer words for a target environment without the
/// SPIR-V Float64 capability (VulkanSoftFloat64.cpp, ADR-0178 Phase 4a): every f64 value becomes the i64 holding its
/// bit pattern and every f64 arith/math operation (add, sub, mul, div, neg, cmp, select, min/max, extf/truncf,
/// sitofp/uitofp/fptosi/fptoui, bitcast, fma, sqrt, rsqrt, floor, ceil, round, roundeven, trunc, abs, copysign)
/// becomes integer arithmetic, round to nearest even, bit-identical to hardware binary64. Where the target also lacks
/// Int64 the i64 words are split by MLIR's wide-integer emulation. With Float64 the pass does nothing. Runs after
/// createVulkanF64MathExpansionPass (the transcendentals are arithmetic by then) and before MathToSPIRV.
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanSoftFloat64Pass();

/// Create the pass that computes every 64-bit integer of a module exactly on (low, high) 32-bit word pairs for a
/// target environment without the SPIR-V Int64 capability (VulkanSoftFloat64.cpp, ADR-0184,
/// TypeLegalization::INT64_WORD_PAIR): an INT64 / UINT64 tensor, a position register, the trailing element-offset
/// table every carrier takes, the words of the soft-float binary64. MLIR's wide-integer emulation (i64 ->
/// vector<2xi32>) splits what it can; the pass first rewrites, in i64 arithmetic the emulation then splits, division
/// and remainder (a 32-bit fast path, restoring long division otherwise), the high word of a widening product, int ->
/// f32/f16 conversions in one rounding and a runtime shift amount that may be 0, so the value is the 64-bit
/// arithmetic's for every operand. A register tile (vector) of 64-bit integers is reported by name, never narrowed.
/// With Int64 the pass does nothing. Runs after createVulkanSoftFloat64Pass (which legalizes the same way for a module
/// with f64) and before the Stage-1 cleanup.
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanWideIntegerPass();

/// Create the pass that returns native's IEEE result, gradual underflow included, for every scalar float operation
/// of a width whose subnormals the device flushes (VulkanSoftFloat64.cpp, ADR-0177 amendment).
/// `flushingWidths` holds the DenormPreserve bits the device lacks among the widths it computes in hardware (0x1
/// f16, 0x2 f32, 0x4 f64). +, -, *, /, fma, sqrt and rsqrt take an exact integer arm, rounded once to the operand's
/// format, when their operand bit patterns say the hardware result could differ; neg, abs, copysign, comparisons and
/// min/max are decided on the bit patterns; floor/ceil/round/trunc of a subnormal are a constant by sign. With no
/// flushing width the pass does nothing. Runs after the Stage-1 lowerings and the BF16 software lowering, before the
/// float conversion legalizations and GPU outlining.
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanSubnormalArithmeticPass(
    uint8_t flushingWidths, uint32_t hardwarePreservedOps = 0);

/// What a SPIR-V producer contributes to the shared legalization sequence (addSpirvLegalizationPasses).
struct SpirvLegalizationStage {
  /// Name the bf16 / half software lowerings report failures under ("Vulkan", "Level Zero").
  const char* producer = "";
  /// Adds the producer's canonicalizer and CSE after a legalization step; returns false when it cannot be added
  /// (Vulkan's bounded canonicalizer records the stage name in its pipeline trace).
  std::function<bool(mlir::OpPassManager&, const char* stage)> cleanup;
  /// Producer-specific passes right after the integer legalization, before the first cleanup (Vulkan: its 32-bit
  /// fast path for 64-bit division). Empty for a producer with none.
  std::function<void(mlir::OpPassManager&)> afterIntegerLegalization;
};

/// ADR-0191 phase 7: the one float / integer legalization sequence every SPIR-V producer runs between its op lowering
/// and GPU outlining, decided by the target profile alone, in this order:
///   f64 math expansion  (SHADER always: GLSL.std.450 has no f64 transcendentals and MathToSPIRV no Shader erf/erfc/
///                        trunc; KERNEL only without Float64, OpenCL.std covers the rest)
///   soft binary64       (without Float64)
///   wide integers       (without Int64), then stage.afterIntegerLegalization, then cleanup
///   bf16 software lowering (a module that carries bf16), cleanup
///   half software lowering (HALF not native, kernelspec::spirvNativeHalfStorage), cleanup
///   subnormal arithmetic (kernelspec::spirvFlushingFloatWidths != 0)
///   f32 -> f64 subnormal widen (f32 subnormals not preserved)
///   f16 <-> f32 subnormal widen (kernelspec::spirvHalfConversionNativeExact false)
/// The gates read the RAW float-controls masks of the profile, never a legalized fact. Returns false when a cleanup
/// cannot be added.
SD_LIB_EXPORT bool addSpirvLegalizationPasses(mlir::PassManager& pm, mlir::ModuleOp module,
                                              const kernelspec::SpirvTargetProfile& profile,
                                              const SpirvLegalizationStage& stage);

/// `loc` marked for float arithmetic that must stay separately rounded at every float width: an exact residual step
/// such as emitRoundedDivide's FMA correction, which a driver without float controls may contract or reassociate
/// back to the plain approximate result. VulkanPipelineCache::mlirToSpirv decorates every FAdd/FSub/FMul/FDiv/GL.Fma
/// whose location carries the mark NoContraction (binary64 arithmetic is decorated regardless). The producer itself
/// moved to kernelspec::spirvSeparatelyRoundedLoc (graph/kernelspec/SpirvNumericPrimitives.h, ADR-0141/0154): nothing
/// in it called a Vulkan API, so Level Zero's own producer tags the identical marker. isVulkanSeparatelyRoundedLoc
/// stays here -- it is Vulkan's own NoContraction-decoration walk's detector (VulkanPipelineCache.cpp) -- and now
/// reads kernelspec::kSeparatelyRoundedLocName directly.
bool isVulkanSeparatelyRoundedLoc(mlir::Location loc);

}  // namespace graph
}  // namespace sd

#endif  // (HAVE_VULKAN || HAVE_LEVELZERO) && HAVE_MLIR
#endif  // LIBND4J_VULKAN_OP_LOWERINGS_H
