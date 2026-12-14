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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The one declaration of the shared SPIR-V lane's primitive translation
// surface, compiled in every Vulkan build (HAVE_VULKAN) AND every Level Zero
// build (HAVE_LEVELZERO, ADR-0160), with or without the MLIR compiler.
//
// SD_VULKAN_EXPR_TRANSLATIONS / SD_VULKAN_TENSOR_TRANSLATIONS list every table
// entry (statement, composition, admission predicate, device requirement)
// once. Each flavor's own .cpp (VulkanOpLowerings.cpp, LevelZeroOpLowerings.cpp)
// expands them twice: into the admission tables registered for its own
// kEngine* in every build of that flavor (SpirvMetadataLane, no IR), and,
// under HAVE_MLIR, into the emission tables whose statements write MLIR
// (kernelspec::SpirvSimtLane<Flavor>). Both expansions bind the same
// admission predicates below over the same type state
// (kernelspec::SpirvLaneTypeState), so an exporting build and a
// precompiled-only device decide every slot identically -- for either
// flavor, since none of these predicates reads SpirvFlavor at all.
//
// Pure C++: no MLIR or Vulkan/Level Zero API dependency.
//
#ifndef LIBND4J_VULKAN_LANE_METADATA_H
#define LIBND4J_VULKAN_LANE_METADATA_H

#include <config.h>

#if (defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/SpirvFlavor.h>
#include <graph/kernelspec/SpirvLaneTypeState.h>
#include <graph/vulkan/VulkanOpLowerings.h>

#if defined(HAVE_MLIR) && HAVE_MLIR
#include <graph/kernelspec/SpirvSimtLane.h>
#endif

#include <cstring>
#include <string>
#include <vector>

// NODE_POLICY(statement, admission)   the per-node precision scope
// MAP(op, statement)                  a scalar statement (via vulkanStatement)
// ADMIT(op, statement, admission)     a scalar statement with its admission
// DIRECT(op, statement)               a statement over the SIMT lane itself
// COMPOSE(op)                         a shared ExprGraph composition
// REQUIRE(op, capability)             a device capability the entry needs
#define SD_VULKAN_EXPR_TRANSLATIONS(NODE_POLICY, MAP, ADMIT, DIRECT, COMPOSE, REQUIRE)                          \
  NODE_POLICY(emitVulkanNodePolicy, vulkanAdmitNodePolicy)                                                       \
  MAP(INPUT, kexprInput) MAP(SCALAR_PARAM, kexprConstant) MAP(CONST_F, kexprConstant) MAP(SELECT, kexprSelect) \
  /* ExprOp::FMA (contractFmaSumGraph's SERIAL_FMA K-step): the shared SpirvExprLane statement */              \
  /* (SpirvExprLane.h's kexprFma), the identical mlir::math::FmaOp the ADD/SUB fma-contraction */              \
  /* branch below already builds for the pattern-matched case -- never gated by this lane's */                 \
  /* own CONTRACT_ONE_PRODUCT fmaPolicy, which has nothing to decide for an explicit node. */                   \
  MAP(FMA, kexprFma)                                                                                            \
  ADMIT(STORAGE_ROUND, kexprStorageRound, vulkanAdmitStorageRound)                                               \
  /* MIN/MAX are native's sd_min/sd_max ternaries over CMP and SELECT. */                                        \
  COMPOSE(MIN) COMPOSE(MAX)                                                                                      \
  /* SQRT is the correctly rounded root composed over this lane's SQRT_SEED */                                    \
  /* (GLSL Sqrt, not correctly rounded on Vulkan): composeRoundedSqrt. */                                         \
  COMPOSE(SQRT) MAP(SQRT_SEED, kexprUnary)                                                                       \
  MAP(NEG, kexprUnary) MAP(ABS, kexprUnary) MAP(LOG, kexprUnary)                                                 \
  /* LOG10/LOG2 are the project's composeLogarithmInBase (KernelExpr.h, ADR-0196); GLSL.std.450 Log2 is ~3 ulp, */ \
  /* so both compose it through emitLogBaseAccurate under NoContraction (decorateSpirvNoContraction): */          \
  /* native's bits. */                                                                                            \
  MAP(LOG10, kexprUnary) MAP(LOG2, kexprUnary)                                                                   \
  MAP(LOG1P, kexprUnary) MAP(SIN, kexprUnary) MAP(COS, kexprUnary) MAP(TAN, kexprUnary)                          \
  MAP(ATAN, kexprUnary) MAP(FLOOR, kexprUnary) MAP(CEIL, kexprUnary)                                             \
  MAP(RINT, kexprUnary) MAP(TRUNC, kexprUnary)                                                                   \
  /* ROUND is native's round/roundf (half away from zero) over this table's */                                   \
  /* own FLOOR/ABS/SELECT/ADD/SUB/MUL/NEG/CMP_LT/CMP_GE/CMP_EQ (composeRoundHalfAway, */                          \
  /* KernelExprMath.cpp's exprComposition), the same composition MLX/OpenVINO */                                 \
  /* already `.compose(ExprOp::ROUND)` instead of a per-lane copysign-based copy. */                             \
  COMPOSE(ROUND)                                                                                                 \
  /* Transcendental algorithms: EXP maps to kexprUnary (exact f64 Cody-Waite */                                   \
  /* when shaderFloat64 + Int64 hold, falling back to composeExpWithTailAndScale */                               \
  /* otherwise); EXPM1/ERF/ERFC compose over it. */                                                               \
  MAP(EXP, kexprUnary) COMPOSE(EXPM1) COMPOSE(ERF) COMPOSE(ERFC)                                                  \
  /* FAST_EXP composes its width split centrally; only its __expf primitive is */                                \
  /* mapped (SpirvExprLane.h's emitFastExpApprox: GLSL.std.450 Exp2 at f32).   */                                \
  COMPOSE(FAST_EXP) MAP(FAST_EXP_APPROX, kexprUnary)                                                             \
  COMPOSE(ASIN) COMPOSE(ACOS) COMPOSE(ATAN2) MAP(TANH, kexprUnary) COMPOSE(SINH) COMPOSE(COSH)                  \
  /* EXP_SCALED: SINH/COSH's narrow-width branch (composeSinhScalar/        */ \
  /* composeCoshScalar) reaches this token directly; RINT/FLOOR/SELECT/    */ \
  /* CMP_LT/arithmetic are all MAP'd above, so composeExpScaled's expCore  */ \
  /* expansion is fully legal here, same as EXP's own composition.        */ \
  COMPOSE(EXP_SCALED)                                                                                            \
  MAP(MUL, kexprArithmetic) MAP(DIV, kexprArithmetic) MAP(POW, kexprArithmetic)                                  \
  /* FMOD is exact (emitFmodExact), not arith.remf. */                                                           \
  MAP(FMOD, kexprFmodExact)                                                                                      \
  /* ADD/SUB take the one explicit fma the shared contraction policy admits. */                                  \
  ADMIT(ADD, kexprSum, vulkanAdmitSumFma) ADMIT(SUB, kexprSum, vulkanAdmitSumFma)                                \
  MAP(CMP_LT, kexprCompare) MAP(CMP_LE, kexprCompare) MAP(CMP_GT, kexprCompare)                                  \
  MAP(CMP_GE, kexprCompare) MAP(CMP_EQ, kexprCompare) MAP(CMP_NE, kexprCompare)                                  \
  MAP(NOT, kexprLogical) MAP(AND, kexprLogical) MAP(OR, kexprLogical)                                            \
  /* Inverse hyperbolics expand over LOG/LOG1P/SQRT/ABS at the node's width. */                                  \
  COMPOSE(ASINH) COMPOSE(ACOSH) COMPOSE(ATANH)                                                                   \
  MAP(BIT_AND, kexprBitwise) MAP(BIT_OR, kexprBitwise) MAP(BIT_XOR, kexprBitwise) MAP(BIT_NOT, kexprBitwise)     \
  MAP(SHL, kexprShift) MAP(SHR, kexprShift)                                                                      \
  MAP(MUL_HI, kexprMulHi)                                                                                        \
  /* POSITION_WORD splits the 64-bit counter under shaderInt64, else emits */                                    \
  /* the 32-bit word pair (positions fit 32 bits there; kexprPositionWord). */                                   \
  MAP(POSITION_WORD, kexprPositionWord)                                                                          \
  /* OUTPUT_COORD: the destination element's own coordinate along one output  */ \
  /* axis (ADR-0134), folded from lane.index under lane.outputShape via the   */ \
  /* same kspecReadAxisCoordinate CPU-MLIR's lane calls (kexprOutputCoord).   */ \
  MAP(OUTPUT_COORD, kexprOutputCoord)                                                                             \
  /* OUTPUT_EXTENT: the extent of one output axis, one constant of the frozen lane.outputShape      */ \
  /* (kspecOutputAxisExtent). Qualified: the Vulkan and Level Zero lowerings each bring the other   */ \
  /* statements in with a using-declaration, and this one needs neither file's list to change.      */ \
  MAP(OUTPUT_EXTENT, kernelspec::kexprOutputExtent)                                                               \
  /* SCALAR_INTEGRAL: runtime integral scalar read from the kernel's SHAPE_TABLE argument words    */ \
  /* (ADR-0194, ruling 4551550c), shared by Vulkan SHADER and Level Zero KERNEL flavors.           */ \
  MAP(SCALAR_INTEGRAL, kernelspec::kexprScalarIntegral)                                                           \
  /* REDUCE_POSITION (ReduceContract.h's matchPositionProgram, ADR-0141): a statement over the SIMT */ \
  /* lane itself -- SpirvSimtLane.h's vulkanReduceOrdinal returns the e.positions() value foldStep */ \
  /* bound on that lane, the one the index-pair fold consumes for ARGMAX/ARGMIN. */                    \
  DIRECT(REDUCE_POSITION, vulkanReduceOrdinal)                                                                    \
  /* INPUT_GATHER: a computed-coordinate read (ADR-0134/0141), via SpirvExprLane's own  */ \
  /* loadTensor (gatherMemrefs/gatherOperands, bound by SpirvSimtLane::beginKernel).    */ \
  MAP(INPUT_GATHER, kexprInputGather)                                                                             \
  /* REMAINDER: two FMODs plus the fmod(x,y) vs fmod(x,2y) parity rule. */                                       \
  COMPOSE(REMAINDER)                                                                                             \
  /* No SPIR-V gamma family: the shared templatemath.h/gammaMathFunc.h port. */                                  \
  COMPOSE(LGAMMA) COMPOSE(DIGAMMA) COMPOSE(POLYGAMMA)                                                            \
  /* IGAMMA/IGAMMAC compose through BOUNDED_LOOP's scf.while. */                                                 \
  DIRECT(BOUNDED_LOOP, vulkanBoundedLoop)                                                                        \
  COMPOSE(IGAMMA) COMPOSE(IGAMMAC)                                                                               \
  MAP(BITCAST, kexprBitcast)                                                                                     \
  /* ConversionCompositions.h's composeTruth, BITCAST-based so a driver     */ \
  /* without float controls cannot flush a subnormal/-0 truth test.        */ \
  MAP(TRUTH, kexprTruth)                                                                                         \
  /* ExprOp::CONVERT (ADR-0165 Decision 1, step 2): dispatches to           */ \
  /* vulkanNarrowScalar, the same saturating/BOOL/FP8-aware composition     */ \
  /* NARROW's own storage-boundary cast uses. The typed plan reads a        */ \
  /* CONVERT's operand in the type it holds and holds the result in the     */ \
  /* target, so emitVulkanNodePolicy converts neither side: the edge a      */ \
  /* CONVERT owns is converted exactly once.                                */ \
  MAP(CONVERT, kexprConvert)

// EMIT(op, statement) | EXPAND(op) | REQUIRE(op, capability). REDUCE and
// CONTRACT uses Vulkan's short-vector dot; REDUCE expands through the shared fold trees.
#define SD_VULKAN_TENSOR_TRANSLATIONS(EMIT, EXPAND, REQUIRE)                                            \
  EMIT(WIDEN, vulkanTensorWiden) EMIT(NARROW, vulkanTensorNarrow) EMIT(FILL, vulkanTensorFill)         \
  EMIT(BROADCAST, vulkanTensorBroadcast) EMIT(RESHAPE, vulkanTensorReshape)                            \
  EMIT(HALVES, vulkanTensorHalves) EMIT(BELOW, vulkanTensorBelow) EMIT(SELECT, vulkanTensorSelect)     \
  EMIT(READ, vulkanTensorRead) EXPAND(REDUCE) EMIT(CHUNK, vulkanTensorChunk)                           \
  EMIT(POSITIONS, vulkanTensorPositions) EMIT(LOOP, vulkanTensorLoop)                                  \
  EMIT(PRECEDES, vulkanTensorPrecedes) EMIT(CONTRACT, vulkanTensorContract) EMIT(OFFSET, vulkanTensorOffset)               \
  EMIT(TAKE, vulkanTensorTake) EMIT(WHEN, vulkanTensorWhen)                                            \
  /* PAD (admitGeometry's optional token): the operand's positions past its width take the constant. */ \
  EMIT(PAD, vulkanTensorPad)                                                                           \
  /* HALVING_LOOP (optional): a fold's tree levels in one scf.for, so the merge -- an attention walk's   \
     online-softmax step -- is emitted once rather than once per level. */                            \
  EMIT(HALVING_LOOP, vulkanTensorHalvingLoop)                                                          \
  /* POSITIONS holds i64 position registers. A device without shaderInt64 satisfies the requirement through the \
     engine's INT64_WORD_PAIR legalization (DeviceProfile::hasOrLegalizes; ensureVulkanKernelLaneMetadata declares it, \
     VulkanWideIntegerPass builds it), so the row is admitted exactly when the pipeline builds it. */ \
  REQUIRE(POSITIONS, INT64)

// The whole-tensor structural primitives (KernelTemplates.h PERMUTE / PREFIX /
// IOTA) are rejected: one invocation presents one position, so READ, OFFSET and
// BELOW are the statements above, never expanded. Applied to both Vulkan
// tensor tables after SD_VULKAN_TENSOR_TRANSLATIONS, through the one builder
// every per-position lane shares (KernelTemplates.h's
// rejectWholeTensorPositionalOps, ADR-0154) instead of a Vulkan-local copy of
// the same three .reject() calls NVRTC/PTX's JitSimtLane and Triton also
// carried.
#define SD_VULKAN_TENSOR_POSITIONAL_REJECTIONS(TABLE) \
  kernelspec::rejectWholeTensorPositionalOps(TABLE, "strided load", "index arithmetic");

namespace sd {
namespace graph {

// Vulkan's lane traits: one invocation per position or one workgroup per row
// (not whole-space values), folding in the native device-block association.
// SPIR-V Shader's ordinary vector instructions have at most four components.
// This is a primitive type limit, not a launch size or an op-specific tile.
inline constexpr LongType kVulkanContractVectorWidth = 4;

// ── Capability honesty, decided once at the registration ───────────────────
//
// #71a IEEE float-control modes. SPIR-V expresses explicit float control as
// (1) the FPRoundingMode decoration on conversions only, with Rte the
// implicit default for ordinary fp32/f64 arithmetic and RTZ/RTP/RTN
// expressible on a width only when the driver reports the matching
// VkPhysicalDeviceFloatControlsProperties feature (shaderRoundingModeRTE/
// RTZ/RTP/RTN Float16/32/64) and the entry point declares the mode (the
// denorm/signed-zero analogues of those masks are the ones
// VulkanDeviceContext.cpp queries today: VulkanDeviceCaps::
// denormPreserveMask / signedZeroInfNanPreserveMask, declared as
// DenormPreserve / SignedZeroInfNanPreserve execution modes by
// VulkanPipelineCache::mlirToSpirv for the widths the shader uses), and
// (2) the NoContraction decoration, the one per-operation IEEE control
// SPIR-V defines. What the SPIR-V model does NOT offer is a per-arithmetic-
// op rounding selector: RTZ/RTP/RTN arithmetic is not expressible for f32/
// f64 Shader ops, and no decoration pins one FAdd's rounding independently
// of its width's declared execution mode. The lane therefore keeps every IEEE exact-mode op
// expressed where SPIR-V genuinely does:
//   * rint  -> math::RoundEvenOp (RTE, ties-to-even — the native contract),
//              floor/ceil/trunc through GLSL.std.450 Floor/Ceil or the exact
//              trunc expansion (VulkanF64Math.cpp) — these are total
//              functions, not rounding-mode-dependent;
//   * every contraction-sensitive step carries the NoContraction mark
//             (vulkanSeparatelyRoundedLoc -> OpNoContraction), which is the
//             per-op IEEE control SPIR-V actually defines;
//   * fp32/f64 arithmetic keeps RTE semantics (the SPIR-V default and the
//             native --prec-div/--prec-sqrt=RTE default), no host-math
//             fallback exists, and no op needs an RTZ/RTP/RTN arithmetic
//             mode today, so nothing declines on rounding.
// A future row demanding RTZ-contracted arithmetic (fp32::fast-math style)
// would decline here with the named reason below; central DeviceProfile has
// no rounding-mode capability fact (DeviceCapability FP16..MATRIX_UNIT cover
// arithmetic widths only), so admission states the gap in the dispatch's own
// nativeReason rather than a profile bit.
//
// #71b NativeSlotRegion. LaneTableTraits::nativeRegions stays null: the
// central native-region rule (kernelspec::nativeRegionAdmission,
// RowDispatch.cpp) admits a region only on a lane whose registered
// mechanism runs the slot's own native op INSIDE its backend graph, the way
// the ACL lane appends one arm_compute::IFunction to its segment chain
// (AclKernelExprLane.cpp). Vulkan's segment is one command buffer of recorded
// vkCmdDispatch stages lowered from the central RowDispatch program itself;
// it has no backend-graph node form a native declarable op could be appended
// as, and every op it admits is emitted through these tables. The table
// assigns every ExprOp a statement or shared composition (seal() enforces
// it), so a row native CUDA would serve by supply() declines here instead
// with the admission walk's own named reason — the ExprLaneTable legality
// answer (device requirement: "cannot emit <op>: <capability>") or the stage
// admission's refusal — never a silent host-math fallback, and never a
// supply() entry that could not execute as a recorded command (a host-side
// NativeSlotRegion::execute detour would split the segment and lose replay,
// which the contract forbids). Coverage (KernelLaneCoverage.cpp) consequently
// reports COVERAGE_LANE_NATIVE_REGIONS vulkan NONE and answers DECLINE with
// cause NATIVE_SLOT:<op> for a supplied-primitive row, the honest verdict.
//
// #66 RNG paired/search/rejection schedules. RowProgramKind::
// RANDOM_GENERATION is a central family: familyStages/admitFamilyStage/
// emitFamilyStage (RandomStageHooks.h) plan, admit and emit every random
// dispatch through the ONE random_family::Walk driven by
// RandomGenerationContract.h's describers — MAP (one draw per position:
// uniform, bernoulli, exponential), INTEGER_UNIFORM, SCHEDULE (GAUSSIAN/
// LOG_NORMAL's paired Box-Muller draw, TRUNCATED_NORMAL's redraw loop,
// BINOMIAL's trial loop, CHOICE's CDF search loop, POISSON's Knuth/PTRS
// attempt loops, GAMMA's Marsaglia-Tsang attempts), DROPOUT and BIAS_SUM.
// The walk reaches only tokens this lane's tables already emit (OFFSET/
// TAKE/FILL/BROADCAST/SELECT/LOOP/WIDEN/NARROW and the ExprOps
// SD_VULKAN_EXPR_TRANSLATIONS maps, POSITION_WORD included -- with or
// without shaderInt64, through the 32-bit word pair there), so
// admission of a random schedule IS this file's registration: no per-op
// Vulkan kernel exists or may be added. The generator words arrive as the
// central RUNTIME_STATE UINT32[4] operand — VulkanSegmentRecorder stages
// kernelspec::runtimeStateBytes before every replay and advances the bound
// generator with kernelspec::advanceRuntimeState after the successful
// replay (the same transport the token sampler uses), so the Philox stream
// never touches host math. A distribution whose describer reaches a
// primitive these tables reject declines with the walk's own named refusal —
// verbatim central texts, e.g. "device <id> has no 64-bit integer arithmetic
// for INT64 random indices" (Walk::bind, DeviceCapability::INT64) or "a
// random schedule REMAINDER is defined over integral values only" — and the
// op runs native with that reason.
// No hand-copied sibling: every SPIR-V SIMT lane's LaneTableTraits (fold
// order, fma policy, CONTRACT tiling) is one function of its flavor and its
// own proven vector width, kernelspec::spirvLaneTableTraits() (SpirvFlavor.h,
// pure C++ -- no MLIR dependency, matching this header's own contract). A
// future Level Zero lane calls the identical function with its own flavor
// and tile instead of re-deriving the same traits.
inline kernelspec::LaneTableTraits vulkanLaneTableTraits() {
  // ADR-0144/G1: dataDependentExtents true -- extends Triton's scoped
  // cudaEventSynchronize exception to Vulkan's own
  // new host-blocking wait (VulkanReplayHandle::waitForReplayIdle(), reused
  // rather than reimplemented; see graph/vulkan/VulkanGraphBackend.cpp's
  // VulkanCompactionCountReader, wired against
  // VulkanSegmentRecorder::compactionTotalScratchForSlot()).
  return kernelspec::spirvLaneTableTraits(kernelspec::SpirvFlavor::SHADER, kVulkanContractVectorWidth,
                                          /*dataDependentExtents=*/true,
                                          /*bindsRangeShapeTable=*/true);
}

template <typename Lane>
void vulkanTensorTypeCoverage(kernelspec::TensorLaneTable<Lane>& table) {
  // Storage is widened by the shared template before dot. Integer, DOUBLE
  // and quantized contractions keep their central ordered expansion.
  table.covers(kernelspec::TensorOp::CONTRACT, {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32});
  // vulkanTensorContract dots two f32 tiles (spirv.Dot) and returns the f32
  // sum: each covered storage widened to an f32 accumulator, nothing else.
  // Every operand is read exactly (ContractInputPrecision::EXACT): a widened
  // HALF/BF16 is exact in f32, so no rounded-reading tuple is registered.
  table.contracts(kernelspec::denseContractSignatures({DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32},
                                                      {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32},
                                                      {DataType::FLOAT32}));
  // spirv.Dot is one invocation's inner product of its own two K-vectors.
  table.contractGeometry(kernelspec::ContractGeometry::POSITION_VECTORS);
  // vulkanTensorWhen branches each invocation on its own condition for a
  // PER_LANE WHEN (an scf.if lowered to OpSelectionMerge/OpBranchConditional,
  // simtPerLaneCondition), and its region admits no barrier.
  table.predicates({kernelspec::PredicateScope::PER_LANE});
}

// The type state every Vulkan admission predicate reads, bound by the one
// bindTypes decision, is kernelspec::SpirvLaneTypeState
// (graph/kernelspec/SpirvLaneTypeState.h) -- moved there (ADR-0141/0154
// lane-sharing cleanup) so BOTH this admission lane and the MLIR emission
// lane (kernelspec::SpirvExprLane, graph/kernelspec/SpirvExprLane.h, which
// derives its mlir types from this same state via syncTypes) bind the
// identical pure-C++ state instead of a hand-copied sibling. No alias is
// kept here; every reference below uses the shared name directly.

// A node's annotated precision applies to its operands AND result: a node
// with a computeType computes in that type. The one rule both lanes scope a
// node by. Moved to kernelspec::SpirvNodeTypes
// (graph/kernelspec/SpirvLaneTypeState.h, ADR-0141/0154/0160 lane-sharing
// cleanup): graph/kernelspec/SpirvSimtLane.h's (non-template) SpirvNodeScope
// needs this type and its of/apply helpers declared inside the kernelspec
// layer it lives in, not reachable through a graph/vulkan include. No second
// definition here -- these are thin Vulkan-named aliases over the shared
// kernelspec:: functions, kept so the admission predicates below (and any
// other pre-existing Vulkan-named caller) need no rename.
using VulkanNodeTypes = kernelspec::SpirvNodeTypes;
inline VulkanNodeTypes vulkanNodeTypesOf(const kernelspec::SpirvLaneTypeState& state) {
  return kernelspec::spirvNodeTypesOf(state);
}
inline void vulkanApplyNodeTypes(kernelspec::SpirvLaneTypeState& state, const VulkanNodeTypes& types) {
  kernelspec::spirvApplyNodeTypes(state, types);
}
inline VulkanNodeTypes vulkanScopedNodeTypes(const kernelspec::SpirvLaneTypeState& state, const kernelspec::ExprNode& node) {
  return kernelspec::spirvScopedNodeTypes(state, node);
}

// ── ADD/SUB with fma contraction (FmaSumContraction.h) ───────────────────────
//
// Vulkan's driver has no DAGCombiner-style contraction decision to reproduce
// (every body op is NoContraction-tagged). The shared policy is SEPARATE, the
// arithmetic of every artifact's native code (-ffp-contract=off host code,
// nvcc --fmad=false kernels), so no ADD/SUB site contracts: only an explicit
// ExprOp::FMA becomes one GLFma. compute is F32 or F64 here: narrower formats
// live in storage, not compute.
inline kernelspec::FmaSumWalkPolicy vulkanFmaPolicy(const kernelspec::SpirvLaneTypeState& state) {
  // Vulkan's native eager and compiled routes share this explicit GLFma
  // policy; driver contraction is disabled. The policy itself is declared
  // once, backend-neutrally, in kernelspec::spirvFmaPolicy
  // (FmaSumContraction.h) -- the same constant vulkanLaneTableTraits()'s
  // fmaPolicy field carries (spirvLaneTableTraits() sets
  // NativeFmaPolicy::SEPARATE identically for every SpirvFlavor)
  // -- not re-derived here, and not depended on by SpirvExprLane.h's kexprSum
  // (which calls kernelspec::spirvFmaPolicy directly, so it needs no
  // Vulkan-namespace symbol in scope).
  auto policy = kernelspec::spirvFmaPolicy(state.computeFloatBits, state.storageFloatBits, state.graph);
  // Both SPIR-V flavors must honor a re-registration's admission traits.
  if (const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits())
    policy.nativeArithmetic = registered->fmaPolicy;
  return policy;
}

// ── Admission predicates, shared by both table expansions ───────────────────
// Each reads the lane's type state through simtInner(), which both
// VulkanSimtLane and VulkanMetadataLane expose (kernelspec::SimtLane).

template <typename Lane>
kernelspec::RouteVerdict vulkanAdmitSumFma(const Lane& lane, const kernelspec::ExprNode& node) {
  const kernelspec::SpirvLaneTypeState& state = lane.simtInner();
  if (state.integral || node.noContraction) return kernelspec::RouteVerdict();
  // vulkanFmaPolicy reads the compute width; a lane bound to no float compute
  // type cannot state it.
  if (state.computeFloatBits == 0)
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                             "the lane binds no float compute type for the ADD/SUB contraction decision");
  return kernelspec::admitFmaSum(state.graph, node, vulkanFmaPolicy(state));
}

template <typename Lane>
kernelspec::RouteVerdict vulkanAdmitStorageRound(const Lane& lane, const kernelspec::ExprNode&) {
  const kernelspec::SpirvLaneTypeState& state = lane.simtInner();
  if (state.integral || state.storageFloatBits != 0 ||
      state.boundStorage == sd::DataType::FLOAT8 || state.boundStorage == sd::DataType::FLOAT8_E5M2)
    return kernelspec::RouteVerdict();
  return "the output storage is not a float format";
}

// Per-node precision applies to operands AND result. Storage rounding remains
// an independent conversion to the storage type, even in a DOUBLE scope.
//
// A DOUBLE node is admitted on every device: with shaderFloat64 it is f64 arithmetic, without it
// VulkanPipelineCache inserts VulkanSoftFloat64Pass (VulkanSoftFloat64.cpp), which computes the same
// binary64 results exactly on integer words (ADR-0178 Phase 4a: every lane accepts every dtype the native
// op admits and computes it exactly; it never declines or narrows).
template <typename Lane>
kernelspec::RouteVerdict vulkanAdmitNodePolicy(const Lane& lane, const kernelspec::ExprNode& node,
                                               typename kernelspec::ExprLaneTable<Lane>::Admission admission) {
  kernelspec::SpirvLaneTypeState& state = lane.simtInner();
  const VulkanNodeTypes outer = vulkanNodeTypesOf(state);
  vulkanApplyNodeTypes(state, vulkanScopedNodeTypes(state, node));
  const kernelspec::RouteVerdict why = admission ? admission(lane, node) : kernelspec::RouteVerdict();
  vulkanApplyNodeTypes(state, outer);
  return why;
}

// ── The admission lane ──────────────────────────────────────────────────────
// An admission-only value domain, never an IR domain: a register is a tag and
// an index is that tag, exactly the relation SpirvSimtLane's mlir::Value
// register and index have (Value = SimtValue<Reg>, Index = Reg), so every
// type-level admission rule (LaneWholeSpace, Value vs Index) answers alike.
// VulkanOpLowerings.cpp static_asserts that agreement against the MLIR lane.
// Flavor-independent: no field or method here reads SpirvFlavor, so one
// definition serves every flavor (SHADER and KERNEL alike) -- only
// SpirvMetadataLane below (its probeEmission delegation target) needs the
// Flavor template parameter.
struct VulkanMetadataRegister {};

struct VulkanMetadataScalar : kernelspec::SpirvLaneTypeState {
  using Value = VulkanMetadataRegister;
  void bind(std::vector<Value> values) { inputTotal = static_cast<int>(values.size()); }

  // The bit-pattern predicate primitives (KernelExprEmitter.h's
  // LaneBitPredicates) in the admission tag domain. The emission lane's
  // scalar state offers them in every build that emits, so central admission
  // (laneComparesOnBits -> floatEnvironmentNodeRejection) must answer the
  // same for the registered tables: a device whose comparisons flush admits
  // float CMP_* / TRUTH, which emission decides on bit patterns
  // (emitPredicateOnBits). Like the metadata statements, these adapters fail
  // closed: an admission walk never emits.
  VulkanMetadataRegister exprConversionLane() {
    THROW_EXCEPTION("Vulkan admission metadata has no conversion lane; the MLIR emission lane emits");
    return {};
  }
  sd::DataType exprValueType(const Value&) const {
    THROW_EXCEPTION("Vulkan admission metadata holds no typed value; the MLIR emission lane emits");
    return sd::DataType::UNKNOWN;
  }
  static Value exprConversionValue(const Value&) {
    THROW_EXCEPTION("Vulkan admission metadata holds no conversion value; the MLIR emission lane emits");
    return {};
  }
};

// Templated on Flavor ONLY so probeEmission (below, HAVE_MLIR-gated) can
// delegate to the correct flavor's real emission lane
// (kernelspec::spirvKernelLaneFor<Flavor>(), graph/kernelspec/SpirvSimtLane.h)
// -- never through its own body, which reads no SpirvFlavor at all.
// `VulkanMetadataLane` (below) is the SHADER instantiation Vulkan has always
// used; a Level Zero build instantiates `SpirvMetadataLane<KERNEL>` the same
// way LevelZeroOpLowerings.cpp instantiates
// `kernelspec::SpirvSimtLane<KERNEL>`.
template <kernelspec::SpirvFlavor Flavor>
class SpirvMetadataLane : public kernelspec::SimtLane<VulkanMetadataScalar> {
 public:
  using Index = VulkanMetadataRegister;
  static constexpr bool mutableTensorArguments = true;
  // Admission mirror of kernelspec::SpirvSimtLane<Flavor>::kFoldsChunksInProgram
  // (graph/kernelspec/SpirvSimtLane.h, the emitting lane's declaration): the
  // emitter realizes a chunked order (ReduceOrder::chunks > 1) as an
  // in-program sequence inside one workgroup per row, and the registered
  // tables answer admission on THIS type, so every chunk-capability check
  // (kernel_templates::LaneChunkedFold) must say the same. The static_asserts
  // after VulkanMetadataLane below keep the two declarations from drifting.
  static constexpr bool kFoldsChunksInProgram = true;
  SpirvMetadataLane() : kernelspec::SimtLane<VulkanMetadataScalar>(VulkanMetadataScalar{}) {}
  std::string bindTypes(const kernelspec::LaneTypes& types) { return simtInner().bindTypes(types); }
#if defined(HAVE_MLIR) && HAVE_MLIR
  // ADR-0141 (EmissionProbe.h): each flavor's kEngine* registers THIS
  // type (ensureVulkanKernelLaneMetadata / ensureLevelZeroKernelLaneMetadata), so
  // HasProbeEmission<Lane> is evaluated against it, never the emission lane.
  // It holds no builder or module, so a build carrying the MLIR compiler
  // delegates to the emission lane's own real probeEmission against
  // kernelspec::spirvKernelLaneFor<Flavor>() -- the way CpuMetadataLane
  // delegates to CpuExprLane. A precompiled-only build cannot emit and
  // declares no probe.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<SpirvMetadataLane>& tables,
                                        const kernelspec::RowDispatch& dispatch) {
    (void)tables;
    kernelspec::SpirvSimtLane<Flavor> emission;
    return emission.probeEmission(kernelspec::spirvKernelLaneFor<Flavor>(), dispatch);
  }
#endif
  // The same representation bridge in the admission tag domain. No IR or
  // per-op scheduling is performed by these exact wrap/unwrap operations.
  Value valueFromIndex(const Index& index) { return Value{index, 1, 1, 1, false}; }
  Index indexFromValue(const Value& value) {
    if (value.width != 1) THROW_EXCEPTION("Vulkan metadata index bridge requires scalar values");
    return value.reg;
  }
  // Admission mirror of kernelspec::SpirvSimtLane<Flavor>::loadOutputTensor
  // (graph/kernelspec/SpirvSimtLane.h, the emitting lane's declaration): that
  // lane reads back an output this kernel already wrote, so
  // LaneTableTraits::outputReadBack (KernelLane::derivedTraits =
  // HasOutputRead<Lane>) must be true on the registered tables too, or
  // dispatchStages' one read of it (RowDispatchStages.cpp, a staged part that
  // reads a sibling node's real output) declines on vulkan and levelzero a
  // program the emitter builds. Fails closed like the statement adapters: every
  // call site (DispatchIO::readRealOutputOperand / readOutput, CarriedStageHooks'
  // loadOutput) is an emission-time read, never reached by an admission walk.
  Value loadOutputTensor(int, const std::vector<Index>&) {
    THROW_EXCEPTION("Vulkan admission metadata cannot read back an output; the MLIR emission lane emits");
    return {};
  }
  // Admission mirror of kernelspec::SpirvSimtLane<Flavor>::retypeScratch: LaneTableTraits::retypesScratchStorage
  // (KernelLane::derivedTraits = HasScratchRetype<Lane>) must hold on the registered tables too, or dispatchStages
  // declines on vulkan and levelzero a staged program with a scratch storage-view edge the emitter builds
  // (stagedScratchRetypeRejection, RowDispatch.h). Fails closed: DispatchIO::retypeScratchEdge is an emission-time
  // call, never reached by an admission walk.
  Value retypeScratch(const Value&, DataType) {
    THROW_EXCEPTION("Vulkan admission metadata cannot retype a scratch value; the MLIR emission lane emits");
    return {};
  }
  // Admission mirror of kernelspec::SpirvSimtLane<Flavor>::storeTensorSlice (HasStoreTensorSlice, RowDispatchTemplates.h).
  void storeTensorSlice(int, const std::vector<Index>&, int, const Value&, const Value&) {
    THROW_EXCEPTION("Vulkan admission metadata cannot emit a slice store; the MLIR emission lane emits");
  }
  // Admission mirror of kernelspec::SpirvSimtLane<Flavor>::recordKernelStatus (LaneKernelStatus, KernelLaneTables.h):
  // SHADER implements recordKernelStatus; KERNEL does not yet (SpirvSimtLane.h:805-808).
  template <kernelspec::SpirvFlavor F = Flavor,
            std::enable_if_t<F == kernelspec::SpirvFlavor::SHADER, int> = 0>
  void recordKernelStatus(const Value&, int32_t, const Value&, const Value&) {
    THROW_EXCEPTION("Vulkan admission metadata cannot emit a kernel status claim; the MLIR emission lane emits");
  }
};

// Vulkan's own SHADER instantiation -- the type `VulkanOpLowerings.cpp` has
// always used, unchanged in name and behavior.
using VulkanMetadataLane = SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>;

#if defined(HAVE_MLIR) && HAVE_MLIR
// Drift check at compile time (admission == build, ADR-0141): the registered
// tables answer on SpirvMetadataLane<Flavor> and the compiler emits on
// kernelspec::SpirvSimtLane<Flavor>; both are complete here (SpirvSimtLane.h is
// MLIR-only and included above under the same condition), so the two types'
// answer to "can this lane fold a chunked order" must be equal for both
// flavors. This header is included by every translation unit that registers
// these tables (VulkanOpLowerings.cpp, LevelZeroOpLowerings.cpp) and by the
// Vulkan backend files, so every build that carries the MLIR emitter checks
// both flavors; a build without MLIR has no emitting lane to compare with.
static_assert(kernelspec::kernel_templates::LaneChunkedFold<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::value ==
                  kernelspec::kernel_templates::LaneChunkedFold<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::value,
              "SpirvMetadataLane<SHADER> (registered Vulkan admission lane) and SpirvSimtLane<SHADER> (emitting lane) "
              "disagree on LaneChunkedFold; mirror SpirvSimtLane's kFoldsChunksInProgram / parallelChunks.");
static_assert(kernelspec::kernel_templates::LaneChunkedFold<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::value ==
                  kernelspec::kernel_templates::LaneChunkedFold<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::value,
              "SpirvMetadataLane<KERNEL> (registered Level Zero admission lane) and SpirvSimtLane<KERNEL> (emitting "
              "lane) disagree on LaneChunkedFold; mirror SpirvSimtLane's kFoldsChunksInProgram / parallelChunks.");
// The output read-back capability (kernelspec::HasOutputRead, KernelTemplates.h),
// for both flavors: the registered tables' outputReadBack derives from the
// admission lane's type, the emitter reads back through SpirvSimtLane's own
// loadOutputTensor.
static_assert(kernelspec::HasOutputRead<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::value ==
                  kernelspec::HasOutputRead<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::value,
              "SpirvMetadataLane<SHADER> (registered Vulkan admission lane) and SpirvSimtLane<SHADER> (emitting lane) "
              "disagree on HasOutputRead; mirror SpirvSimtLane's loadOutputTensor.");
static_assert(kernelspec::HasOutputRead<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::value ==
                  kernelspec::HasOutputRead<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::value,
              "SpirvMetadataLane<KERNEL> (registered Level Zero admission lane) and SpirvSimtLane<KERNEL> (emitting "
              "lane) disagree on HasOutputRead; mirror SpirvSimtLane's loadOutputTensor.");
// The scratch storage retype (kernelspec::HasScratchRetype, KernelLaneTables.h), for both flavors: the registered
// tables' retypesScratchStorage derives from the admission lane's type, the emitter reinterprets through
// SpirvSimtLane's own retypeScratch.
static_assert(kernelspec::HasScratchRetype<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::value ==
                  kernelspec::HasScratchRetype<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::value,
              "SpirvMetadataLane<SHADER> (registered Vulkan admission lane) and SpirvSimtLane<SHADER> (emitting lane) "
              "disagree on HasScratchRetype; mirror SpirvSimtLane's retypeScratch.");
static_assert(kernelspec::HasScratchRetype<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::value ==
                  kernelspec::HasScratchRetype<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::value,
              "SpirvMetadataLane<KERNEL> (registered Level Zero admission lane) and SpirvSimtLane<KERNEL> (emitting "
              "lane) disagree on HasScratchRetype; mirror SpirvSimtLane's retypeScratch.");
// The slice-granular output store (kernelspec::HasStoreTensorSlice, RowDispatchTemplates.h), for both flavors:
// admission and emission must agree on whether RowGraph loop STORE_AT slice stores are supported.
static_assert(kernelspec::HasStoreTensorSlice<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::value ==
                  kernelspec::HasStoreTensorSlice<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::value,
              "SpirvMetadataLane<SHADER> (registered Vulkan admission lane) and SpirvSimtLane<SHADER> (emitting lane) "
              "disagree on HasStoreTensorSlice; mirror SpirvSimtLane's storeTensorSlice.");
static_assert(kernelspec::HasStoreTensorSlice<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::value ==
                  kernelspec::HasStoreTensorSlice<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::value,
              "SpirvMetadataLane<KERNEL> (registered Level Zero admission lane) and SpirvSimtLane<KERNEL> (emitting "
              "lane) disagree on HasStoreTensorSlice; mirror SpirvSimtLane's storeTensorSlice.");
// The remaining detected facts VulkanOpLowerings.cpp / LevelZeroOpLowerings.cpp do
// not already pair (they assert whole-space, Value-vs-Index, the index bridge,
// the mapped program call, the bit-pattern predicates and the probe). Both lanes
// answer alike today; the asserts keep the next lane edit from splitting them.
// LaneInputWrite is a composite on purpose: the twin declares
// mutableTensorArguments, the emitter has storeInputTensor + loadOutputTensor.
static_assert(kernelspec::LaneInputWrite<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::available ==
                  kernelspec::LaneInputWrite<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::available,
              "SpirvMetadataLane<SHADER> and SpirvSimtLane<SHADER> disagree on LaneInputWrite");
static_assert(kernelspec::LaneInputWrite<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::available ==
                  kernelspec::LaneInputWrite<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::available,
              "SpirvMetadataLane<KERNEL> and SpirvSimtLane<KERNEL> disagree on LaneInputWrite");
static_assert(kernelspec::LaneKernelStatus<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::available ==
                  kernelspec::LaneKernelStatus<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::available,
              "SpirvMetadataLane<SHADER> and SpirvSimtLane<SHADER> disagree on LaneKernelStatus");
static_assert(kernelspec::LaneKernelStatus<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::available ==
                  kernelspec::LaneKernelStatus<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::available,
              "SpirvMetadataLane<KERNEL> and SpirvSimtLane<KERNEL> disagree on LaneKernelStatus");
static_assert(kernelspec::LaneAccumulator<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::reported ==
                  kernelspec::LaneAccumulator<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::reported,
              "SpirvMetadataLane<SHADER> and SpirvSimtLane<SHADER> disagree on LaneAccumulator (accumulatorType)");
static_assert(kernelspec::LaneAccumulator<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::reported ==
                  kernelspec::LaneAccumulator<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::reported,
              "SpirvMetadataLane<KERNEL> and SpirvSimtLane<KERNEL> disagree on LaneAccumulator (accumulatorType)");
static_assert(kernelspec::kernel_templates::LaneExpandsOrderedReduce<SpirvMetadataLane<kernelspec::SpirvFlavor::SHADER>>::value ==
                  kernelspec::kernel_templates::LaneExpandsOrderedReduce<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::SHADER>>::value,
              "SpirvMetadataLane<SHADER> and SpirvSimtLane<SHADER> disagree on kExpandsOrderedReduce");
static_assert(kernelspec::kernel_templates::LaneExpandsOrderedReduce<SpirvMetadataLane<kernelspec::SpirvFlavor::KERNEL>>::value ==
                  kernelspec::kernel_templates::LaneExpandsOrderedReduce<kernelspec::SpirvSimtLane<kernelspec::SpirvFlavor::KERNEL>>::value,
              "SpirvMetadataLane<KERNEL> and SpirvSimtLane<KERNEL> disagree on kExpandsOrderedReduce");
#endif

// Registers Vulkan's admission tables for kernelspec::kEngineVulkan (once;
// later calls are no-ops). Every Vulkan build registers them, whether or not
// it carries the MLIR compiler; it claims no device or compiler.
void ensureVulkanKernelLaneMetadata();

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN || HAVE_LEVELZERO
#endif  // LIBND4J_VULKAN_LANE_METADATA_H
