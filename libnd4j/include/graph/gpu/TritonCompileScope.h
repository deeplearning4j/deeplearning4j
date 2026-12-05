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
// TritonCompileScope: the Triton lane's "should compile" policy, kept
// deliberately separate from "can compile" (lane admission --
// tritonRangeRejection / kernelspec::admitRangeOnRegisteredLane,
// TritonKernelExprLane.cpp). Re-expresses graph/gpu/SectionTypeConfig.h's
// shouldStayNativeOrdered() (ADR-0136 C.7/B.6b), which this in-flight
// lowering migration dropped along with its one call site
// (TritonGraphBackend_compile.cu) when admission moved to
// TritonSegmentPlanner.h/kernelspec::dispatchSlot, over the live
// kernelspec::KernelCategory classifier instead of the retired
// KernelSectionType -- KernelSectionType and SectionTypeConfig.h no longer
// exist anywhere in the tree, so this is a re-expression, not a restoration.
//
// Default scope is ELEMENTWISE+IDENTITY-like only
// (kernelspec::isPerElementCategory), widened only by explicit
// TritonConfig::compileAll()/includeTypes() (Environment::tritonCompileAll()/
// tritonIncludeTypes()) -- a measured performance decision (ADR-0136:
// widening to decode MATMUL cost 9.5%). SHAPE_MANIPULATION/CONSTANT_GENERATION,
// plus a DATA_MOVEMENT row whose layoutExpansion is a real shape remap rather
// than the CONCAT/STACK/SPLIT/UNSTACK/SPLIT_V/TILE/REPEAT family, stay
// native-ordered independent of compileAll unless explicitly included.
// MATMUL follows the same default-scope rule with graph capture on or off: a
// Triton MATMUL's replay refreshes the one indirect arg table every Triton stage
// kernel uses, so capture is no reason to keep an opted-in MATMUL native
// (ADR-0141 retired the unevidenced capture carve-out).
//
// Three layers, one policy:
//   * tritonCompileScopeRejection(row[, policy]) -- the pure category rule.
//     Needs no slot, so the Triton lane declares it, for a KernelSpec row in
//     the abstract under tritonDefaultScopePolicy(), as the registered
//     LaneTableTraits::defaultCompileScope (TritonKernelExprLane.cpp), which
//     the ADR-0141 coverage census (KernelLaneCoverage.cpp) reads from the
//     registered traits like every other lane fact.
//   * tritonCompileScopeRejection(slot, row, policy, ...) -- the same rule plus
//     the two per-slot facts only a live slot has: a legacy-ABI matmul whose
//     iArgs request a non-default arithmetic mode (no cuBLAS fallback exists,
//     so it is never scoped out) and an ADR-0167 pin or Triton-first preference
//     (tritonSlotLiftedByRoutingPolicy).
//   * tritonDemoteShapeControlRuns -- the small-integer shape-control
//     heuristic, which is a property of RUNS of slots and live array
//     metadata, so it runs once over the whole admitted range.
// All three are shared by both Triton targets through the one call site
// (TritonSegmentPlanner.cpp's dispatchAndAdmitSlots, reached by both
// TritonGraphBackend_compile.cu and TritonCpuGraphBackend.cpp), so a row's
// "will this actually compile by default" answer never drifts between the
// planner and the census -- the single-source-of-truth gap ADR-0141's
// worklog already flagged for the retired file.
//
// There is deliberately NO per-op exclusion list here. The retired
// TritonConfig::excludeOps()/isExcludedOp() knob (ND4J_TRITON_EXCLUDE_OPS,
// nd4j.triton.excludeOps) was removed from TritonConfig, Environment (C++ and
// Java), ND4JSystemProperties, BenchmarkConfig and the platform tests in the
// same working-tree sweep; ADR-0167's nd4j.dsp.opBackendPriority rule
// `declarable/<op>=native` is its replacement and is enforced upstream of this
// file -- applyGraphLaneRoutingPolicy() never offers a Triton backend to a slot
// whose rule omits it. The rule key is the op's census identity, so a legacy-family op
// (scalar / pairwise / transform / ...) is excludable too:
// `legacy/<FAMILY>/<opNumber>=native`. See ADR-0136 C.7 for the semantics table.

#ifndef LIBND4J_GRAPH_GPU_TRITONCOMPILESCOPE_H
#define LIBND4J_GRAPH_GPU_TRITONCOMPILESCOPE_H

#include <config.h>

// Whether TritonCompileScope.cpp is part of this artifact. Mirrors the source
// admission in cmake/MainBuildFlow.cmake exactly: graph/gpu/*.cpp is dropped
// from a Vulkan artifact wholesale, from a host artifact unless triton-cpu is
// built (the `_triton_cpu_neutral_names` allowlist, which lists this file),
// and kept for CUDA / Level Zero Triton builds. A translation unit that
// declares this policy and may be built into an artifact without this file
// (TritonKernelExprLane.cpp's lane traits) keys that declaration on THIS macro,
// never on HAVE_TRITON alone -- HAVE_TRITON can be on in an artifact that does
// not link this file.
#if HAVE_TRITON && !defined(SD_VULKAN) && (HAVE_TRITON_CPU || defined(SD_CUDA) || defined(SD_LEVEL_ZERO))
#define SD_HAS_TRITON_COMPILE_SCOPE 1
#else
#define SD_HAS_TRITON_COMPILE_SCOPE 0
#endif

#if SD_HAS_TRITON_COMPILE_SCOPE

#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

// The two knobs the category rule reads, captured once so a caller sweeping
// many rows/slots parses tritonIncludeTypes() once and the census can ask the
// DEFAULT policy without depending on the process's live configuration.
struct TritonScopePolicy {
  bool compileAll = false;                                           // Environment::tritonCompileAll()
  std::unordered_set<kernelspec::KernelCategory> includedTypes;      // parseTritonIncludeTypes(tritonIncludeTypes())
};

// The process's live Triton scope configuration (Environment).
TritonScopePolicy tritonLiveScopePolicy();

// What Triton compiles when nothing was asked for: compileAll off, no include
// types. The census reports against this -- deterministic,
// independent of the process's configuration, and therefore safe to memoize.
TritonScopePolicy tritonDefaultScopePolicy();

// Empty: `row`'s category is in Triton's compile scope under `policy`.
// Non-empty: why it must stay native-ordered regardless of what the lane's own
// admission tables (tritonRangeRejection / kernelspec::admitRangeOnRegisteredLane)
// already said. `row` is a KernelSpec (kernelspec::RowDispatch::row); a null row
// (no central row matched) answers "" -- there is no category to scope, and the
// lane's own admission already has the authoritative answer for that case.
// `liftedByRoutingPolicy` lifts the default-scope floor for a slot an ADR-0167 rule pins to
// a graph backend or lists a graph backend ahead of `native` for.
std::string tritonCompileScopeRejection(const kernelspec::KernelSpec* row, const TritonScopePolicy& policy,
                                        bool liftedByRoutingPolicy = false);

// The same under the live Environment policy, with no slot (census callers who
// really want the process's configuration rather than the default).
std::string tritonCompileScopeRejection(const kernelspec::KernelSpec* row);

// A slot the production planner asks about. Adds the two per-slot facts the
// row-only form cannot see (see the header comment); forwards to the row form.
// `outputSlots`/`totalOutputSlots` resolve the slot's representative dtype for
// its ADR-0167 rule lookup.
std::string tritonCompileScopeRejection(const NativeSlot& slot, const kernelspec::KernelSpec* row,
                                        const TritonScopePolicy& policy, NDArray* const* outputSlots,
                                        int totalOutputSlots);

// Every TritonConfig::includeTypes() token, resolved through the central
// category vocabulary (kernelspec::resolveKernelCategoryToken,
// KernelCategoryTokens.h) -- this lane keeps no token table of its own: every
// current kernelspec::kernelCategoryName(), plus the pre-ADR-0141
// fine-grained KernelSectionType names real configs still write
// (TestSmolDoclingOptimizedPipeline.java, TestDspConfigurationMatrix.java) --
// GATHER, GATHER_ND, CONCAT, SPLIT, SPLIT_V, STACK, TILE, STRIDED_SLICE,
// SCATTER_ND, SCATTER_ND_UPDATE all resolve to kernelspec::KernelCategory::
// DATA_MOVEMENT; CONST_GEN to CONSTANT_GENERATION; SHAPE_MANIP to
// SHAPE_MANIPULATION; ATTENTION to FUSED_ATTENTION. An unrecognized token is
// silently dropped (DSP_DIAG(COMPILE) logs it), exactly as the retired
// TritonGraphBackend_compile.cu parser already did.
std::unordered_set<kernelspec::KernelCategory> parseTritonIncludeTypes(const std::string& csv);

// Whether (category, layoutExpansion, sourceCoordKind) is native-ordered
// independent of compileAll, the way SHAPE_MANIPULATION/CONSTANT_GENERATION
// always were. A DATA_MOVEMENT row whose layoutExpansion names a real
// permute/transpose/reshape/broadcast/slice/reverse/roll/pad/band-mask/
// window remap is shape-manipulation in every sense this floor cares about,
// even though ADR-0141 files it under DATA_MOVEMENT rather than
// SHAPE_MANIPULATION (KernelSpec.h's LayoutExpansion comment; ADR-0141's own
// planned rowIsStaticallyTritonNativeOrdered drew the same line). The
// CONCAT/STACK/SPLIT/UNSTACK/SPLIT_V/TILE/REPEAT family stays merely "not
// compiled by default" -- liftable by compileAll alone, matching HEAD's
// GATHER/CONCAT/SPLIT/.../SCATTER_ND_UPDATE bucket.
// SourceCoordKind::INDIRECT (gather/scatter by index operand) is excluded on
// purpose: its real section depends on live-shape affordability this static
// function never sees.
bool tritonCategoryAlwaysNativeOrdered(kernelspec::KernelCategory category, kernelspec::LayoutExpansion layoutExpansion,
                                       kernelspec::SourceCoordKind sourceCoordKind);

// ADR-0167 Level 2: whether `slot`'s nd4j.dsp.opBackendPriority rule asks for a
// graph backend over native -- a rule matched (op identity, dtype, artifact
// device) and at least one non-`native` choice is listed ahead of the first
// `native` (graphLaneRoutingPin().prefers, which every pin also satisfies;
// RoutingPolicySegmentHelpers.h, the one place the (identity key, dtypeToken,
// device) triple is derived). The author's explicit preference outranks the
// default-scope floor exactly as an explicit tritonIncludeTypes entry does, so
// the floor defers to it, for both forms:
//   * a PIN (no `native` listed): native is forbidden, and demoting the slot to
//     native here would make the plan fail closed (graphLaneRoutingSegmentFailure);
//   * an ordered preference (`triton,native`): native stays a legitimate later
//     choice, so a Triton decline is NOT an error -- the lift only removes the
//     default floor's veto, it does not make Triton mandatory.
// Candidate filtering (applyGraphLaneRoutingPolicy) offers a slot only to
// backends its rule lists ahead of `native`, so a slot that reaches a Triton
// planner under either form is one the rule lists; the scope layer does not
// re-check the backend name. `native,triton` (native first) prefers nothing.
// `outputSlots` supplies the representative dtype when the slot has no cached
// output shape yet. False (one lock-free atomic load) when no rule is set.
bool tritonSlotLiftedByRoutingPolicy(const NativeSlot& slot, NDArray* const* outputSlots, int totalOutputSlots);

// The small-integer shape-control heuristic (HEAD:
// TritonGraphBackend_compile.cu's sectionLooksLikeShapeControl /
// slotLooksLikeShapeControl): bookkeeping ops (position ids, axis scalars,
// shape arithmetic) whose operands and results are all tiny integral/BOOL
// arrays are cheaper to run natively than to compile. Applied to each maximal
// run of consecutive slots in [first, last] that are still admitted
// (`rejections[at]` empty) and share one KernelCategory -- the re-expression of
// a HEAD "section", which was a run of one section type. A run is demoted (its
// `rejections` entries set) only when EVERY slot in it looks like shape
// control, its category is not explicitly listed in `policy.includedTypes`
// (an explicit include must not be overridden by a heuristic -- LLM decode's
// legitimate length-1 int64 GATHERs trip it), no slot is lifted by routing
// policy (tritonSlotLiftedByRoutingPolicy), and no slot requests non-default
// matmul arithmetic. `dispatches` and `rejections` are indexed by slot - first.
// The array predicate is the one shared bounded predicate
// (ops/declarable/SmallIntegralControl.h isSmallIntegralControlBounded -- the
// same dtype set OpDescriptor::isSmallIntegralControl, SameDiff's shape-cache
// predicate, applies) called with HEAD's bound: length 0..64 (empty arrays
// count) and rank <= 8, not OpDescriptor's 1..32. See TritonCompileScope.cpp
// kHeadShapeControlMaxLength. Traits come from dsp::resolveSlotTraits.
void tritonDemoteShapeControlRuns(const TritonScopePolicy& policy, NativeSlot* slots, int first, int last,
                                  const std::vector<kernelspec::RowDispatch>& dispatches,
                                  std::vector<std::string>& rejections, NDArray** outputSlots, int totalOutputSlots,
                                  NDArray** externalInputs, int numExternalInputs);

}  // namespace graph
}  // namespace sd

#endif  // SD_HAS_TRITON_COMPILE_SCOPE
#endif  // LIBND4J_GRAPH_GPU_TRITONCOMPILESCOPE_H
