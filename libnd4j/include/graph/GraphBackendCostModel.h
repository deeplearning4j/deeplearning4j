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

#ifndef LIBND4J_GRAPH_BACKEND_COST_MODEL_H
#define LIBND4J_GRAPH_BACKEND_COST_MODEL_H

#include <graph/GraphBackend.h>

#include <vector>

namespace sd {
namespace graph {

/**
 * Single source of truth for the two decisions that used to live as literal
 * constants duplicated across individual GraphBackend implementations:
 *
 *   1. The per-backend "is this segment big enough to be worth a compiler
 *      lane instead of native execution" profitability floor
 *      (see ADR-0142). This does NOT replace capability admission
 *      (canResolveSegment's mappability checks stay on each backend, per
 *      the "op traits via addTraits(), backend catalogs do not replace
 *      op-local traits" rule) -- it only centralizes the "is it big enough
 *      to be worth it" threshold so every backend answers the same
 *      question the same way instead of re-deriving it ad hoc.
 *
 *   2. The GEM_AUTO candidate ranking used once multiple backends have all
 *      honestly admitted (canResolveSegment/isResolvable returned true for)
 *      the same segment. Honest admission is enforced by each backend's own
 *      canResolveSegment plus the existing KernelSpecLaneRowParityTest /
 *      MlirCpu*ParityTest suites (a lane that cannot produce native-parity
 *      results for a (row, dtype) must not admit it) -- this cost model
 *      never second-guesses admission and never gates it behind a separate
 *      parity manifest. It only orders backends that already, honestly,
 *      said yes.
 *
 * Implementations live in GraphBackendCostModel.cpp, not inline here, on
 * purpose: Stage 2 replaces rankForAuto()'s body with real per-segment
 * scoring, and that must stay a .cpp-only ccache-cheap change rather than a
 * header change that invalidates every translation unit that includes this
 * file (see AGENTS.md header discipline).
 *
 * Stage 1 (current): clearsProfitabilityFloor() is a pure refactor of the
 * literal segment-size floor a prior MlirCpuGraphBackend::canFuseSegment/
 * canResolveSegment override used to apply -- same inputs, same decision,
 * one definition instead of two copies. MlirCpuGraphBackend declares neither
 * override today (GraphBackend.h's defaults route a lane-backed backend's
 * canFuseSegment/canResolveSegment through laneSegmentRejection instead), so
 * this function currently has no live caller; it stays as Stage-1 scaffolding
 * for the day a backend reintroduces a segment-size floor, rather than
 * re-deriving the same two-copy literal again. rankForAuto() is an
 * intentional no-op placeholder: it does
 * not reorder its input at all, so every call site that adopts it is
 * byte-for-byte behavior-identical to not calling it. This is deliberate --
 * see ADR-0142 -- because the resolved candidate order it receives may
 * already reflect a plan-local backendPriority_ override
 * (NativeDynamicShapePlan_segments.cpp's getGraphBackendCandidates()), and a
 * Stage-1 reorder keyed only on resolutionPriority() would silently undo
 * that override. Stage 2 replaces the no-op body with real per-segment
 * scoring (fused-op count, measured-speed-vs-native veto per the stage-2
 * validation plan) while keeping this same contract: never reorder
 * candidates the caller has already pinned/overridden.
 */
class GraphBackendCostModel {
 public:
  /**
   * Reproduces, input-for-input, the profitability floor a prior
   * MlirCpuGraphBackend::canFuseSegment/::canResolveSegment override used to
   * apply as a literal `(end - start + 1) < 2` check, before that override
   * was removed in favor of the lane-admission default (GraphBackend.h):
   *
   *   - segSize >= 2 always clears the floor (something to fuse).
   *   - segSize == 1 clears the floor only when noCompetingLaneSingleton is
   *     true or when explicitSegmentOverride is true (the caller pinned
   *     this exact backend to this exact segment via
   *     setSegmentBackendOverride; there is no competitor to lose to
   *     because there is no competition).
   *
   * noCompetingLaneSingleton covers every singleton row where there is no
   * "native is just as good" alternative to lose to, because no OTHER
   * compiled lane exists for it today:
   *
   *   - A singleton CONSTANT_GENERATION row consuming the
   *     shared kernelspec::RandomGenerationContract (RNG draws) -- this
   *     compiled lane is their only compiled consumer.
   *   - A singleton CONSTANT_GENERATION row consuming the
   *     shared kernelspec::ConstantGenerationContract IOTA kinds (onehot/
   *     eye/sequence_mask/lin_space/arithmetic_sequence/rank/size/size_at/
   *     shape_of/min_max_datatype) or FILL (create/ones_as/zeros_as) --
   *     same reasoning: each caller derives this from its own backend's
   *     row/contract predicate (e.g. CPU's isCpuConstantGenerationContractRow
   *     || isCpuRandomProgram), never from an op-name list.
   *
   * No new inputs are read beyond what each call site already computed
   * locally before this function existed.
   */
  static bool clearsProfitabilityFloor(int segSize, bool noCompetingLaneSingleton,
                                        bool explicitSegmentOverride);

  /**
   * The eager-call profitability floor: is `elementCount` (the admitted
   * call's output length) big enough that compiling/caching a one-op MLIR
   * segment is worth it instead of just running the native op. Previously a
   * literal `constexpr LongType minimumElements = 1024` duplicated inside
   * platform/mlir/mlirUtils.cpp's mlirHelperUsable -- the eager-path sibling
   * of clearsProfitabilityFloor() above (which gates the GRAPH/segment path:
   * "is this fused segment big enough"), not a reuse of it: a one-op eager
   * call has no segment size to read, only an output element count. Stage 1:
   * a pure refactor, same literal, one definition instead of a value nothing
   * else could ever reference by name.
   */
  static bool clearsEagerElementFloor(LongType elementCount);

  /**
   * Single source of truth for "is the running host Apple Silicon" (ARM64
   * under Apple's toolchain, i.e. the Metal/unified-memory chip MLX was
   * actually engineered for). Every CPU GraphBackend that needs to express a
   * chip-affinity default in its own resolutionPriority(request) calls this
   * instead of re-deriving the macro check locally (see triageInc20.md
   * "2(b)": GEM_AUTO on x86 Linux was unconditionally preferring the MLX CPU
   * wrapper -- available-and-linked is not the same as chip-optimal).
   *
   * Compile-time only, matching the existing `#if defined(__APPLE__)`
   * branch already used for diagnostics in MlxGraphBackend.cpp's
   * mlxBackendLabel(): Apple's toolchain does not ship this target to
   * non-Apple-Silicon hosts in the current build matrix, so no separate
   * __arm64__/__aarch64__ test is needed here.
   */
  static bool hostIsAppleSiliconChip();

  /**
   * Device-lane profitability floor for ATTENTION / ONLINE_SOFTMAX, the
   * GPU-block-cooperative sibling of clearsProfitabilityFloor() above:
   * `threads` is the SAME value a contract's resolved device fold order
   * carries (graph/kernelspec/AttentionStageHooks.h's
   * attention_family::attentionDeviceFoldOrder(contract, storageType)
   * .threads, which in turn mirrors native CUDA's own
   * fusedGQADecodeKernel launch width through getFusedGQADecodeDims --
   * see that function's doc comment). A fold of 0 (no CUDA build, or an
   * unsupported contract -- attentionDeviceFoldOrder's own #ifdef SD_CUDA /
   * c.supported() guards) never clears the floor: there is no device launch
   * shape to be profitable about. A fold narrower than one warp also
   * declines: the warp-shuffle tree the row program's device lane shares
   * with native (ReduceContract.h's ONLINE_SOFTMAX monoid,
   * onlineSoftmaxMergeMax/onlineSoftmaxMergeMass) assumes at least one full
   * warp folding a KV tile, the same granularity native's own kernel folds
   * at.
   *
   * ATTENTION's row program asks this floor for a CUDA device-block lane
   * (AttentionStageHooks.cpp's attentionDeviceRowRejection, reached through
   * admitFamilyStage<FamilyTag<RowProgramKind::ATTENTION>>), so the floor is
   * stated here once and never re-derived at the call site. The
   * warp-width constant it compares against
   * (attention_family::AttentionDeviceFold::kWarpWidth) is read in the .cpp,
   * not duplicated here, so this header stays free of a kernelspec include
   * (the .cpp pulls in AttentionStageHooks.h's declarations through
   * graph/kernelspec/RowDispatch.h, the only way that header may be
   * included -- it #errors otherwise).
   */
  static bool clearsAttentionDeviceFloor(int threads);

  /**
   * Device-lane profitability floor for ATTENTION / ONLINE_SOFTMAX on a lane
   * with no fixed 32-lane warp width (Vulkan) -- clearsAttentionDeviceFloor()'s
   * sibling for exactly that lane, ADR-0141's "ONLINE_SOFTMAX gets a
   * REDUCE-shaped admission" entry's item 8. `subgroupSize` is the target
   * device's own DeviceProfile::subgroupSize (kernelspec/DeviceProfile.h); 0
   * (unknown / not reported) never clears, the same way a 0 CUDA fold never
   * clears clearsAttentionDeviceFloor() -- there is no cooperative width to be
   * profitable about. A subgroup narrower than one warp-equivalent tile
   * (attention_family::AttentionDeviceFold::kWarpWidth) also declines, for
   * the identical reason clearsAttentionDeviceFloor() declines a sub-warp
   * CUDA fold: the row program's device lane shares the SAME
   * onlineSoftmaxMergeMax/onlineSoftmaxMergeMass warp-shuffle-shaped tree
   * with native, which assumes at least that many cooperating lanes folding
   * one KV tile together. `sharedMemoryBytes` is the device's own
   * DeviceProfile::sharedMemoryBytes (one workgroup's local-memory budget);
   * `requiredBytes` is the CALLER's own resolved per-workgroup footprint for
   * holding one cooperative tile's query/output row plus the running (max,
   * mass, P@V) state: attentionDeviceRowRejection computes it from the
   * emitted fold's own lane count, per-walk feature count and accumulator
   * width, not restated here. Either budget missing (<= 0) declines, the
   * same "nothing to be profitable about" reasoning as a 0 CUDA fold.
   *
   * attentionDeviceRowRejection asks this floor for every device-block lane
   * that is not a CUDA build: Vulkan's SHADER flavor and Level Zero's KERNEL
   * flavor, which read their `subgroupSize` and `sharedMemoryBytes` from the
   * device's own profile.
   */
  static bool clearsAttentionVulkanSharedMemFloor(int subgroupSize, LongType sharedMemoryBytes,
                                                   LongType requiredBytes);

  /**
   * One ATTENTION forward's shape, as the device-block pricing below reads
   * it. `elementBytes` is the Q/K/V/output storage element size.
   * `causal`/`window` bound the keys native reads per query row (it never
   * loads a key past a row's causal end); the emitted fold walks every key.
   */
  struct AttentionTrafficShape {
    LongType batch = 0, seqQ = 0, qHeads = 0, kvHeads = 0, seqK = 0, headDim = 0, elementBytes = 0;
    bool hasBias = false, causal = false;
    LongType window = 0;
    // dot_product_attention_v2's in-place KV cache (AttentionContract::gguf): native's own
    // visible-key count depends on the decode-step-dynamic cache position, never a shape fact
    // this cost model can know statically, so nativeKeyRange treats it the same as the
    // no-causal/no-window case (the full seqK) rather than applying the non-cache causal offset,
    // which is meaningless once seqK is the cache's full length.
    bool gguf = false;
    // A key sequence split across a past cache and a current window
    // (attention_family::attentionKeysSplit; seqK is the joined length). The emitted fold
    // loads every position's K and V element from both segments and picks one
    // (emitDeviceBlockRows' keyedRead), so each of those reads happens twice; native
    // concatenates the two segments into one K and one V ahead of its fused kernel.
    bool splitKeys = false;
  };

  /**
   * Global-memory bytes the emitted device-block fold
   * (AttentionStageHooks.h's emitDeviceBlockRows) moves: one program per
   * (batch, query row, query head); `walks` KV walks (one whenever the
   * device holds the D + 2 accumulators, attentionDeviceWalks), each reading
   * every key padded to a whole `lanes` chunk, the full K row per key for
   * the score, the query row once per chunk and the bias per key; every V
   * feature is read once across the walks; the output row is written once.
   * A split key sequence (`splitKeys`) reads every K and V element twice.
   */
  static double attentionDeviceBlockBytes(const AttentionTrafficShape& shape, int lanes, LongType walks);

  /**
   * Global-memory bytes native CUDA's fused attention moves for the same
   * shape: the per-row GQA kernel (fusedGQADecodeKernel, decode and
   * grouped-head multi-row queries) reads each row's visible K/V once; the
   * tiled flash kernel (fusedAttention3D, ungrouped multi-row queries) reads
   * K/V once per query tile. A split key sequence (`splitKeys`) adds the
   * concatenation ahead of the kernel: K and V are each read from their two
   * segments and written once at the joined length.
   */
  static double attentionNativeDeviceBytes(const AttentionTrafficShape& shape);

  /**
   * Whether the emitted device-block fold is priced strictly below native
   * fused attention on a build that has one (CUDA). Ties go to native: the
   * emitted fold moves no fewer bytes and lacks native's coalesced shared-
   * memory staging, so equal traffic is not a win. A build with no native
   * device attention kernel (Vulkan) has nothing to compare against and
   * does not call this.
   */
  static bool attentionDeviceBlockBeatsNative(const AttentionTrafficShape& shape, int lanes, LongType walks);

  /**
   * GEM_AUTO candidate ranking hook. `candidates` is already-admitted,
   * already-ordered (by GraphBackendResolver::resolve()'s
   * resolutionPriority() descending stable_sort, optionally re-ordered by
   * a plan-local backendPriority_ override) -- see
   * NativeDynamicShapePlan_segments.cpp's getGraphBackendCandidates().
   *
   * Stage 1: intentionally does nothing. `candidates` is left exactly as
   * the caller passed it in. This keeps every call site that adopts the
   * hook provably behavior-identical to not calling it at all, which is
   * the stage-1 requirement (see ADR-0142 and the stage-1 platform-tests
   * backend-selection-is-unchanged case).
   *
   * Stage 2 extends this with per-segment, per-dtype scoring, including a
   * measured-speed-vs-native veto: a lane that honestly admits a segment
   * class+dtype but is not at least as fast as native op-by-op execution
   * (oneDNN/ACL-backed) for that class+dtype loses the ranking for that
   * class, without being removed from the catalog for classes where it
   * wins (see the stage-2 validation plan in ADR-0142). That per-segment
   * scoring needs segment/slot data this hook's signature does not carry
   * yet (its sole call site is NativeDynamicShapePlan_segments.cpp's
   * segmentGraphBackendCandidates(), outside this class's ownership) and
   * remains unimplemented here; it is intentionally not attempted by
   * widening this signature in the same change that fixes the chip-affinity
   * default, to avoid touching that shared call site. The chip-affinity
   * default (host ISA/vendor: x86, ARM NEON/SVE/ACL, Apple Silicon) is
   * instead expressed per-backend in resolutionPriority(request) via
   * hostIsAppleSiliconChip() above, which this stage-1 no-op hook composes
   * with unchanged.
   */
  static void rankForAuto(const GraphBackendRequest& request,
                           std::vector<GraphBackend*>& candidates);
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_BACKEND_COST_MODEL_H
