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

#ifndef LIBND4J_HEXAGON_GRAPH_BACKEND_H
#define LIBND4J_HEXAGON_GRAPH_BACKEND_H

#include <system/common.h>

#ifdef HAVE_HEXAGON_MLIR

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/FusedKernelAbi.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// Forward declarations — defined in NativeDynamicShapePlan.h
struct NativeSlot;
struct GraphSegment;
class GraphReplayHandle;
class HexagonReplayHandle;

/**
 * Hexagon MLIR graph backend for the native plan executor: the KernelSpec
 * lowering lane kernelspec::kEngineHexagon.
 *
 * A lowering lane, not a kernel set: a segment runs the CPU-MLIR module
 * (CpuIRBuilder over the central row dispatch, CpuKernelExprLane's tables)
 * built for the Hexagon device profile and compiled by the hexagon-mlir
 * runtime for HVX, or a vendor AOT build of that same module. The lane's
 * tables are the CPU-MLIR lane's, registered under kEngineHexagon, and its
 * device is the profile registered at device initialization; the
 * GraphBackend defaults answer every admission from those two. The kernel
 * binds the module's arguments (graph/FusedKernelAbi.h) for both kinds of
 * kernel.
 *
 * Singleton pattern — one instance per process.
 */
class SD_LIB_EXPORT HexagonGraphBackend : public GraphBackend {
 public:
  ~HexagonGraphBackend() override;

  // Non-copyable
  HexagonGraphBackend(const HexagonGraphBackend&) = delete;
  HexagonGraphBackend& operator=(const HexagonGraphBackend&) = delete;

  /**
   * Get the singleton instance (reference, matching TpuGraphBackend pattern).
   */
  static HexagonGraphBackend& getInstance();

  // ── GraphBackend interface ─────────────────────────────────────────────

  const char* name() const override { return "Hexagon MLIR"; }

  /**
   * Check if the Hexagon backend is available at runtime.
   * Returns true if HexagonRuntimeManager can load the runtime and
   * at least one NPU device is present.
   */
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;

  /**
   * kernelspec::kEngineHexagon: the lane whose registered tables (the
   * CPU-MLIR lane's) and device profile answer this backend's slot and
   * segment admission centrally.
   */
  const char* kernelLaneEngine() const override;

  /**
   * This backend's compiled artifact is a backend replay handle: a ready
   * HexagonReplayHandle recording of the segment's central range-program
   * kernel (the TpuGraphBackend artifact contract). The plan's lifecycle
   * seals the segment on that handle and treats steady-state dispatch as
   * playback instead of recompilation.
   */
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override;

  /**
   * Compile an admitted graph segment into an NPU kernel.
   *   0. Re-run the central range admission (laneSegmentRejection, the
   *      planner's call) so compiling and admitting are one decision
   *   1. Import the segment's vendor AOT kernel when the request names an
   *      artifact directory holding one for this range and shape key; its
   *      .meta identity (profile key, range, rows, shape key) must equal the
   *      admitted range's, or compilation fails closed naming both sides
   *   2. With no artifact present and runtime compilation allowed, build the
   *      CpuIRBuilder module for the segment's device profile
   *      (HexagonIRBuilder) and compile its bytecode via the hexagon-mlir
   *      runtime
   *   3. Store the kernel handle with its argument mapping and binding
   *   4. Record the compiled central range program on the segment's
   *      HexagonReplayHandle (captureSegmentReplay) so steady-state
   *      executes route through playback; a recording failure fails the
   *      compile closed
   */
  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;
  bool compileSegment(const GraphBackendRequest& request,
                      GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey, int totalSlots,
                      int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  /**
   * Execute a previously compiled segment on the Hexagon NPU: route through
   * the segment's replay handle when a ready recording of this exact
   * central range program exists (playback with THIS call's live arrays);
   * otherwise re-check the live arrays against the compiled binding, then
   * dispatch the kernel with the module's packed arguments and wait for
   * completion.
   */
  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;
  Status executeSegment(const GraphBackendRequest& request,
                        GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  /**
   * Invalidate all cached compiled kernels (e.g., on shape change).
   */
  void invalidateCache() override;

  /**
   * Get the compilation audit for the most recent compileSegment() call.
   */
  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  // ── Configuration ─────────────────────────────────────────────────────

  /**
   * TCM capacity in bytes (256KB) the device profile's fusedWorkingSetBytes
   * carries when HexagonRuntimeManager::getTcmCapacity() reports none (0).
   */
  static constexpr size_t TCM_CAPACITY = 256 * 1024;

 private:
  HexagonGraphBackend();

  // ── Compiled kernel cache ─────────────────────────────────────────────

  struct CompiledKernel {
    void* kernelHandle = nullptr;   // Opaque kernel from HexagonRuntimeManager
    void* npuContext = nullptr;     // NPU context used for compilation
    int startSlot = -1;
    int endSlot = -1;
    int totalSlots = 0;
    // The kernel's arguments (buildArgMappings order) and the binding they
    // were compiled for: the kernel bakes every layout and storage relation.
    std::vector<ArgMapping> argMappings;
    FusedKernelBinding binding;
    std::vector<CompilationAuditEntry> audit;
    // The admitted range's members (member m is slot startSlot + m) when any declares RUNTIME_STATE;
    // empty otherwise. Their operands are the module's typed runtime inputs, after the ordinary inputs, in
    // member then operand order; executeSegment stages their words every execution.
    std::vector<kernelspec::RowDispatch> members;
    // Published evidence (EmissionEvidence.h): every admitted member, the artifact identity their COMPILED /
    // EXECUTED / CACHE_REUSED facts name, and which run facts were published (read and set under cacheMtx_).
    std::vector<kernelspec::RowDispatch> evidenceMembers;
    std::string artifactIdentity;
    bool executionEvidencePublished = false;
    bool cacheEvidencePublished = false;
  };

  // Hexagon's own runtime-compilation/artifact-directory fields, layered onto
  // the shared (GraphBackendCommon.h) SegmentCacheKey/SegmentCacheHash --
  // same startSlot/endSlot/shapeKey/segInternalDtypeHash every other lane
  // keys on (segInternalDtypeHash now guards the FLOAT32/INT8 collision this
  // key previously allowed: two domains with the same shape key but
  // different segment-internal dtypes used to share one cache entry).
  // The base key's constructor fills the ADR-0168 dispatchFingerprint; this one takes every field, so a
  // call site cannot omit it.
  struct SegmentCacheKey : sd::graph::SegmentCacheKey {
    bool allowRuntimeCompilation;
    std::string artifactDirectory;
    SegmentCacheKey(int start, int end, LongType shape, size_t segDtypeHash, bool runtimeCompilation,
                    std::string artifactDir)
        : sd::graph::SegmentCacheKey(start, end, shape, segDtypeHash),
          allowRuntimeCompilation(runtimeCompilation),
          artifactDirectory(std::move(artifactDir)) {}
    bool operator==(const SegmentCacheKey& o) const {
      return sd::graph::SegmentCacheKey::operator==(o) &&
             allowRuntimeCompilation == o.allowRuntimeCompilation &&
             artifactDirectory == o.artifactDirectory;
    }
  };

  struct SegmentCacheHash {
    size_t operator()(const SegmentCacheKey& k) const {
      size_t h = sd::graph::SegmentCacheHash()(k);
      h ^= std::hash<bool>()(k.allowRuntimeCompilation) << 4;
      h ^= std::hash<std::string>()(k.artifactDirectory) << 5;
      return h;
    }
  };

  // One kernel per argument layout of a cache domain.
  std::unordered_map<SegmentCacheKey, std::vector<CompiledKernel>, SegmentCacheHash> cache_;
  struct FailedKernel {
    std::vector<ArgMapping> argMappings;
    FusedKernelBinding binding;
    std::string reason;
  };
  std::unordered_map<SegmentCacheKey, std::vector<FailedKernel>, SegmentCacheHash> failedCache_;
  mutable std::mutex cacheMtx_;

  // Most recent compilation audit
  std::vector<CompilationAuditEntry> lastCompilationAudit_;

  // ── Capture / replay lifecycle (GraphBackendArtifactKind::
  //    BACKEND_REPLAY_HANDLE, the TpuGraphBackend contract) ────────────────

  /**
   * Open the capture window over the admitted range: create the segment's
   * HexagonReplayHandle on seg.exec.replayHandle, record the compiled
   * central range-program kernel, and seal + finalize it. Called by
   * compileSegment after a kernel was resolved (AOT import, JIT compile, or
   * a cache-hit reuse): a fresh cache entry records a new capture, a
   * cache-hit reuse re-attaches the ready recording to THIS segment.
   *
   * Recording consumes the central program: the recorded unit is the
   * kernel HexagonIRBuilder built from the admitted range's central
   * RowDispatch/KernelSpec program — there is no hexagon-private op
   * recipe. `handle` records through recordSegment(kernelHandle,
   * npuContext, argMappings, start, end).
   *
   * @return false with `reason` set when capture or finalization failed;
   *         the caller reports the compile as failed (fail closed) rather
   *         than leaving a segment whose replay artifact never existed.
   */
  bool captureSegmentReplay(const GraphBackendRequest& request, GraphSegment& seg,
                            const CompiledKernel& compiled, LongType shapeKey,
                            std::string* reason);

  /**
   * Route one steady-state execution through the segment's replay handle:
   * verify the handle is ready and compiled for this call's shape key, bind
   * THIS call's live arrays and staged RUNTIME_STATE inputs (`runtimeInputs`,
   * borrowed for the call), then handle->replay(). Returns false (with
   * `reason`) when the handle cannot serve this call; the caller falls
   * through to direct dispatch of the live compiled kernel — never to a
   * stale recording.
   */
  bool replaySegment(GraphSegment& seg, const GraphBackendRequest& request,
                     LongType shapeKey, NDArray** externalInputs,
                     int numExternalInputs, NDArray** outputSlots,
                     int totalOutputSlots, const std::vector<NDArray*>& runtimeInputs,
                     std::string* reason);

  // NPU context for the backend (device 0, initialized at construction)
  void* npuContext_ = nullptr;

  // The segment currently owning the backend's capture window, and the
  // shape key its recording was made for. The backend serves one segment
  // capture at a time (compileSegment and executeSegment hold cacheMtx_);
  // captureSegmentReplay replaces both atomically on every fresh compile.
  GraphSegment* captureSegment_ = nullptr;
  LongType captureShapeKey_ = 0;

  /**
   * Ensure the NPU context of device 0 is initialized and its device
   * profile registered (kernelspec::registerDeviceProfile, ordinal 0).
   * @return true if npuContext_ is valid and the profile is registered
   */
  bool ensureNpuContext();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
#endif  // LIBND4J_HEXAGON_GRAPH_BACKEND_H
