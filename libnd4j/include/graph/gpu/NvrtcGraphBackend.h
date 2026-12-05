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

#ifndef LIBND4J_NVRTC_GRAPH_BACKEND_H
#define LIBND4J_NVRTC_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/JitGraphBackendCommon.h>

#ifdef SD_CUDA

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

/**
 * NVRTC GPU compiler backend for the native plan executor.
 *
 * A KernelSpec lowering lane (RowDispatch.h): the central dispatcher picks
 * every slot's program and drives its templates through NvrtcKernelExprLane's
 * registered tables and section-5 interface; this backend compiles the CUDA C
 * module the lane emits with NVRTC (nvrtcCompileProgram) to CUBIN for the
 * device's sm_XX and loads it via the CUDA Driver API. Admission is the
 * GraphBackend defaults over the registered tables (kernelLaneEngine), on the
 * DeviceProfile the constructor registers for every CUDA ordinal (the
 * default slotDeviceProfile reads it per slot). Every op's math is generated from
 * its shared KernelSpec body, so it is bit-exact with eager libnd4j by
 * construction; operands may be broadcast or strided views (the shared JIT
 * argument ABI in JitGraphBackendCommon.h).
 *
 * Dispatch priority: Triton -> NVRTC -> PTX -> CUDA Graphs -> slot-by-slot
 */
class NvrtcGraphBackend : public GraphBackend {
 public:
  NvrtcGraphBackend();
  ~NvrtcGraphBackend() override;

  const char* name() const override { return "NVRTC"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.requiresPlatformReplayHandle = true;
    policy.requiresCaptureSafeNativeRanges = true;
    // Central admission answers per slot (a row whose program reaches a
    // primitive the lane's tables do not translate runs native), so the plan
    // must split at those slots rather than hand this backend a range it can
    // only decline whole.
    policy.requiresCapabilityPartitioning = true;
    policy.artifactKind = GraphBackendArtifactKind::PLATFORM_REPLAY_REQUIRED;
    // ADR-0144/G1: extends Triton's scoped cudaEventSynchronize exception to
    // NVRTC (and PTX, Vulkan). The 9-arg
    // executeSegment(..., DynamicOutputResizer*) override below mirrors
    // TritonGraphBackend's proven grow/launch/shrink structure, and its
    // NvrtcCompactionCountReader now performs that one blocking wait + count
    // readback through the shared kernelspec::DynamicOutputExtents path
    // (jitLookupCompactionTotalScratch/jitReadBackCompactionCount, shared
    // with PTX). Flipped together with this lane's own
    // LaneTableTraits::dataDependentExtents (JitSimtLane.h's tables(),
    // shared with PTX) -- central admission (RowDispatchTemplates.h's
    // admitDispatch) now admits a hasDynamicOutputSize() range onto this
    // backend. isCapturable() still excludes every such range from capture
    // candidacy, so the readback here is reached only on a fresh, never
    // captured/replayed segment.
    policy.supportsDataDependentExtents = true;
    return policy;
  }
  const char* kernelLaneEngine() const override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;
  // The compile plan lowering runs (GraphBackendResolver::lowerSegment): the request's
  // recorded keyed-external values describe the segment's slots as admission did. The
  // overload above wraps it for a caller with no plan request.
  bool compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                      int totalOutputSlots, LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  // G1 / ADR-0144: DynamicOutputResizer-carrying overload, written against
  // kernelspec::growDataDependentOutputs/shrinkDataDependentOutputs
  // (DynamicOutputExtents.h) mirroring TritonGraphBackend's proven structure
  // exactly. Reachable: planningPolicy() above sets supportsDataDependentExtents
  // true, so executeSegmentWithSpecificBackend admits a data-dependent-extent
  // range onto this backend and calls this overload with a non-null resizer.
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream,
                        DynamicOutputResizer* dynamicOutputResizer) override;

  void prepareSegmentForCapture(GraphSegment& seg, void* stream) override;
  Status refreshSegmentRuntimeValues(GraphSegment& seg, NativeSlot* slots, void* stream);
  void recordSegmentReplay(GraphSegment& seg, void* stream);

  void invalidateCache() override;

  /**
   * Remove cache entries compiled for the given live-plan segment instances.
   * Called from NativeDynamicShapePlan teardown (platformFreePlanResources)
   * so a closed plan's compiled CUmodules are not held in this process-wide
   * singleton cache forever. See jitInvalidateCacheForSegment's doc comment
   * for the matching/safety contract.
   */
  void invalidateCacheForSegments(const std::vector<const GraphSegment*>& segmentInstances) override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  static NvrtcGraphBackend& getInstance();

 private:
  JitKernelCache cache_;
  std::mutex cacheMtx_;
  std::vector<CompilationAuditEntry> lastCompilationAudit_;

  // Get compute capability string for current device
  static std::string getComputeArch();
};

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_NVRTC_GRAPH_BACKEND_H
