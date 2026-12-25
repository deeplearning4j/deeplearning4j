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

#ifndef LIBND4J_PTX_GRAPH_BACKEND_H
#define LIBND4J_PTX_GRAPH_BACKEND_H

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
 * PTX template GPU backend for the native plan executor.
 *
 * A KernelSpec lowering lane (RowDispatch.h): the central dispatcher picks
 * every slot's program and drives its templates through PtxKernelExprLane's
 * registered tables and section-5 interface; this backend loads the PTX
 * module the lane emits directly via cuModuleLoadDataEx, which JIT-compiles
 * PTX to SASS (no separate compile step). Admission is the GraphBackend
 * defaults over the registered tables (kernelLaneEngine), on the
 * DeviceProfile the constructor registers for every CUDA ordinal (the
 * default slotDeviceProfile reads it per slot). Every op's math is generated
 * from its shared KernelSpec body; correctly rounded transcendentals call
 * PtxLibmModule's spliced libdevice wrappers.
 *
 * Dispatch priority: Triton -> NVRTC -> PTX -> CUDA Graphs -> slot-by-slot
 */
class PtxGraphBackend : public GraphBackend {
 public:
  PtxGraphBackend();
  ~PtxGraphBackend() override;

  const char* name() const override { return "PTX Template"; }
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
    // ADR-0144/G1: see the matching comment in NvrtcGraphBackend.h -- extends
    // Triton's scoped cudaEventSynchronize
    // exception to this lane too. The 9-arg executeSegment override below
    // performs that readback through PtxCompactionCountReader, sharing
    // jitLookupCompactionTotalScratch/jitReadBackCompactionCount with NVRTC.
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

  // ADR-0144/G1: see the matching declaration and comment on
  // NvrtcGraphBackend. Reachable: planningPolicy() above admits a
  // data-dependent-extent range onto this backend.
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

  static PtxGraphBackend& getInstance();

 private:
  JitKernelCache cache_;
  std::mutex cacheMtx_;
  std::unordered_map<std::string, std::vector<char>> cubinCache_;
  std::mutex cubinCacheMtx_;
  std::vector<CompilationAuditEntry> lastCompilationAudit_;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_PTX_GRAPH_BACKEND_H
