/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_GRAPH_BACKEND_H
#define LIBND4J_VULKAN_GRAPH_BACKEND_H

#include <config.h>
#include <system/common.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/GraphBackend.h>

#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace graph {

struct NativeSlot;
struct GraphSegment;

/**
 * Vulkan graph backend: the KernelSpec lowering lane kernelspec::kEngineVulkan,
 * registered in the graph-backend catalog (graphBackendCatalogEntries()) like
 * every other compiled lane.
 *
 * The executable is a backend replay handle (GraphBackendArtifactKind::
 * BACKEND_REPLAY_HANDLE, the TPU/Hexagon contract): compileSegment records the
 * admitted segment into a VulkanReplayHandle command buffer through
 * VulkanSegmentRecorder (one fused program per admitted range, otherwise one
 * dispatch per slot stage) and leaves it on seg.exec.replayHandle; the plan's
 * shared lifecycle seals the segment on it, and executeSegment replays it with
 * THIS call's live arrays.
 *
 * Admission is per slot: the recorder emits one dispatch per slot, so a range
 * is admitted when each slot that records device work is admitted by the
 * central dispatcher on the device the plan placed it on. Metadata slots (a
 * resolved view, a forward identity) record nothing and are native-handled.
 */
class SD_LIB_EXPORT VulkanGraphBackend : public GraphBackend {
 public:
  static VulkanGraphBackend& getInstance();

  VulkanGraphBackend(const VulkanGraphBackend&) = delete;
  VulkanGraphBackend& operator=(const VulkanGraphBackend&) = delete;

  const char* name() const override { return "Vulkan"; }

  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  const char* kernelLaneEngine() const override;
  GraphBackendPlanningPolicy planningPolicy(const GraphBackendRequest& request) const override;

  // Per-slot admission (see the class comment).
  bool canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots, int start, int end) override;
  bool canResolveSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) override;
  bool canFuseSegment(NativeSlot* slots, int start, int end) override;
  std::string slotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) override;
  std::string segmentRejection(const GraphBackendRequest& request, NativeSlot* slots, int start,
                               int end) override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots, LongType shapeKey, int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr, int numRequestedOutputs = 0) override;
  bool compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                      int totalOutputSlots, LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  Status executeSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots, void* stream) override;
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream) override;
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream, DynamicOutputResizer* dynamicOutputResizer) override;

  // Recordings are segment-owned (seg.exec.replayHandle); the backend keeps no
  // cross-segment artifact cache to invalidate.
  void invalidateCache() override {}

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

 private:
  VulkanGraphBackend();

  mutable std::mutex auditMutex_;
  std::vector<CompilationAuditEntry> lastCompilationAudit_;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_GRAPH_BACKEND_H
