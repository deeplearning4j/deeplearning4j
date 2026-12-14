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

#ifndef LIBND4J_VULKAN_REPLAY_HANDLE_H
#define LIBND4J_VULKAN_REPLAY_HANDLE_H

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/GraphReplayHandle.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanPipelineCache.h>
#include <vulkan/vulkan.h>

#include <memory>
#include <string>
#include <vector>

// Include the full recorder header so unique_ptr<VulkanSegmentRecorder> can
// generate a complete destructor without an incomplete-type error.
#include <graph/vulkan/VulkanSegmentRecorder.h>

namespace sd {
namespace graph {

/**
 * Vulkan compute implementation of GraphReplayHandle.
 *
 * Records Vulkan compute commands into a command buffer once, then replays
 * by resubmitting the same command buffer on subsequent calls. Vulkan
 * command buffers are explicitly designed for record-once, submit-many
 * usage, making this a natural fit for the replay abstraction.
 *
 * Lifecycle:
 *   1. beginCapture() - resets and begins recording the command buffer
 *   2. [caller records compute dispatches via recordDispatch() or directly]
 *   3. endCapture()   - ends command buffer recording
 *   4. finalize()     - transitions to READY (no-op for Vulkan; buffer is
 *                       already resubmittable after endCapture)
 *   5. replay()       - enqueues the command buffer on the execution stream
 *                       and returns (no host wait; see waitForReplayIdle)
 *
 * The handle borrows the canonical VkDevice and compute queue from
 * VulkanDeviceContext. It owns only replay-local command, fence, workspace,
 * descriptor, and compiled-pipeline state.
 */
class SD_LIB_EXPORT VulkanReplayHandle : public GraphReplayHandle {
 public:
  explicit VulkanReplayHandle(int deviceId = 0);
  /**
   * Never blocks on the GPU. With the last replay retired, every object is
   * released here. With it still in flight (CUDA's stream-ordered release,
   * like cudaFreeAsync): the residency pins go to the pipeline cache's
   * deferred-retire list keyed on the replay's stream sequence
   * (VulkanPipelineCache::deferPinRelease), and the command pool, workspace,
   * host buffers and recorder move to a retirement handle the stream destroys
   * once it retired that replay.
   */
  ~VulkanReplayHandle() override;

  // Non-copyable
  VulkanReplayHandle(const VulkanReplayHandle&) = delete;
  VulkanReplayHandle& operator=(const VulkanReplayHandle&) = delete;

  // -- GraphReplayHandle interface ------------------------------------------

  bool beginCapture(void* stream) override;
  bool endCapture(void* stream) override;
  bool finalize() override;
  bool replay(void* stream) override;

  ReplayState getState() const override;
  ReplayStatistics getStatistics() const override;
  const char* backendName() const override { return "Vulkan Compute"; }

  // -- Workspace management -------------------------------------------------

  bool allocateWorkspace(size_t bytes, int deviceId = 0,
                         void* registryPtr = nullptr, int segIdx = 0) override;
  void releaseWorkspace(void* registryPtr = nullptr, int segIdx = 0) override;
  void freeHostPointers() override;

  // -- Vulkan-specific accessors --------------------------------------------

  /** Get the recorded command buffer (valid after beginCapture). */
  VkCommandBuffer getCommandBuffer() const { return cmdBuffer_; }

  /** Get the logical device for creating pipelines/descriptors. */
  VkDevice getDevice() const { return device_; }

  /** Get the physical device for querying memory properties. */
  VkPhysicalDevice getPhysicalDevice() const { return physicalDevice_; }

  /** Get the compute queue family index. */
  uint32_t getComputeQueueFamily() const { return computeQueueFamily_; }

  /** Get device ID this handle was created for. */
  int getDeviceId() const override { return deviceId_; }

  /**
   * Wait only for this handle's most recent replay submission (the CUDA
   * cudaGraphLaunch + cudaStreamSynchronize-at-the-consumer split: replay()
   * enqueues, the host blocks here only when it must reuse or destroy the
   * command buffer). VK_SUCCESS when nothing is in flight.
   */
  VkResult waitForReplayIdle() const;

  /** Non-blocking: true when no replay of this command buffer is in flight. */
  bool isReplayComplete() const;

  /**
   * Drop the completion tracking of the last replay once its stream has
   * itself retired that submission (completed, or discarded because it never
   * ran / the device was lost). Destruction then releases the command pool,
   * workspace and recorder without consulting the stream -- this is what lets
   * VulkanExecutionStream::releaseAfterQueuedWork destroy a handle from its
   * completion path (stream lock held) the way cudaFreeAsync releases memory,
   * instead of the destructor's host wait. Never call it with the replay
   * still in flight.
   */
  void forgetRetiredReplay() {
    lastReplayStream_ = nullptr;
    lastReplayStreamId_ = 0;
    lastReplaySequence_ = 0;
  }

  /** Replay submissions made through replay() (each is one stream entry). */
  uint64_t replaySubmitCount() const { return replaySubmitCount_; }
  /** Host blocking waits issued by waitForReplayIdle(). */
  uint64_t replayHostWaitCount() const { return replayHostWaitCount_; }
  /** Pipeline barriers recorded into the current command buffer. */
  int getNumBarriers() const { return numBarriers_; }

  /**
   * Record a dependency-aware barrier between two dispatches of this command
   * buffer. memoryDependency=false records an execution-only dependency (a
   * write-after-read hazard); true makes the listed buffers' compute writes
   * available and visible to later compute reads and writes (read-after-write
   * and write-after-write hazards). An empty buffer list with
   * memoryDependency=true records a global memory barrier.
   */
  void recordHazardBarrier(const VkBuffer* buffers, uint32_t bufferCount,
                           bool memoryDependency);

  /** Incremented by every beginCapture(); recorders reset hazard state on change. */
  uint64_t captureEpoch() const { return captureEpoch_; }

  /** Capabilities enabled on the exact logical device used for replay. */
  const VulkanDeviceCaps* getDeviceCaps() const {
    return deviceContext_ != nullptr ? &deviceContext_->caps() : nullptr;
  }

  bool isFp16Supported() const {
    return deviceContext_ != nullptr && deviceContext_->caps().fp16 &&
           deviceContext_->caps().storage16;
  }

  /** Get the device's subgroup size (Adreno: 64/128, Mali: 16). */
  uint32_t getSubgroupSize() const {
    return deviceContext_ != nullptr ? deviceContext_->caps().subgroupSize : 0;
  }

  /**
   * Check if the device supports Unified Memory Architecture (UMA).
   * UMA means HOST_VISIBLE and DEVICE_LOCAL share the same physical memory,
   * enabling zero-copy access without staging buffers on mobile GPUs.
   * Valid only after initVulkan() has been called (i.e., after the first
   * beginCapture() or allocateWorkspace()).
   */
  bool isUmaAvailable() const { return umaDetected_; }

  /**
   * Record a compute dispatch into the command buffer during capture.
   *
   * Binds the given compute pipeline and descriptor set, then records a
   * vkCmdDispatch with the specified work group counts.
   *
   * @param pipeline       Compute pipeline to bind
   * @param layout         Pipeline layout matching the descriptor set layout
   * @param descriptorSet  Descriptor set with buffer bindings
   * @param groupCountX    Number of work groups in X dimension
   * @param groupCountY    Number of work groups in Y dimension
   * @param groupCountZ    Number of work groups in Z dimension
   * @param pushConstants  Optional per-dispatch push-constant bytes (the
   *                       Vulkan form of CUDA by-value kernel arguments),
   *                       recorded with vkCmdPushConstants at offset 0 for the
   *                       compute stage right before vkCmdDispatch. The bytes
   *                       are copied into the command buffer, so each replay
   *                       re-issues the recorded values. nullptr / 0 = none.
   *                       `layout` must have been created with a
   *                       push-constant range of at least pushConstantBytes
   *                       (VulkanPipelineCache::acquire pushConstantBytes).
   * @param pushConstantBytes Byte count (multiple of 4) of pushConstants.
   */
  void setNextDispatchLabel(const std::string& label) { nextDispatchLabel_ = label; }

  void recordDispatch(VkPipeline pipeline, VkPipelineLayout layout,
                      VkDescriptorSet descriptorSet,
                      uint32_t groupCountX, uint32_t groupCountY,
                      uint32_t groupCountZ,
                      const void* pushConstants = nullptr,
                      uint32_t pushConstantBytes = 0);

  /**
   * Record a compute dispatch by compiling (or retrieving a cached) pipeline
   * from the given MLIR module string.
   *
   * On the first call for a (opName, mlirModuleStr) pair the MLIR module is
   * lowered to SPIR-V, a VkPipeline is created, and the result is cached in
   * pipelineCache_. Subsequent calls for the same pair reuse the cached
   * pipeline without recompilation.
   *
   * @param opName         Human-readable op name used for the cache key and
   *                       diagnostic messages.
   * @param mlirModuleStr  Textual MLIR module containing the compute kernel.
   * @param descriptorSet  Descriptor set with buffer bindings (must match the
   *                       layout created by VulkanPipelineCache).
   * @param groupCountX    Number of work groups in X dimension.
   * @param groupCountY    Number of work groups in Y dimension.
   * @param groupCountZ    Number of work groups in Z dimension.
   * @param compilationPolicy Artifact policy of the recording owner, passed
   *                       to VulkanPipelineCache::acquire unchanged.
   * @return               true on success, false if pipeline compilation fails.
   */
  bool recordDispatch(const std::string& opName,
                      const std::string& mlirModuleStr,
                      VkDescriptorSet descriptorSet,
                      uint32_t groupCountX, uint32_t groupCountY,
                      uint32_t groupCountZ,
                      const GraphCompilationPolicy& compilationPolicy);

  /**
   * Resolve (compile or reuse) a pipeline from the device-wide cache and PIN
   * it for this handle's current recording. Every pipeline whose handles are
   * recorded into this handle's command buffer must be obtained here: the
   * pin keeps the residency LRU from destroying it while the recorded buffer
   * can still be replayed. Pins of the current recording are held until the
   * next re-record completes (endCapture) or cleanup(), both after a
   * completed replay wait.
   *
   * @return false (cause in VulkanPipelineCache::lastCompileFailureReason())
   *         on any compile/artifact/Vulkan failure or when no cache is bound.
   */
  bool acquirePipeline(const std::string& opName,
                       const std::string& mlirModuleStr,
                       const GraphCompilationPolicy& compilationPolicy,
                       uint32_t pushConstantBytes,
                       VulkanResolvedPipeline& out);

  /** Pipelines pinned by this handle's current recording. */
  size_t pinnedPipelineCount() const { return pins_.size(); }

  /**
   * Record a memory barrier for compute-to-compute synchronization.
   *
   * Inserts a pipeline barrier between dispatches to ensure writes from
   * one dispatch are visible to the next.
   */
  void recordComputeBarrier();

  /**
   * Record a raw vkCmdCopyBuffer of `bytes` from `src` offset 0 to `dst`
   * offset 0 -- the DataBuffer::memcpy(z, x, 0, 0) shape (buffer-start bytes,
   * independent of array offsets/shapes/strides) of the LAYOUT contract's
   * BUFFER_BYTES storage action. The copy is bracketed by explicit barriers
   * (shader/transfer writes -> transfer reads; transfer writes -> shader and
   * transfer work), so it orders like a dispatch against any compute or
   * transfer work recorded around it in this command buffer. Counts as one
   * dispatch in getNumDispatches() and one memory op in getStatistics().
   *
   * @return false (no command recorded) when not capturing or either buffer
   *         is null / `bytes` is zero; callers treat that as a recording
   *         failure, never as an executed no-op.
   */
  bool recordBufferCopy(VkBuffer src, VkBuffer dst, VkDeviceSize bytes);

  /**
   * Record a batch of buffer-to-buffer region copies into disjoint regions of
   * `dst` with one pre-order and one post-order transfer barrier. Used by
   * contiguous leading-axis CONCAT/STACK transports so large-fanin concats
   * execute via hardware DMA without building an N-input shader.
   */
  bool recordBufferCopyRegions(const VkBuffer* srcs, const VkDeviceSize* srcOffsets,
                               const VkDeviceSize* dstOffsets, const VkDeviceSize* sizes,
                               size_t count, VkBuffer dst);

  /** Number of dispatches recorded so far (valid after endCapture). */
  int getNumDispatches() const { return numDispatches_; }

  /** Number of raw buffer copies recorded so far (valid after endCapture). */
  int getNumBufferCopies() const { return numBufferCopies_; }

  /**
   * True when this handle has at least one recorded compute dispatch and
   * therefore replay() will execute GPU work. A false result is valid for a
   * captured segment containing only view/identity aliases: replay remains a
   * zero-compute metadata operation, matching CUDA DSP. Callers must reject an
   * empty command buffer only when the segment itself contains compute slots.
   */
  bool replayDoesCompute() const { return numDispatches_ > 0; }

  /**
   * Return the device-wide MLIR pipeline cache (bound in initVulkan()).
   * Used by VulkanSegmentRecorder to compile and cache op pipelines.
   */
  VulkanPipelineCache* getPipelineCache() const { return pipelineCache_; }

  /** Attach a recorder for Vulkan-native segment dispatch. */
  void setRecorder(std::unique_ptr<VulkanSegmentRecorder> recorder) {
    recorder_ = std::move(recorder);
  }

  /** Transfer sole ownership from a raw-pointer producer; caller must not delete it. */
  void adoptRecorder(VulkanSegmentRecorder* recorder) {
    recorder_.reset(recorder);
  }

  /** Return the attached recorder, or nullptr if none. */
  VulkanSegmentRecorder* getRecorder() const { return recorder_.get(); }

  /** Release and return ownership of the recorder (caller takes it). */
  std::unique_ptr<VulkanSegmentRecorder> releaseRecorder() {
    return std::move(recorder_);
  }

  // -- Android lifecycle management -----------------------------------------

  /**
   * Suspend Vulkan resources on device loss (pause event).
   * Invalidates command buffers and cleans up device-specific state.
   */
  void suspend();

  /**
   * Resume Vulkan execution after device loss (resume event).
   * Reinitializes Vulkan if necessary.
   */
  void resume();

  /**
   * Check if device has been lost.
   * @return true if device loss was detected, false otherwise
   */
  bool isDeviceLost() const;

  /**
   * Human-readable detail for the most recent replay() failure (e.g. which
   * Vulkan call failed and its VkResult), or empty if replay() has not yet
   * failed. Lets callers (NativeDynamicShapePlan.cpp's segment-execution
   * fail() path) surface the exact driver-level cause of a
   * "vulkan_replay_submission_failed" error instead of a bare status code.
   */
  const std::string& lastReplayFailureReason() const {
    return lastReplayFailureReason_;
  }

  // -- Backend teardown (vulkanSuspend / device loss) -----------------------

  /**
   * Release the Vulkan objects of EVERY live replay handle while the logical
   * devices they borrow still exist, and invalidate each handle permanently.
   * Called by vulkanSuspend() (and vulkanResume() after a device loss) after
   * every context's queue was drained and BEFORE
   * VulkanDeviceContext::destroyAll(): a handle that kept its command pool,
   * workspace or recorder past that point would destroy them on a dead
   * VkDevice later. An invalidated handle refuses beginCapture()/replay()
   * with a clear reason; its owning plan must be rebuilt. Returns the number
   * of handles invalidated by this call.
   */
  static int invalidateAllForDeviceTeardown();

  /** Live (constructed, not yet destroyed) replay handles. */
  static int liveHandleCount();

  /** True once invalidateAllForDeviceTeardown() released this handle. */
  bool isInvalidatedByTeardown() const { return invalidatedByTeardown_; }

 private:
  // Set by invalidateAllForDeviceTeardown(); never cleared.
  bool invalidatedByTeardown_ = false;

  ReplayState state_;
  int deviceId_;

  // Vulkan handles
  // instance_, physicalDevice_, and device_ are borrowed from the canonical
  // VulkanDeviceContext/manager and are never destroyed here.
  // cmdPool_ and cmdBuffer_ are replay-local and owned by this handle.
  VulkanDeviceContext* deviceContext_ = nullptr;
  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  uint32_t computeQueueFamily_ = 0;
  VkCommandPool cmdPool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmdBuffer_ = VK_NULL_HANDLE;

  // Completion of the most recent replay: the stream entry that carries it
  // (a fence or the device's deferred step batch). The stream's unique id
  // guards against a destroyed stream's address being reused.
  void* lastReplayStream_ = nullptr;
  uint64_t lastReplayStreamId_ = 0;
  uint64_t lastReplaySequence_ = 0;
  uint64_t replaySubmitCount_ = 0;
  mutable uint64_t replayHostWaitCount_ = 0;
  int numBarriers_ = 0;
  uint64_t captureEpoch_ = 0;

  // Workspace memory
  VkBuffer workspaceBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory workspaceMemory_ = VK_NULL_HANDLE;
  size_t workspaceSize_ = 0;

  // Host-visible staging buffers tracked for freeHostPointers
  std::vector<VkBuffer> hostBuffers_;
  std::vector<VkDeviceMemory> hostMemoryAllocations_;

  // Statistics
  int replayCount_ = 0;
  int numDispatches_ = 0;
  int numBufferCopies_ = 0;
  double captureStartTimeMs_ = 0.0;
  double captureTimeMs_ = 0.0;
  double lastReplayTimeMs_ = 0.0;

  // Detail for the most recent replay() failure; see
  // lastReplayFailureReason() above.
  std::string lastReplayFailureReason_;

  // Optional GPU timestamp query pool (allocated only when DSP_DIAG_TIMING is active).
  VkQueryPool timestampQueryPool_ = VK_NULL_HANDLE;
  uint32_t timestampQueryCapacity_ = 0;
  float timestampPeriodNs_ = 0.0f;
  bool timestampProfilingActive_ = false;
  mutable bool timestampReportedForCapture_ = false;
  std::string nextDispatchLabel_;
  struct TimestampDispatchEntry {
    std::string label;
    uint32_t groupX;
    uint32_t groupY;
    uint32_t groupZ;
  };
  std::vector<TimestampDispatchEntry> timestampEntries_;
  void reportTimestampProfile() const;

  // Device info for diagnostics
  std::string deviceName_;
  uint32_t apiVersion_ = 0;

  bool initialized_ = false;
  bool umaDetected_ = false;
  bool deviceLost_ = false;

  // Pipeline cache: compiles MLIR→SPIR-V→VkPipeline and caches results.
  // Borrowed from VulkanDeviceContext::shaderPipelineCache() in initVulkan():
  // eager execution builds a fresh handle per op call, so a handle-owned cache
  // rebuilt every pipeline on every call. The device context destroys it after
  // vkDeviceWaitIdle, the only point that proves no recorded command buffer
  // still references its pipelines.
  VulkanPipelineCache* pipelineCache_ = nullptr;

  // Residency pins on every pipeline recorded into cmdBuffer_ (current
  // recording). beginCapture() moves them to previousPins_ once the previous
  // replay is proven idle; endCapture() then drops previousPins_, so a
  // re-record that reuses the same pipelines never lets them become
  // evictable in between. cleanup() releases both after its replay wait;
  // the destructor defers both on the last replay's stream sequence when
  // that replay is still in flight (pins are never dropped unreleased).
  VulkanPipelinePins pins_;
  VulkanPipelinePins previousPins_;

  // Optional segment recorder: when set, Vulkan commands for each op have
  // been recorded and replay() will execute them (no slot-by-slot fallback).
  std::unique_ptr<VulkanSegmentRecorder> recorder_;

  /**
   * Initialize the Vulkan instance, device, queue, command pool, command
   * buffer, and fence. Called lazily on first beginCapture().
   * @return true if all Vulkan objects were created successfully
   */
  bool initVulkan();

  /**
   * Find a memory type matching the given filter and property flags.
   * @param typeFilter  Bitmask from VkMemoryRequirements::memoryTypeBits
   * @param properties  Required memory property flags
   * @return Memory type index, or UINT32_MAX if none found
   */
  uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);

  /**
   * Read the device's Unified Memory Architecture (UMA) classification from
   * VulkanDeviceContext::caps().uma (computed once per device; discrete GPUs
   * are never UMA) and report it once per device.
   */
  void detectUMA();

  /**
   * Destroy all Vulkan objects in reverse creation order.
   * Safe to call multiple times and with VK_NULL_HANDLE values.
   */
  void cleanup();

  /**
   * Destructor path for a replay still in flight on a live stream: defer the
   * pins on its sequence and move every device object to a retirement handle
   * released by that stream's completion (or discard) callback. Returns false
   * (nothing moved) when the replay's stream no longer exists.
   */
  bool retireInFlight();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_REPLAY_HANDLE_H
