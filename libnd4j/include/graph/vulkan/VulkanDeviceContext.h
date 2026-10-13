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

#ifndef LIBND4J_VULKAN_DEVICE_CONTEXT_H
#define LIBND4J_VULKAN_DEVICE_CONTEXT_H

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>
#include <graph/vulkan/VulkanDeviceManager.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

class VulkanPipelineCache;

// ---------------------------------------------------------------------------
// Device capability flags queried once at context creation time.
// ---------------------------------------------------------------------------
struct VulkanDeviceCaps {
  bool fp16           = false;  // shaderFloat16 enabled on the logical device
  bool fp64           = false;  // shaderFloat64 enabled on the logical device
  bool int64          = false;  // shaderInt64 enabled on the logical device
  bool bufferDeviceAddress = false;  // enabled feature and resolved core/KHR entry point
  bool int8           = false;  // shaderInt8 enabled on the logical device
  bool int16          = false;  // shaderInt16 enabled on the logical device
  bool storage16      = false;  // storageBuffer16BitAccess enabled on the logical device
  bool storage8       = false;  // storageBuffer8BitAccess enabled on the logical device
  bool timelineSem    = false;  // VK_KHR_timeline_semaphore or Vulkan 1.2 core
  bool memoryBudget   = false;  // VK_EXT_memory_budget
  bool extMemHost     = false;  // VK_EXT_external_memory_host (zero-copy staging)
  bool externalMemoryFd = false;  // VK_KHR_external_memory_fd enabled and usable
  bool externalSemaphoreFd = false;  // VK_KHR_external_semaphore_fd enabled and usable
  bool externalMemoryDedicatedOnly = false;  // exported buffers require dedicated allocation
  uint32_t subgroupSize = 0;    // physical subgroup size
  uint32_t apiVersion = 0;      // negotiated API version (VK_API_VERSION_*)
  uint32_t computeQueueFamily  = UINT32_MAX;
  uint32_t transferQueueFamily = UINT32_MAX;  // dedicated transfer queue, or UINT32_MAX
  // VkPhysicalDeviceLimits.maxComputeWorkGroupCount[0..2], copied verbatim from the
  // same VkPhysicalDeviceProperties2 query already used for subgroup size. Used to
  // admission-reject dispatch geometry that would exceed the device's compute grid
  // (e.g. a single-dispatch row sweep over an oversized vocabulary) instead of
  // silently truncating or wrapping it. 0 means "not yet queried".
  uint32_t maxComputeWorkGroupCount[3] = {0, 0, 0};
  // VkPhysicalDeviceLimits workgroup bounds (CUDA maxThreadsPerBlock /
  // sharedMemPerBlock analogs) from the same query. 0 means "not yet queried".
  uint32_t maxComputeWorkGroupInvocations = 0;
  uint32_t maxComputeWorkGroupSizeX = 0;
  uint32_t maxComputeSharedMemorySize = 0;
  // VkPhysicalDeviceLimits storage-buffer descriptor bounds from the same
  // query. Every recorded kernel operand (input, output, and any
  // recorder-owned scratch) is one STORAGE_BUFFER binding of the compute
  // stage, so these bound how many operands ONE dispatch may bind. 0 means
  // "not yet queried". Read through vulkanMaxStorageBuffersPerDispatch().
  uint32_t maxPerStageDescriptorStorageBuffers = 0;
  uint32_t maxDescriptorSetStorageBuffers = 0;
  // VkPhysicalDeviceLimits.maxStorageBufferRange: the largest `range` one
  // STORAGE_BUFFER descriptor may bind (a uint32_t limit -- Vulkan has no
  // 64-bit storage-buffer range; the spec minimum is 2^27 bytes). A binding
  // wider than this is undefined behaviour, so every recorded binding is
  // admission-checked against it (vulkanStorageBindingFits) and an operand
  // that does not fit is bound as a window. 0 means "not yet queried".
  uint32_t maxStorageBufferRange = 0;
  // VkPhysicalDeviceLimits.minStorageBufferOffsetAlignment: a STORAGE_BUFFER
  // descriptor's `offset` must be a multiple of it (windowed bindings).
  uint64_t minStorageBufferOffsetAlignment = 0;
  // VkPhysicalDeviceMaintenance4Properties.maxBufferSize (Vulkan 1.3 core or
  // VK_KHR_maintenance4): the largest VkBuffer the device creates. 0 means
  // the device does not report it (pre-1.3 without maintenance4).
  uint64_t maxBufferSize = 0;
  // VkPhysicalDeviceLimits.maxPushConstantsSize (bytes).
  uint32_t maxPushConstantsSize = 0;
  // Unified memory architecture: device-local memory the host can map
  // directly. Classified once per device context by vulkanDeviceIsUma().
  bool uma = false;
};

/**
 * Storage-buffer bindings one compute dispatch may carry on this device: the
 * smaller of the per-stage and per-set limits (a recorded kernel uses one
 * descriptor set holding only compute-stage storage buffers). 0 when the
 * limits were not queried.
 */
inline uint32_t vulkanMaxStorageBuffersPerDispatch(const VulkanDeviceCaps& caps) {
  const uint32_t perStage = caps.maxPerStageDescriptorStorageBuffers;
  const uint32_t perSet = caps.maxDescriptorSetStorageBuffers;
  if (perStage == 0) return perSet;
  if (perSet == 0) return perStage;
  return perStage < perSet ? perStage : perSet;
}

/**
 * True when the physical device has a single memory system shared with the
 * host, so a HOST_VISIBLE|DEVICE_LOCAL memory type is ordinary device memory
 * and a workspace there needs no staging (integrated/mobile GPUs, CPU devices).
 * A discrete GPU is never UMA, even though it exposes HOST_VISIBLE|DEVICE_LOCAL
 * through its PCIe BAR window (256 MiB, or all of VRAM with Resizable BAR).
 * That window is a small separate heap on non-ReBAR boards, and host access to
 * it crosses PCIe either way.
 */
inline bool vulkanDeviceIsUma(VkPhysicalDeviceType deviceType,
                              const VkPhysicalDeviceMemoryProperties& memProps) {
  if (deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return false;
  const VkMemoryPropertyFlags umaFlags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((memProps.memoryTypes[i].propertyFlags & umaFlags) == umaFlags) return true;
  }
  return false;
}

/**
 * CUDA-style block size for a multi-invocation Vulkan kernel: the largest
 * power of two <= preferred that the device admits as a 1-D workgroup
 * (maxComputeWorkGroupInvocations and maxComputeWorkGroupSize[0]) and whose
 * workgroup scratch of bytesPerInvocation fits maxComputeSharedMemorySize.
 * Mirrors the CUDA launch-dims policy (LaunchDims.cu clamps the named block
 * size to the device) instead of hardcoding one device's number. Returns 1
 * only when the limits are unknown. The chosen size is part of the emitted
 * MLIR (nd4j.workgroup_size), so it is part of the pipeline-cache key.
 */
inline int64_t vulkanWorkgroupSize(const VulkanDeviceCaps& caps,
                                   int64_t preferred = 256,
                                   int64_t bytesPerInvocation = 0) {
  int64_t limit = static_cast<int64_t>(caps.maxComputeWorkGroupInvocations);
  if (caps.maxComputeWorkGroupSizeX != 0) {
    limit = std::min<int64_t>(limit, caps.maxComputeWorkGroupSizeX);
  }
  if (bytesPerInvocation > 0 && caps.maxComputeSharedMemorySize != 0) {
    limit = std::min<int64_t>(
        limit, static_cast<int64_t>(caps.maxComputeSharedMemorySize) /
                   bytesPerInvocation);
  }
  if (limit <= 0) return 1;
  int64_t size = 1;
  while (size * 2 <= preferred && size * 2 <= limit) size *= 2;
  return size;
}

// ---------------------------------------------------------------------------
// VulkanDeviceContext — the LaunchContext analog for Vulkan (ADR-0111 §2)
//
// Lazily created per-device singleton bundle owning:
//   - VkDevice with features enabled per VulkanDeviceCaps.
//   - Compute and optional dedicated transfer VkQueue.
//   - Per-thread VkCommandPool registry (command pools are externally
//     synchronized — may NOT be shared across threads, unlike CUDA streams).
//   - Per-device descriptor-pool arena and VkPipelineCache.
//   - Timeline semaphore (when apiVersion >= 1.2 or VK_KHR_timeline_semaphore
//     is available) as the device's ordering spine.  This semaphore drives the
//     VulkanMemoryPool retire-list sweeps (Task 1 integration).
//
// VulkanDeviceContext is the canonical logical-device owner. Replay handles
// borrow its device and queue, and own only replay-local command/fence state.
// Capability checks therefore describe features enabled on the exact device
// that executes the recorded commands.
//
// Thread safety: the context itself is thread-safe (mutex on lazy init).
// Per-thread command pools are accessed only from their owning thread.
//
// Device loss: VK_ERROR_DEVICE_LOST marks the context lost and hard-fails
// ongoing work on that device.  No silent re-init.
// ---------------------------------------------------------------------------
class SD_LIB_EXPORT VulkanDeviceContext {
 public:
  /**
   * Get the per-device context for deviceId, lazily creating it.
   * Returns nullptr if Vulkan is not initialized or deviceId is invalid.
   */
  static VulkanDeviceContext* getContext(int deviceId);

  /**
   * The already-created context for deviceId, or nullptr. Never creates one,
   * so teardown code can visit live devices without resurrecting others.
   */
  static VulkanDeviceContext* existingContext(int deviceId);

  /**
   * Backend suspension (vulkanSuspend/vulkanResume). While suspended,
   * getContext() returns nullptr for every device, so all Vulkan work fails
   * hard instead of silently re-creating a logical device. Only an explicit
   * vulkanResume() clears it; that is also the only way back from a device
   * loss once the backend tore the lost device down.
   */
  static void setSuspended(bool suspended);
  static bool isSuspended();

  /**
   * Destroy all contexts (call at process exit / unit test teardown).
   * Waits for device idle before destroying.
   */
  static void destroyAll();

  /** True while any canonical logical-device context is still owned. */
  static bool hasLiveContexts();

  /**
   * Device-context generation: incremented by every destroyAll(). A cache of
   * device-resident arrays tagged with an older generation was allocated on
   * logical devices that no longer exist and must not be reused.
   */
  static uint64_t generation();

  /**
   * Register a releaser for process-wide caches of device-resident arrays
   * (idempotent per function). releaseResidentCaches() runs every releaser;
   * vulkanShutdown() calls it BEFORE the memory pool and streams shut down,
   * and destroyAll() calls it before destroying any context, so cached
   * arrays are freed through a live pool and never outlive their device.
   */
  static void addResidentCacheReleaser(void (*releaser)());
  static void releaseResidentCaches();

  ~VulkanDeviceContext();

  // Non-copyable, non-movable
  VulkanDeviceContext(const VulkanDeviceContext&) = delete;
  VulkanDeviceContext& operator=(const VulkanDeviceContext&) = delete;

  // ── Device identity ──────────────────────────────────────────────────

  int deviceId() const { return deviceId_; }
  VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
  VkDevice device() const { return device_; }
  const VulkanDeviceCaps& caps() const { return caps_; }

  /**
   * True exactly once per device context: the caller that gets true reports
   * the device's memory model (caps().uma). Every replay handle borrows this
   * context, so the report is not repeated per handle.
   */
  bool claimMemoryModelReport() {
    return !memoryModelReported_.exchange(true, std::memory_order_acq_rel);
  }

  /** True only when this logical device can export/import both memory and semaphores. */
  bool hasExternalDeviceSharing() const {
    return caps_.externalMemoryFd && caps_.externalSemaphoreFd &&
           getMemoryFdFn_ != nullptr && getMemoryFdPropertiesFn_ != nullptr &&
           getSemaphoreFdFn_ != nullptr && importSemaphoreFdFn_ != nullptr;
  }

  /** GPU virtual address of a bound, address-enabled buffer; zero when unavailable. */
  VkDeviceAddress bufferAddress(VkBuffer buffer) const {
    if (!caps_.bufferDeviceAddress || bufferDeviceAddressFn_ == nullptr ||
        buffer == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE) return 0;
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return bufferDeviceAddressFn_(device_, &info);
  }

  PFN_vkGetMemoryFdKHR getMemoryFdFn() const { return getMemoryFdFn_; }
  PFN_vkGetMemoryFdPropertiesKHR getMemoryFdPropertiesFn() const {
    return getMemoryFdPropertiesFn_;
  }
  PFN_vkGetSemaphoreFdKHR getSemaphoreFdFn() const { return getSemaphoreFdFn_; }
  PFN_vkImportSemaphoreFdKHR importSemaphoreFdFn() const {
    return importSemaphoreFdFn_;
  }

  // ── Queues ────────────────────────────────────────────────────────────

  /**
   * Submit to the canonical compute queue with Vulkan-required host external
   * synchronization shared by replay, transfers, and DSP execution. Any
   * deferred batch (see beginDeferredSubmission) is flushed first, so a direct
   * submission can never overtake work that was logically enqueued before it.
   */
  VkResult submitCompute(uint32_t submitCount,
                         const VkSubmitInfo* submitInfos, VkFence fence,
                         uint64_t* queueOrder = nullptr);

  /**
   * Queue-order ticket of the most recent submission (direct or deferred).
   * Tickets are assigned in the order work reaches (or is guaranteed to
   * reach) the canonical queue, so an entry whose ticket equals this value
   * completes after every earlier submission on the device -- the proof
   * VulkanExecutionStream::retireAllocation needs to piggyback a free.
   */
  uint64_t latestQueueOrder() const {
    return queueOrderTicket_.load(std::memory_order_acquire);
  }

  /** Wait for the canonical compute queue through the same synchronization. */
  VkResult waitComputeIdle();

  // ── Deferred step submission (CUDA in-order stream batching) ──────────
  //
  // CUDA enqueues a whole decode step (graph launches, H2D parameter copies,
  // sampler kernels) on one in-order stream and the host blocks once, at the
  // token readback. The Vulkan analog: while a window is open on the calling
  // thread, stream submissions that need no semaphore wait are appended to one
  // pending batch instead of reaching vkQueueSubmit. The batch goes to the
  // queue as ONE vkQueueSubmit (every command buffer in a single VkSubmitInfo,
  // in enqueue order, signalling the submission timeline) when the host must
  // observe completion (waitSubmission), when any direct submission would
  // otherwise overtake it, or when the outermost window closes. Requires a
  // timeline semaphore; without one streams submit each entry directly, still
  // without host waits.

  /**
   * Open or nest the deferred-submission window for the calling thread.
   * Returns false (nothing opened; do not call endDeferredSubmission) when the
   * device has no submission timeline, is lost, or another thread owns the
   * window.
   */
  bool beginDeferredSubmission();

  /** Close one nesting level; the outermost close flushes the batch. */
  VkResult endDeferredSubmission();

  /**
   * Append commandBuffer (may be VK_NULL_HANDLE for a pure ordering marker) to
   * the open batch when the calling thread owns the window. On success
   * `value` is the submission-timeline value that proves its completion.
   */
  bool deferSubmission(VkCommandBuffer commandBuffer, uint64_t& value,
                       uint64_t* queueOrder = nullptr);

  /** Submit the pending batch now (no-op when nothing is pending). */
  VkResult flushDeferredSubmission();

  enum class SubmissionStatus { PENDING, COMPLETE, FAILED };

  /** Non-blocking completion query for a value returned by deferSubmission. */
  SubmissionStatus submissionStatus(uint64_t value);

  /**
   * Block until `value` completes, flushing its batch first when it is still
   * pending. Counts one host wait when the host actually has to block.
   */
  VkResult waitSubmission(uint64_t value);

  bool hasSubmissionTimeline() const { return submissionTimeline_ != VK_NULL_HANDLE; }

  // ── Submission/synchronization counters (DSP_DIAG + structure tests) ──

  /**
   * Record one host-side blocking wait on this device's queue work. A wait
   * made while the calling thread is inside a VulkanTeardownWaitScope (plan /
   * segment resource release, replay-handle destruction, stream destruction)
   * is also counted in teardownHostWaitCount(), which plan/handle teardown
   * keeps at 0 by contract (it is handle-scoped and stream-ordered).
   * Every wait is also counted process-wide (processHostWaitCount() /
   * processTeardownHostWaitCount()), which outlives the context: backend
   * suspension destroys every context, and its own waits must stay countable.
   */
  void noteHostWait() {
    hostWaitCount_.fetch_add(1, std::memory_order_relaxed);
    processHostWaitCount_.fetch_add(1, std::memory_order_relaxed);
    if (teardownWaitScopeDepth() > 0) {
      teardownHostWaitCount_.fetch_add(1, std::memory_order_relaxed);
      processTeardownHostWaitCount_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  /** Host waits on every Vulkan device since process start (all contexts, live or destroyed). */
  static uint64_t processHostWaitCount() {
    return processHostWaitCount_.load(std::memory_order_relaxed);
  }
  /** The part of processHostWaitCount() made inside a VulkanTeardownWaitScope. */
  static uint64_t processTeardownHostWaitCount() {
    return processTeardownHostWaitCount_.load(std::memory_order_relaxed);
  }
  /**
   * Calling thread's VulkanTeardownWaitScope nesting depth. Thread-local, so
   * a host wait another thread makes concurrently (another plan's result read)
   * is never attributed to teardown.
   */
  static int& teardownWaitScopeDepth() {
    static thread_local int depth = 0;
    return depth;
  }
  /** Host waits on this device made inside a VulkanTeardownWaitScope. */
  uint64_t teardownHostWaitCount() const {
    return teardownHostWaitCount_.load(std::memory_order_relaxed);
  }
  /** Record pipeline barriers executed by a replayed command buffer. */
  void noteReplayBarriers(uint64_t barriers) {
    replayBarrierCount_.fetch_add(barriers, std::memory_order_relaxed);
  }
  uint64_t queueSubmitCount() const { return queueSubmitCount_.load(std::memory_order_relaxed); }
  uint64_t hostWaitCount() const { return hostWaitCount_.load(std::memory_order_relaxed); }
  uint64_t deferredFlushCount() const { return deferredFlushCount_.load(std::memory_order_relaxed); }
  uint64_t deferredEntryCount() const { return deferredEntryCount_.load(std::memory_order_relaxed); }
  uint64_t replayBarrierCount() const { return replayBarrierCount_.load(std::memory_order_relaxed); }

  // ── Per-thread command pools ──────────────────────────────────────────

  /**
   * Obtain (or lazily create) the command pool for the calling thread on
   * this device.  May NOT be shared across threads.
   */
  VkCommandPool getThreadCommandPool();

  /** Release the command pool for the calling thread (call on thread exit). */
  void releaseThreadCommandPool();

  // ── Descriptor pool ──────────────────────────────────────────────────

  /** The per-device descriptor pool arena. */
  VkDescriptorPool descriptorPool() const { return descriptorPool_; }

  /**
   * Allocate/free descriptor sets through the device context so all users
   * obey Vulkan's external-synchronization rule for a shared descriptor pool.
   */
  VkResult allocateDescriptorSets(const VkDescriptorSetAllocateInfo* allocateInfo,
                                  VkDescriptorSet* descriptorSets);
  VkResult freeDescriptorSets(uint32_t descriptorSetCount,
                              const VkDescriptorSet* descriptorSets);

  // ── Pipeline cache ────────────────────────────────────────────────────

  /**
   * The per-device VkPipelineCache.  Pipeline/JIT caches MUST be keyed by
   * deviceId — never share across devices (the JIT/ZLUDA lesson).
   */
  VkPipelineCache pipelineCache() const { return pipelineCache_; }

  /**
   * Persist the driver VkPipelineCache blob to disk (ADR 0115 Tier 2).
   * One blob per physical device, keyed by vendorID/deviceID/driverVersion/
   * pipelineCacheUUID. Safe no-op when persistence is disabled, the context
   * is uninitialized or lost, or the blob size is unchanged since the last
   * flush. Called after replay finalization (kill-safety on mobile) and at
   * context destroy.
   */
  bool savePipelineCacheBlob();

  /** Device-lifetime MLIR/SPIR-V shader cache shared by eager native kernels. */
  VulkanPipelineCache* shaderPipelineCache() const {
    return shaderPipelineCache_.get();
  }

  // ── Timeline semaphore (ordering spine) ───────────────────────────────

  /**
   * Whether this device supports timeline semaphores (Vulkan 1.2 core or
   * VK_KHR_timeline_semaphore extension).
   */
  bool hasTimelineSemaphore() const { return timelineSemaphore_ != VK_NULL_HANDLE; }

  /**
   * Advance the device timeline by signalling `value` via host.
   * Used to drive VulkanMemoryPool::sweep() after confirmed submission.
   */
  void signalTimeline(uint64_t value);

  /**
   * Block the host until the device timeline reaches `value`.
   * Timeout in nanoseconds (default: 5 seconds).
   */
  bool waitTimeline(uint64_t value, uint64_t timeoutNs = 5000000000ULL);

  /**
   * Query the current device timeline value without blocking.
   */
  uint64_t queryTimeline() const;

  /**
   * Increment and return the next timeline value to use for a submission.
   * Thread-safe.
   */
  uint64_t nextTimelineValue() { return nextTimelineValue_.fetch_add(1, std::memory_order_relaxed) + 1; }

  /**
   * Convenience: submit work and advance the device timeline, then sweep the
   * memory pool for entries whose timeline has passed.
   */
  void submitAndSweep(VkSubmitInfo submitInfo, uint64_t timelineValue);

  // ── Device loss ───────────────────────────────────────────────────────

  // A lost context rejects every later submission with VK_ERROR_DEVICE_LOST
  // (submitCompute, the deferred batch flush, waitComputeIdle), whether the
  // loss was reported by the driver or injected by vulkanInjectDeviceLost().
  bool isLost() const { return lost_.load(std::memory_order_acquire); }
  void markLost() { lost_.store(true, std::memory_order_release); }

  /**
   * Teardown-only drain: vkDeviceWaitIdle on the logical device even when the
   * context is marked lost. An injected loss leaves the GPU running work
   * submitted before the injection; nothing that work touches may be freed
   * until it finished. A real loss returns VK_ERROR_DEVICE_LOST at once.
   */
  VkResult waitDeviceIdleForTeardown();

 private:
  explicit VulkanDeviceContext(int deviceId);

  bool initialize();
  void destroy();

  // Find queue families on the physical device.
  uint32_t findComputeQueueFamily() const;
  uint32_t findTransferQueueFamily(uint32_t computeFamily) const;

  // Build the required/optional extension lists based on device caps.
  std::vector<const char*> selectExtensions(
      const std::vector<VkExtensionProperties>& available);

  // ── State ────────────────────────────────────────────────────────────

  int              deviceId_       = -1;
  VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
  VkDevice         device_         = VK_NULL_HANDLE;
  VulkanDeviceCaps caps_;

  VkQueue  computeQueue_  = VK_NULL_HANDLE;
  VkQueue  transferQueue_ = VK_NULL_HANDLE;
  mutable std::mutex computeQueueMtx_;

  // Per-thread command pool registry.
  mutable std::mutex          cmdPoolMtx_;
  std::unordered_map<std::thread::id, VkCommandPool> cmdPools_;

  // Fences whose wait failed are retained until device teardown proves idle.
  mutable std::mutex          unresolvedFenceMtx_;
  std::vector<VkFence>        unresolvedFences_;

  VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
  mutable std::mutex descriptorPoolMtx_;
  VkPipelineCache  pipelineCache_  = VK_NULL_HANDLE;
  // Tier-2 blob persistence state (ADR 0115): serializes flushes and skips
  // rewrites when vkGetPipelineCacheData reports an unchanged size.
  mutable std::mutex pipelineCacheBlobMtx_;
  size_t lastSavedPipelineCacheBytes_ = 0;
  std::unique_ptr<VulkanPipelineCache> shaderPipelineCache_;

  // Timeline semaphore (VK_NULL_HANDLE when not supported). Entry points
  // are resolved from the exact core-or-KHR capability path enabled on VkDevice.
  VkSemaphore                       timelineSemaphore_ = VK_NULL_HANDLE;
  PFN_vkSignalSemaphore             signalSemaphoreFn_ = nullptr;
  PFN_vkWaitSemaphores              waitSemaphoresFn_ = nullptr;
  PFN_vkGetSemaphoreCounterValue    getSemaphoreCounterValueFn_ = nullptr;
  PFN_vkGetBufferDeviceAddress       bufferDeviceAddressFn_ = nullptr;

  // Cross-device Vulkan sharing. These entry points are resolved only when the
  // exact logical device enabled the corresponding opaque-FD extensions.
  PFN_vkGetMemoryFdKHR              getMemoryFdFn_ = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR    getMemoryFdPropertiesFn_ = nullptr;
  PFN_vkGetSemaphoreFdKHR           getSemaphoreFdFn_ = nullptr;
  PFN_vkImportSemaphoreFdKHR        importSemaphoreFdFn_ = nullptr;

  std::mutex                        timelineSignalMtx_;
  std::atomic<uint64_t>             nextTimelineValue_{0};

  // Deferred step submission. submissionTimeline_ is queue-signalled only (the
  // host-signalled timelineSemaphore_ above drives pool sweeps), so its counter
  // reaching V proves every batch through V executed. Lock order:
  // deferredMtx_ -> computeQueueMtx_; the context never calls into streams.
  VkResult flushDeferredLocked();
  VkSemaphore                       submissionTimeline_ = VK_NULL_HANDLE;
  std::mutex                        deferredMtx_;
  std::atomic<bool>                 deferredPending_{false};
  std::atomic<bool>                 deferredWindowActive_{false};
  std::thread::id                   deferredOwner_;
  int                               deferredDepth_ = 0;
  bool                              deferredBatchOpen_ = false;
  uint64_t                          deferredBatchValue_ = 0;
  uint64_t                          lastSubmissionValue_ = 0;
  std::vector<VkCommandBuffer>      deferredCommandBuffers_;
  std::vector<uint64_t>             failedSubmissionValues_;
  std::atomic<uint64_t>             completedSubmissionValue_{0};
  // Assigned under computeQueueMtx_ (deferred entries also set deferredPending_
  // under it), so ticket order is queue order. See latestQueueOrder().
  std::atomic<uint64_t>             queueOrderTicket_{0};

  std::atomic<uint64_t>             queueSubmitCount_{0};
  std::atomic<uint64_t>             hostWaitCount_{0};
  std::atomic<uint64_t>             teardownHostWaitCount_{0};
  std::atomic<uint64_t>             deferredFlushCount_{0};
  std::atomic<uint64_t>             deferredEntryCount_{0};
  std::atomic<uint64_t>             replayBarrierCount_{0};

  std::atomic<bool>         lost_{false};
  std::atomic<bool>         memoryModelReported_{false};

  // Global context registry (indexed by deviceId).
  static std::mutex                                contextsMtx_;
  static std::vector<std::unique_ptr<VulkanDeviceContext>> contexts_;
  static std::atomic<uint64_t>                     generation_;
  static std::atomic<bool>                         suspended_;
  // Process-wide host-wait counters (see noteHostWait()).
  static std::atomic<uint64_t>                     processHostWaitCount_;
  static std::atomic<uint64_t>                     processTeardownHostWaitCount_;
  static std::mutex                                releasersMtx_;
  static std::vector<void (*)()>                   releasers_;
};

/**
 * RAII marker for plan/handle teardown code paths: while one is alive on the
 * calling thread, every VulkanDeviceContext::noteHostWait() on that thread is
 * also counted as a teardown host wait (teardownHostWaitCount(), reported as
 * `teardownHostWaits=` in Vulkan plan stats). Nests.
 */
class VulkanTeardownWaitScope {
 public:
  VulkanTeardownWaitScope() { ++VulkanDeviceContext::teardownWaitScopeDepth(); }
  ~VulkanTeardownWaitScope() { --VulkanDeviceContext::teardownWaitScopeDepth(); }
  VulkanTeardownWaitScope(const VulkanTeardownWaitScope&) = delete;
  VulkanTeardownWaitScope& operator=(const VulkanTeardownWaitScope&) = delete;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_DEVICE_CONTEXT_H
