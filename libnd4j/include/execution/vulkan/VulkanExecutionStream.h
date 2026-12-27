/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_EXECUTION_STREAM_H
#define LIBND4J_VULKAN_EXECUTION_STREAM_H

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

class VulkanDeviceContext;
struct VulkanAllocRecord;

/**
 * A real Vulkan execution stream.
 *
 * Every stream owns a command pool and an ordered list of fence-backed queue
 * submissions. All streams for a device submit through that device context's
 * canonical queue, so Vulkan queue order provides CUDA-style same-device stream
 * ordering without host-side queue-idle calls. Async transfer staging and
 * deferred frees live until their submission fence completes.
 */
class SD_LIB_EXPORT VulkanExecutionStream {
 public:
  /**
   * Create a caller-owned stream. A stream an earlier owner handed back with
   * retire() is reused (under a fresh uniqueId) once everything it carried has
   * completed; otherwise a new one is created.
   */
  static VulkanExecutionStream* create(int deviceId);
  /** Synchronize the stream (host wait on its own work), then destroy it. */
  static bool destroy(VulkanExecutionStream* stream);
  /**
   * Non-blocking release of a caller-owned stream: the cudaStreamDestroy
   * contract (returns at once; work already queued still runs to completion
   * and its stream-ordered releases -- releaseAfterQueuedWork, retireAllocation
   * -- still fire) without the host wait destroy() pays. The stream stays
   * active until its queued work retires, so a (stream, uniqueId, sequence)
   * recorded against it keeps resolving through isComplete(); create() on the
   * same device then reuses it under a new uniqueId, and destroyAll() frees it.
   * Never waits on the device or on any other stream. The caller must not
   * submit to the stream after this call.
   */
  static bool retire(VulkanExecutionStream* stream);
  static VulkanExecutionStream* fromOpaque(void* stream, bool allowDefault = true);
  static VulkanExecutionStream* defaultExecution(int deviceId);
  static VulkanExecutionStream* defaultCopy(int deviceId);

  /**
   * Return the stream bound to this thread, or the device's execution stream
   * when no explicit binding exists. This is the capture-safe stream lookup
   * used by Vulkan helpers whose legacy interface does not carry a stream.
   */
  static VulkanExecutionStream* currentOrDefault(int deviceId = -1);

  /** Bind an active stream to this thread and return the previous binding. */
  static VulkanExecutionStream* setCurrent(VulkanExecutionStream* stream);

  static bool synchronizeDevice(int deviceId);
  static void destroyAll();

  /**
   * Query whether a direct Vulkan copy is legal for the two device contexts.
   * Opaque-FD import/export is restricted to logical devices backed by the same
   * underlying physical device. Distinct physical devices require a shared
   * device-group VkDevice with heap-specific peer-memory support.
   */
  static bool isCrossDeviceCopySupported(int srcDeviceId, int dstDeviceId,
                                         std::string* reason = nullptr);

  /**
   * Whether data can be moved between the two device contexts at all: both
   * logical devices exist and are not lost. A pair without a direct path
   * (isCrossDeviceCopySupported) is copied through host memory
   * (VulkanMemoryPool::copyDeviceToDeviceThroughHost), the same way CUDA's
   * peer copy is staged by the driver between GPUs without P2P access.
   */
  static bool isCrossDeviceTransferAvailable(int srcDeviceId, int dstDeviceId,
                                             std::string* reason = nullptr);

  /**
   * Whether a stream on dstDeviceId can copy straight out of the source
   * allocation: its own device's memory, or memory exported for opaque-FD
   * import between logical devices of one physical device. Anything else has
   * to go through host memory.
   */
  static bool canReadDirectly(const VulkanAllocRecord& source, int dstDeviceId);

  ~VulkanExecutionStream();

  VulkanExecutionStream(const VulkanExecutionStream&) = delete;
  VulkanExecutionStream& operator=(const VulkanExecutionStream&) = delete;

  int deviceId() const { return deviceId_; }
  bool isActive() const;
  uint64_t lastSequence() const;
  /** True when this stream holds a submission at or after `queueOrder`; writes its sequence. */
  bool latestSequenceCoversQueueOrder(uint64_t queueOrder, uint64_t& outSequence) const;

  /** NativeOps copy flags: 0 H2H, 1 H2D, 2 D2H, 3 D2D. */
  bool enqueueCopy(void* dst, const void* src, VkDeviceSize bytes, int direction,
                   VkDeviceSize dstOffset = 0, VkDeviceSize srcOffset = 0);

  /**
   * Same-device D2D scatter/gather copy: ONE vkCmdCopyBuffer carrying every
   * region in ONE submission. Region offsets are byte offsets relative to the
   * dst / src pointers (view interiors are folded in here, like enqueueCopy).
   * Used for strided views a single range cannot express -- the rows of the
   * last sequence position of a [B, S, V] array, or rows x stop-id element
   * writes of a dtype sentinel -- without a kernel, a host round trip or one
   * submission per region. Destination regions must be pairwise disjoint,
   * and no destination region may overlap a source region.
   */
  bool enqueueDeviceCopyRegions(void* dst, const void* src,
                                const std::vector<VkBufferCopy>& regions);

  /** Byte-wise device memset, preserving stream ordering for every byte count. */
  bool enqueueFill(void* dst, int value, VkDeviceSize bytes, VkDeviceSize dstOffset = 0);

  /** 32-bit word device fill via vkCmdFillBuffer (requires 4-byte aligned offset and length). */
  bool enqueueFillU32(void* dst, uint32_t wordPattern, VkDeviceSize bytes, VkDeviceSize dstOffset = 0);

  /** Cross-device staged transport. Enqueues both legs, with no calling-thread wait. */
  bool enqueueCopyThroughHost(void* dst, const void* src, VkDeviceSize bytes,
                              VkDeviceSize dstOffset = 0, VkDeviceSize srcOffset = 0);

  /** Order subsequent work after producer's currently queued work, including across devices. */
  bool orderAfter(VulkanExecutionStream* producer);

  /**
   * Submit an externally owned, executable command buffer. The caller must keep
   * it alive and must not reset it before waitThrough(sequence) completes.
   * `onSuccess` belongs to THIS original submission, installed atomically with
   * its pending entry. It runs only after its fence/timeline proves success,
   * never on rejection, failed deferred batches, discard, or device loss.
   * A later successful sequence/marker does not attest this submission.
   */
  uint64_t submitExternal(VkCommandBuffer commandBuffer);
  uint64_t submitExternal(VkCommandBuffer commandBuffer, std::function<void()> onSuccess);

  /**
   * Record and submit one stream-owned command buffer. Cleanup callbacks run
   * after its fence completes (or immediately if recording/submission fails).
   */
  uint64_t enqueueCommands(
      const std::function<bool(VkCommandBuffer)>& recorder,
      std::vector<std::function<void()>> cleanupCallbacks = {});

  /** Enqueue a host callback after all submissions previously queued here. */
  uint64_t enqueueHostCallback(std::function<void()> callback);

  bool waitThrough(uint64_t sequence);
  /** Non-blocking: true once `sequence` (and everything before it) completed. */
  bool isComplete(uint64_t sequence);
  bool synchronize();
  bool waitEvent(const class VulkanExecutionEvent& event);

  /**
   * Process-unique identity of this stream object. A stream pointer can be
   * reused by a later allocation after destroy(); callers that remember a
   * (stream, sequence) pair compare this id to know the pair is still theirs.
   */
  uint64_t uniqueId() const { return uniqueId_.load(std::memory_order_acquire); }

  /**
   * Release a pool allocation only after all work currently queued on this
   * stream completes. This is the Vulkan equivalent of cudaFreeAsync ordering.
   * The deferred free is bound to the allocation's identity (address plus
   * VulkanAllocRecord::generation) at retire time, so it can never release a
   * later allocation at the same address. A non-zero `generation` is the
   * identity the caller recorded at allocation time: when ptr's current
   * identity differs, the call is a counted no-op that returns true (see
   * VulkanMemoryPool::consumeStaleOrInvalidated()).
   */
  bool retireAllocation(void* ptr, uint64_t generation = 0);

  /**
   * Stream-ordered release of an object that work queued on THIS stream still
   * uses (cudaFreeAsync / cudaLaunchHostFunc for host-owned resources): the
   * release is attached to this stream's newest pending entry and runs once
   * that entry is retired -- completed, or discarded because it never ran or
   * the device was lost -- so no host wait and no extra queue submission is
   * needed. It runs on the completion path with this stream's lock held and
   * must not call back into this stream.
   *
   * Returns false, leaving `release` untouched, when this stream has nothing
   * in flight (everything queued here already completed) or is inactive; the
   * caller then releases the object itself.
   */
  bool releaseAfterQueuedWork(std::function<void()>& release);

 private:
  struct StagingAllocation {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    bool coherent = false;
    // Logical vkCreateBuffer size. Bucketed/rounded up so a recycled
    // allocation can satisfy any request no larger than this.
    VkDeviceSize capacity = 0;
    // steady_clock nanoseconds of the last return to stagingPool_; the idle
    // trim only releases buffers that have not been reused recently.
    int64_t pooledAtNanos = 0;
  };

  struct HostCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
  };

  struct PendingSubmission {
    uint64_t sequence = 0;
    // Exactly one completion proof: a per-submission fence, or (for work
    // appended to the device's deferred step batch) the batch's value on the
    // device submission timeline.
    VkFence fence = VK_NULL_HANDLE;
    uint64_t timelineValue = 0;
    // Device queue-order ticket (VulkanDeviceContext::latestQueueOrder).
    uint64_t queueOrder = 0;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    bool ownsCommandBuffer = false;
    std::vector<StagingAllocation> staging;
    std::vector<HostCopy> hostCopies;
    std::vector<std::function<void()>> completionCallbacks;
    std::vector<std::function<void()>> cleanupCallbacks;
  };

  explicit VulkanExecutionStream(int deviceId, bool backendOwned);

  bool initialize();
  bool createStaging(VkDeviceSize bytes, VkBufferUsageFlags usage,
                     StagingAllocation& staging);
  bool flushStaging(const StagingAllocation& staging);
  bool invalidateStaging(const StagingAllocation& staging);
  VkCommandBuffer beginOneShot();
  bool endOneShot(VkCommandBuffer commandBuffer);
  // Completed submissions return their fence and one-shot command buffer here
  // instead of destroying them: vkCreateFence/vkDestroyFence and command-buffer
  // allocate/free are kernel round trips on discrete drivers, paid on every
  // eager op, copy and event record. Both require mutex_.
  VkFence acquireFence();
  void recycleFence(VkFence fence);
  void recycleCommandBuffer(VkCommandBuffer commandBuffer);
  void destroyRecycledHandles();
  uint64_t submit(VkCommandBuffer commandBuffer, bool ownsCommandBuffer,
                  std::vector<StagingAllocation>&& staging,
                  std::vector<HostCopy>&& hostCopies,
                  std::vector<std::function<void()>>&& callbacks,
                  VkSemaphore waitSemaphore = VK_NULL_HANDLE,
                  VkPipelineStageFlags waitStage =
                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                  std::vector<std::function<void()>>&& cleanupCallbacks = {});
    bool collectCompleted(bool wait, uint64_t throughSequence);
    // Non-blocking completion status of one entry (VK_SUCCESS, VK_NOT_READY,
    // or an error), and the blocking wait on it. Neither counts a host wait:
    // synchronize()/waitThrough() count theirs through noteHostWaitRequest.
    VkResult pendingStatus(const PendingSubmission& pending);
    VkResult waitPending(const PendingSubmission& pending);
    // Counts one host wait on the device context when `sequence` is beyond
    // hostWaitedSequence_, and advances it. Requires mutex_.
    void noteHostWaitRequest(uint64_t sequence);
    void completeAndDestroy(PendingSubmission& pending);
    void discardAndDestroy(PendingSubmission& pending);
    void destroyStaging(StagingAllocation& staging);

    // Reusable staging-buffer pool. Every pooled buffer is created with both
    // transfer-src and transfer-dst usage so any bucket can satisfy either
    // direction later. All three methods require the caller to hold mutex_
    // (the same contract createStaging/destroyStaging already have).
    bool acquireStagingFromPool(VkDeviceSize bytes, StagingAllocation& staging);
    void recycleStaging(StagingAllocation&& staging);
    // Releases pooled buffers idle for at least minIdleNanos (all of them when
    // 0) until the pool holds no more than retainBytes.
    void trimStagingPool(VkDeviceSize retainBytes, int64_t minIdleNanos = 0);

  static VulkanExecutionStream* createBackendOwned(int deviceId);
  static VulkanExecutionStream* lookup(void* stream, bool includeDestroyed);
  // A retired stream on deviceId whose queued work has all retired, removed
  // from retiredStreams_ and given a fresh uniqueId; nullptr when none is
  // idle. Never blocks: a stream whose lock is busy is skipped.
  static VulkanExecutionStream* claimRetired(int deviceId);

  int deviceId_ = -1;
  // Atomic: a reused (retired, then re-created) stream gets a new identity
  // while other threads may compare it against a remembered one.
  std::atomic<uint64_t> uniqueId_{0};
  bool backendOwned_ = false;
  bool active_ = false;
  // Handed back through retire(); guarded by registryMutex_.
  bool retired_ = false;
  VulkanDeviceContext* context_ = nullptr;
  VkDevice device_ = VK_NULL_HANDLE;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;

  mutable std::mutex mutex_;
  uint64_t nextSequence_ = 1;
  uint64_t completedSequence_ = 0;
  uint64_t lastQueueOrder_ = 0;
  // Highest sequence a synchronize()/waitThrough() request has asked for.
  // completedSequence_ also advances through non-blocking polls, so it cannot
  // tell whether the host synchronized with an entry. Guarded by mutex_.
  uint64_t hostWaitedSequence_ = 0;
  // Shared by every stream on this VkDevice; host-transport failures must be
  // observed even when the caller reads the result through a sibling stream.
  std::atomic<bool>* asynchronousFailure_ = nullptr;
  std::deque<PendingSubmission> pending_;
  // Signaled-and-reset fences and executed one-shot command buffers ready for
  // reuse (bounded by kMaxRecycledHandles each).
  static constexpr size_t kMaxRecycledHandles = 64;
  std::vector<VkFence> fencePool_;
  std::vector<VkCommandBuffer> commandBufferPool_;

  // Per-device-stream staging-buffer cache. Avoids a vkCreateBuffer/
  // vkAllocateMemory/vkMapMemory round trip (and the matching teardown) on
  // every enqueueCopy/enqueueFill by recycling completed staging buffers
  // instead of destroying them.
  std::vector<StagingAllocation> stagingPool_;
  VkDeviceSize stagingPoolBytes_ = 0;
  uint32_t cachedStagingMemoryType_ = UINT32_MAX;
  bool cachedStagingCoherent_ = false;

  static std::mutex registryMutex_;
  static std::unordered_set<VulkanExecutionStream*> allStreams_;
  static std::unordered_set<VulkanExecutionStream*> activeStreams_;
  static std::vector<VulkanExecutionStream*> ownedStreams_;
  // Caller-owned streams handed back through retire(), still in
  // ownedStreams_/activeStreams_ until create() reuses them or destroyAll().
  static std::vector<VulkanExecutionStream*> retiredStreams_;
  static std::unordered_map<int, VulkanExecutionStream*> defaultExecutionStreams_;
  static std::unordered_map<int, VulkanExecutionStream*> defaultCopyStreams_;
};

/** Scope a legacy stream-less helper to the caller's Vulkan execution stream. */
class SD_LIB_EXPORT VulkanExecutionStreamGuard {
 public:
  explicit VulkanExecutionStreamGuard(VulkanExecutionStream* stream)
      : previous_(VulkanExecutionStream::setCurrent(stream)) {}
  ~VulkanExecutionStreamGuard() { VulkanExecutionStream::setCurrent(previous_); }

  VulkanExecutionStreamGuard(const VulkanExecutionStreamGuard&) = delete;
  VulkanExecutionStreamGuard& operator=(const VulkanExecutionStreamGuard&) = delete;

 private:
  VulkanExecutionStream* previous_;
};

/** Fence position recorded from a VulkanExecutionStream. */
class SD_LIB_EXPORT VulkanExecutionEvent {
 public:
  static VulkanExecutionEvent* create();
  static bool destroy(VulkanExecutionEvent* event);
  static void destroyAll();
  static VulkanExecutionEvent* fromOpaque(void* event);

  bool record(VulkanExecutionStream* stream);
  bool synchronize();
  int deviceId() const { return deviceId_; }
  bool isRecorded() const { return stream_ != nullptr || completed_; }

 private:
  VulkanExecutionEvent() = default;
  ~VulkanExecutionEvent() = default;

  mutable std::mutex mutex_;
  VulkanExecutionStream* stream_ = nullptr;
  uint64_t sequence_ = 0;
  int deviceId_ = -1;
  bool completed_ = false;

  static std::mutex registryMutex_;
  static std::unordered_set<VulkanExecutionEvent*> events_;

  friend class VulkanExecutionStream;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_EXECUTION_STREAM_H
