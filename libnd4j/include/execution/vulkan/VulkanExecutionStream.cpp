/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <execution/vulkan/VulkanExecutionStream.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/Threads.h>
#include <graph/DspDiagnostics.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <helpers/logger.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace sd {
namespace graph {

std::mutex VulkanExecutionStream::registryMutex_;
std::unordered_set<VulkanExecutionStream*> VulkanExecutionStream::allStreams_;
std::unordered_set<VulkanExecutionStream*> VulkanExecutionStream::activeStreams_;
std::vector<VulkanExecutionStream*> VulkanExecutionStream::ownedStreams_;
std::vector<VulkanExecutionStream*> VulkanExecutionStream::retiredStreams_;
std::unordered_map<int, VulkanExecutionStream*> VulkanExecutionStream::defaultExecutionStreams_;
std::unordered_map<int, VulkanExecutionStream*> VulkanExecutionStream::defaultCopyStreams_;

std::mutex VulkanExecutionEvent::registryMutex_;
std::unordered_set<VulkanExecutionEvent*> VulkanExecutionEvent::events_;

extern void vulkanEagerFlushBatchesForStream(void* streamPtr);
extern void vulkanEagerFlushBatchesForDevice(int deviceId);
extern void vulkanEagerFlushBatchesReferencing(void* ptr);
extern void vulkanEagerFlushAllBatches();
extern bool vulkanDeviceDeferredActiveOnThisThread(int deviceId);
extern bool vulkanDeviceComputeKnownIdle(int deviceId, uint64_t latestOrder);
extern void vulkanDeviceNoteQueueOrderCompleted(int deviceId, uint64_t completedOrder);
extern bool vulkanDeviceHasDeferredPending(int deviceId);

namespace {

constexpr int kFastActiveStreamCap = 8;
std::atomic<uint64_t> g_activeStreamSeq{0};
std::atomic<int> g_fastActiveStreamCount{0};
std::atomic<const VulkanExecutionStream*> g_fastActiveStreams[kFastActiveStreamCap];

// Must be called while holding VulkanExecutionStream::registryMutex_.
void publishActiveStreamSnapshotLocked(
    const std::unordered_set<VulkanExecutionStream*>& active) {
  const uint64_t seq = g_activeStreamSeq.load(std::memory_order_relaxed);
  g_activeStreamSeq.store(seq + 1ULL, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (active.size() <= static_cast<size_t>(kFastActiveStreamCap)) {
    int i = 0;
    for (const VulkanExecutionStream* s : active) {
      g_fastActiveStreams[i++].store(s, std::memory_order_relaxed);
    }
    g_fastActiveStreamCount.store(i, std::memory_order_relaxed);
  } else {
    g_fastActiveStreamCount.store(-1, std::memory_order_relaxed);
  }
  g_activeStreamSeq.store(seq + 2ULL, std::memory_order_release);
}

// Coalesced transfer batch for consecutive deferrable H2D (vkCmdUpdateBuffer) and
// same-device D2D (vkCmdCopyBuffer) operations inside a thread's active deferred
// submission window. Collapses ~52 one-shot transfer VkCommandBuffers + ~156
// global ALL_COMMANDS/HOST barriers per LLM decode token into 2 command buffers
// (one pre-replay, one post-replay) with 4 barriers.
struct BufferByteRange {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize begin = 0;
  VkDeviceSize end = 0;
};

struct SmallBufferRangeList {
  static constexpr uint32_t kInlineCap = 64;
  BufferByteRange inlineRanges[kInlineCap];
  uint32_t inlineCount = 0;
  std::vector<BufferByteRange> overflow;

  bool overlaps(VkBuffer buf, VkDeviceSize begin, VkDeviceSize end) const noexcept {
    if (begin >= end) return false;
    for (uint32_t i = 0; i < inlineCount; ++i) {
      const auto& r = inlineRanges[i];
      if (r.buffer == buf && r.begin < end && begin < r.end) return true;
    }
    for (const auto& r : overflow) {
      if (r.buffer == buf && r.begin < end && begin < r.end) return true;
    }
    return false;
  }

  void push(VkBuffer buf, VkDeviceSize begin, VkDeviceSize end) {
    if (begin >= end) return;
    if (inlineCount < kInlineCap) {
      inlineRanges[inlineCount++] = {buf, begin, end};
    } else {
      overflow.push_back({buf, begin, end});
    }
  }

  void clear() noexcept {
    inlineCount = 0;
    overflow.clear();
  }
};

struct OpenTransferBatch {
  VulkanExecutionStream* stream = nullptr;
  int deviceId = -1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  SmallBufferRangeList writtenRanges;
  SmallBufferRangeList readRanges;
  uint32_t opCount = 0;
  std::function<bool(VkCommandBuffer, bool)> flushFn;
};

std::atomic<int> g_totalOpenTransferBatches{0};

struct OpenTransferBatchesTls {
  std::vector<OpenTransferBatch> batches;
  VulkanExecutionStream* flushingStream = nullptr;

  ~OpenTransferBatchesTls() {
    if (!batches.empty()) {
      g_totalOpenTransferBatches.fetch_sub(static_cast<int>(batches.size()),
                                           std::memory_order_relaxed);
    }
  }
};

thread_local OpenTransferBatchesTls g_transferBatchesTls;

inline void pushOpenTransferBatch(OpenTransferBatch&& created) {
  auto& batches = g_transferBatchesTls.batches;
  if (batches.capacity() < 4) {
    batches.reserve(4);
  }
  batches.emplace_back(std::move(created));
  g_totalOpenTransferBatches.fetch_add(1, std::memory_order_relaxed);
}

inline OpenTransferBatch eraseOpenTransferBatchAt(size_t index) {
  auto& batches = g_transferBatchesTls.batches;
  OpenTransferBatch batch = std::move(batches[index]);
  batches.erase(batches.begin() + static_cast<std::ptrdiff_t>(index));
  g_totalOpenTransferBatches.fetch_sub(1, std::memory_order_relaxed);
  return batch;
}

inline bool rangeOverlapsList(const SmallBufferRangeList& list, VkBuffer buf,
                              VkDeviceSize begin, VkDeviceSize end) noexcept {
  return list.overlaps(buf, begin, end);
}

void recordIntraBatchTransferBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void recordCoalescedTransferPostBarrier(VkCommandBuffer cmd) {
  // Coalesced transfer batches contain only H2D vkCmdUpdateBuffer and same-device D2D
  // vkCmdCopyBuffer (never D2H), so no TRANSFER->HOST cache-flush barrier is needed.
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

bool flushOpenTransferBatchForStream(VulkanExecutionStream* stream, bool lockMutex) {
  if (g_totalOpenTransferBatches.load(std::memory_order_relaxed) == 0 || stream == nullptr) {
    return true;
  }
  auto& tls = g_transferBatchesTls;
  if (tls.batches.empty() || tls.flushingStream == stream) {
    return true;
  }
  for (size_t i = 0; i < tls.batches.size(); ++i) {
    if (tls.batches[i].stream != stream) continue;
    OpenTransferBatch batch = eraseOpenTransferBatchAt(i);
    if (batch.cmd == VK_NULL_HANDLE || !batch.flushFn) return true;
    VulkanExecutionStream* prevFlushing = tls.flushingStream;
    tls.flushingStream = stream;
    const bool ok = batch.flushFn(batch.cmd, lockMutex);
    tls.flushingStream = prevFlushing;
    return ok;
  }
  return true;
}

void flushOtherTransferBatchesForDevice(int deviceId, VulkanExecutionStream* keepStream) {
  if (g_totalOpenTransferBatches.load(std::memory_order_relaxed) == 0) return;
  auto& tls = g_transferBatchesTls;
  if (tls.batches.empty()) return;
  for (size_t i = 0; i < tls.batches.size();) {
    if (tls.batches[i].deviceId != deviceId ||
        tls.batches[i].stream == keepStream ||
        tls.batches[i].stream == tls.flushingStream) {
      ++i;
      continue;
    }
    OpenTransferBatch batch = eraseOpenTransferBatchAt(i);
    if (batch.cmd != VK_NULL_HANDLE && batch.flushFn) {
      VulkanExecutionStream* prevFlushing = tls.flushingStream;
      tls.flushingStream = batch.stream;
      (void)batch.flushFn(batch.cmd, /*lockMutex=*/true);
      tls.flushingStream = prevFlushing;
    }
  }
}

}  // namespace

void vulkanFlushTransferBatchesForDevice(int deviceId) {
  flushOtherTransferBatchesForDevice(deviceId, nullptr);
}

namespace {

std::atomic<bool> g_anyCurrentStreamSet{false};
std::atomic<VulkanExecutionStream*> g_defaultExecution0{nullptr};
std::atomic<VulkanExecutionStream*> g_defaultCopy0{nullptr};
thread_local VulkanExecutionStream* currentExecutionStream = nullptr;

std::mutex transportErrorsMutex;
std::unordered_map<VkDevice, std::atomic<bool>*> transportErrors;
std::atomic<bool>* transportErrorFor(VkDevice device) {
  std::lock_guard<std::mutex> lock(transportErrorsMutex);
  auto& state = transportErrors[device];
  if (state == nullptr) state = new std::atomic<bool>(false);
  return state;
}

// Non-peer Vulkan devices cannot share device memory. Progress their host-staged
// transport by polling independent fences, never by waiting on the execution
// thread (or taking a stream lock held by an end-of-call synchronize). The GPU
// destination waits on a host-set event, so later submissions cannot overtake
// the upload. This also supplies cross-device write-after-read dependencies.
class HostTransportProgress {
 public:
  static HostTransportProgress& instance() {
    static HostTransportProgress progress;
    return progress;
  }
  void add(std::function<bool()> poll) {
    std::lock_guard<std::mutex> lock(mutex_);
    jobs_.emplace_back(std::move(poll));
    changed_.notify_all();
  }
  void drain() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return jobs_.empty() && !polling_; });
  }
 private:
  HostTransportProgress() : worker_([this] { run(); }) {}
  ~HostTransportProgress() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      changed_.notify_all();
    }
    worker_.join();
  }
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      changed_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
      if (stopping_ && jobs_.empty()) return;
      auto jobs = std::move(jobs_);
      jobs_.clear();
      polling_ = true;
      lock.unlock();
      std::vector<std::function<bool()>> pending;
      for (auto& poll : jobs) if (!poll()) pending.emplace_back(std::move(poll));
      lock.lock();
      for (auto& poll : pending) jobs_.emplace_back(std::move(poll));
      polling_ = false;
      changed_.notify_all();
      if (!jobs_.empty()) changed_.wait_for(lock, std::chrono::microseconds(50));
    }
  }
  std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<std::function<bool()>> jobs_;
  bool polling_ = false;
  bool stopping_ = false;
  std::thread worker_;
};

struct HostTransportBridge {
  VkDevice sourceDevice = VK_NULL_HANDLE;
  VkDevice targetDevice = VK_NULL_HANDLE;
  VkFence sourceFence = VK_NULL_HANDLE;
  VkEvent ready = VK_NULL_HANDLE;
  std::atomic<int> references{1};
  std::atomic<bool> failed{false};
  std::vector<std::function<void()>> cleanup;
  ~HostTransportBridge() {
    for (auto& release : cleanup) release();
    if (sourceFence != VK_NULL_HANDLE) vkDestroyFence(sourceDevice, sourceFence, nullptr);
    if (ready != VK_NULL_HANDLE) vkDestroyEvent(targetDevice, ready, nullptr);
  }
  void release() { if (references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this; }
  bool initialize(VulkanDeviceContext* source, VkDevice target) {
    sourceDevice = source->device();
    targetDevice = target;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkEventCreateInfo eventInfo{};
    eventInfo.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    return vkCreateFence(sourceDevice, &fenceInfo, nullptr, &sourceFence) == VK_SUCCESS &&
           vkCreateEvent(targetDevice, &eventInfo, nullptr, &ready) == VK_SUCCESS;
  }
  bool start(VulkanDeviceContext* source, std::atomic<bool>* deviceFailure,
             std::function<bool()> publish = [] { return true; }) {
    VkSubmitInfo marker{};
    marker.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    if (source->submitCompute(1, &marker, sourceFence) != VK_SUCCESS) return false;
    references.fetch_add(1, std::memory_order_relaxed);
    HostTransportProgress::instance().add([this, source, deviceFailure, publish = std::move(publish)] {
      const VkResult status = vkGetFenceStatus(sourceDevice, sourceFence);
      if (status != VK_SUCCESS && status != VK_ERROR_DEVICE_LOST) return false;
      if (status != VK_SUCCESS || !publish()) {
        failed.store(true, std::memory_order_release);
        deviceFailure->store(true, std::memory_order_release);
      }
      const VkResult signalled = vkSetEvent(targetDevice, ready);
      if (signalled != VK_SUCCESS && signalled != VK_ERROR_DEVICE_LOST) return false;
      if (status == VK_ERROR_DEVICE_LOST) source->markLost();
      release();
      return true;
    });
    return true;
  }
  void recordWait(VkCommandBuffer commandBuffer) const {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdWaitEvents(commandBuffer, 1, &ready, VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 1, &barrier, 0, nullptr, 0, nullptr);
  }
};

uint64_t nextUniqueStreamId() {
  static std::atomic<uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Staging-pool sizing. DSP tiny-graph slot copies are typically a few bytes
// to a few KiB, so bucketing keeps the common case to one allocation ever per
// stream instead of one per transfer. Buffers above kMaxPoolableStagingBytes
// are rare bulk transfers; pooling them would retain large host-visible
// allocations for little reuse benefit, so they are allocated/destroyed
// directly instead of through the pool.
constexpr VkDeviceSize kMinStagingBytes = 4096;
constexpr VkDeviceSize kMaxPoolableStagingBytes = 16ull << 20;
constexpr VkDeviceSize kMaxPooledStagingBytes = 64ull << 20;
constexpr VkDeviceSize kMaxInFlightStagingBytes = 32ull << 20;
constexpr VkDeviceSize kUmaDirectUploadThreshold = 1ull << 20;
constexpr VkDeviceSize kIdleRetainStagingBytes = 4ull << 20;
// A pooled buffer is only an idle-trim candidate once it has gone unused this
// long. Trimming on every idle synchronize released the buffers a chunked or
// repeated transfer had just recycled, so every chunk paid vkAllocateMemory +
// vkMapMemory (fresh, faulting host pages) + vkFreeMemory again.
constexpr int64_t kStagingIdleTrimNanos = 2'000'000'000LL;

int64_t steadyNowNanos() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

VkDeviceSize stagingBucketSize(VkDeviceSize bytes) {
  VkDeviceSize size = std::max(bytes, kMinStagingBytes);
  VkDeviceSize power = kMinStagingBytes;
  while (power < size) power <<= 1;
  return power;
}

VkDeviceSize allocationBufferSize(VkDeviceSize logicalSize) {
  if (logicalSize == 0 ||
      logicalSize > std::numeric_limits<VkDeviceSize>::max() - 3u) {
    return 0;
  }
  return (logicalSize + 3u) & ~VkDeviceSize(3u);
}

void recordTransferBarriers(VkCommandBuffer commandBuffer, bool before) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  // Copies, fills and replays of one step share a deferred batch with no fence
  // wait between them (CUDA same-stream order), so transfer->transfer chains
  // (H2D upload then a staging D2D copy, fill then copy) need their transfer
  // writes in the source scope and transfer accesses in the destination scope.
  if (before) {
    // Host writes need no access bit here (HOST_WRITE is only valid with the HOST source stage): vkQueueSubmit
    // makes the host writes before it, an upload's staging included, visible to the commands it submits. The
    // transfer-write bit stays: it is the TRANSFER->TRANSFER dependency for a staging D2D copy or fill that
    // precedes this upload in the same deferred batch.
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
  } else {
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    // HOST_READ is omitted here for the same reason HOST_WRITE is omitted above (only valid with the HOST
    // destination stage, which ALL_COMMANDS does not cover); the dedicated hostBarrier below carries it with
    // the correct HOST destination stage instead. TRANSFER_READ/WRITE stay queued so a later transfer in the
    // same deferred batch still sees this one's writes.
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);

    // A download's staging memory is read by the host once the fence signals. HOST_READ is only a valid destination
    // access of the HOST pipeline stage (the pseudo-stage no command executes in, and which ALL_COMMANDS does not
    // include), so the writes of the copy become available to the host domain through a dependency whose destination
    // stage is HOST; without it nothing in this command buffer asks for the copy's writes to reach the host.
    VkMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier,
                         0, nullptr, 0, nullptr);
  }
}

#if !defined(_WIN32)
struct ExternalCopyResources {
  VulkanDeviceContext* sourceContext = nullptr;  // Same lifetime requirement as sourceDevice.
  VkDevice sourceDevice = VK_NULL_HANDLE;
  VkDevice targetDevice = VK_NULL_HANDLE;
  VkSemaphore sourceSemaphore = VK_NULL_HANDLE;
  VkSemaphore targetSemaphore = VK_NULL_HANDLE;
  VkFence sourceFence = VK_NULL_HANDLE;
  bool sourceSubmitted = false;
  VkBuffer targetAliasBuffer = VK_NULL_HANDLE;
  VkDeviceMemory targetAliasMemory = VK_NULL_HANDLE;
  int memoryFd = -1;
  int semaphoreFd = -1;

  ~ExternalCopyResources() {
    if (memoryFd >= 0) close(memoryFd);
    if (semaphoreFd >= 0) close(semaphoreFd);
    if (targetDevice != VK_NULL_HANDLE) {
      if (targetSemaphore != VK_NULL_HANDLE)
        vkDestroySemaphore(targetDevice, targetSemaphore, nullptr);
      if (targetAliasBuffer != VK_NULL_HANDLE)
        vkDestroyBuffer(targetDevice, targetAliasBuffer, nullptr);
      if (targetAliasMemory != VK_NULL_HANDLE)
        vkFreeMemory(targetDevice, targetAliasMemory, nullptr);
    }
    if (sourceDevice != VK_NULL_HANDLE) {
      if (sourceSemaphore != VK_NULL_HANDLE)
        vkDestroySemaphore(sourceDevice, sourceSemaphore, nullptr);
      if (sourceFence != VK_NULL_HANDLE)
        vkDestroyFence(sourceDevice, sourceFence, nullptr);
    }
  }
};

void releaseExternalCopy(ExternalCopyResources* resources) {
  if (!resources->sourceSubmitted) { delete resources; return; }
  const VkResult ready = vkGetFenceStatus(resources->sourceDevice, resources->sourceFence);
  if (ready == VK_SUCCESS || ready == VK_ERROR_DEVICE_LOST) { delete resources; return; }
  // The source signal's fence can lag the target's semaphore wait. Keep the
  // export objects alive until a nonblocking status query proves completion.
  HostTransportProgress::instance().add([resources] {
    const VkResult status = vkGetFenceStatus(resources->sourceDevice, resources->sourceFence);
    if (status != VK_SUCCESS && status != VK_ERROR_DEVICE_LOST) return false;
    delete resources;
    return true;
  });
}
#endif

}  // namespace

VulkanExecutionStream::VulkanExecutionStream(int deviceId, bool backendOwned)
    : deviceId_(deviceId), uniqueId_(nextUniqueStreamId()), backendOwned_(backendOwned) {}

VulkanExecutionStream::~VulkanExecutionStream() {
  // Destroying a stream is teardown: its synchronize (and the error-recovery
  // device idle below) count as teardown host waits.
  VulkanTeardownWaitScope teardownScope;
  bool destructionSafe = synchronize();
  if (!destructionSafe && context_ != nullptr && context_->isLost()) {
    // collectCompleted only marks the context lost for VK_ERROR_DEVICE_LOST.
    // In that state submitted work cannot complete normally, so immediate
    // discard is the only valid ownership transition.
    std::lock_guard<std::mutex> guard(mutex_);
    while (!pending_.empty()) {
      discardAndDestroy(pending_.front());
      pending_.pop_front();
    }
    destructionSafe = true;
  } else if (!destructionSafe && device_ != VK_NULL_HANDLE) {
    // This is teardown-only error recovery, not a transfer fallback. A
    // non-device-loss fence error leaves submissions owned by pending_. Prove
    // the whole logical device idle before completing and destroying them.
    // Deferred entries must reach the queue first or "idle" proves nothing.
    if (context_ != nullptr) {
      (void)context_->flushDeferredSubmission();
      context_->noteHostWait();
    }
    const VkResult idleResult = vkDeviceWaitIdle(device_);
    if (idleResult == VK_SUCCESS) {
      std::lock_guard<std::mutex> guard(mutex_);
      while (!pending_.empty()) {
        auto& pending = pending_.front();
        // Device idle proves accepted direct work finished, not that a
        // deferred batch ever reached the queue. Its ORIGINAL timeline value
        // must independently attest success, including during teardown.
        const bool originalSucceeded = pending.timelineValue == 0 ||
            (context_ != nullptr && context_->submissionStatus(pending.timelineValue) ==
                                       VulkanDeviceContext::SubmissionStatus::COMPLETE);
        if (originalSucceeded) completeAndDestroy(pending);
        else discardAndDestroy(pending);  // idle proves safe retirement only
        pending_.pop_front();
      }
      destructionSafe = true;
    } else if (idleResult == VK_ERROR_DEVICE_LOST) {
      if (context_ != nullptr) context_->markLost();
      std::lock_guard<std::mutex> guard(mutex_);
      while (!pending_.empty()) {
        discardAndDestroy(pending_.front());
        pending_.pop_front();
      }
      destructionSafe = true;
    }
  }

  // Pooled staging buffers are only ever placed here by completeAndDestroy,
  // i.e. after their fence proved the GPU is done with them. That proof does
  // not depend on destructionSafe (which concerns the still-pending queue
  // above), so drain the pool unconditionally. Vulkan object destruction is
  // valid even after VK_ERROR_DEVICE_LOST.
  if (device_ != VK_NULL_HANDLE) {
    trimStagingPool(0);
    // Recycled fences/command buffers were proven complete before entering
    // the pools, so they are retired regardless of destructionSafe.
    std::lock_guard<std::mutex> guard(mutex_);
    destroyRecycledHandles();
  }

  if (destructionSafe && device_ != VK_NULL_HANDLE &&
      commandPool_ != VK_NULL_HANDLE) {
    vkDestroyCommandPool(device_, commandPool_, nullptr);
    commandPool_ = VK_NULL_HANDLE;
  }
}

bool VulkanExecutionStream::initialize() {
  auto& manager = VulkanDeviceManager::getInstance();
  if (!manager.initialize()) {
    sd_printf("VulkanExecutionStream::initialize: device manager initialization failed device=%d\n",
              deviceId_);
    return false;
  }
  if (deviceId_ < 0 || deviceId_ >= manager.deviceCount()) {
    sd_printf("VulkanExecutionStream::initialize: invalid device=%d count=%d\n",
              deviceId_, manager.deviceCount());
    return false;
  }

  context_ = VulkanDeviceContext::getContext(deviceId_);
  if (context_ == nullptr) {
    sd_printf("VulkanExecutionStream::initialize: no device context device=%d\n",
              deviceId_);
    return false;
  }
  if (context_->isLost()) {
    sd_printf("VulkanExecutionStream::initialize: device is lost device=%d\n",
              deviceId_);
    return false;
  }

  device_ = context_->device();
  asynchronousFailure_ = transportErrorFor(device_);
  if (device_ == VK_NULL_HANDLE) {
    sd_printf("VulkanExecutionStream::initialize: null logical device device=%d\n",
              deviceId_);
    return false;
  }

  VkCommandPoolCreateInfo poolInfo{};
  poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                   VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  poolInfo.queueFamilyIndex = context_->caps().computeQueueFamily;
  const VkResult result =
      vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanExecutionStream::initialize: vkCreateCommandPool failed "
              "device=%d queueFamily=%u flags=0x%x result=%d\n",
              deviceId_, static_cast<unsigned>(poolInfo.queueFamilyIndex),
              static_cast<unsigned>(poolInfo.flags), static_cast<int>(result));
    commandPool_ = VK_NULL_HANDLE;
    return false;
  }
  active_ = true;
  return true;
}

VulkanExecutionStream* VulkanExecutionStream::create(int deviceId) {
  // Reuse a stream an earlier owner retired once its queued work retired:
  // its command pool, fences and staging pool are already built, and its
  // sequence numbers keep increasing, so a position recorded against its old
  // identity stays valid (the fresh uniqueId tells old holders it moved on).
  if (auto* recycled = claimRetired(deviceId)) return recycled;
  auto* result = new VulkanExecutionStream(deviceId, false);
  if (!result->initialize()) {
    delete result;
    return nullptr;
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  allStreams_.insert(result);
  activeStreams_.insert(result);
  publishActiveStreamSnapshotLocked(activeStreams_);
  ownedStreams_.push_back(result);
  return result;
}

VulkanExecutionStream* VulkanExecutionStream::createBackendOwned(int deviceId) {
  auto* result = new VulkanExecutionStream(deviceId, true);
  if (!result->initialize()) {
    delete result;
    return nullptr;
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  allStreams_.insert(result);
  activeStreams_.insert(result);
  publishActiveStreamSnapshotLocked(activeStreams_);
  ownedStreams_.push_back(result);
  return result;
}

bool VulkanExecutionStream::destroy(VulkanExecutionStream* stream) {
  if (stream == nullptr) return false;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    if (activeStreams_.find(stream) == activeStreams_.end() || stream->backendOwned_) return false;
  }
  if (!stream->synchronize()) return false;

  // A recorded event remains valid after CUDA-style stream destruction: stream
  // destruction proves its recorded position complete, so detach such events.
  {
    std::lock_guard<std::mutex> eventRegistryGuard(VulkanExecutionEvent::registryMutex_);
    for (auto* event : VulkanExecutionEvent::events_) {
      std::lock_guard<std::mutex> eventGuard(event->mutex_);
      if (event->stream_ == stream) {
        event->stream_ = nullptr;
        event->sequence_ = 0;
        event->completed_ = true;
      }
    }
  }

  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    stream->active_ = false;
    activeStreams_.erase(stream);
    publishActiveStreamSnapshotLocked(activeStreams_);
    allStreams_.erase(stream);
    retiredStreams_.erase(
        std::remove(retiredStreams_.begin(), retiredStreams_.end(), stream),
        retiredStreams_.end());
    auto it = std::find(ownedStreams_.begin(), ownedStreams_.end(), stream);
    if (it == ownedStreams_.end()) return false;
    ownedStreams_.erase(it);
  }
  if (currentExecutionStream == stream) currentExecutionStream = nullptr;
  delete stream;
  return true;
}

bool VulkanExecutionStream::retire(VulkanExecutionStream* stream) {
  if (stream == nullptr) return false;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    if (activeStreams_.find(stream) == activeStreams_.end() || stream->backendOwned_ ||
        stream->retired_ ||
        std::find(ownedStreams_.begin(), ownedStreams_.end(), stream) == ownedStreams_.end()) {
      return false;
    }
  }
  if (currentExecutionStream == stream) currentExecutionStream = nullptr;
  // Retire whatever already completed (status queries only, no wait) and drop
  // the idle staging pool of a stream nothing is using any more. A busy lock
  // means another thread is collecting it right now; skip, never block.
  {
    std::unique_lock<std::mutex> lock(stream->mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      stream->collectCompleted(false, 0);
      if (stream->pending_.empty()) stream->trimStagingPool(0);
    }
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  if (activeStreams_.find(stream) == activeStreams_.end() || stream->retired_) return false;
  stream->retired_ = true;
  retiredStreams_.push_back(stream);
  return true;
}

VulkanExecutionStream* VulkanExecutionStream::claimRetired(int deviceId) {
  std::vector<VulkanExecutionStream*> candidates;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    if (retiredStreams_.empty()) return nullptr;
    for (auto* stream : retiredStreams_) {
      if (stream->deviceId_ == deviceId) candidates.push_back(stream);
    }
  }
  for (auto* stream : candidates) {
    // Lock order is stream -> registry (completion callbacks query the
    // registry), so the stream is examined outside the registry lock and the
    // claim re-validated under it.
    bool idle = false;
    {
      std::unique_lock<std::mutex> lock(stream->mutex_, std::try_to_lock);
      if (!lock.owns_lock()) continue;
      stream->collectCompleted(false, 0);
      idle = stream->pending_.empty() && stream->context_ != nullptr &&
             !stream->context_->isLost() &&
             !stream->asynchronousFailure_->load(std::memory_order_acquire);
    }
    if (!idle) continue;
    std::lock_guard<std::mutex> guard(registryMutex_);
    auto it = std::find(retiredStreams_.begin(), retiredStreams_.end(), stream);
    if (it == retiredStreams_.end()) continue;  // claimed meanwhile
    if (activeStreams_.find(stream) == activeStreams_.end()) continue;
    retiredStreams_.erase(it);
    stream->retired_ = false;
    stream->uniqueId_.store(nextUniqueStreamId(), std::memory_order_release);
    return stream;
  }
  return nullptr;
}

VulkanExecutionStream* VulkanExecutionStream::lookup(void* opaque, bool includeDestroyed) {
  if (opaque == nullptr) return nullptr;
  auto* candidate = reinterpret_cast<VulkanExecutionStream*>(opaque);
  if (!includeDestroyed) {
    // Fast path for the persistent device-0 default streams (cleared only in
    // destroyAll() before teardown): avoids seqlock + acquire fence on every
    // steady-state decode token.
    if (candidate == g_defaultExecution0.load(std::memory_order_acquire) ||
        candidate == g_defaultCopy0.load(std::memory_order_acquire)) {
      return candidate;
    }
    const uint64_t seq1 = g_activeStreamSeq.load(std::memory_order_acquire);
    if ((seq1 & 1ULL) == 0ULL) {
      const int count = g_fastActiveStreamCount.load(std::memory_order_relaxed);
      if (count >= 0 && count <= kFastActiveStreamCap) {
        bool found = false;
        for (int i = 0; i < count; ++i) {
          if (g_fastActiveStreams[i].load(std::memory_order_relaxed) == candidate) {
            found = true;
            break;
          }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_activeStreamSeq.load(std::memory_order_relaxed) == seq1) {
          return found ? candidate : nullptr;
        }
      }
    }
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  const auto& registry = includeDestroyed ? allStreams_ : activeStreams_;
  return registry.find(candidate) == registry.end() ? nullptr : candidate;
}

VulkanExecutionStream* VulkanExecutionStream::fromOpaque(void* opaque, bool allowDefault) {
  if (opaque == nullptr) {
    return allowDefault ? currentOrDefault() : nullptr;
  }
  return lookup(opaque, false);
}

VulkanExecutionStream* VulkanExecutionStream::currentOrDefault(int deviceId) {
  if (g_anyCurrentStreamSet.load(std::memory_order_relaxed)) {
    VulkanExecutionStream* cur = currentExecutionStream;
    if (cur != nullptr && cur->isActive() &&
        (deviceId < 0 || cur->deviceId() == deviceId)) {
      return cur;
    }
  }
  const int resolvedDevice =
      deviceId >= 0 ? deviceId : VulkanDeviceManager::currentDeviceId();
  return defaultExecution(resolvedDevice);
}

VulkanExecutionStream* VulkanExecutionStream::setCurrent(VulkanExecutionStream* stream) {
  if (stream != nullptr) {
    if (!stream->isActive()) {
      return g_anyCurrentStreamSet.load(std::memory_order_relaxed) ? currentExecutionStream : nullptr;
    }
    g_anyCurrentStreamSet.store(true, std::memory_order_relaxed);
    VulkanExecutionStream* previous = currentExecutionStream;
    currentExecutionStream = stream;
    return previous;
  }
  if (!g_anyCurrentStreamSet.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  VulkanExecutionStream* previous = currentExecutionStream;
  currentExecutionStream = nullptr;
  return previous;
}

bool VulkanExecutionStream::isCrossDeviceCopySupported(
    int srcDeviceId, int dstDeviceId, std::string* reason) {
  auto fail = [&](const std::string& message) {
    if (reason != nullptr) *reason = message;
    return false;
  };
  if (srcDeviceId < 0 || dstDeviceId < 0) {
    return fail("invalid Vulkan device id");
  }
  auto* source = VulkanDeviceContext::getContext(srcDeviceId);
  auto* target = VulkanDeviceContext::getContext(dstDeviceId);
  if (source == nullptr || target == nullptr) {
    return fail("Vulkan logical device context is unavailable");
  }
  if (source->isLost() || target->isLost()) {
    return fail("Vulkan logical device is lost");
  }
  if (srcDeviceId == dstDeviceId) {
    if (reason != nullptr) reason->clear();
    return true;
  }
  if (source->physicalDevice() != target->physicalDevice()) {
    return fail(
        "Vulkan device IDs refer to different underlying physical devices; "
        "opaque-FD import is only valid for memory exported by the same "
        "underlying physical device, while direct peer memory requires one "
        "shared device-group VkDevice and heap-specific peer support");
  }
#if defined(_WIN32)
  return fail("same-physical-device opaque-FD Vulkan sharing is unavailable on Windows");
#else
  if (!source->hasExternalDeviceSharing()) {
    return fail("source Vulkan device lacks opaque-FD external memory/semaphore export");
  }
  if (!target->hasExternalDeviceSharing()) {
    return fail("destination Vulkan device lacks opaque-FD external memory/semaphore import");
  }
  if (reason != nullptr) reason->clear();
  return true;
#endif
}

bool VulkanExecutionStream::isCrossDeviceTransferAvailable(
    int srcDeviceId, int dstDeviceId, std::string* reason) {
  auto fail = [&](const std::string& message) {
    if (reason != nullptr) *reason = message;
    return false;
  };
  if (srcDeviceId < 0 || dstDeviceId < 0) {
    return fail("invalid Vulkan device id");
  }
  auto* source = VulkanDeviceContext::getContext(srcDeviceId);
  auto* target = VulkanDeviceContext::getContext(dstDeviceId);
  if (source == nullptr || target == nullptr) {
    return fail("Vulkan logical device context is unavailable");
  }
  if (source->isLost() || target->isLost()) {
    return fail("Vulkan logical device is lost");
  }
  if (reason != nullptr) reason->clear();
  return true;
}

bool VulkanExecutionStream::canReadDirectly(const VulkanAllocRecord& source, int dstDeviceId) {
  if (source.deviceId == dstDeviceId) return true;
#if defined(_WIN32)
  return false;
#else
  auto* target = VulkanDeviceContext::getContext(dstDeviceId);
  return target != nullptr &&
         isCrossDeviceCopySupported(source.deviceId, dstDeviceId) &&
         source.externalShareable &&
         source.backingMemory != VK_NULL_HANDLE &&
         source.backingSize != 0 &&
         !(target->caps().externalMemoryDedicatedOnly && !source.dedicated);
#endif
}

VulkanExecutionStream* VulkanExecutionStream::defaultExecution(int deviceId) {
  if (deviceId == 0) {
    if (auto* cached = g_defaultExecution0.load(std::memory_order_acquire)) {
      return cached;
    }
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  auto it = defaultExecutionStreams_.find(deviceId);
  if (it != defaultExecutionStreams_.end()) {
    if (deviceId == 0 && it->second != nullptr) {
      g_defaultExecution0.store(it->second, std::memory_order_release);
    }
    return it->second;
  }

  auto* created = new VulkanExecutionStream(deviceId, true);
  if (!created->initialize()) {
    delete created;
    return nullptr;
  }
  allStreams_.insert(created);
  activeStreams_.insert(created);
  publishActiveStreamSnapshotLocked(activeStreams_);
  ownedStreams_.push_back(created);
  defaultExecutionStreams_[deviceId] = created;
  if (deviceId == 0) {
    g_defaultExecution0.store(created, std::memory_order_release);
  }
  return created;
}

VulkanExecutionStream* VulkanExecutionStream::defaultCopy(int deviceId) {
  if (deviceId == 0) {
    if (auto* cached = g_defaultCopy0.load(std::memory_order_acquire)) {
      return cached;
    }
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  auto it = defaultCopyStreams_.find(deviceId);
  if (it != defaultCopyStreams_.end()) {
    if (deviceId == 0 && it->second != nullptr) {
      g_defaultCopy0.store(it->second, std::memory_order_release);
    }
    return it->second;
  }

  auto* created = new VulkanExecutionStream(deviceId, true);
  if (!created->initialize()) {
    delete created;
    return nullptr;
  }
  allStreams_.insert(created);
  activeStreams_.insert(created);
  publishActiveStreamSnapshotLocked(activeStreams_);
  ownedStreams_.push_back(created);
  defaultCopyStreams_[deviceId] = created;
  if (deviceId == 0) {
    g_defaultCopy0.store(created, std::memory_order_release);
  }
  return created;
}

bool VulkanExecutionStream::synchronizeDevice(int deviceId) {
  // A device that does not exist cannot be synchronized. After shutdown the
  // manager is uninitialized and no streams remain, so there is nothing to
  // check against and nothing to wait for.
  auto& devices = VulkanDeviceManager::getInstance();
  if (deviceId < 0 || (devices.isInitialized() && deviceId >= devices.deviceCount())) {
    return false;
  }
  std::vector<VulkanExecutionStream*> streams;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    streams.reserve(allStreams_.size());
    for (auto* stream : allStreams_) {
      if (stream->deviceId_ == deviceId) streams.push_back(stream);
    }
  }
  bool ok = true;
  for (auto* stream : streams) ok = stream->synchronize() && ok;
  return ok;
}

void VulkanExecutionStream::destroyAll() {
  std::vector<VulkanExecutionStream*> snapshot;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    snapshot.assign(allStreams_.begin(), allStreams_.end());
  }
  for (auto* stream : snapshot) stream->synchronize();
  HostTransportProgress::instance().drain();

  {
    std::lock_guard<std::mutex> eventRegistryGuard(VulkanExecutionEvent::registryMutex_);
    for (auto* event : VulkanExecutionEvent::events_) {
      std::lock_guard<std::mutex> eventGuard(event->mutex_);
      event->stream_ = nullptr;
      event->sequence_ = 0;
      event->completed_ = true;
    }
  }

  std::vector<VulkanExecutionStream*> owned;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    g_defaultExecution0.store(nullptr, std::memory_order_release);
    g_defaultCopy0.store(nullptr, std::memory_order_release);
    for (auto* stream : allStreams_) stream->active_ = false;
    activeStreams_.clear();
    publishActiveStreamSnapshotLocked(activeStreams_);
    allStreams_.clear();
    retiredStreams_.clear();
    defaultExecutionStreams_.clear();
    defaultCopyStreams_.clear();
    owned.swap(ownedStreams_);
  }
  currentExecutionStream = nullptr;
  for (auto* stream : owned) delete stream;
  HostTransportProgress::instance().drain();
  std::lock_guard<std::mutex> errorsLock(transportErrorsMutex);
  for (const auto& entry : transportErrors) delete entry.second;
  transportErrors.clear();
}

bool VulkanExecutionStream::isActive() const {
  if (this == g_defaultExecution0.load(std::memory_order_acquire) ||
      this == g_defaultCopy0.load(std::memory_order_acquire)) {
    return true;
  }
  const uint64_t seq1 = g_activeStreamSeq.load(std::memory_order_acquire);
  if ((seq1 & 1ULL) == 0ULL) {
    const int count = g_fastActiveStreamCount.load(std::memory_order_relaxed);
    if (count >= 0 && count <= kFastActiveStreamCap) {
      bool found = false;
      for (int i = 0; i < count; ++i) {
        if (g_fastActiveStreams[i].load(std::memory_order_relaxed) == this) {
          found = true;
          break;
        }
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      if (g_activeStreamSeq.load(std::memory_order_relaxed) == seq1) {
        return found;
      }
    }
  }
  std::lock_guard<std::mutex> guard(registryMutex_);
  return activeStreams_.find(const_cast<VulkanExecutionStream*>(this)) != activeStreams_.end();
}

uint64_t VulkanExecutionStream::lastSequence() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return nextSequence_ - 1;
}

bool VulkanExecutionStream::latestSequenceCoversQueueOrder(uint64_t queueOrder, uint64_t& outSequence) const {
  if (queueOrder == 0) return false;
  std::lock_guard<std::mutex> guard(mutex_);
  if (nextSequence_ <= 1 || lastQueueOrder_ < queueOrder) return false;
  outSequence = nextSequence_ - 1;
  return true;
}

bool VulkanExecutionStream::acquireStagingFromPool(VkDeviceSize bytes, StagingAllocation& staging) {
  if (bytes == 0 || bytes > kMaxPoolableStagingBytes) return false;
  // Smallest pooled buffer that already covers the request wins; a request
  // larger than every pooled bucket falls through to a fresh allocation.
  size_t bestIndex = stagingPool_.size();
  VkDeviceSize bestCapacity = std::numeric_limits<VkDeviceSize>::max();
  for (size_t i = 0; i < stagingPool_.size(); ++i) {
    if (stagingPool_[i].capacity >= bytes && stagingPool_[i].capacity < bestCapacity) {
      bestCapacity = stagingPool_[i].capacity;
      bestIndex = i;
    }
  }
  if (bestIndex == stagingPool_.size()) return false;
  staging = std::move(stagingPool_[bestIndex]);
  stagingPool_.erase(stagingPool_.begin() + static_cast<std::ptrdiff_t>(bestIndex));
  stagingPoolBytes_ -= staging.capacity;
  return true;
}

void VulkanExecutionStream::recycleStaging(StagingAllocation&& staging) {
  if (staging.device == VK_NULL_HANDLE) return;
  if (staging.capacity == 0 || staging.capacity > kMaxPoolableStagingBytes ||
      stagingPoolBytes_ + staging.capacity > kMaxPooledStagingBytes) {
    destroyStaging(staging);
    return;
  }
  staging.pooledAtNanos = steadyNowNanos();
  stagingPoolBytes_ += staging.capacity;
  stagingPool_.emplace_back(std::move(staging));
}

void VulkanExecutionStream::trimStagingPool(VkDeviceSize retainBytes, int64_t minIdleNanos) {
  if (stagingPool_.empty() || stagingPoolBytes_ <= retainBytes) return;
  const int64_t now = minIdleNanos > 0 ? steadyNowNanos() : 0;
  // Oldest returns first: they are the least likely to be reused.
  for (size_t i = 0; i < stagingPool_.size() && stagingPoolBytes_ > retainBytes;) {
    if (minIdleNanos > 0 && now - stagingPool_[i].pooledAtNanos < minIdleNanos) {
      ++i;
      continue;
    }
    StagingAllocation victim = std::move(stagingPool_[i]);
    stagingPool_.erase(stagingPool_.begin() + static_cast<std::ptrdiff_t>(i));
    stagingPoolBytes_ -= victim.capacity;
    destroyStaging(victim);
  }
}

bool VulkanExecutionStream::createStaging(VkDeviceSize bytes, VkBufferUsageFlags usage,
                                          StagingAllocation& staging) {
  if (bytes == 0 || device_ == VK_NULL_HANDLE) return false;
  if (acquireStagingFromPool(bytes, staging)) return true;

  // Round up to a bucket so this allocation can satisfy a later request of
  // any size up to its capacity instead of being a one-shot buffer.
  const VkDeviceSize capacity =
      bytes > kMaxPoolableStagingBytes ? bytes : stagingBucketSize(bytes);

  VkBufferCreateInfo bufferInfo{};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = capacity;
  // Every staging buffer supports both transfer directions so a pooled
  // bucket can serve an upload now and a download later (or vice versa).
  bufferInfo.usage =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer buffer = VK_NULL_HANDLE;
  if (vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) return false;

  VkMemoryRequirements requirements{};
  vkGetBufferMemoryRequirements(device_, buffer, &requirements);

  int bestType = -1;
  bool coherent = false;
  // The memory-type scan only has to run once per device: cache the winning
  // index and reuse it as long as it still satisfies this buffer's
  // memoryTypeBits, instead of calling vkGetPhysicalDeviceMemoryProperties
  // on every staging allocation.
  if (cachedStagingMemoryType_ != UINT32_MAX &&
      (requirements.memoryTypeBits & (1u << cachedStagingMemoryType_)) != 0) {
    bestType = static_cast<int>(cachedStagingMemoryType_);
    coherent = cachedStagingCoherent_;
  } else {
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(context_->physicalDevice(), &properties);
    int bestScore = -1;
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
      if ((requirements.memoryTypeBits & (1u << i)) == 0) continue;
      const auto flags = properties.memoryTypes[i].propertyFlags;
      if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
      int score = 0;
      if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) score += 4;
      if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0) score += 2;
      if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) score += 1;
      if (score > bestScore) {
        bestScore = score;
        bestType = static_cast<int>(i);
        coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
      }
    }
    if (bestType >= 0) {
      cachedStagingMemoryType_ = static_cast<uint32_t>(bestType);
      cachedStagingCoherent_ = coherent;
    }
  }
  if (bestType < 0) {
    vkDestroyBuffer(device_, buffer, nullptr);
    return false;
  }

  // The host reads every download through this mapping, so which memory type it is (coherent, cached, device local)
  // matters when a read-back disagrees with the device: log each type's flags once (VkMemoryPropertyFlagBits:
  // DEVICE_LOCAL 0x1, HOST_VISIBLE 0x2, HOST_COHERENT 0x4, HOST_CACHED 0x8).
  static std::atomic<uint32_t> loggedStagingTypes{0};
  const uint32_t stagingTypeBit = 1u << static_cast<uint32_t>(bestType);
  if ((loggedStagingTypes.fetch_or(stagingTypeBit, std::memory_order_relaxed) & stagingTypeBit) == 0) {
    // The memory-type scan above is cached, so the flags are read here, once per logged type.
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(context_->physicalDevice(), &properties);
    DSP_DIAG(MEMORY,
             "Vulkan::createStaging: device=%d memoryType=%d propertyFlags=0x%x coherent=%d",
             deviceId_, bestType,
             static_cast<unsigned>(properties.memoryTypes[bestType].propertyFlags),
             coherent ? 1 : 0);
  }

  VkMemoryAllocateInfo allocInfo{};
  allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.allocationSize = requirements.size;
  allocInfo.memoryTypeIndex = static_cast<uint32_t>(bestType);
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped = nullptr;
  if (vkAllocateMemory(device_, &allocInfo, nullptr, &memory) != VK_SUCCESS ||
      vkBindBufferMemory(device_, buffer, memory, 0) != VK_SUCCESS ||
      vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
    if (mapped != nullptr) vkUnmapMemory(device_, memory);
    if (memory != VK_NULL_HANDLE) vkFreeMemory(device_, memory, nullptr);
    vkDestroyBuffer(device_, buffer, nullptr);
    return false;
  }

  staging = {};
  staging.device = device_;
  staging.buffer = buffer;
  staging.memory = memory;
  staging.mapped = mapped;
  staging.coherent = coherent;
  staging.capacity = capacity;
  return true;
}

bool VulkanExecutionStream::flushStaging(const StagingAllocation& staging) {
  if (staging.coherent) return true;
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = staging.memory;
  range.offset = 0;
  range.size = VK_WHOLE_SIZE;
  return vkFlushMappedMemoryRanges(device_, 1, &range) == VK_SUCCESS;
}

bool VulkanExecutionStream::invalidateStaging(const StagingAllocation& staging) {
  if (staging.coherent) return true;
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = staging.memory;
  range.offset = 0;
  range.size = VK_WHOLE_SIZE;
  return vkInvalidateMappedMemoryRanges(device_, 1, &range) == VK_SUCCESS;
}

void VulkanExecutionStream::destroyStaging(StagingAllocation& staging) {
  if (staging.device == VK_NULL_HANDLE) return;
  if (staging.mapped != nullptr) vkUnmapMemory(staging.device, staging.memory);
  if (staging.buffer != VK_NULL_HANDLE) vkDestroyBuffer(staging.device, staging.buffer, nullptr);
  if (staging.memory != VK_NULL_HANDLE) vkFreeMemory(staging.device, staging.memory, nullptr);
  staging = {};
}

VkFence VulkanExecutionStream::acquireFence() {
  if (!fencePool_.empty()) {
    VkFence fence = fencePool_.back();
    fencePool_.pop_back();
    return fence;
  }
  VkFenceCreateInfo fenceInfo{};
  fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  if (vkCreateFence(device_, &fenceInfo, nullptr, &fence) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return fence;
}

void VulkanExecutionStream::recycleFence(VkFence fence) {
  if (fence == VK_NULL_HANDLE) return;
  // Only signaled fences reach here (collectCompleted proved them); a reset
  // fence is indistinguishable from a freshly created unsignaled one.
  if (fencePool_.size() < kMaxRecycledHandles &&
      vkResetFences(device_, 1, &fence) == VK_SUCCESS) {
    fencePool_.push_back(fence);
    return;
  }
  vkDestroyFence(device_, fence, nullptr);
}

void VulkanExecutionStream::recycleCommandBuffer(VkCommandBuffer commandBuffer) {
  if (commandBuffer == VK_NULL_HANDLE) return;
  // The pool is created with RESET_COMMAND_BUFFER_BIT, so the next
  // vkBeginCommandBuffer implicitly resets an executed buffer.
  if (commandBufferPool_.size() < kMaxRecycledHandles) {
    commandBufferPool_.push_back(commandBuffer);
    return;
  }
  vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
}

void VulkanExecutionStream::destroyRecycledHandles() {
  if (device_ == VK_NULL_HANDLE) return;
  for (VkFence fence : fencePool_) vkDestroyFence(device_, fence, nullptr);
  fencePool_.clear();
  if (commandPool_ != VK_NULL_HANDLE && !commandBufferPool_.empty()) {
    vkFreeCommandBuffers(device_, commandPool_,
                         static_cast<uint32_t>(commandBufferPool_.size()),
                         commandBufferPool_.data());
  }
  commandBufferPool_.clear();
}

VkCommandBuffer VulkanExecutionStream::beginOneShot() {
  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  if (!commandBufferPool_.empty()) {
    commandBuffer = commandBufferPool_.back();
    commandBufferPool_.pop_back();
  } else {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool_;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &allocInfo, &commandBuffer) != VK_SUCCESS) {
      return VK_NULL_HANDLE;
    }
  }

  VkCommandBufferBeginInfo beginInfo{};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    return VK_NULL_HANDLE;
  }
  return commandBuffer;
}

bool VulkanExecutionStream::endOneShot(VkCommandBuffer commandBuffer) {
  return commandBuffer != VK_NULL_HANDLE && vkEndCommandBuffer(commandBuffer) == VK_SUCCESS;
}

uint64_t VulkanExecutionStream::submit(
    VkCommandBuffer commandBuffer, bool ownsCommandBuffer,
    std::vector<StagingAllocation>&& staging, std::vector<HostCopy>&& hostCopies,
    std::vector<std::function<void()>>&& callbacks,
    VkSemaphore waitSemaphore, VkPipelineStageFlags waitStage,
    std::vector<std::function<void()>>&& cleanupCallbacks) {
  if (g_totalOpenTransferBatches.load(std::memory_order_relaxed) != 0 &&
      g_transferBatchesTls.flushingStream != this &&
      !flushOpenTransferBatchForStream(this, /*lockMutex=*/false)) {
    for (auto& allocation : staging) destroyStaging(allocation);
    if (ownsCommandBuffer && commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }
    for (auto& cleanup : cleanupCallbacks) cleanup();
    return 0;
  }
  // CUDA in-order stream batching: inside the calling thread's deferred step
  // window, work that needs no semaphore wait joins the device's pending
  // batch (one vkQueueSubmit per step) and is proven complete by the batch's
  // submission-timeline value instead of a fence of its own.
  uint64_t deferredValue = 0;
  uint64_t queueOrder = 0;
  if (waitSemaphore == VK_NULL_HANDLE &&
      context_->deferSubmission(commandBuffer, deferredValue, &queueOrder)) {
    PendingSubmission pending;
    pending.sequence = nextSequence_++;
    pending.timelineValue = deferredValue;
    pending.queueOrder = queueOrder;
    lastQueueOrder_ = queueOrder;
    pending.commandBuffer = commandBuffer;
    pending.ownsCommandBuffer = ownsCommandBuffer;
    pending.staging = std::move(staging);
    pending.hostCopies = std::move(hostCopies);
    pending.completionCallbacks = std::move(callbacks);
    pending.cleanupCallbacks = std::move(cleanupCallbacks);
    const uint64_t sequence = pending.sequence;
    pending_.emplace_back(std::move(pending));
    return collectCompleted(false, 0) ? sequence : 0;
  }

  VkFence fence = acquireFence();
  if (fence == VK_NULL_HANDLE) {
    for (auto& allocation : staging) destroyStaging(allocation);
    if (ownsCommandBuffer && commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }
    for (auto& cleanup : cleanupCallbacks) cleanup();
    return 0;
  }

  VkSubmitInfo submitInfo{};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.waitSemaphoreCount =
      waitSemaphore == VK_NULL_HANDLE ? 0u : 1u;
  submitInfo.pWaitSemaphores =
      waitSemaphore == VK_NULL_HANDLE ? nullptr : &waitSemaphore;
  submitInfo.pWaitDstStageMask =
      waitSemaphore == VK_NULL_HANDLE ? nullptr : &waitStage;
  submitInfo.commandBufferCount = commandBuffer == VK_NULL_HANDLE ? 0u : 1u;
  submitInfo.pCommandBuffers = commandBuffer == VK_NULL_HANDLE ? nullptr : &commandBuffer;
  const VkResult result = context_->submitCompute(1, &submitInfo, fence, &queueOrder);
  if (result != VK_SUCCESS) {
    vkDestroyFence(device_, fence, nullptr);
    for (auto& allocation : staging) destroyStaging(allocation);
    if (ownsCommandBuffer && commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }
    for (auto& cleanup : cleanupCallbacks) cleanup();
    if (result == VK_ERROR_DEVICE_LOST) context_->markLost();
    return 0;
  }

  PendingSubmission pending;
  pending.sequence = nextSequence_++;
  pending.fence = fence;
  pending.queueOrder = queueOrder;
  lastQueueOrder_ = queueOrder;
  pending.commandBuffer = commandBuffer;
  pending.ownsCommandBuffer = ownsCommandBuffer;
  pending.staging = std::move(staging);
  pending.hostCopies = std::move(hostCopies);
  pending.completionCallbacks = std::move(callbacks);
  pending.cleanupCallbacks = std::move(cleanupCallbacks);
  const uint64_t sequence = pending.sequence;
  pending_.emplace_back(std::move(pending));
  return collectCompleted(false, 0) ? sequence : 0;
}

uint64_t VulkanExecutionStream::enqueueCommands(
    const std::function<bool(VkCommandBuffer)>& recorder,
    std::vector<std::function<void()>> cleanupCallbacks) {
  if (!isActive() || !recorder) {
    for (auto& cleanup : cleanupCallbacks) cleanup();
    return 0;
  }

  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  VkCommandBuffer commandBuffer = beginOneShot();
  if (commandBuffer == VK_NULL_HANDLE || !recorder(commandBuffer) ||
      !endOneShot(commandBuffer)) {
    if (commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }
    for (auto& cleanup : cleanupCallbacks) cleanup();
    return 0;
  }

  return submit(commandBuffer, true, {}, {}, {}, VK_NULL_HANDLE,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                std::move(cleanupCallbacks));
}

bool VulkanExecutionStream::orderAfter(VulkanExecutionStream* producer) {
  if (producer == nullptr || !isActive() || !producer->isActive()) return false;
  vulkanEagerFlushBatchesForStream(producer);
  vulkanEagerFlushBatchesForStream(this);
  vulkanFlushTransferBatchesForDevice(producer->deviceId());
  vulkanFlushTransferBatchesForDevice(deviceId_);
  if (producer->deviceId() == deviceId_) return true;  // canonical queue order
#if !defined(_WIN32)
  if (isCrossDeviceCopySupported(producer->deviceId(), deviceId_)) {
    // Peers use a GPU semaphore dependency, not the host-transport progress
    // engine. Import/export follows the same enabled contract as peer copies.
    auto* resources = new ExternalCopyResources();
    resources->sourceContext = producer->context_;
    resources->sourceDevice = producer->device_;
    resources->targetDevice = device_;
    auto fail = [resources] { releaseExternalCopy(resources); return false; };
    VkExportSemaphoreCreateInfo exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphoreInfo.pNext = &exportInfo;
    if (vkCreateSemaphore(producer->device_, &semaphoreInfo, nullptr,
                           &resources->sourceSemaphore) != VK_SUCCESS) return fail();
    VkSemaphoreGetFdInfoKHR getFd{};
    getFd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    getFd.semaphore = resources->sourceSemaphore;
    getFd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (producer->context_->getSemaphoreFdFn()(producer->device_, &getFd,
                                               &resources->semaphoreFd) != VK_SUCCESS) return fail();
    semaphoreInfo.pNext = nullptr;
    if (vkCreateSemaphore(device_, &semaphoreInfo, nullptr,
                           &resources->targetSemaphore) != VK_SUCCESS) return fail();
    VkImportSemaphoreFdInfoKHR importInfo{};
    importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    importInfo.semaphore = resources->targetSemaphore;
    importInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    importInfo.fd = resources->semaphoreFd;
    if (context_->importSemaphoreFdFn()(device_, &importInfo) != VK_SUCCESS) return fail();
    resources->semaphoreFd = -1;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(producer->device_, &fenceInfo, nullptr, &resources->sourceFence) != VK_SUCCESS)
      return fail();
    VkSubmitInfo signal{};
    signal.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    signal.signalSemaphoreCount = 1;
    signal.pSignalSemaphores = &resources->sourceSemaphore;
    if (producer->context_->submitCompute(1, &signal, resources->sourceFence) != VK_SUCCESS) return fail();
    resources->sourceSubmitted = true;
    std::lock_guard<std::mutex> lock(mutex_);
    return submit(VK_NULL_HANDLE, false, {}, {}, {}, resources->targetSemaphore,
                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                  {[resources] { releaseExternalCopy(resources); }}) != 0;
  }
#endif
  auto* bridge = new HostTransportBridge();
  if (!bridge->initialize(producer->context_, device_) ||
      !bridge->start(producer->context_, asynchronousFailure_)) {
    bridge->release();
    return false;
  }
  return enqueueCommands([bridge](VkCommandBuffer commandBuffer) {
    bridge->recordWait(commandBuffer);
    return true;
  }, {[this, bridge] {
    if (bridge->failed.load(std::memory_order_acquire))
      asynchronousFailure_->store(true, std::memory_order_release);
    bridge->release();
  }}) != 0;
}

bool VulkanExecutionStream::enqueueCopyThroughHost(void* dst, const void* src, VkDeviceSize bytes,
                                                   VkDeviceSize dstOffset, VkDeviceSize srcOffset) {
  if (bytes == 0) return true;
  auto& pool = VulkanMemoryPool::getInstance();
  VulkanAllocRecord sourceRecord, targetRecord;
  VkDeviceSize sourceInterior = 0, targetInterior = 0;
  if (!isActive() || !pool.resolveRecord(const_cast<void*>(src), sourceRecord, sourceInterior) ||
      !pool.resolveRecord(dst, targetRecord, targetInterior) || targetRecord.deviceId != deviceId_ ||
      sourceRecord.deviceId == deviceId_ || srcOffset > sourceRecord.logicalSize - sourceInterior ||
      bytes > sourceRecord.logicalSize - sourceInterior - srcOffset ||
      dstOffset > targetRecord.logicalSize - targetInterior ||
      bytes > targetRecord.logicalSize - targetInterior - dstOffset) return false;
  auto* source = defaultCopy(sourceRecord.deviceId);
  if (source == nullptr) return false;
  vulkanEagerFlushBatchesForDevice(sourceRecord.deviceId);
  vulkanEagerFlushBatchesForDevice(deviceId_);
  vulkanFlushTransferBatchesForDevice(sourceRecord.deviceId);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  constexpr VkDeviceSize kChunkBytes = 8ull << 20;
  struct StagingSlot {
    StagingAllocation download, upload;
    std::atomic<int> references{1};
    void release() { if (references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this; }
    ~StagingSlot() {
      for (auto allocation : {download, upload}) {
        if (allocation.device == VK_NULL_HANDLE) continue;
        if (allocation.mapped != nullptr) vkUnmapMemory(allocation.device, allocation.memory);
        if (allocation.buffer != VK_NULL_HANDLE) vkDestroyBuffer(allocation.device, allocation.buffer, nullptr);
        if (allocation.memory != VK_NULL_HANDLE) vkFreeMemory(allocation.device, allocation.memory, nullptr);
      }
    }
  };
  struct StagingRing {
    StagingSlot* slots[2] = {nullptr, nullptr};
    ~StagingRing() { for (auto* slot : slots) if (slot != nullptr) slot->release(); }
  } ring;
  // A two-slot pipeline bounds pinned staging to 32 MiB even for multi-GiB
  // copies. Reuse is a GPU dependency on the prior uploads, not host-side
  // backpressure. Both devices can still overlap their copy engines.
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize count = std::min(bytes - done, kChunkBytes);
    auto*& slot = ring.slots[(done / kChunkBytes) % 2];
    if (slot == nullptr) {
      slot = new StagingSlot();
      {
        std::lock_guard<std::mutex> lock(source->mutex_);
        if (!source->createStaging(count, VK_BUFFER_USAGE_TRANSFER_DST_BIT, slot->download)) return false;
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!createStaging(count, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, slot->upload)) return false;
      }
    } else if (!source->orderAfter(this)) {
      return false;
    }
    const StagingAllocation download = slot->download;
    const StagingAllocation upload = slot->upload;
    auto* bridge = new HostTransportBridge();
    // Ring ownership ends at return, but each chunk keeps its slot until BOTH
    // queues and the progress callback release it, including failure paths.
    slot->references.fetch_add(1, std::memory_order_relaxed);
    bridge->cleanup.emplace_back([held = slot] { held->release(); });
    if (!bridge->initialize(source->context_, device_)) { bridge->release(); return false; }
    bridge->references.fetch_add(1, std::memory_order_relaxed);
    const uint64_t read = source->enqueueCommands([=](VkCommandBuffer commandBuffer) {
      recordTransferBarriers(commandBuffer, true);
      VkBufferCopy region{sourceInterior + srcOffset + done, 0, count};
      vkCmdCopyBuffer(commandBuffer, sourceRecord.buffer, download.buffer, 1, &region);
      recordTransferBarriers(commandBuffer, false);
      return true;
    }, {[bridge] { bridge->release(); }});
    if (read == 0 || !bridge->start(source->context_, asynchronousFailure_, [download, upload, count] {
      VkMappedMemoryRange range{};
      range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      range.memory = download.memory;
      range.size = VK_WHOLE_SIZE;
      if (!download.coherent && vkInvalidateMappedMemoryRanges(download.device, 1, &range) != VK_SUCCESS)
        return false;
      std::memcpy(upload.mapped, download.mapped, static_cast<size_t>(count));
      range.memory = upload.memory;
      return upload.coherent || vkFlushMappedMemoryRanges(upload.device, 1, &range) == VK_SUCCESS;
    })) { bridge->release(); return false; }
    if (enqueueCommands([=](VkCommandBuffer commandBuffer) {
      bridge->recordWait(commandBuffer);
      recordTransferBarriers(commandBuffer, true);
      VkBufferCopy region{0, targetInterior + dstOffset + done, count};
      vkCmdCopyBuffer(commandBuffer, upload.buffer, targetRecord.buffer, 1, &region);
      recordTransferBarriers(commandBuffer, false);
      return true;
    }, {[this, bridge] {
      if (bridge->failed.load(std::memory_order_acquire))
        asynchronousFailure_->store(true, std::memory_order_release);
      bridge->release();
    }}) == 0) return false;
    done += count;
  }
  return true;
}

bool VulkanExecutionStream::enqueueCopy(void* dst, const void* src, VkDeviceSize bytes,
                                        int direction, VkDeviceSize dstOffset,
                                        VkDeviceSize srcOffset) {
  if (!isActive() || dst == nullptr || src == nullptr || direction < 0 || direction > 3) return false;
  if (bytes == 0) return true;
  auto& pool = VulkanMemoryPool::getInstance();
  VulkanAllocRecord dstRecord;
  VulkanAllocRecord srcRecord;
  VkDeviceSize dstInterior = 0;
  VkDeviceSize srcInterior = 0;
  bool hasDstRecord = false;
  bool hasSrcRecord = false;
  {
    extern bool vulkanTryLookupPreResolvedCopyRecord(const VulkanMemoryPool& pool, const void* ptr,
                                                     VulkanAllocRecord& outRec, VkDeviceSize& outOff);
    auto flushTokenIfTracked = [&](const void* ptr, VulkanAllocRecord& outRec,
                                   VkDeviceSize& outInterior, bool& outCached) -> bool {
      if (!vulkanTryLookupPreResolvedCopyRecord(pool, ptr, outRec, outInterior) &&
          !pool.resolveRecord(const_cast<void*>(ptr), outRec, outInterior)) {
        return false;
      }
      outCached = true;
      void* basePtr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(ptr) - static_cast<uintptr_t>(outInterior));
      vulkanEagerFlushBatchesReferencing(basePtr);
      if (basePtr != ptr) vulkanEagerFlushBatchesReferencing(const_cast<void*>(ptr));
      return true;
    };
    if (direction == 1) {
      if (!flushTokenIfTracked(dst, dstRecord, dstInterior, hasDstRecord))
        vulkanEagerFlushBatchesForDevice(deviceId_);
    } else if (direction == 2) {
      if (!flushTokenIfTracked(src, srcRecord, srcInterior, hasSrcRecord))
        vulkanEagerFlushBatchesForDevice(deviceId_);
    } else if (direction == 3) {
      const bool sOk = flushTokenIfTracked(src, srcRecord, srcInterior, hasSrcRecord);
      const bool dOk = flushTokenIfTracked(dst, dstRecord, dstInterior, hasDstRecord);
      if (!sOk || !dOk) vulkanEagerFlushBatchesForDevice(deviceId_);
    } else {
      vulkanEagerFlushBatchesForDevice(deviceId_);
    }
  }

  if (direction == 3) {
    if (!hasSrcRecord && !pool.resolveRecord(const_cast<void*>(src), srcRecord, srcInterior)) {
      return false;
    }
    hasSrcRecord = true;
    if (srcRecord.deviceId != deviceId_ && !canReadDirectly(srcRecord, deviceId_))
      return enqueueCopyThroughHost(dst, src, bytes, dstOffset, srcOffset);
  }

  flushOtherTransferBatchesForDevice(deviceId_, this);
  std::unique_lock<std::mutex> guard(mutex_);
  // vkCmdCopyBuffer is byte-granular. Preserve the caller's exact range;
  // padding a request would overwrite adjacent logical array data.
  const VkDeviceSize commandBytes = bytes;

  std::vector<StagingAllocation> staging;
  std::vector<HostCopy> hostCopies;
  std::vector<std::function<void()>> callbacks;

  // One vkCmdCopyBuffer per entry, all recorded into the same submission.
  struct CopyChunk {
    VkBuffer source;
    VkBuffer destination;
    VkBufferCopy region;
  };
  std::vector<CopyChunk> chunks;
  // dst/src may themselves be interior (view) pointers into a larger pool
  // allocation; each branch below resolves them and folds the interior
  // offset into each chunk's srcOffset/dstOffset so every VkBufferCopy
  // region lands on the caller's real byte range, the same way a real CUDA
  // device address already encodes it.

  // The host side of a copy is read or written through its pointer, and a
  // device-local allocation's pointer is a registry token, not memory.
  const bool hostDestination = direction == 0 || direction == 2;
  const bool hostSource = direction == 0 || direction == 1;
  if ((hostDestination && !pool.isHostAddressable(dst)) ||
      (hostSource && !pool.isHostAddressable(src))) {
    return false;
  }

  if (direction == 0) {
    // Host-to-host: ordered behind earlier queue work by the empty batch's
    // fence (see enqueueHostCallback); no command buffer is needed.
    callbacks.emplace_back([dst, src, bytes, dstOffset, srcOffset]() {
      std::memmove(static_cast<uint8_t*>(dst) + dstOffset,
                   static_cast<const uint8_t*>(src) + srcOffset,
                   static_cast<size_t>(bytes));
    });
    return submit(VK_NULL_HANDLE, false, {}, {}, std::move(callbacks)) != 0;
  }

  if (direction == 1) {
    const bool resolvedDst = hasDstRecord || pool.resolveRecord(dst, dstRecord, dstInterior);
    if (!resolvedDst ||
        dstRecord.deviceId != deviceId_ ||
        dstOffset > dstRecord.logicalSize - dstInterior ||
        bytes > (dstRecord.logicalSize - dstInterior) - dstOffset) {
      return false;
    }
    // UMA direct-write fast path: on unified-memory GPUs (Android Mali/Adreno) whose
    // DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT allocation is already mapped, copying
    // directly avoids temporary staging VkDeviceMemory + GPU copy pass. Always take
    // this path for large uploads (>= 1 MiB) to avoid doubling peak RAM; also take it
    // whenever this stream is idle and outside a deferred submission batch for medium
    // uploads (> 64 KiB) or ANY size when the compute queue is already known idle (e.g.
    // initial model weight loading of ~200 small norm/bias tensors without stalling or
    // polluting pending_ with one-shot vkCmdUpdateBuffer submits).
    const bool noOpenTransferBatches =
        g_totalOpenTransferBatches.load(std::memory_order_relaxed) == 0 ||
        g_transferBatchesTls.batches.empty();
    // Poll completed submissions first so finished fence-tracked work advances
    // g_lastIdleQueueOrder and empties pending_ before checking deviceKnownIdle.
    if (!pending_.empty()) {
      collectCompleted(false, 0);
    }
    const bool deviceKnownIdle =
        context_ != nullptr &&
        vulkanDeviceComputeKnownIdle(deviceId_, context_->latestQueueOrder());
    const bool streamAndThreadIdle =
        pending_.empty() && noOpenTransferBatches &&
        !vulkanDeviceHasDeferredPending(deviceId_);
    const bool idleUmaDirectUpload =
        streamAndThreadIdle &&
        ((commandBytes > 65536 && !vulkanDeviceDeferredActiveOnThisThread(deviceId_)) ||
         deviceKnownIdle);
    if ((commandBytes >= kUmaDirectUploadThreshold || idleUmaDirectUpload) &&
        context_ != nullptr && context_->caps().uma &&
        dstRecord.hostVisible && dstRecord.mappedPtr != nullptr &&
        (dstRecord.memoryPropertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
      if (!streamAndThreadIdle || !deviceKnownIdle) {
        if (!flushOpenTransferBatchForStream(this, /*lockMutex=*/false)) {
          return false;
        }
        if (!pending_.empty() && !collectCompleted(true, nextSequence_ - 1)) {
          return false;
        }
        const VkResult flushRes = context_->flushDeferredSubmission();
        if (flushRes != VK_SUCCESS) {
          if (flushRes == VK_ERROR_DEVICE_LOST) context_->markLost();
          return false;
        }
        const VkResult idleRes = context_->waitComputeIdle();
        if (idleRes != VK_SUCCESS) {
          if (idleRes == VK_ERROR_DEVICE_LOST) context_->markLost();
          return false;
        }
      }
      uint8_t* const dstBase =
          static_cast<uint8_t*>(dstRecord.mappedPtr) + dstInterior + dstOffset;
      const uint8_t* const srcBase =
          static_cast<const uint8_t*>(src) + srcOffset;
      // Only parallelize very large buffers (>= 4 MiB, e.g. embedding / lm_head):
      // below 4 MiB on Android UMA, 4-thread parallel_for triggers mmap_lock page-fault
      // contention and OpenMP wakeup overhead across hundreds of medium tensors.
      constexpr VkDeviceSize kUmaParallelCopyMinBytes = 4u * 1024u * 1024u;
      if (commandBytes >= kUmaParallelCopyMinBytes) {
        constexpr size_t kChunkGranularity = 256u * 1024u;
        const size_t totalBytes = static_cast<size_t>(commandBytes);
        const sd::LongType numChunks = static_cast<sd::LongType>(
            (totalBytes + kChunkGranularity - 1u) / kChunkGranularity);
        samediff::Threads::parallel_for(
            [dstBase, srcBase, totalBytes](sd::LongType /*thread_id*/,
                                           sd::LongType start, sd::LongType stop,
                                           sd::LongType /*inc*/) {
              const size_t beginOff = static_cast<size_t>(start) * kChunkGranularity;
              if (beginOff >= totalBytes) return;
              const size_t endOff =
                  std::min(static_cast<size_t>(stop) * kChunkGranularity, totalBytes);
              if (endOff > beginOff) {
                std::memcpy(dstBase + beginOff, srcBase + beginOff, endOff - beginOff);
              }
            },
            0, numChunks, 1, 4);
      } else {
        std::memcpy(dstBase, srcBase, static_cast<size_t>(commandBytes));
      }
      return true;
    }

    auto waitForStagingHeadroom = [&](VkDeviceSize needed) -> bool {
      while (!pending_.empty()) {
        VkDeviceSize inFlight = 0;
        for (const auto& entry : pending_) {
          for (const auto& alloc : entry.staging) inFlight += alloc.capacity;
        }
        if (inFlight + needed <= kMaxInFlightStagingBytes) return true;
        if (!collectCompleted(true, pending_.front().sequence)) return false;
      }
      return true;
    };

    // Large non-UMA uploads (> 16 MiB) stream one bounded chunk per submission
    // with in-flight staging backpressure so uploading hundreds of megabytes of
    // weights never holds the entire tensor (or entire model) simultaneously in
    // unswappable staging VkDeviceMemory.
    if (commandBytes > kMaxPoolableStagingBytes) {
      for (VkDeviceSize done = 0; done < commandBytes;) {
        const VkDeviceSize count = std::min(commandBytes - done, kMaxPoolableStagingBytes);
        if (!waitForStagingHeadroom(count)) return false;
        StagingAllocation upload;
        if (!createStaging(count, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload)) {
          return false;
        }
        std::memcpy(upload.mapped,
                    static_cast<const uint8_t*>(src) + srcOffset + done,
                    static_cast<size_t>(count));
        if (!flushStaging(upload)) {
          destroyStaging(upload);
          return false;
        }
        VkCommandBuffer chunkCmd = beginOneShot();
        if (chunkCmd == VK_NULL_HANDLE) {
          destroyStaging(upload);
          return false;
        }
        recordTransferBarriers(chunkCmd, true);
        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = dstInterior + dstOffset + done;
        region.size = count;
        vkCmdCopyBuffer(chunkCmd, upload.buffer, dstRecord.buffer, 1, &region);
        recordTransferBarriers(chunkCmd, false);
        if (!endOneShot(chunkCmd)) {
          vkFreeCommandBuffers(device_, commandPool_, 1, &chunkCmd);
          destroyStaging(upload);
          return false;
        }
        std::vector<StagingAllocation> chunkStaging;
        chunkStaging.emplace_back(std::move(upload));
        if (submit(chunkCmd, true, std::move(chunkStaging), {}, {}) == 0) {
          return false;
        }
        done += count;
      }
      return true;
    }

    // Inline vkCmdUpdateBuffer fast path for small 4-byte-aligned H2D uploads (<= 64 KiB,
    // e.g. per-token decode scalars & RoPE slices): eliminates staging VkBuffer allocation,
    // stagingPool_ churn, and vkFlushMappedMemoryRanges on every token. Inside an active
    // deferred submission window, coalesce into this stream's open transfer command buffer.
    if (commandBytes <= 65536 && (commandBytes & 3) == 0 && ((dstInterior + dstOffset) & 3) == 0) {
      if (context_ != nullptr && vulkanDeviceDeferredActiveOnThisThread(deviceId_)) {
        auto& openBatches = g_transferBatchesTls.batches;
        OpenTransferBatch* batch = nullptr;
        for (auto& b : openBatches) {
          if (b.stream == this) {
            batch = &b;
            break;
          }
        }
        const VkDeviceSize dstRangeBegin = dstInterior + dstOffset;
        const VkDeviceSize dstRangeEnd = dstRangeBegin + commandBytes;
        if (batch == nullptr) {
          VkCommandBuffer batchCmd = beginOneShot();
          if (batchCmd == VK_NULL_HANDLE) return false;
          recordTransferBarriers(batchCmd, true);
          OpenTransferBatch created;
          created.stream = this;
          created.deviceId = deviceId_;
          created.cmd = batchCmd;
          created.flushFn = [this](VkCommandBuffer cmd, bool lockMutex) -> bool {
            std::unique_lock<std::mutex> lk(mutex_, std::defer_lock);
            if (lockMutex) lk.lock();
            recordCoalescedTransferPostBarrier(cmd);
            if (!endOneShot(cmd)) {
              vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
              return false;
            }
            return submit(cmd, true, {}, {}, {}) != 0;
          };
          pushOpenTransferBatch(std::move(created));
          batch = &openBatches.back();
        } else if (rangeOverlapsList(batch->writtenRanges, dstRecord.buffer, dstRangeBegin, dstRangeEnd) ||
                   rangeOverlapsList(batch->readRanges, dstRecord.buffer, dstRangeBegin, dstRangeEnd)) {
          recordIntraBatchTransferBarrier(batch->cmd);
          batch->writtenRanges.clear();
          batch->readRanges.clear();
        }
        vkCmdUpdateBuffer(batch->cmd, dstRecord.buffer, dstRangeBegin, commandBytes,
                          static_cast<const uint8_t*>(src) + srcOffset);
        batch->writtenRanges.push(dstRecord.buffer, dstRangeBegin, dstRangeEnd);
        batch->opCount++;
        return true;
      }
      VkCommandBuffer updateCmd = beginOneShot();
      if (updateCmd == VK_NULL_HANDLE) return false;
      recordTransferBarriers(updateCmd, true);
      vkCmdUpdateBuffer(updateCmd, dstRecord.buffer, dstInterior + dstOffset, commandBytes,
                        static_cast<const uint8_t*>(src) + srcOffset);
      recordTransferBarriers(updateCmd, false);
      if (!endOneShot(updateCmd)) {
        vkFreeCommandBuffers(device_, commandPool_, 1, &updateCmd);
        return false;
      }
      return submit(updateCmd, true, {}, {}, {}) != 0;
    }

    if (!waitForStagingHeadroom(commandBytes)) return false;
    StagingAllocation upload;
    if (!createStaging(commandBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload)) {
      return false;
    }
    std::memcpy(upload.mapped,
                static_cast<const uint8_t*>(src) + srcOffset,
                static_cast<size_t>(commandBytes));
    if (!flushStaging(upload)) {
      destroyStaging(upload);
      return false;
    }
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dstInterior + dstOffset;
    region.size = commandBytes;
    chunks.push_back({upload.buffer, dstRecord.buffer, region});
    staging.emplace_back(std::move(upload));
  } else if (direction == 2) {
    const bool resolvedSrc = hasSrcRecord || pool.resolveRecord(const_cast<void*>(src), srcRecord, srcInterior);
    if (!resolvedSrc ||
        srcRecord.deviceId != deviceId_ ||
        srcOffset > srcRecord.logicalSize - srcInterior ||
        bytes > (srcRecord.logicalSize - srcInterior) - srcOffset) {
      return false;
    }
    // Bulk downloads land in poolable chunks for the same reason as uploads;
    // each chunk is copied out to its slice of dst once the fence signals.
    for (VkDeviceSize done = 0; done < commandBytes;) {
      const VkDeviceSize count = std::min(commandBytes - done, kMaxPoolableStagingBytes);
      StagingAllocation download;
      if (!createStaging(count, VK_BUFFER_USAGE_TRANSFER_DST_BIT, download)) {
        for (auto& allocation : staging) destroyStaging(allocation);
        return false;
      }
      VkBufferCopy region{};
      region.srcOffset = srcInterior + srcOffset + done;
      region.dstOffset = 0;
      region.size = count;
      chunks.push_back({srcRecord.buffer, download.buffer, region});
      hostCopies.push_back({static_cast<uint8_t*>(dst) + dstOffset + done,
                            download.mapped, static_cast<size_t>(count)});
      staging.emplace_back(std::move(download));
      done += count;
    }
  } else {
    const bool resolvedDst = hasDstRecord || pool.resolveRecord(dst, dstRecord, dstInterior);
    const bool resolvedSrc = hasSrcRecord || pool.resolveRecord(const_cast<void*>(src), srcRecord, srcInterior);
    if (!resolvedDst || !resolvedSrc ||
        dstRecord.deviceId != deviceId_ ||
        dstOffset > dstRecord.logicalSize - dstInterior ||
        bytes > (dstRecord.logicalSize - dstInterior) - dstOffset ||
        srcOffset > srcRecord.logicalSize - srcInterior ||
        bytes > (srcRecord.logicalSize - srcInterior) - srcOffset) {
      return false;
    }

    if (srcRecord.deviceId == deviceId_) {
      VkBufferCopy region{};
      region.srcOffset = srcInterior + srcOffset;
      region.dstOffset = dstInterior + dstOffset;
      region.size = commandBytes;
      if (context_ != nullptr && vulkanDeviceDeferredActiveOnThisThread(deviceId_)) {
        auto& openBatches = g_transferBatchesTls.batches;
        OpenTransferBatch* batch = nullptr;
        for (auto& b : openBatches) {
          if (b.stream == this) {
            batch = &b;
            break;
          }
        }
        const VkDeviceSize srcRangeBegin = region.srcOffset;
        const VkDeviceSize srcRangeEnd = srcRangeBegin + commandBytes;
        const VkDeviceSize dstRangeBegin = region.dstOffset;
        const VkDeviceSize dstRangeEnd = dstRangeBegin + commandBytes;
        if (batch == nullptr) {
          VkCommandBuffer batchCmd = beginOneShot();
          if (batchCmd == VK_NULL_HANDLE) return false;
          recordTransferBarriers(batchCmd, true);
          OpenTransferBatch created;
          created.stream = this;
          created.deviceId = deviceId_;
          created.cmd = batchCmd;
          created.flushFn = [this](VkCommandBuffer cmd, bool lockMutex) -> bool {
            std::unique_lock<std::mutex> lk(mutex_, std::defer_lock);
            if (lockMutex) lk.lock();
            recordCoalescedTransferPostBarrier(cmd);
            if (!endOneShot(cmd)) {
              vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
              return false;
            }
            return submit(cmd, true, {}, {}, {}) != 0;
          };
          pushOpenTransferBatch(std::move(created));
          batch = &openBatches.back();
        } else if (rangeOverlapsList(batch->writtenRanges, srcRecord.buffer, srcRangeBegin, srcRangeEnd) ||
                   rangeOverlapsList(batch->writtenRanges, dstRecord.buffer, dstRangeBegin, dstRangeEnd) ||
                   rangeOverlapsList(batch->readRanges, dstRecord.buffer, dstRangeBegin, dstRangeEnd)) {
          recordIntraBatchTransferBarrier(batch->cmd);
          batch->writtenRanges.clear();
          batch->readRanges.clear();
        }
        vkCmdCopyBuffer(batch->cmd, srcRecord.buffer, dstRecord.buffer, 1, &region);
        batch->readRanges.push(srcRecord.buffer, srcRangeBegin, srcRangeEnd);
        batch->writtenRanges.push(dstRecord.buffer, dstRangeBegin, dstRangeEnd);
        batch->opCount++;
        return true;
      }
      chunks.push_back({srcRecord.buffer, dstRecord.buffer, region});
    } else {
#if defined(_WIN32)
      return false;
#else
      if (!canReadDirectly(srcRecord, deviceId_)) return false;

      auto* sourceContext =
          VulkanDeviceContext::getContext(srcRecord.deviceId);
      if (sourceContext == nullptr) return false;

      auto* resources = new ExternalCopyResources();
      auto failExternal = [&resources]() {
        releaseExternalCopy(resources);
        resources = nullptr;
        return false;
      };
      resources->sourceContext = sourceContext;
      resources->sourceDevice = sourceContext->device();
      resources->targetDevice = device_;

      VkMemoryGetFdInfoKHR memoryFdInfo = {};
      memoryFdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
      memoryFdInfo.memory = srcRecord.backingMemory;
      memoryFdInfo.handleType =
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      if (sourceContext->getMemoryFdFn()(
              resources->sourceDevice, &memoryFdInfo,
              &resources->memoryFd) != VK_SUCCESS ||
          resources->memoryFd < 0) {
        return failExternal();
      }

      // Imported buffers must reproduce the exported buffer's creation
      // geometry, especially for dedicated external-memory allocations.
      const VkDeviceSize aliasSize = allocationBufferSize(srcRecord.logicalSize);
      if (aliasSize == 0) return failExternal();

      VkExternalMemoryBufferCreateInfo externalBufferInfo = {};
      externalBufferInfo.sType =
          VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
      externalBufferInfo.handleTypes =
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

      VkBufferCreateInfo aliasInfo = {};
      aliasInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      aliasInfo.pNext = &externalBufferInfo;
      aliasInfo.size = aliasSize;
      aliasInfo.usage = srcRecord.bufferUsage;
      if (aliasInfo.usage == 0 ||
          ((srcRecord.allocationFlags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) != 0 &&
           !context_->caps().bufferDeviceAddress)) return failExternal();
      aliasInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (vkCreateBuffer(device_, &aliasInfo, nullptr,
                         &resources->targetAliasBuffer) != VK_SUCCESS) {
        return failExternal();
      }

      VkMemoryRequirements aliasRequirements = {};
      vkGetBufferMemoryRequirements(
          device_, resources->targetAliasBuffer, &aliasRequirements);
      if (aliasRequirements.size == 0 ||
          aliasRequirements.memoryTypeBits == 0 ||
          aliasRequirements.alignment == 0 ||
          (srcRecord.offsetInBlock % aliasRequirements.alignment) != 0 ||
          srcRecord.offsetInBlock + aliasRequirements.size <
              srcRecord.offsetInBlock ||
          srcRecord.offsetInBlock + aliasRequirements.size >
              srcRecord.backingSize) {
        return failExternal();
      }

      // OPAQUE_FD imports must come from the same underlying physical device.
      // For that handle type vkGetMemoryFdPropertiesKHR is forbidden, so retain
      // the exported allocation's memory type and validate it against the alias.
      VkPhysicalDeviceMemoryProperties targetMemoryProperties = {};
      vkGetPhysicalDeviceMemoryProperties(
          context_->physicalDevice(), &targetMemoryProperties);
      const uint32_t targetMemoryType = srcRecord.memTypeIdx;
      if (targetMemoryType >= targetMemoryProperties.memoryTypeCount ||
          (aliasRequirements.memoryTypeBits & (1u << targetMemoryType)) == 0 ||
          (targetMemoryProperties.memoryTypes[targetMemoryType].propertyFlags &
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
        return failExternal();
      }

      VkMemoryDedicatedAllocateInfo dedicatedInfo = {};
      dedicatedInfo.sType =
          VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
      dedicatedInfo.buffer = resources->targetAliasBuffer;

      VkImportMemoryFdInfoKHR importMemoryInfo = {};
      importMemoryInfo.sType =
          VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
      importMemoryInfo.pNext =
          srcRecord.dedicated ? &dedicatedInfo : nullptr;
      importMemoryInfo.handleType =
          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      importMemoryInfo.fd = resources->memoryFd;

      VkMemoryAllocateInfo importAllocateInfo = {};
      importAllocateInfo.sType =
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      importAllocateInfo.pNext = &importMemoryInfo;
      importAllocateInfo.allocationSize = srcRecord.backingSize;
      importAllocateInfo.memoryTypeIndex = targetMemoryType;
      VkMemoryAllocateFlagsInfo importedFlags{};
      importedFlags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
      importedFlags.flags = srcRecord.allocationFlags;
      if (importedFlags.flags != 0) {
        importedFlags.pNext = importAllocateInfo.pNext;
        importAllocateInfo.pNext = &importedFlags;
      }
      if (vkAllocateMemory(
              device_, &importAllocateInfo, nullptr,
              &resources->targetAliasMemory) != VK_SUCCESS) {
        return failExternal();
      }
      // A successful Vulkan import consumes the file descriptor.
      resources->memoryFd = -1;

      if (vkBindBufferMemory(
              device_, resources->targetAliasBuffer,
              resources->targetAliasMemory,
              srcRecord.offsetInBlock) != VK_SUCCESS) {
        return failExternal();
      }

      VkExportSemaphoreCreateInfo exportSemaphoreInfo = {};
      exportSemaphoreInfo.sType =
          VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
      exportSemaphoreInfo.handleTypes =
          VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
      VkSemaphoreCreateInfo sourceSemaphoreInfo = {};
      sourceSemaphoreInfo.sType =
          VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sourceSemaphoreInfo.pNext = &exportSemaphoreInfo;
      if (vkCreateSemaphore(
              resources->sourceDevice, &sourceSemaphoreInfo, nullptr,
              &resources->sourceSemaphore) != VK_SUCCESS) {
        return failExternal();
      }

      VkFenceCreateInfo sourceFenceInfo = {};
      sourceFenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (vkCreateFence(
              resources->sourceDevice, &sourceFenceInfo, nullptr,
              &resources->sourceFence) != VK_SUCCESS) {
        return failExternal();
      }

      VkSubmitInfo sourceSignal = {};
      sourceSignal.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      sourceSignal.signalSemaphoreCount = 1;
      sourceSignal.pSignalSemaphores = &resources->sourceSemaphore;
      const VkResult sourceSubmitResult = sourceContext->submitCompute(
          1, &sourceSignal, resources->sourceFence);
      if (sourceSubmitResult != VK_SUCCESS) {
        if (sourceSubmitResult == VK_ERROR_DEVICE_LOST)
          sourceContext->markLost();
        return failExternal();
      }
      resources->sourceSubmitted = true;

      VkSemaphoreGetFdInfoKHR semaphoreFdInfo = {};
      semaphoreFdInfo.sType =
          VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
      semaphoreFdInfo.semaphore = resources->sourceSemaphore;
      semaphoreFdInfo.handleType =
          VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
      if (sourceContext->getSemaphoreFdFn()(
              resources->sourceDevice, &semaphoreFdInfo,
              &resources->semaphoreFd) != VK_SUCCESS ||
          resources->semaphoreFd < 0) {
        return failExternal();
      }

      VkSemaphoreCreateInfo targetSemaphoreInfo = {};
      targetSemaphoreInfo.sType =
          VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      if (vkCreateSemaphore(
              device_, &targetSemaphoreInfo, nullptr,
              &resources->targetSemaphore) != VK_SUCCESS) {
        return failExternal();
      }

      VkImportSemaphoreFdInfoKHR importSemaphoreInfo = {};
      importSemaphoreInfo.sType =
          VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
      importSemaphoreInfo.semaphore = resources->targetSemaphore;
      importSemaphoreInfo.handleType =
          VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
      importSemaphoreInfo.fd = resources->semaphoreFd;
      if (context_->importSemaphoreFdFn()(
              device_, &importSemaphoreInfo) != VK_SUCCESS) {
        return failExternal();
      }
      // A successful Vulkan import consumes the file descriptor.
      resources->semaphoreFd = -1;

      VkCommandBuffer commandBuffer = beginOneShot();
      if (commandBuffer == VK_NULL_HANDLE) return failExternal();
      recordTransferBarriers(commandBuffer, true);
      VkBufferCopy region = {};
      region.srcOffset = srcInterior + srcOffset;
      region.dstOffset = dstInterior + dstOffset;
      region.size = commandBytes;
      vkCmdCopyBuffer(commandBuffer, resources->targetAliasBuffer,
                      dstRecord.buffer, 1, &region);
      recordTransferBarriers(commandBuffer, false);
      if (!endOneShot(commandBuffer)) {
        vkFreeCommandBuffers(
            device_, commandPool_, 1, &commandBuffer);
        return failExternal();
      }

      std::vector<std::function<void()>> externalCleanup;
      externalCleanup.emplace_back([resources]() { releaseExternalCopy(resources); });
      const bool copied = submit(commandBuffer, true, {}, {}, {},
                                 resources->targetSemaphore,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 std::move(externalCleanup)) != 0;
      guard.unlock();
      // The target copy engine read the source allocation in place. Order
      // future writes/frees on its owning queue after that read, like CUDA's
      // stream wait on the peer-copy completion event. Never hold both stream
      // locks at once (oppositely directed concurrent copies are legal).
      auto* sourceStream = defaultCopy(srcRecord.deviceId);
      return copied && sourceStream != nullptr && sourceStream->orderAfter(this);
#endif
    }
  }

  VkCommandBuffer commandBuffer = beginOneShot();
  if (commandBuffer == VK_NULL_HANDLE) {
    for (auto& allocation : staging) destroyStaging(allocation);
    return false;
  }
  recordTransferBarriers(commandBuffer, true);
  for (const auto& chunk : chunks) {
    vkCmdCopyBuffer(commandBuffer, chunk.source, chunk.destination, 1, &chunk.region);
  }
  recordTransferBarriers(commandBuffer, false);
  if (!endOneShot(commandBuffer)) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    for (auto& allocation : staging) destroyStaging(allocation);
    return false;
  }
  return submit(commandBuffer, true, std::move(staging), std::move(hostCopies), {}) != 0;
}

bool VulkanExecutionStream::enqueueDeviceCopyRegions(void* dst, const void* src,
                                                     const std::vector<VkBufferCopy>& regions) {
  if (!isActive() || dst == nullptr || src == nullptr) return false;
  if (regions.empty()) return true;
  {
    auto& pool = VulkanMemoryPool::getInstance();
    auto flushTokenIfTracked = [&](const void* ptr) -> bool {
      VulkanAllocRecord rec;
      VkDeviceSize interior = 0;
      if (!pool.resolveRecord(const_cast<void*>(ptr), rec, interior)) return false;
      void* basePtr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(ptr) - static_cast<uintptr_t>(interior));
      vulkanEagerFlushBatchesReferencing(basePtr);
      if (basePtr != ptr) vulkanEagerFlushBatchesReferencing(const_cast<void*>(ptr));
      return true;
    };
    if (!flushTokenIfTracked(src) || !flushTokenIfTracked(dst)) {
      vulkanEagerFlushBatchesForDevice(deviceId_);
    }
  }
  // vkCmdCopyBuffer takes a uint32_t region count.
  if (regions.size() > std::numeric_limits<uint32_t>::max()) return false;

  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  auto& pool = VulkanMemoryPool::getInstance();
  VulkanAllocRecord dstRecord;
  VulkanAllocRecord srcRecord;
  VkDeviceSize dstInterior = 0;
  VkDeviceSize srcInterior = 0;
  if (!pool.resolveRecord(dst, dstRecord, dstInterior) ||
      !pool.resolveRecord(const_cast<void*>(src), srcRecord, srcInterior) ||
      dstRecord.deviceId != deviceId_ || srcRecord.deviceId != deviceId_ ||
      dstInterior > dstRecord.logicalSize || srcInterior > srcRecord.logicalSize) {
    return false;
  }
  // Every region inside its logical allocation, overflow-checked exactly like
  // enqueueCopy's single-range bounds; the view interiors are folded in.
  const auto fits = [](VkDeviceSize offset, VkDeviceSize size, VkDeviceSize available) {
    return offset <= available && size <= available - offset;
  };
  std::vector<VkBufferCopy> resolved;
  resolved.reserve(regions.size());
  for (const VkBufferCopy& region : regions) {
    if (region.size == 0) continue;
    if (!fits(region.dstOffset, region.size, dstRecord.logicalSize - dstInterior) ||
        !fits(region.srcOffset, region.size, srcRecord.logicalSize - srcInterior)) {
      return false;
    }
    VkBufferCopy copy{};
    copy.srcOffset = srcInterior + region.srcOffset;
    copy.dstOffset = dstInterior + region.dstOffset;
    copy.size = region.size;
    resolved.push_back(copy);
  }
  if (resolved.empty()) return true;

  VkCommandBuffer commandBuffer = beginOneShot();
  if (commandBuffer == VK_NULL_HANDLE) return false;
  recordTransferBarriers(commandBuffer, true);
  vkCmdCopyBuffer(commandBuffer, srcRecord.buffer, dstRecord.buffer,
                  static_cast<uint32_t>(resolved.size()), resolved.data());
  recordTransferBarriers(commandBuffer, false);
  if (!endOneShot(commandBuffer)) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    return false;
  }
  return submit(commandBuffer, true, {}, {}, {}) != 0;
}

bool VulkanExecutionStream::enqueueFill(void* dst, int value, VkDeviceSize bytes,
                                        VkDeviceSize dstOffset) {
  if (!isActive() || dst == nullptr) return false;
  if (bytes == 0) return true;
  auto& pool = VulkanMemoryPool::getInstance();
  VulkanAllocRecord record;
  // dst may be an interior (view) pointer; fold its offset into every
  // dstOffset-derived value below so the fill lands on the caller's real
  // byte range within record's VkBuffer.
  VkDeviceSize dstInterior = 0;
  if (!pool.resolveRecord(dst, record, dstInterior)) {
    vulkanEagerFlushBatchesForDevice(deviceId_);
    return false;
  }
  {
    void* basePtr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dst) - static_cast<uintptr_t>(dstInterior));
    vulkanEagerFlushBatchesReferencing(basePtr);
    if (basePtr != dst) vulkanEagerFlushBatchesReferencing(dst);
  }
  if (record.deviceId != deviceId_ ||
      dstOffset > record.logicalSize - dstInterior ||
      bytes > (record.logicalSize - dstInterior) - dstOffset) {
    return false;
  }
  const VkDeviceSize effectiveOffset = dstInterior + dstOffset;

  const bool wholeBuffer = effectiveOffset == 0 && bytes == record.logicalSize;
  const VkDeviceSize endOffset = effectiveOffset + bytes;
  const VkDeviceSize maxOffset =
      std::numeric_limits<VkDeviceSize>::max();
  const VkDeviceSize alignedCandidate =
      effectiveOffset > maxOffset - 3u
          ? endOffset
          : (effectiveOffset + 3u) & ~VkDeviceSize(3u);
  const VkDeviceSize alignedBegin = std::min(endOffset, alignedCandidate);
  const VkDeviceSize prefixBytes = wholeBuffer ? 0 : alignedBegin - effectiveOffset;
  const VkDeviceSize middleBytes =
      wholeBuffer ? 0 : (endOffset - alignedBegin) & ~VkDeviceSize(3u);
  const VkDeviceSize suffixBytes =
      wholeBuffer ? 0 : endOffset - alignedBegin - middleBytes;
  const VkDeviceSize edgeBytes = prefixBytes + suffixBytes;
  const uint32_t byteValue =
      static_cast<uint32_t>(static_cast<uint8_t>(value));
  const uint32_t pattern =
      byteValue | (byteValue << 8u) | (byteValue << 16u) |
      (byteValue << 24u);

  // Coalesce 4-byte-aligned / whole-buffer fills into the thread-local deferred
  // OpenTransferBatch when inside a deferred scope (e.g. resetFixedExecutionState
  // nullifying dozens of KV/recurrent buffers), collapsing N one-shot command
  // buffers + 2N full pipeline barriers into a single submission.
  if ((wholeBuffer || (edgeBytes == 0 && middleBytes != 0)) && context_ != nullptr &&
      vulkanDeviceDeferredActiveOnThisThread(deviceId_)) {
    flushOtherTransferBatchesForDevice(deviceId_, this);
    std::unique_lock<std::mutex> guard(mutex_);
    auto& openBatches = g_transferBatchesTls.batches;
    OpenTransferBatch* batch = nullptr;
    for (auto& b : openBatches) {
      if (b.stream == this) {
        batch = &b;
        break;
      }
    }
    const VkDeviceSize fillOffset = wholeBuffer ? 0 : alignedBegin;
    const VkDeviceSize fillSize = wholeBuffer ? VK_WHOLE_SIZE : middleBytes;
    const VkDeviceSize fillRangeBegin = fillOffset;
    const VkDeviceSize fillRangeEnd = wholeBuffer ? VK_WHOLE_SIZE : (fillOffset + middleBytes);
    if (batch == nullptr) {
      VkCommandBuffer batchCmd = beginOneShot();
      if (batchCmd == VK_NULL_HANDLE) return false;
      recordTransferBarriers(batchCmd, true);
      OpenTransferBatch created;
      created.stream = this;
      created.deviceId = deviceId_;
      created.cmd = batchCmd;
      created.flushFn = [this](VkCommandBuffer cmd, bool lockMutex) -> bool {
        std::unique_lock<std::mutex> lk(mutex_, std::defer_lock);
        if (lockMutex) lk.lock();
        recordCoalescedTransferPostBarrier(cmd);
        if (!endOneShot(cmd)) {
          vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
          return false;
        }
        return submit(cmd, true, {}, {}, {}) != 0;
      };
      pushOpenTransferBatch(std::move(created));
      batch = &openBatches.back();
    } else if (rangeOverlapsList(batch->writtenRanges, record.buffer, fillRangeBegin, fillRangeEnd) ||
               rangeOverlapsList(batch->readRanges, record.buffer, fillRangeBegin, fillRangeEnd)) {
      recordIntraBatchTransferBarrier(batch->cmd);
      batch->writtenRanges.clear();
      batch->readRanges.clear();
    }
    vkCmdFillBuffer(batch->cmd, record.buffer, fillOffset, fillSize, pattern);
    batch->writtenRanges.push(record.buffer, fillRangeBegin, fillRangeEnd);
    batch->opCount++;
    return true;
  }

  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  std::vector<StagingAllocation> staging;
  VkBuffer edgeBuffer = VK_NULL_HANDLE;
  if (edgeBytes != 0) {
    StagingAllocation edges;
    if (!createStaging(edgeBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, edges)) {
      return false;
    }
    std::memset(edges.mapped, static_cast<unsigned char>(value),
                static_cast<size_t>(edgeBytes));
    if (!flushStaging(edges)) {
      destroyStaging(edges);
      return false;
    }
    edgeBuffer = edges.buffer;
    staging.emplace_back(std::move(edges));
  }

  VkCommandBuffer commandBuffer = beginOneShot();
  if (commandBuffer == VK_NULL_HANDLE) {
    for (auto& allocation : staging) destroyStaging(allocation);
    return false;
  }
  recordTransferBarriers(commandBuffer, true);
  if (wholeBuffer) {
    vkCmdFillBuffer(commandBuffer, record.buffer, 0, VK_WHOLE_SIZE, pattern);
  } else {
    if (prefixBytes != 0) {
      VkBufferCopy prefix = {};
      prefix.srcOffset = 0;
      prefix.dstOffset = effectiveOffset;
      prefix.size = prefixBytes;
      vkCmdCopyBuffer(commandBuffer, edgeBuffer, record.buffer, 1, &prefix);
    }
    if (middleBytes != 0) {
      vkCmdFillBuffer(commandBuffer, record.buffer, alignedBegin, middleBytes,
                      pattern);
    }
    if (suffixBytes != 0) {
      VkBufferCopy suffix = {};
      suffix.srcOffset = prefixBytes;
      suffix.dstOffset = alignedBegin + middleBytes;
      suffix.size = suffixBytes;
      vkCmdCopyBuffer(commandBuffer, edgeBuffer, record.buffer, 1, &suffix);
    }
  }
  recordTransferBarriers(commandBuffer, false);
  if (!endOneShot(commandBuffer)) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    for (auto& allocation : staging) destroyStaging(allocation);
    return false;
  }
  return submit(commandBuffer, true, std::move(staging), {}, {}) != 0;
}

bool VulkanExecutionStream::enqueueFillU32(void* dst, uint32_t wordPattern, VkDeviceSize bytes,
                                           VkDeviceSize dstOffset) {
  if (!isActive() || dst == nullptr) return false;
  if (bytes == 0) return true;
  if ((bytes & 3u) != 0) return false;
  auto& pool = VulkanMemoryPool::getInstance();
  VulkanAllocRecord record;
  VkDeviceSize dstInterior = 0;
  if (!pool.resolveRecord(dst, record, dstInterior)) {
    vulkanEagerFlushBatchesForDevice(deviceId_);
    return false;
  }
  {
    void* basePtr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dst) - static_cast<uintptr_t>(dstInterior));
    vulkanEagerFlushBatchesReferencing(basePtr);
    if (basePtr != dst) vulkanEagerFlushBatchesReferencing(dst);
  }
  if (record.deviceId != deviceId_ ||
      dstOffset > record.logicalSize - dstInterior ||
      bytes > (record.logicalSize - dstInterior) - dstOffset) {
    return false;
  }
  const VkDeviceSize effectiveOffset = dstInterior + dstOffset;
  if ((effectiveOffset & 3u) != 0) return false;
  const bool wholeBuffer = effectiveOffset == 0 && bytes == record.logicalSize;
  const VkDeviceSize fillSize = wholeBuffer ? VK_WHOLE_SIZE : bytes;

  flushOtherTransferBatchesForDevice(deviceId_, this);
  std::unique_lock<std::mutex> guard(mutex_);
  if (context_ != nullptr && vulkanDeviceDeferredActiveOnThisThread(deviceId_)) {
    auto& openBatches = g_transferBatchesTls.batches;
    OpenTransferBatch* batch = nullptr;
    for (auto& b : openBatches) {
      if (b.stream == this) {
        batch = &b;
        break;
      }
    }
    const VkDeviceSize fillRangeBegin = effectiveOffset;
    const VkDeviceSize fillRangeEnd = effectiveOffset + fillSize;
    if (batch == nullptr) {
      VkCommandBuffer batchCmd = beginOneShot();
      if (batchCmd == VK_NULL_HANDLE) return false;
      recordTransferBarriers(batchCmd, true);
      OpenTransferBatch created;
      created.stream = this;
      created.deviceId = deviceId_;
      created.cmd = batchCmd;
      created.flushFn = [this](VkCommandBuffer cmd, bool lockMutex) -> bool {
        std::unique_lock<std::mutex> lk(mutex_, std::defer_lock);
        if (lockMutex) lk.lock();
        recordCoalescedTransferPostBarrier(cmd);
        if (!endOneShot(cmd)) {
          vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
          return false;
        }
        return submit(cmd, true, {}, {}, {}) != 0;
      };
      pushOpenTransferBatch(std::move(created));
      batch = &openBatches.back();
    } else if (rangeOverlapsList(batch->writtenRanges, record.buffer, fillRangeBegin, fillRangeEnd) ||
               rangeOverlapsList(batch->readRanges, record.buffer, fillRangeBegin, fillRangeEnd)) {
      recordIntraBatchTransferBarrier(batch->cmd);
      batch->writtenRanges.clear();
      batch->readRanges.clear();
    }
    vkCmdFillBuffer(batch->cmd, record.buffer, effectiveOffset, fillSize, wordPattern);
    batch->writtenRanges.push(record.buffer, fillRangeBegin, fillRangeEnd);
    batch->opCount++;
    return true;
  }

  VkCommandBuffer commandBuffer = beginOneShot();
  if (commandBuffer == VK_NULL_HANDLE) return false;
  recordTransferBarriers(commandBuffer, true);
  vkCmdFillBuffer(commandBuffer, record.buffer, effectiveOffset, fillSize, wordPattern);
  recordTransferBarriers(commandBuffer, false);
  if (!endOneShot(commandBuffer)) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    return false;
  }
  return submit(commandBuffer, true, {}, {}, {}) != 0;
}

uint64_t VulkanExecutionStream::submitExternal(VkCommandBuffer commandBuffer) {
  return submitExternal(commandBuffer, {});
}

uint64_t VulkanExecutionStream::submitExternal(VkCommandBuffer commandBuffer, std::function<void()> onSuccess) {
  if (!isActive() || commandBuffer == VK_NULL_HANDLE) return 0;
  vulkanFlushTransferBatchesForDevice(deviceId_);
  vulkanEagerFlushBatchesForDevice(deviceId_);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  std::vector<std::function<void()>> completed;
  if (onSuccess) completed.emplace_back(std::move(onSuccess));
  // Use the original pending entry's success-only channel. Cleanup is a
  // lifetime channel: it also runs when a deferred batch never reaches the
  // queue and therefore cannot prove execution, even on a healthy device.
  return submit(commandBuffer, false, {}, {}, std::move(completed));
}

uint64_t VulkanExecutionStream::enqueueHostCallback(std::function<void()> callback) {
  if (!isActive() || !callback) return 0;
  vulkanFlushTransferBatchesForDevice(deviceId_);
  vulkanEagerFlushBatchesForStream(this);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  // An empty batch is enough: a fence signal operation's first
  // synchronization scope covers every command submitted earlier to the
  // queue, so no (empty) command buffer has to be recorded per callback.
  std::vector<std::function<void()>> callbacks;
  callbacks.emplace_back(std::move(callback));
  return submit(VK_NULL_HANDLE, false, {}, {}, std::move(callbacks));
}

void VulkanExecutionStream::completeAndDestroy(PendingSubmission& pending) {
  for (const auto& allocation : pending.staging) invalidateStaging(allocation);
  for (const auto& copy : pending.hostCopies) {
    if (copy.dst != nullptr && copy.src != nullptr && copy.bytes > 0) {
      std::memcpy(copy.dst, copy.src, copy.bytes);
    }
  }
  for (auto& callback : pending.completionCallbacks) callback();
  for (auto& allocation : pending.staging) recycleStaging(std::move(allocation));
  if (pending.ownsCommandBuffer && pending.commandBuffer != VK_NULL_HANDLE) {
    recycleCommandBuffer(pending.commandBuffer);
    pending.commandBuffer = VK_NULL_HANDLE;
  }
  if (pending.fence != VK_NULL_HANDLE) {
    recycleFence(pending.fence);
    pending.fence = VK_NULL_HANDLE;
  }
  for (auto& cleanup : pending.cleanupCallbacks) cleanup();
  if (pending.queueOrder != 0) {
    vulkanDeviceNoteQueueOrderCompleted(deviceId_, pending.queueOrder);
  }
  completedSequence_ = std::max(completedSequence_, pending.sequence);
}

void VulkanExecutionStream::discardAndDestroy(PendingSubmission& pending) {
  // A failed deferred submit OR confirmed device loss reaches this path.
  // Host copies and success callbacks must not run: these writes are
  // unproven (or never ran). Only resource/cleanup ownership is retired.
  for (auto& allocation : pending.staging) destroyStaging(allocation);
  if (pending.ownsCommandBuffer && pending.commandBuffer != VK_NULL_HANDLE) {
    vkFreeCommandBuffers(device_, commandPool_, 1, &pending.commandBuffer);
  }
  if (pending.fence != VK_NULL_HANDLE) {
    vkDestroyFence(device_, pending.fence, nullptr);
  }
  for (auto& cleanup : pending.cleanupCallbacks) cleanup();
}

VkResult VulkanExecutionStream::pendingStatus(const PendingSubmission& pending) {
  if (pending.timelineValue != 0) {
    switch (context_->submissionStatus(pending.timelineValue)) {
      case VulkanDeviceContext::SubmissionStatus::COMPLETE:
        return VK_SUCCESS;
      case VulkanDeviceContext::SubmissionStatus::PENDING:
        return VK_NOT_READY;
      case VulkanDeviceContext::SubmissionStatus::FAILED:
        return context_->isLost() ? VK_ERROR_DEVICE_LOST : VK_ERROR_UNKNOWN;
    }
  }
  return pending.fence != VK_NULL_HANDLE ? vkGetFenceStatus(device_, pending.fence)
                                         : VK_ERROR_UNKNOWN;
}

VkResult VulkanExecutionStream::waitPending(const PendingSubmission& pending) {
  if (pending.timelineValue != 0) {
    const VkResult result = context_->waitSubmission(pending.timelineValue);
    if (result != VK_SUCCESS && context_->isLost()) return VK_ERROR_DEVICE_LOST;
    return result;
  }
  if (pending.fence == VK_NULL_HANDLE) return VK_ERROR_UNKNOWN;
  // Not counted here: the synchronization request that led here already
  // counted its one host wait (noteHostWaitRequest).
  return vkWaitForFences(device_, 1, &pending.fence, VK_TRUE,
                         std::numeric_limits<uint64_t>::max());
}

void VulkanExecutionStream::noteHostWaitRequest(uint64_t sequence) {
  // One host wait per synchronization request that reaches past everything an
  // earlier request already covered, whether or not it has to block. Counting
  // only the calls that block made the count depend on timing: submit() polls
  // for completed work, and a target the device finished before the host asked
  // is retired by that poll (or reports complete to the status query in
  // collectCompleted), so its synchronization left no trace.
  if (sequence == 0 || sequence <= hostWaitedSequence_) return;
  hostWaitedSequence_ = sequence;
  if (context_ != nullptr) context_->noteHostWait();
}

bool VulkanExecutionStream::collectCompleted(bool wait, uint64_t throughSequence) {
  // CUDA stream semantics: the queue is in-order, so completion of the
  // target position proves every earlier position. Block on the target entry
  // only (one host wait per synchronize/waitThrough), then retire everything
  // before it by status query. An earlier entry whose fence status has not
  // been observed yet is waited on individually (its signal is already due).
  if (wait && !pending_.empty()) {
    const PendingSubmission* target = nullptr;
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
      if (throughSequence == 0 || it->sequence <= throughSequence) {
        target = &*it;
        break;
      }
    }
    if (target != nullptr && pendingStatus(*target) == VK_NOT_READY) {
      const VkResult targetResult = waitPending(*target);
      if (targetResult == VK_ERROR_DEVICE_LOST) {
        context_->markLost();
        while (!pending_.empty()) {
          discardAndDestroy(pending_.front());
          pending_.pop_front();
        }
        return false;
      }
      // Any other wait error is resolved entry-by-entry below: a failed
      // deferred batch is discarded, an unproven fence keeps its ownership.
    }
  }

  bool failed = false;
  while (!pending_.empty()) {
    PendingSubmission& pending = pending_.front();
    VkResult result = pendingStatus(pending);
    if (result == VK_NOT_READY) {
      if (!wait || (throughSequence != 0 && pending.sequence > throughSequence)) break;
      result = waitPending(pending);
    }
    if (result == VK_ERROR_UNKNOWN && pending.timelineValue != 0) {
      // The deferred batch holding this entry never reached the queue
      // (vkQueueSubmit failed). Its commands will never run: retire the
      // handles without publishing host copies or completion callbacks.
      discardAndDestroy(pending);
      pending_.pop_front();
      failed = true;
      continue;
    }
    if (result == VK_ERROR_DEVICE_LOST) {
      context_->markLost();
      while (!pending_.empty()) {
        discardAndDestroy(pending_.front());
        pending_.pop_front();
      }
      return false;
    }
    if (result != VK_SUCCESS) {
      // OOM, validation, and unknown fence errors do not prove queue completion.
      // Keep every submission and its cleanup ownership intact so a later poll,
      // synchronization, or device-idle teardown can resolve it safely.
      return false;
    }
    completeAndDestroy(pending);
    pending_.pop_front();
    if (wait && throughSequence != 0 && completedSequence_ >= throughSequence) break;
  }
  // The stream has nothing left in flight: an idle stream has no reason to
  // keep holding onto more than a small floor of recycled staging memory that
  // nothing has reused for a while. Buffers recycled moments ago stay pooled,
  // since the next chunk or replay readback is about to ask for them again.
  if (pending_.empty()) trimStagingPool(kIdleRetainStagingBytes, kStagingIdleTrimNanos);
  if (failed || (asynchronousFailure_ != nullptr &&
                 asynchronousFailure_->load(std::memory_order_acquire))) return false;
  return throughSequence == 0 || completedSequence_ >= throughSequence;
}

bool VulkanExecutionStream::waitThrough(uint64_t sequence) {
  if (sequence == 0) return true;
  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  if (sequence < nextSequence_) noteHostWaitRequest(sequence);
  if (completedSequence_ >= sequence) return true;
  if (sequence >= nextSequence_) return false;
  return collectCompleted(true, sequence);
}

bool VulkanExecutionStream::isComplete(uint64_t sequence) {
  if (sequence == 0) return true;
  std::lock_guard<std::mutex> guard(mutex_);
  if (completedSequence_ >= sequence) return true;
  collectCompleted(false, 0);
  return completedSequence_ >= sequence;
}

bool VulkanExecutionStream::synchronize() {
  vulkanFlushTransferBatchesForDevice(deviceId_);
  vulkanEagerFlushBatchesForDevice(deviceId_);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  const uint64_t target = nextSequence_ - 1;
  noteHostWaitRequest(target);
  if (target == 0 || completedSequence_ >= target)
    return asynchronousFailure_ == nullptr || !asynchronousFailure_->load(std::memory_order_acquire);
  return collectCompleted(true, target);
}

bool VulkanExecutionStream::waitEvent(const VulkanExecutionEvent& event) {
  std::lock_guard<std::mutex> eventGuard(event.mutex_);
  if (event.deviceId_ != deviceId_) return false;
  if (event.completed_) return true;
  if (event.stream_ == nullptr || event.sequence_ == 0) return false;
  // record() submits an explicit marker on the canonical per-device VkQueue.
  // Queue submission is externally synchronized by VulkanDeviceContext; every
  // submission made on this stream after waitEvent therefore follows that marker.
  return true;
}

bool VulkanExecutionStream::releaseAfterQueuedWork(std::function<void()>& release) {
  if (!release || !isActive()) return false;
  vulkanEagerFlushBatchesForStream(this);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  std::lock_guard<std::mutex> guard(mutex_);
  collectCompleted(false, 0);
  if (pending_.empty()) return false;
  // The newest entry completes after every earlier entry of this in-order
  // stream. Cleanup callbacks run on both retirement paths (completeAndDestroy
  // and discardAndDestroy), so the release is never lost on device loss.
  pending_.back().cleanupCallbacks.emplace_back(std::move(release));
  release = nullptr;
  return true;
}

bool VulkanExecutionStream::retireAllocation(void* ptr, uint64_t generation) {
  if (!isActive() || ptr == nullptr) return false;
  vulkanEagerFlushBatchesReferencing(ptr);
  vulkanFlushTransferBatchesForDevice(deviceId_);
  auto& pool = VulkanMemoryPool::getInstance();
  // A caller-recorded identity that is invalidated or no longer current is
  // settled here without touching any live allocation.
  if (generation != 0 && pool.consumeStaleOrInvalidated(ptr, generation)) return true;
  VulkanAllocRecord record;
  VkDeviceSize interior = 0;
  if (!pool.resolveRecord(ptr, record, interior) || interior != 0 || record.deviceId != deviceId_) return false;
  // Bind the deferred free to this identity: by the time it runs, the
  // address can only belong to this allocation or to nothing.
  const uint64_t identity = record.generation;

  auto freeCallback = [ptr, identity]() {
    VulkanMemoryPool::getInstance().freeImmediateIfGeneration(ptr, identity);
  };
  // Stream-ordered reuse, as cudaFreeAsync: once the free sits at a queue
  // position after every submission that can still touch ptr, the memory is
  // reusable by work ordered after it. The pool returns the span now and the
  // deferred free above retires the rest (recycleSpanInQueueOrder). Without
  // this a free inside an open deferred-submission window stays unusable
  // until the whole window's batch is submitted and completes.
  auto recycleInQueueOrder = [&pool, ptr, identity]() { pool.recycleSpanInQueueOrder(ptr, identity); };

  // Fast path: piggyback the free on whatever this stream already has
  // in flight. A single VkQueue per device completes submissions in the
  // order they were submitted, so once this stream's own latest pending
  // submission signals, every earlier submission on the device's canonical
  // queue -- including whatever wrote ptr, on this stream or another one --
  // has also completed. That only holds when the entry is the device's most
  // recent submission (replays are enqueue-only, so a sibling stream may hold
  // newer in-flight work that still reads ptr). This costs no new vkQueueSubmit.
  bool attached = false;
  {
    std::lock_guard<std::mutex> guard(mutex_);
    collectCompleted(false, 0);
    if (!pending_.empty() &&
        pending_.back().queueOrder == context_->latestQueueOrder()) {
      pending_.back().completionCallbacks.emplace_back(freeCallback);
      attached = true;
    }
  }
  if (attached) {
    recycleInQueueOrder();
    return true;
  }

  // This stream has nothing outstanding of its own, but ptr may have last
  // been touched through a sibling stream on the same device (the
  // DataBuffer cross-stream event path uses exactly that: a write recorded
  // on one stream, waited on and later retired through another). Prove the
  // whole device queue is idle -- every stream for this deviceId_ has
  // nothing pending -- before trusting an immediate free.
  std::vector<VulkanExecutionStream*> siblings;
  {
    std::lock_guard<std::mutex> registryGuard(registryMutex_);
    siblings.reserve(activeStreams_.size());
    for (auto* candidate : activeStreams_) {
      if (candidate != this && candidate->deviceId_ == deviceId_) siblings.push_back(candidate);
    }
  }
  bool deviceIdle = true;
  for (auto* sibling : siblings) {
    std::lock_guard<std::mutex> siblingGuard(sibling->mutex_);
    sibling->collectCompleted(false, 0);
    if (!sibling->pending_.empty()) {
      deviceIdle = false;
      break;
    }
  }
  if (deviceIdle) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      // Re-check: a concurrent submit on this stream could have landed while
      // the sibling scan above ran without holding this stream's own lock.
      collectCompleted(false, 0);
      if (pending_.empty()) {
        pool.freeImmediateIfGeneration(ptr, identity);
        return true;
      }
      pending_.back().completionCallbacks.emplace_back(freeCallback);
    }
    recycleInQueueOrder();
    return true;
  }

  // A sibling stream still has work queued and this stream has nothing of
  // its own to attach to: there is no already-pending fence on this stream
  // whose completion is provably ordered after that sibling's in-flight
  // submission. A fresh marker submission is the only way left to place a
  // provable ordering point after it on the canonical queue.
  if (enqueueHostCallback(freeCallback) == 0) return false;
  recycleInQueueOrder();
  return true;
}

VulkanExecutionEvent* VulkanExecutionEvent::create() {
  auto* event = new VulkanExecutionEvent();
  std::lock_guard<std::mutex> guard(registryMutex_);
  events_.insert(event);
  return event;
}

VulkanExecutionEvent* VulkanExecutionEvent::fromOpaque(void* opaque) {
  if (opaque == nullptr) return nullptr;
  auto* candidate = reinterpret_cast<VulkanExecutionEvent*>(opaque);
  std::lock_guard<std::mutex> guard(registryMutex_);
  return events_.find(candidate) == events_.end() ? nullptr : candidate;
}

bool VulkanExecutionEvent::destroy(VulkanExecutionEvent* event) {
  if (event == nullptr) return false;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    auto it = events_.find(event);
    if (it == events_.end()) return false;
    events_.erase(it);
  }
  // Events are logical queue positions, not Vulkan handles. Destroying one
  // drops only the observer; the owning stream retains its submitted work and
  // completion resources. Matching cudaEventDestroy, this is non-blocking.
  delete event;
  return true;
}

void VulkanExecutionEvent::destroyAll() {
  std::vector<VulkanExecutionEvent*> snapshot;
  {
    std::lock_guard<std::mutex> guard(registryMutex_);
    snapshot.assign(events_.begin(), events_.end());
    events_.clear();
  }
  for (auto* event : snapshot) {
    delete event;
  }
}

bool VulkanExecutionEvent::record(VulkanExecutionStream* stream) {
  if (stream == nullptr || !stream->isActive()) return false;
  const uint64_t marker = stream->enqueueHostCallback([]() {});
  if (marker == 0) return false;
  std::lock_guard<std::mutex> guard(mutex_);
  stream_ = stream;
  sequence_ = marker;
  deviceId_ = stream->deviceId();
  completed_ = false;
  return true;
}

bool VulkanExecutionEvent::synchronize() {
  VulkanExecutionStream* stream = nullptr;
  uint64_t sequence = 0;
  {
    std::lock_guard<std::mutex> guard(mutex_);
    stream = stream_;
    sequence = sequence_;
  }
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (completed_) return true;
  }
  return stream != nullptr && stream->waitThrough(sequence);
}

struct VulkanBatchedD2DCopyItem {
  void* dstSpecial = nullptr;
  void* srcSpecial = nullptr;
  uint64_t bytes = 0;
  uint64_t dstOffset = 0;
  uint64_t srcOffset = 0;
  uint64_t cachedEpoch = 0;
  uint64_t cachedDstVkBuf = 0;
  uint64_t cachedDstBaseOff = 0;
  uint64_t cachedDstLogicalSize = 0;
  uint64_t cachedSrcVkBuf = 0;
  uint64_t cachedSrcBaseOff = 0;
  uint64_t cachedSrcLogicalSize = 0;
  int cachedDeviceId = -1;
};

bool vulkanEnqueueSameDeviceD2DBatch(VulkanExecutionStream* stream,
                                     VulkanBatchedD2DCopyItem* items,
                                     size_t count) {
  static_assert(sizeof(VkBuffer) <= sizeof(uint64_t),
                "VkBuffer must fit inside uint64_t cache slot");
  if (stream == nullptr || !stream->isActive() || items == nullptr || count == 0) {
    return false;
  }
  const int dev = stream->deviceId();
  if (dev < 0) return false;

  // Single-atomic fast check when no eager batches are open; otherwise flushes
  // any open eager batches on this device before recording the D2D copy batch.
  vulkanEagerFlushBatchesForDevice(dev);

  auto& pool = VulkanMemoryPool::getInstance();
  const uint64_t poolEpoch = pool.registryClearEpoch();

  // Resolve and bounds-check every item before opening the command buffer so
  // any fallback leaves the stream completely untouched.
  for (size_t i = 0; i < count; ++i) {
    auto& item = items[i];
    if (item.dstSpecial == nullptr || item.srcSpecial == nullptr || item.bytes == 0) {
      return false;
    }
    const bool cacheHit =
        item.cachedEpoch == poolEpoch && item.cachedDeviceId == dev &&
        item.cachedDstVkBuf != 0 && item.cachedSrcVkBuf != 0;
    if (!cacheHit) {
      VulkanAllocRecord dstRecord{};
      VulkanAllocRecord srcRecord{};
      VkDeviceSize dstInterior = 0;
      VkDeviceSize srcInterior = 0;
      if (!pool.resolveRecord(item.dstSpecial, dstRecord, dstInterior) ||
          !pool.resolveRecord(item.srcSpecial, srcRecord, srcInterior) ||
          dstRecord.deviceId != dev || srcRecord.deviceId != dev ||
          dstRecord.buffer == VK_NULL_HANDLE || srcRecord.buffer == VK_NULL_HANDLE) {
        return false;
      }
      uint64_t dstBufBits = 0;
      uint64_t srcBufBits = 0;
      std::memcpy(&dstBufBits, &dstRecord.buffer, sizeof(VkBuffer));
      std::memcpy(&srcBufBits, &srcRecord.buffer, sizeof(VkBuffer));
      item.cachedEpoch = poolEpoch;
      item.cachedDstVkBuf = dstBufBits;
      item.cachedDstBaseOff = static_cast<uint64_t>(dstInterior);
      item.cachedDstLogicalSize = static_cast<uint64_t>(dstRecord.logicalSize);
      item.cachedSrcVkBuf = srcBufBits;
      item.cachedSrcBaseOff = static_cast<uint64_t>(srcInterior);
      item.cachedSrcLogicalSize = static_cast<uint64_t>(srcRecord.logicalSize);
      item.cachedDeviceId = dev;
    }
    if (item.cachedDstBaseOff > item.cachedDstLogicalSize ||
        item.dstOffset > item.cachedDstLogicalSize - item.cachedDstBaseOff ||
        item.bytes > (item.cachedDstLogicalSize - item.cachedDstBaseOff) - item.dstOffset ||
        item.cachedSrcBaseOff > item.cachedSrcLogicalSize ||
        item.srcOffset > item.cachedSrcLogicalSize - item.cachedSrcBaseOff ||
        item.bytes > (item.cachedSrcLogicalSize - item.cachedSrcBaseOff) - item.srcOffset) {
      return false;
    }
  }

  const uint64_t seq = stream->enqueueCommands([items, count](VkCommandBuffer cmd) -> bool {
    recordTransferBarriers(cmd, true);
    SmallBufferRangeList writtenRanges;
    SmallBufferRangeList readRanges;
    for (size_t i = 0; i < count; ++i) {
      const auto& item = items[i];
      VkBuffer dstBuf = VK_NULL_HANDLE;
      VkBuffer srcBuf = VK_NULL_HANDLE;
      std::memcpy(&dstBuf, &item.cachedDstVkBuf, sizeof(VkBuffer));
      std::memcpy(&srcBuf, &item.cachedSrcVkBuf, sizeof(VkBuffer));
      VkBufferCopy region{};
      region.srcOffset = static_cast<VkDeviceSize>(item.cachedSrcBaseOff + item.srcOffset);
      region.dstOffset = static_cast<VkDeviceSize>(item.cachedDstBaseOff + item.dstOffset);
      region.size = static_cast<VkDeviceSize>(item.bytes);
      const VkDeviceSize srcEnd = region.srcOffset + region.size;
      const VkDeviceSize dstEnd = region.dstOffset + region.size;
      if (rangeOverlapsList(writtenRanges, srcBuf, region.srcOffset, srcEnd) ||
          rangeOverlapsList(writtenRanges, dstBuf, region.dstOffset, dstEnd) ||
          rangeOverlapsList(readRanges, dstBuf, region.dstOffset, dstEnd)) {
        recordIntraBatchTransferBarrier(cmd);
        writtenRanges.clear();
        readRanges.clear();
      }
      vkCmdCopyBuffer(cmd, srcBuf, dstBuf, 1, &region);
      readRanges.push(srcBuf, region.srcOffset, srcEnd);
      writtenRanges.push(dstBuf, region.dstOffset, dstEnd);
    }
    recordCoalescedTransferPostBarrier(cmd);
    return true;
  });
  return seq != 0;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
