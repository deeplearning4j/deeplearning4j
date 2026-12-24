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

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/DspDiagnostics.h>
#include <execution/vulkan/VulkanExecutionStream.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

// ── Timing helper ────────────────────────────────────────────────────────────

static double nowMs() {
  auto tp = std::chrono::high_resolution_clock::now();
  return std::chrono::duration<double, std::milli>(tp.time_since_epoch()).count();
}

// ── Live-handle registry (backend teardown) ─────────────────────────────────
//
// Every handle borrows a VkDevice from VulkanDeviceContext. vulkanSuspend()
// destroys those devices, so it must first release each handle's command pool,
// workspace and recorder through the still-live device. Recursive: releasing
// one handle's recorder may destroy another handle on the same thread.

namespace {

std::recursive_mutex& liveHandlesMutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

std::unordered_set<VulkanReplayHandle*>& liveHandles() {
  static auto* handles = new std::unordered_set<VulkanReplayHandle*>();
  return *handles;
}

const char* kTeardownInvalidatedReason =
    "Vulkan replay handle was invalidated by vulkanSuspend()/device-loss "
    "recovery: the logical device it was recorded on no longer exists. The "
    "owning plan must be rebuilt (clear the plan cache and recompile).";

thread_local bool tlsEagerSingleUseCapture = false;

struct CachedTimestampCaps {
  bool supported = false;
  float timestampPeriodNs = 0.0f;
};

struct TimestampCapsCache {
  std::mutex mutex;
  std::unordered_map<uint64_t, CachedTimestampCaps> byKey;
};

TimestampCapsCache& timestampCapsCache() {
  static auto* cache = new TimestampCapsCache();
  return *cache;
}

CachedTimestampCaps queryTimestampCapsCached(VkPhysicalDevice phys, uint32_t queueFamily) {
  const uint64_t key =
      (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(phys)) * 11400714819323198485ull) ^
      static_cast<uint64_t>(queueFamily);
  auto& cache = timestampCapsCache();
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.byKey.find(key);
    if (it != cache.byKey.end()) return it->second;
  }
  CachedTimestampCaps caps;
  VkPhysicalDeviceProperties props = {};
  vkGetPhysicalDeviceProperties(phys, &props);
  uint32_t qfCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
  std::vector<VkQueueFamilyProperties> qfProps(qfCount);
  if (qfCount > 0) vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfProps.data());
  caps.supported =
      props.limits.timestampPeriod > 0.0f &&
      queueFamily < qfCount &&
      qfProps[queueFamily].timestampValidBits > 0;
  caps.timestampPeriodNs = props.limits.timestampPeriod;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.byKey[key] = caps;
  }
  return caps;
}

}  // namespace

void vulkanSetEagerCaptureHint(bool active) {
  tlsEagerSingleUseCapture = active;
}

bool vulkanIsEagerCaptureHint() {
  return tlsEagerSingleUseCapture;
}

extern void vulkanEagerFlushAllBatches();
extern void vulkanEagerDrainHandlePool();
extern int vulkanEagerPooledHandleCount();

int VulkanReplayHandle::liveHandleCount() {
  std::lock_guard<std::recursive_mutex> guard(liveHandlesMutex());
  const int total = static_cast<int>(liveHandles().size());
  const int pooled = vulkanEagerPooledHandleCount();
  return total > pooled ? (total - pooled) : 0;
}

int VulkanReplayHandle::invalidateAllForDeviceTeardown() {
  // Flush any open fused eager batches and release idle pooled eager handles
  // first so they don't keep devices/pools alive across teardown.
  vulkanEagerFlushAllBatches();
  vulkanEagerDrainHandlePool();
  // Backend teardown: the replay-idle waits below (counted by the stream's
  // waitPending/waitSubmission) are teardown-attributed host waits, whoever
  // calls this (vulkanSuspend also holds its own scope; scopes nest).
  VulkanTeardownWaitScope teardownScope;
  int invalidated = 0;
  {
    std::lock_guard<std::recursive_mutex> guard(liveHandlesMutex());
    // Snapshot: releasing a recorder may destroy (and unregister) handles.
    // Retirement handles (see retireInFlight) are live handles too, so their
    // command pools, workspaces and recorders are released here as well.
    std::vector<VulkanReplayHandle*> snapshot(liveHandles().begin(), liveHandles().end());
    for (auto* handle : snapshot) {
      if (liveHandles().find(handle) == liveHandles().end()) continue;
      if (handle->invalidatedByTeardown_) continue;
      if (handle->device_ != VK_NULL_HANDLE) {
        const VkResult idle = handle->waitForReplayIdle();
        // The wait collects the replay's stream, and the stream's completion or
        // device-loss discard (VulkanExecutionStream::collectCompleted ->
        // discardAndDestroy) runs the cleanup callbacks that own retirement
        // handles. A retirement handle's replay is on that stream, so the wait
        // can destroy this very handle. Its destructor unregistered it and
        // released its device objects; it must not be touched again.
        if (liveHandles().find(handle) == liveHandles().end()) continue;
        if (idle != VK_SUCCESS) {
          // The caller drained every queue first, so a replay that still did
          // not complete belongs to a lost device: it can never complete and
          // the stream discards it. Drop the tracking so the release below
          // proceeds.
          handle->forgetRetiredReplay();
        }
      }
      handle->freeHostPointers();
      handle->releaseWorkspace();
      handle->cleanup();
      handle->invalidatedByTeardown_ = true;
      handle->deviceLost_ = false;
      handle->state_ = ReplayState::ERRORED;
      handle->lastReplayFailureReason_ = kTeardownInvalidatedReason;
      ++invalidated;
    }
  }
  // Pins deferred by handles destroyed with a replay in flight: the queues
  // were drained, so their submissions retired and the pins drop now, while
  // the caches (and their devices) still exist. Outside the live-handle lock:
  // the stream query may run retirement callbacks that destroy handles.
  VulkanPipelineCache::pollDeferredPinReleasesForDevice(-1);
  return invalidated;
}

// ── Constructor / Destructor ─────────────────────────────────────────────────

VulkanReplayHandle::VulkanReplayHandle(int deviceId)
    : state_(ReplayState::EMPTY),
      deviceId_(deviceId) {
  std::lock_guard<std::recursive_mutex> guard(liveHandlesMutex());
  liveHandles().insert(this);
}

VulkanReplayHandle::~VulkanReplayHandle() {
  // Any host wait below is a teardown wait (teardownHostWaits= in plan stats);
  // the contract is that there are none.
  VulkanTeardownWaitScope teardownScope;
  // Hold liveHandlesMutex() across unregistration and cleanup() so
  // invalidateAllForDeviceTeardown() (which uses the same recursive mutex and
  // lock order) cannot return and let VulkanDeviceContext::destroy() call
  // vkDestroyDevice() while this destructor is still destroying cmdPool_.
  std::lock_guard<std::recursive_mutex> guard(liveHandlesMutex());
  liveHandles().erase(this);
  // Replay is enqueue-only: the command buffer, workspace, host buffers and
  // recorder descriptors may still be read by the last submitted replay.
  // Never wait for it here: an in-flight replay hands everything over to
  // stream-ordered release (retireInFlight).
  if (device_ != VK_NULL_HANDLE && !isReplayComplete() && retireInFlight()) return;
  // The last replay retired (or its stream is gone, which synchronized or
  // discarded it), so none of the waits below blocks.
  freeHostPointers();
  releaseWorkspace();
  cleanup();
  if (device_ != VK_NULL_HANDLE) {
    // cleanup() could not prove the replay retired (lost device). Its pins
    // still go through stream-ordered release -- never dropped unreleased --
    // so the pipelines become evictable once the stream retires the entry.
    sd_printf("VulkanReplayHandle: destroy-time cleanup could not prove the last replay "
              "retired (device=%d); deferring its pipeline pins\n", deviceId_);
    VulkanPipelineCache::deferPinRelease(pins_, lastReplayStream_, lastReplayStreamId_,
                                         lastReplaySequence_);
    VulkanPipelineCache::deferPinRelease(previousPins_, lastReplayStream_,
                                         lastReplayStreamId_, lastReplaySequence_);
  }
}

bool VulkanReplayHandle::retireInFlight() {
  auto* stream = VulkanExecutionStream::fromOpaque(lastReplayStream_, false);
  if (stream == nullptr || stream->uniqueId() != lastReplayStreamId_) return false;

  // Residency pins: the pipeline cache's deferred-retire list, keyed on the
  // replay's stream sequence and polled at the next acquire / replay submit /
  // suspend / backend teardown on the device. Both sets: previousPins_ is
  // non-empty only inside a capture and is covered by the same sequence.
  VulkanPipelineCache::deferPinRelease(pins_, lastReplayStream_, lastReplayStreamId_,
                                       lastReplaySequence_);
  VulkanPipelineCache::deferPinRelease(previousPins_, lastReplayStream_,
                                       lastReplayStreamId_, lastReplaySequence_);

  // Device objects: moved to a retirement handle (registered as a live handle,
  // so backend teardown still releases them on the live device) that the
  // stream destroys from its completion -- or device-loss discard -- path,
  // exactly like the eager executor's per-op handles.
  auto retired = std::make_shared<VulkanReplayHandle>(deviceId_);
  retired->state_ = state_;
  retired->deviceContext_ = deviceContext_;
  retired->instance_ = instance_;
  retired->physicalDevice_ = physicalDevice_;
  retired->device_ = device_;
  retired->computeQueueFamily_ = computeQueueFamily_;
  retired->cmdPool_ = cmdPool_;
  retired->cmdBuffer_ = cmdBuffer_;
  retired->timestampQueryPool_ = timestampQueryPool_;
  retired->timestampQueryCapacity_ = timestampQueryCapacity_;
  retired->timestampPeriodNs_ = timestampPeriodNs_;
  retired->lastReplayStream_ = lastReplayStream_;
  retired->lastReplayStreamId_ = lastReplayStreamId_;
  retired->lastReplaySequence_ = lastReplaySequence_;
  retired->workspaceBuffer_ = workspaceBuffer_;
  retired->workspaceMemory_ = workspaceMemory_;
  retired->workspaceSize_ = workspaceSize_;
  retired->hostBuffers_ = std::move(hostBuffers_);
  retired->hostMemoryAllocations_ = std::move(hostMemoryAllocations_);
  retired->captureWorkspacePtr_ = captureWorkspacePtr_;
  retired->captureWorkspaceBytes_ = captureWorkspaceBytes_;
  retired->workspaceIsExternal_ = workspaceIsExternal_;
  retired->capturedHostPtrs_ = std::move(capturedHostPtrs_);
  retired->deviceName_ = deviceName_;
  retired->apiVersion_ = apiVersion_;
  retired->initialized_ = initialized_;
  retired->umaDetected_ = umaDetected_;
  retired->deviceLost_ = deviceLost_;
  retired->pipelineCache_ = pipelineCache_;
  retired->recorder_ = std::move(recorder_);
  if (retired->recorder_) retired->recorder_->rebindHandle(retired.get());

  // This handle owns nothing any more.
  hostBuffers_.clear();
  hostMemoryAllocations_.clear();
  capturedHostPtrs_.clear();
  cmdPool_ = VK_NULL_HANDLE;
  cmdBuffer_ = VK_NULL_HANDLE;
  timestampQueryPool_ = VK_NULL_HANDLE;
  timestampQueryCapacity_ = 0;
  timestampProfilingActive_ = false;
  timestampEntries_.clear();
  workspaceBuffer_ = VK_NULL_HANDLE;
  workspaceMemory_ = VK_NULL_HANDLE;
  workspaceSize_ = 0;
  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
  pipelineCache_ = nullptr;
  deviceContext_ = nullptr;
  device_ = VK_NULL_HANDLE;
  initialized_ = false;
  forgetRetiredReplay();

  // The callback runs under the stream's lock once the replay's entry (or a
  // later one) retired: forget the tracking first so the retirement handle's
  // destructor releases without querying that stream.
  std::function<void()> release = [retiredHandle = std::move(retired)]() mutable {
    retiredHandle->forgetRetiredReplay();
    retiredHandle.reset();
  };
  if (!stream->releaseAfterQueuedWork(release)) {
    // Nothing queued any more: the replay retired after the check above.
    release();
  }
  return true;
}

// ── Vulkan Initialization ────────────────────────────────────────────────────

bool VulkanReplayHandle::initVulkan() {
  if (initialized_) return true;

  auto& devMgr = VulkanDeviceManager::getInstance();
  if (!devMgr.initialize()) {
    sd_printf("VulkanReplayHandle: VulkanDeviceManager::initialize() failed — no Vulkan devices available\n", 0);
    return false;
  }

  deviceContext_ = VulkanDeviceContext::getContext(deviceId_);
  if (deviceContext_ == nullptr || deviceContext_->isLost()) {
    sd_printf("VulkanReplayHandle: no usable VulkanDeviceContext for device %d\n", deviceId_);
    deviceContext_ = nullptr;
    return false;
  }

  // Borrow the exact logical device whose enabled capabilities are reported by
  // VulkanDeviceCaps. Replay state must never create a parallel feature-less
  // VkDevice and then infer support from the physical device.
  instance_ = devMgr.getInstance_();
  physicalDevice_ = deviceContext_->physicalDevice();
  device_ = deviceContext_->device();
  computeQueueFamily_ = deviceContext_->caps().computeQueueFamily;

  const VulkanDeviceInfo* devInfo = devMgr.getDeviceInfo(deviceId_);
  deviceName_ = devInfo ? devInfo->name : "unknown";
  apiVersion_ = deviceContext_->caps().apiVersion;

  DSP_DIAG(BACKEND,
           "VulkanReplayHandle: borrowing device %s (index %d), fp16=%s storage16=%s fp64=%s subgroup=%u",
           deviceName_.c_str(), deviceId_,
           deviceContext_->caps().fp16 ? "yes" : "no",
           deviceContext_->caps().storage16 ? "yes" : "no",
           deviceContext_->caps().fp64 ? "yes" : "no",
           deviceContext_->caps().subgroupSize);

  VkResult result = VK_SUCCESS;

  // --- Create command pool with reset capability ---
  VkCommandPoolCreateInfo poolInfo = {};
  poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.queueFamilyIndex = computeQueueFamily_;
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

  result = vkCreateCommandPool(device_, &poolInfo, nullptr, &cmdPool_);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: vkCreateCommandPool failed (result=%d)\n", static_cast<int>(result));
    cleanup();
    return false;
  }

  // --- Allocate a single primary command buffer ---
  VkCommandBufferAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocInfo.commandPool = cmdPool_;
  allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocInfo.commandBufferCount = 1;

  result = vkAllocateCommandBuffers(device_, &allocInfo, &cmdBuffer_);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: vkAllocateCommandBuffers failed (result=%d)\n", static_cast<int>(result));
    cleanup();
    return false;
  }

  // Replay completion is tracked by the execution stream entry that carries
  // each submission (VulkanExecutionStream), not by a handle-private fence.
  lastReplayStream_ = nullptr;
  lastReplayStreamId_ = 0;
  lastReplaySequence_ = 0;

  detectUMA();

  // Bind the device-wide pipeline cache so each op signature is compiled once
  // per logical device, not once per handle (eager creates a handle per call).
  pipelineCache_ = deviceContext_->shaderPipelineCache();
  if (pipelineCache_ == nullptr) {
    sd_printf("VulkanReplayHandle: device %d has no shader pipeline cache\n", deviceId_);
    cleanup();
    return false;
  }
  DSP_DIAG(BACKEND, "VulkanReplayHandle: bound device-wide VulkanPipelineCache");

  initialized_ = true;
  return true;
}

uint32_t VulkanReplayHandle::findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
  VkPhysicalDeviceMemoryProperties memProps;
  vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);

  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if ((typeFilter & (1u << i)) &&
        (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
      return i;
    }
  }
  return UINT32_MAX;
}

void VulkanReplayHandle::detectUMA() {
  // Classified once per device by VulkanDeviceContext::initialize()
  // (vulkanDeviceIsUma); eager execution creates a handle per op call, so
  // neither the query nor the report below may run per handle.
  umaDetected_ = deviceContext_->caps().uma;
  if (!deviceContext_->claimMemoryModelReport()) return;

  // Canonical log line checked by the build-verification grep, once per device:
  //   "VulkanReplayHandle: UMA detected=true"  -- mobile/integrated GPU
  //   "VulkanReplayHandle: UMA detected=false" -- discrete dGPU (staging path)
  sd_printf("VulkanReplayHandle: UMA detected=%s\n", umaDetected_ ? "true" : "false");
  if (umaDetected_) {
    sd_printf("VulkanReplayHandle: device %d (%s): host-visible device-local memory available - zero-copy workspace path enabled\n",
              deviceId_, deviceName_.c_str());
  } else {
    sd_printf("VulkanReplayHandle: device %d (%s): discrete GPU memory model - staging buffers required for workspace\n",
              deviceId_, deviceName_.c_str());
  }
}

// ── Capture Lifecycle ────────────────────────────────────────────────────────

bool VulkanReplayHandle::beginCapture(void* /*stream*/) {
  if (invalidatedByTeardown_) {
    lastReplayFailureReason_ = kTeardownInvalidatedReason;
    state_ = ReplayState::ERRORED;
    return false;
  }
  // Lazy initialization on first capture
  lastReplayFailureReason_.clear();
  if (!initialized_ && !initVulkan()) {
    lastReplayFailureReason_ =
        "Vulkan replay handle initialization failed for device " +
        std::to_string(deviceId_);
    state_ = ReplayState::ERRORED;
    return false;
  }

  // A pending command buffer must not be reset: wait for the in-flight
  // replay (a buffer-reuse hazard, one of the host's legitimate wait points).
  VkResult result = waitForReplayIdle();
  if (result != VK_SUCCESS) {
    lastReplayFailureReason_ = "in-flight replay did not complete before re-capture (result=" +
                               std::to_string(static_cast<int>(result)) + ")";
    state_ = ReplayState::ERRORED;
    return false;
  }

  // Reset the command buffer for fresh recording
  result = vkResetCommandBuffer(cmdBuffer_, 0);
  if (result != VK_SUCCESS) {
    lastReplayFailureReason_ = "vkResetCommandBuffer failed (result=" +
                               std::to_string(static_cast<int>(result)) + ")";
    state_ = ReplayState::ERRORED;
    return false;
  }
  // The previous recording is idle and reset, so its pins no longer protect
  // anything executable. Keep them until endCapture() all the same: the new
  // recording usually re-acquires the same pipelines, and dropping the pins
  // now would let the residency LRU evict them in between.
  previousPins_ = std::move(pins_);

  // Begin recording with SIMULTANEOUS_USE_BIT so the same buffer can be
  // submitted multiple times without re-recording
  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

  result = vkBeginCommandBuffer(cmdBuffer_, &beginInfo);
  if (result != VK_SUCCESS) {
    lastReplayFailureReason_ = "vkBeginCommandBuffer failed (result=" +
                               std::to_string(static_cast<int>(result)) + ")";
    state_ = ReplayState::ERRORED;
    return false;
  }

  numDispatches_ = 0;
  numBarriers_ = 0;
  numBufferCopies_ = 0;
  ++captureEpoch_;

  timestampEntries_.clear();
  nextDispatchLabel_.clear();
  timestampReportedForCapture_ = false;
  timestampProfilingActive_ = false;
  if (!tlsEagerSingleUseCapture && DSP_DIAG_ENABLED(TIMING) &&
      physicalDevice_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
    if (timestampQueryPool_ == VK_NULL_HANDLE) {
      const CachedTimestampCaps tsCaps = queryTimestampCapsCached(physicalDevice_, computeQueueFamily_);
      if (tsCaps.supported) {
        constexpr uint32_t kMaxTimestampQueries = 4096;
        VkQueryPoolCreateInfo qpInfo = {};
        qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpInfo.queryCount = kMaxTimestampQueries;
        if (vkCreateQueryPool(device_, &qpInfo, nullptr, &timestampQueryPool_) == VK_SUCCESS) {
          timestampQueryCapacity_ = kMaxTimestampQueries;
          timestampPeriodNs_ = tsCaps.timestampPeriodNs;
        }
      }
    }
    if (timestampQueryPool_ != VK_NULL_HANDLE && timestampQueryCapacity_ > 0) {
      vkCmdResetQueryPool(cmdBuffer_, timestampQueryPool_, 0, timestampQueryCapacity_);
      timestampProfilingActive_ = true;
    }
  }

  // Leading dependency: replays are batched with transfers and other segments
  // on one queue without host waits in between, so this buffer's dispatches
  // must order after earlier compute and transfer writes (and earlier reads of
  // buffers it overwrites) the way kernels on one CUDA stream do. Host writes
  // made before the submission are covered by vkQueueSubmit itself.
  VkMemoryBarrier leading = {};
  leading.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  leading.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                          VK_ACCESS_HOST_WRITE_BIT;
  leading.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_HOST_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &leading, 0, nullptr,
                       0, nullptr);
  numBarriers_++;

  captureStartTimeMs_ = nowMs();
  state_ = ReplayState::CAPTURING;
  return true;
}

bool VulkanReplayHandle::endCapture(void* /*stream*/) {
  if (state_ != ReplayState::CAPTURING) {
    lastReplayFailureReason_ =
        "endCapture called but state is not CAPTURING (state=" +
        std::to_string(static_cast<int>(state_)) + ")";
    return false;
  }

  // Every pipeline the new recording references is pinned in pins_; the
  // previous recording's pins (reset buffer) can go now.
  previousPins_.releaseAll();

  // Trailing dependency: publish this buffer's compute writes to whatever the
  // queue runs next (transfers, other segments, the sampler) and to host reads
  // of mapped memory after the step's single completion wait.
  VkMemoryBarrier trailing = {};
  trailing.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  trailing.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  trailing.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmdBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &trailing, 0, nullptr, 0, nullptr);
  numBarriers_++;

  VkResult result = vkEndCommandBuffer(cmdBuffer_);
  if (result != VK_SUCCESS) {
    lastReplayFailureReason_ = "vkEndCommandBuffer failed (result=" +
                               std::to_string(static_cast<int>(result)) + ")";
    state_ = ReplayState::ERRORED;
    return false;
  }

  captureTimeMs_ = nowMs() - captureStartTimeMs_;
  state_ = ReplayState::CAPTURED;

  // Emit structured GRAPH_REPLAY diagnostic event with Vulkan capture stats.
  // The message format is intentionally parseable (vulkan_backend key=value pairs)
  // so generateJsonReport() can extract and surface them in the "vulkan" JSON block.
  DSP_DIAG(GRAPH_REPLAY,
      "vulkan_backend CAPTURE_DONE device=\"%s\" api_version=0x%08x"
      " dispatches=%d barriers=%d capture_ms=%.3f workspace_bytes=%zu uma=%d fp16=%d",
      deviceName_.c_str(), apiVersion_,
      numDispatches_, numBarriers_, captureTimeMs_,
      workspaceSize_, umaDetected_ ? 1 : 0, isFp16Supported() ? 1 : 0);

  return true;
}

bool VulkanReplayHandle::finalize() {
  if (state_ != ReplayState::CAPTURED) {
    lastReplayFailureReason_ =
        "finalize called but state is not CAPTURED (state=" +
        std::to_string(static_cast<int>(state_)) + ")";
    return false;
  }

  // For Vulkan, the command buffer is already resubmittable after
  // vkEndCommandBuffer. No additional instantiation step is needed
  // (unlike CUDA which requires cudaGraphInstantiate). This method
  // exists to satisfy the GraphReplayHandle lifecycle contract.
  state_ = ReplayState::READY;

  // Tier-2 pipeline binaries (ADR 0115) are written when each pipeline is
  // compiled, so a killed process (mobile) has already persisted them.
  return true;
}

// ── Replay ───────────────────────────────────────────────────────────────────

bool VulkanReplayHandle::replay(void* stream) {
  if (invalidatedByTeardown_) {
    lastReplayFailureReason_ = kTeardownInvalidatedReason;
    state_ = ReplayState::ERRORED;
    return false;
  }
  if (state_ != ReplayState::READY) {
    lastReplayFailureReason_ =
        std::string("replay called but state is not READY (state=") +
        std::to_string(static_cast<int>(state_)) + ")";
    sd_printf("VulkanReplayHandle: replay called but state is not READY (state=%d)\n",
              static_cast<int>(state_));
    return false;
  }

  double replayStart = nowMs();

  if (deviceContext_ == nullptr || deviceContext_->isLost()) {
    lastReplayFailureReason_ =
        deviceContext_ == nullptr
            ? std::string("deviceContext_ is null")
            : std::string("VK_ERROR_DEVICE_LOST: device context is lost (commonly a "
                          "shader access to a destroyed/stale buffer binding in an "
                          "earlier submission)");
    state_ = ReplayState::ERRORED;
    return false;
  }

  // CUDA cudaGraphLaunch semantics: enqueue on the caller's in-order stream
  // and return. The stream entry (a fence, or the device's deferred step
  // batch) proves completion; the host waits only where it consumes results,
  // reuses this command buffer (beginCapture) or destroys it (cleanup).
  // SIMULTANEOUS_USE lets a re-submission be ordered by the queue instead of
  // by a host wait on the previous one.
  VulkanExecutionStream* executionStream =
      stream != nullptr ? VulkanExecutionStream::fromOpaque(stream, false) : nullptr;
  if (executionStream == nullptr || executionStream->deviceId() != deviceId_) {
    // Legacy stream-less callers: every stream of this device submits to the
    // same canonical queue, so the device's current stream keeps queue order.
    executionStream = VulkanExecutionStream::currentOrDefault(deviceId_);
  }
  if (executionStream == nullptr) {
    lastReplayFailureReason_ = "no Vulkan execution stream for device " +
                               std::to_string(deviceId_);
    state_ = ReplayState::ERRORED;
    return false;
  }

  if (timestampProfilingActive_ && !timestampReportedForCapture_ && replayCount_ >= 8 &&
      !timestampEntries_.empty() && isReplayComplete()) {
    reportTimestampProfile();
  }

  const uint64_t sequence = executionStream->submitExternal(
      cmdBuffer_, recorder_ != nullptr ? recorder_->replaySuccessCallback() : std::function<void()>{});
  if (sequence == 0) {
    lastReplayFailureReason_ =
        std::string("vkQueueSubmit failed") +
        (deviceContext_->isLost()
             ? " (VK_ERROR_DEVICE_LOST: GPU device lost; commonly a shader access "
               "to a destroyed/stale buffer binding)"
             : "");
    sd_printf("VulkanReplayHandle: replay submission failed (device=%d lost=%d)\n",
              deviceId_, deviceContext_->isLost() ? 1 : 0);
    state_ = ReplayState::ERRORED;
    return false;
  }
  lastReplayStream_ = executionStream;
  lastReplayStreamId_ = executionStream->uniqueId();
  lastReplaySequence_ = sequence;
  replaySubmitCount_++;
  // Submit-time release point for pins deferred by handles destroyed with a
  // replay in flight (non-blocking; one atomic load when none are pending).
  if (pipelineCache_ != nullptr) pipelineCache_->pollDeferredPinReleases();
  deviceContext_->noteReplayBarriers(static_cast<uint64_t>(numBarriers_));
  lastReplayFailureReason_.clear();

  // Host-side enqueue time (the cudaGraphLaunch analog); device time is
  // observed at the step's single completion wait.
  lastReplayTimeMs_ = nowMs() - replayStart;
  replayCount_++;
  VulkanPipelineCache::recordKernelLaunches(
      static_cast<uint64_t>(numDispatches_));

  // Emit structured GRAPH_REPLAY diagnostic event with Vulkan replay stats.
  DSP_DIAG(GRAPH_REPLAY,
      "vulkan_backend REPLAY_DONE device=\"%s\" replay_count=%d"
      " replay_ms=%.3f dispatches=%d barriers=%d enqueue_only=1 sequence=%llu",
      deviceName_.c_str(), replayCount_,
      lastReplayTimeMs_, numDispatches_, numBarriers_,
      static_cast<unsigned long long>(sequence));

  return true;
}

VkResult VulkanReplayHandle::waitForReplayIdle() const {
  if (lastReplaySequence_ == 0 || lastReplayStream_ == nullptr) return VK_SUCCESS;
  auto* stream = VulkanExecutionStream::fromOpaque(lastReplayStream_, false);
  // A destroyed stream synchronized everything it carried before going away.
  if (stream == nullptr || stream->uniqueId() != lastReplayStreamId_) return VK_SUCCESS;
  if (stream->isComplete(lastReplaySequence_)) return VK_SUCCESS;
  replayHostWaitCount_++;
  if (stream->waitThrough(lastReplaySequence_)) {
    if (timestampProfilingActive_ && !timestampReportedForCapture_ && replayCount_ >= 1 &&
        !timestampEntries_.empty()) {
      reportTimestampProfile();
    }
    return VK_SUCCESS;
  }
  return deviceContext_ != nullptr && deviceContext_->isLost()
             ? VK_ERROR_DEVICE_LOST
             : VK_ERROR_UNKNOWN;
}

bool VulkanReplayHandle::isReplayComplete() const {
  if (lastReplaySequence_ == 0 || lastReplayStream_ == nullptr) return true;
  auto* stream = VulkanExecutionStream::fromOpaque(lastReplayStream_, false);
  if (stream == nullptr || stream->uniqueId() != lastReplayStreamId_) return true;
  return stream->isComplete(lastReplaySequence_);
}

// ── Compute Dispatch Recording ───────────────────────────────────────────────

void VulkanReplayHandle::recordDispatch(VkPipeline pipeline, VkPipelineLayout layout,
                                         VkDescriptorSet descriptorSet,
                                         uint32_t groupCountX, uint32_t groupCountY,
                                         uint32_t groupCountZ,
                                         const void* pushConstants,
                                         uint32_t pushConstantBytes) {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordDispatch called outside of capture\n", 0);
    return;
  }

  vkCmdBindPipeline(cmdBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmdBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                          0, 1, &descriptorSet, 0, nullptr);
  // Per-dispatch kernel arguments: the values are copied into the command
  // buffer now, so every replay of it re-issues them (CUDA-graph semantics).
  if (pushConstants != nullptr && pushConstantBytes != 0) {
    vkCmdPushConstants(cmdBuffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       pushConstantBytes, pushConstants);
  }
  const bool writeTs = timestampProfilingActive_ && timestampQueryPool_ != VK_NULL_HANDLE &&
                       (timestampEntries_.size() + 1) * 2 <= timestampQueryCapacity_;
  const uint32_t tsBase = static_cast<uint32_t>(timestampEntries_.size() * 2);
  if (writeTs) {
    vkCmdWriteTimestamp(cmdBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestampQueryPool_, tsBase);
  }
  vkCmdDispatch(cmdBuffer_, groupCountX, groupCountY, groupCountZ);
  if (writeTs) {
    vkCmdWriteTimestamp(cmdBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestampQueryPool_, tsBase + 1);
    timestampEntries_.push_back(
        {nextDispatchLabel_.empty() ? std::string("dispatch") : nextDispatchLabel_, groupCountX, groupCountY,
         groupCountZ});
  }
  nextDispatchLabel_.clear();

  numDispatches_++;
}

bool VulkanReplayHandle::recordDispatch(const std::string& opName,
                                         const std::string& mlirModuleStr,
                                         VkDescriptorSet descriptorSet,
                                         uint32_t groupCountX,
                                         uint32_t groupCountY,
                                         uint32_t groupCountZ,
                                         const GraphCompilationPolicy& compilationPolicy) {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordDispatch(MLIR) called outside of capture for op '%s'\n",
              opName.c_str());
    return false;
  }

  // Obtain (or compile+cache) the pinned pipeline and its layout together.
  VulkanResolvedPipeline resolved;
  if (!acquirePipeline(opName, mlirModuleStr, compilationPolicy,
                       /*pushConstantBytes=*/0, resolved)) {
    const std::string& cause = VulkanPipelineCache::lastCompileFailureReason();
    sd_printf("VulkanReplayHandle: pipeline compilation failed for op '%s': %s\n",
              opName.c_str(), cause.empty() ? "no diagnostic" : cause.c_str());
    return false;
  }

  // Bind the compute pipeline, then bind the caller-supplied descriptor set
  // using the layout created with it. vkCmdBindDescriptorSets requires the
  // same VkPipelineLayout that was used at pipeline creation.
  vkCmdBindPipeline(cmdBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, resolved.pipeline);

  if (descriptorSet != VK_NULL_HANDLE) {
    vkCmdBindDescriptorSets(cmdBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, resolved.layout,
                            0, 1, &descriptorSet, 0, nullptr);
  }

  vkCmdDispatch(cmdBuffer_, groupCountX, groupCountY, groupCountZ);
  numDispatches_++;
  return true;
}

bool VulkanReplayHandle::acquirePipeline(const std::string& opName,
                                         const std::string& mlirModuleStr,
                                         const GraphCompilationPolicy& compilationPolicy,
                                         uint32_t pushConstantBytes,
                                         VulkanResolvedPipeline& out) {
  out = VulkanResolvedPipeline{};
  // Pins belong to the recording in progress: a pipeline acquired outside a
  // capture could not be recorded (recordDispatch refuses), and its pin would
  // be attributed to the wrong command-buffer generation.
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: acquirePipeline called outside of capture for op '%s'\n",
              opName.c_str());
    return false;
  }
  if (pipelineCache_ == nullptr) {
    sd_printf("VulkanReplayHandle: pipelineCache_ is null — was initVulkan() called?\n", 0);
    return false;
  }
  return pipelineCache_->acquire(opName, mlirModuleStr, device_, compilationPolicy,
                                 pushConstantBytes, pins_, out);
}

void VulkanReplayHandle::recordComputeBarrier() {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordComputeBarrier called outside of capture\n", 0);
    return;
  }

  // Full memory barrier between dispatches: compute shader writes -> later compute shader reads and writes.
  // This is the compute equivalent of a global memory fence between dispatches. A later dispatch that writes what an
  // earlier one wrote (an output filled and then accumulated into, a buffer reused) needs the earlier writes visible
  // to its writes as well, or they may land after its own.
  VkMemoryBarrier barrier = {};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,  // src stage
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,  // dst stage
                       0,          // dependency flags
                       1, &barrier,  // memory barriers
                       0, nullptr,   // buffer barriers
                       0, nullptr);  // image barriers
  numBarriers_++;
}

void VulkanReplayHandle::recordHazardBarrier(const VkBuffer* buffers,
                                             uint32_t bufferCount,
                                             bool memoryDependency) {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordHazardBarrier called outside of capture\n", 0);
    return;
  }
  // CUDA orders kernels on a stream implicitly; Vulkan dispatches in one
  // command buffer need an explicit dependency only where a later dispatch
  // touches a buffer an earlier one wrote (RAW/WAW: memory dependency on the
  // written buffers) or overwrites one an earlier one read (WAR: execution
  // dependency only, no cache operation is needed).
  if (!memoryDependency || buffers == nullptr || bufferCount == 0) {
    vkCmdPipelineBarrier(cmdBuffer_,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 0, nullptr);
    numBarriers_++;
    return;
  }
  std::vector<VkBufferMemoryBarrier> barriers(bufferCount);
  for (uint32_t i = 0; i < bufferCount; ++i) {
    VkBufferMemoryBarrier& barrier = barriers[i];
    barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffers[i];
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
  }
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 0, nullptr,
                       bufferCount, barriers.data(),
                       0, nullptr);
  numBarriers_++;
}

bool VulkanReplayHandle::recordBufferCopy(VkBuffer src, VkBuffer dst, VkDeviceSize bytes) {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordBufferCopy called outside of capture\n", 0);
    return false;
  }
  if (src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE || bytes == 0) {
    sd_printf("VulkanReplayHandle: recordBufferCopy called with an empty copy\n", 0);
    return false;
  }

  // Pre-order: compute/transfer writes made available so far must be visible
  // to this copy's transfer-stage reads (a compute RAW barrier shared with
  // dispatches stops at COMPUTE_SHADER and never scheduled TRANSFER).
  VkMemoryBarrier copySourceOrder = {};
  copySourceOrder.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  copySourceOrder.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  copySourceOrder.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &copySourceOrder, 0, nullptr,
                       0, nullptr);
  numBarriers_++;

  VkBufferCopy region = {};
  region.srcOffset = 0;
  region.dstOffset = 0;
  region.size = bytes;
  vkCmdCopyBuffer(cmdBuffer_, src, dst, 1, &region);
  numDispatches_++;
  numBufferCopies_++;

  // Post-order: the copy's writes must be visible to the compute dispatches
  // and transfers that follow inside this command buffer (the exiting
  // shader-stage hazard barriers never cover a TRANSFER-stage source).
  VkMemoryBarrier copyResultOrder = {};
  copyResultOrder.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  copyResultOrder.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  copyResultOrder.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                       1, &copyResultOrder, 0, nullptr, 0, nullptr);
  numBarriers_++;
  return true;
}

bool VulkanReplayHandle::recordBufferCopyRegions(const VkBuffer* srcs, const VkDeviceSize* srcOffsets,
                                                 const VkDeviceSize* dstOffsets, const VkDeviceSize* sizes,
                                                 size_t count, VkBuffer dst) {
  if (state_ != ReplayState::CAPTURING) {
    sd_printf("VulkanReplayHandle: recordBufferCopyRegions called outside of capture\n", 0);
    return false;
  }
  if (dst == VK_NULL_HANDLE || srcs == nullptr || srcOffsets == nullptr || dstOffsets == nullptr ||
      sizes == nullptr || count == 0) {
    sd_printf("VulkanReplayHandle: recordBufferCopyRegions called with an empty copy batch\n", 0);
    return false;
  }
  for (size_t i = 0; i < count; ++i) {
    if (srcs[i] == VK_NULL_HANDLE || sizes[i] == 0) {
      sd_printf("VulkanReplayHandle: recordBufferCopyRegions called with an invalid region\n", 0);
      return false;
    }
  }

  VkMemoryBarrier copySourceOrder = {};
  copySourceOrder.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  copySourceOrder.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  copySourceOrder.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &copySourceOrder, 0, nullptr,
                       0, nullptr);
  numBarriers_++;

  for (size_t i = 0; i < count; ++i) {
    VkBufferCopy region = {};
    region.srcOffset = srcOffsets[i];
    region.dstOffset = dstOffsets[i];
    region.size = sizes[i];
    vkCmdCopyBuffer(cmdBuffer_, srcs[i], dst, 1, &region);
  }
  numDispatches_++;
  numBufferCopies_ += static_cast<int>(count);

  VkMemoryBarrier copyResultOrder = {};
  copyResultOrder.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  copyResultOrder.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  copyResultOrder.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmdBuffer_,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                       1, &copyResultOrder, 0, nullptr, 0, nullptr);
  numBarriers_++;
  return true;
}

// ── State & Statistics ───────────────────────────────────────────────────────

ReplayState VulkanReplayHandle::getState() const {
  return state_;
}

ReplayStatistics VulkanReplayHandle::getStatistics() const {
  ReplayStatistics stats;
  stats.numOperations = numDispatches_;
  stats.numMemoryOps = numBufferCopies_;
  stats.estimatedMemory = workspaceSize_;
  stats.captureTimeMs = captureTimeMs_;
  stats.lastReplayTimeMs = lastReplayTimeMs_;
  stats.replayCount = replayCount_;
  // Vulkan-specific fields (populated after initVulkan())
  stats.deviceName = deviceName_;
  stats.apiVersion = apiVersion_;
  stats.memoryBudgetBytes = workspaceSize_;  // allocated workspace size
  return stats;
}

// ── Workspace Management ─────────────────────────────────────────────────────

bool VulkanReplayHandle::allocateWorkspace(size_t bytes, int /*deviceId*/,
                                            void* /*registryPtr*/, int /*segIdx*/) {
  if (workspaceBuffer_ != VK_NULL_HANDLE) return true;  // Already allocated
  if (invalidatedByTeardown_) {
    lastReplayFailureReason_ = kTeardownInvalidatedReason;
    return false;
  }

  if (!initialized_ && !initVulkan()) return false;

  // Create a storage buffer for workspace
  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = bytes;
  bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkResult result = vkCreateBuffer(device_, &bufferInfo, nullptr, &workspaceBuffer_);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: vkCreateBuffer failed for workspace (result=%d)\n",
              static_cast<int>(result));
    return false;
  }

  // Query memory requirements
  VkMemoryRequirements memReqs;
  vkGetBufferMemoryRequirements(device_, workspaceBuffer_, &memReqs);

  uint32_t memType = UINT32_MAX;
  const char* strategyUsed = nullptr;

  // Try UMA path (HOST_VISIBLE | DEVICE_LOCAL) if available
  if (umaDetected_) {
    memType = findMemoryType(memReqs.memoryTypeBits,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType != UINT32_MAX) {
      strategyUsed = "UMA (host-visible device-local)";
    }
  }

  // Fall back to device-local only if UMA allocation failed or not available
  if (memType == UINT32_MAX) {
    memType = findMemoryType(memReqs.memoryTypeBits,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType != UINT32_MAX) {
      strategyUsed = "discrete GPU (device-local with staging)";
    }
  }

  if (memType == UINT32_MAX) {
    sd_printf("VulkanReplayHandle: no suitable memory type for workspace\n", 0);
    vkDestroyBuffer(device_, workspaceBuffer_, nullptr);
    workspaceBuffer_ = VK_NULL_HANDLE;
    return false;
  }

  VkMemoryAllocateInfo memAllocInfo = {};
  memAllocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  memAllocInfo.allocationSize = memReqs.size;
  memAllocInfo.memoryTypeIndex = memType;

  result = vkAllocateMemory(device_, &memAllocInfo, nullptr, &workspaceMemory_);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: vkAllocateMemory failed for workspace (result=%d)\n",
              static_cast<int>(result));
    vkDestroyBuffer(device_, workspaceBuffer_, nullptr);
    workspaceBuffer_ = VK_NULL_HANDLE;
    return false;
  }

  result = vkBindBufferMemory(device_, workspaceBuffer_, workspaceMemory_, 0);
  if (result != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: vkBindBufferMemory failed for workspace (result=%d)\n",
              static_cast<int>(result));
    vkFreeMemory(device_, workspaceMemory_, nullptr);
    vkDestroyBuffer(device_, workspaceBuffer_, nullptr);
    workspaceBuffer_ = VK_NULL_HANDLE;
    workspaceMemory_ = VK_NULL_HANDLE;
    return false;
  }

  workspaceSize_ = bytes;
  // Expose to base class for getWorkspacePtr() / getWorkspaceBytes()
  captureWorkspaceBytes_ = bytes;

  DSP_DIAG(MEMORY, "VulkanReplayHandle: allocated %zuMB workspace (%s)",
           bytes / (1024 * 1024), strategyUsed);
  return true;
}

void VulkanReplayHandle::releaseWorkspace(void* /*registryPtr*/, int /*segIdx*/) {
  if (device_ == VK_NULL_HANDLE) return;
  // Buffer-reuse hazard: the last enqueued replay may still read it.
  if (workspaceBuffer_ != VK_NULL_HANDLE && waitForReplayIdle() != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: releaseWorkspace replay wait failed; keeping workspace "
              "(device=%d)\n", deviceId_);
    state_ = ReplayState::ERRORED;
    return;
  }

  if (workspaceBuffer_ != VK_NULL_HANDLE) {
    vkDestroyBuffer(device_, workspaceBuffer_, nullptr);
    workspaceBuffer_ = VK_NULL_HANDLE;
  }
  if (workspaceMemory_ != VK_NULL_HANDLE) {
    vkFreeMemory(device_, workspaceMemory_, nullptr);
    workspaceMemory_ = VK_NULL_HANDLE;
  }
  workspaceSize_ = 0;
  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
}

void VulkanReplayHandle::freeHostPointers() {
  if (device_ == VK_NULL_HANDLE) return;
  if ((!hostBuffers_.empty() || !hostMemoryAllocations_.empty()) &&
      waitForReplayIdle() != VK_SUCCESS) {
    sd_printf("VulkanReplayHandle: freeHostPointers replay wait failed; keeping host buffers "
              "(device=%d)\n", deviceId_);
    state_ = ReplayState::ERRORED;
    return;
  }

  // Free host-visible staging buffers
  for (size_t i = 0; i < hostBuffers_.size(); ++i) {
    if (hostBuffers_[i] != VK_NULL_HANDLE) {
      vkDestroyBuffer(device_, hostBuffers_[i], nullptr);
    }
  }
  hostBuffers_.clear();

  for (size_t i = 0; i < hostMemoryAllocations_.size(); ++i) {
    if (hostMemoryAllocations_[i] != VK_NULL_HANDLE) {
      vkFreeMemory(device_, hostMemoryAllocations_[i], nullptr);
    }
  }
  hostMemoryAllocations_.clear();

  // Also free any raw host pointers tracked by the base class
  for (auto* ptr : capturedHostPtrs_) {
    if (ptr != nullptr) {
      free(ptr);
    }
  }
  capturedHostPtrs_.clear();
}

// ── Android Lifecycle Management ─────────────────────────────────────────────

void VulkanReplayHandle::suspend() {
  // On Android pause or device-lost events, invalidate command buffers and
  // release device-side state.  The Vulkan spec requires all outstanding
  // submissions to finish before destroying any device objects, so we wait
  // for idle first and then reset to EMPTY so the next beginCapture() will
  // reinitialize properly via initVulkan().
  if (!initialized_) return;

  // Drain any in-flight GPU work before tearing down command buffers.
  if (device_ != VK_NULL_HANDLE) {
    VkResult waitResult = waitForReplayIdle();
    if (waitResult != VK_SUCCESS) {
      sd_printf("VulkanReplayHandle: suspend replay wait failed "
                "(result=%d)\n",
                static_cast<int>(waitResult));
      state_ = ReplayState::ERRORED;
      return;
    }
  }

  // Invalidate the recorded command buffer — the recorded kernels reference
  // device addresses that may be invalid after a device-lost event.
  if (cmdBuffer_ != VK_NULL_HANDLE && cmdPool_ != VK_NULL_HANDLE &&
      device_ != VK_NULL_HANDLE) {
    vkResetCommandBuffer(cmdBuffer_, 0);
  }
  // The replay is idle and the buffer can never run again without a fresh
  // capture, so its pipelines become evictable -- as do those deferred by
  // handles destroyed with a replay in flight that has since retired.
  pins_.releaseAll();
  previousPins_.releaseAll();
  if (pipelineCache_ != nullptr) pipelineCache_->pollDeferredPinReleases();

  // Mark the handle as device-lost and return to EMPTY so callers know a
  // fresh capture is required after resume().
  deviceLost_ = true;
  state_ = ReplayState::EMPTY;

  DSP_DIAG(GRAPH_REPLAY, "VulkanReplayHandle: suspended (device=%d, deviceLost=true)", deviceId_);
}

void VulkanReplayHandle::resume() {
  // Called when the Android activity resumes after a pause/device-lost event.
  // We destroy and recreate all Vulkan objects so that the handle is ready for
  // a fresh beginCapture() -> endCapture() -> finalize() -> replay() cycle.
  // A handle released by backend teardown recorded bindings on a logical
  // device that no longer exists; only rebuilding its owning plan recovers.
  if (invalidatedByTeardown_) return;
  if (!deviceLost_ && initialized_) {
    // Device was not actually lost — nothing to do.
    return;
  }

  // Tear down existing (potentially invalid) Vulkan state and reinitialize.
  cleanup();

  deviceLost_ = false;
  state_ = ReplayState::EMPTY;

  // Eagerly reinitialize so callers can immediately start a new capture.
  // On failure we leave the handle in ERRORED so callers can detect the
  // condition via getState() == ERRORED and isDeviceLost() == false.
  if (!initVulkan()) {
    sd_printf("VulkanReplayHandle: resume failed to reinitialize Vulkan (device=%d)\n", deviceId_);
    state_ = ReplayState::ERRORED;
    return;
  }

  DSP_DIAG(GRAPH_REPLAY, "VulkanReplayHandle: resumed successfully (device=%d)", deviceId_);
}

bool VulkanReplayHandle::isDeviceLost() const {
  return deviceLost_;
}

// ── Cleanup ──────────────────────────────────────────────────────────────────

void VulkanReplayHandle::cleanup() {
  if (device_ != VK_NULL_HANDLE) {
    // The last replay's stream entry is the ownership proof for every object
    // below (the command buffer may still be executing on the queue).
    if (waitForReplayIdle() != VK_SUCCESS) {
      state_ = ReplayState::ERRORED;
      return;
    }
    if (timestampProfilingActive_ && !timestampReportedForCapture_ && replayCount_ >= 1 &&
        DSP_DIAG_ENABLED(TIMING)) {
      reportTimestampProfile();
    }
    lastReplayStream_ = nullptr;
    lastReplayStreamId_ = 0;
    lastReplaySequence_ = 0;

    // The recorded command buffer is idle and about to be freed with its
    // pool: its pipelines become evictable (destroyed now if retired).
    pins_.releaseAll();
    previousPins_.releaseAll();

    // The recorder owns descriptor pools and buffers created from this device.
    // Release it while the borrowed device is still available.
    recorder_.reset();

    // The pipeline cache is borrowed from the device context, which owns its
    // lifetime; other handles keep using its pipelines.
    pipelineCache_ = nullptr;

    // Destroy only replay-local objects. The logical device and queue are
    // borrowed from VulkanDeviceContext and remain valid for other handles.
    // Command buffer is freed implicitly when the pool is destroyed.
    // Guard against a torn-down VkDevice (e.g. concurrent SIGTERM shutdown).
    cmdBuffer_ = VK_NULL_HANDLE;
    const bool deviceAlive = (deviceContext_ != nullptr && deviceContext_->device() == device_);

    if (timestampQueryPool_ != VK_NULL_HANDLE) {
      if (deviceAlive) vkDestroyQueryPool(device_, timestampQueryPool_, nullptr);
      timestampQueryPool_ = VK_NULL_HANDLE;
      timestampQueryCapacity_ = 0;
    }
    timestampProfilingActive_ = false;
    timestampEntries_.clear();

    if (cmdPool_ != VK_NULL_HANDLE) {
      if (deviceAlive) vkDestroyCommandPool(device_, cmdPool_, nullptr);
      cmdPool_ = VK_NULL_HANDLE;
    }
  }

  instance_ = VK_NULL_HANDLE;
  physicalDevice_ = VK_NULL_HANDLE;
  device_ = VK_NULL_HANDLE;
  deviceContext_ = nullptr;
  initialized_ = false;
  state_ = ReplayState::EMPTY;
}

void VulkanReplayHandle::reportTimestampProfile() const {
  if (!timestampProfilingActive_ || timestampReportedForCapture_ || timestampQueryPool_ == VK_NULL_HANDLE ||
      device_ == VK_NULL_HANDLE || timestampEntries_.empty() || timestampPeriodNs_ <= 0.0f) {
    return;
  }
  const uint32_t count = static_cast<uint32_t>(timestampEntries_.size());
  const uint32_t queries = count * 2;
  std::vector<uint64_t> values(queries, 0);
  const VkResult res = vkGetQueryPoolResults(
      device_, timestampQueryPool_, 0, queries, values.size() * sizeof(uint64_t), values.data(),
      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
  if (res != VK_SUCCESS) return;
  timestampReportedForCapture_ = true;

  const double nsToMs = static_cast<double>(timestampPeriodNs_) * 1.0e-6;
  struct Agg {
    double totalMs = 0.0;
    uint32_t count = 0;
    double maxMs = 0.0;
  };
  std::unordered_map<std::string, Agg> byLabel;
  struct Single {
    double ms;
    size_t idx;
  };
  std::vector<Single> singles;
  singles.reserve(count);
  double sumDispatchMs = 0.0;
  uint64_t minStart = values[0];
  uint64_t maxEnd = values[1];
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t t0 = values[i * 2];
    const uint64_t t1 = values[i * 2 + 1];
    if (t0 < minStart) minStart = t0;
    if (t1 > maxEnd) maxEnd = t1;
    const double ms = t1 >= t0 ? static_cast<double>(t1 - t0) * nsToMs : 0.0;
    sumDispatchMs += ms;
    const std::string& rawLbl = timestampEntries_[i].label;
    const size_t hashPos = rawLbl.find('#');
    const std::string aggLbl = hashPos != std::string::npos ? rawLbl.substr(0, hashPos) : rawLbl;
    auto& a = byLabel[aggLbl];
    a.totalMs += ms;
    a.count++;
    if (ms > a.maxMs) a.maxMs = ms;
    singles.push_back({ms, i});
  }
  const double spanMs = maxEnd >= minStart ? static_cast<double>(maxEnd - minStart) * nsToMs : sumDispatchMs;

  std::vector<std::pair<std::string, Agg>> sorted(byLabel.begin(), byLabel.end());
  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.second.totalMs > b.second.totalMs; });

  DSP_DIAG(TIMING,
           "vulkan_gpu_profile SUMMARY dispatches=%u replay=%d span_ms=%.3f sum_dispatch_ms=%.3f",
           count, replayCount_, spanMs, sumDispatchMs);
  for (size_t i = 0; i < sorted.size() && i < 35; ++i) {
    const auto& [lbl, a] = sorted[i];
    const double pct = sumDispatchMs > 0.0 ? (100.0 * a.totalMs / sumDispatchMs) : 0.0;
    const double avgUs = a.count > 0 ? (a.totalMs * 1000.0 / a.count) : 0.0;
    DSP_DIAG(TIMING,
             "vulkan_gpu_profile OP %-48s total_ms=%8.3f (%5.1f%%) count=%4u avg_us=%8.1f max_ms=%7.3f",
             lbl.c_str(), a.totalMs, pct, a.count, avgUs, a.maxMs);
  }
  std::sort(singles.begin(), singles.end(), [](const Single& a, const Single& b) { return a.ms > b.ms; });
  for (size_t i = 0; i < singles.size() && i < 25; ++i) {
    const auto& e = timestampEntries_[singles[i].idx];
    DSP_DIAG(TIMING,
             "vulkan_gpu_profile TOP[%zu] idx=%zu %-48s grid=(%u,%u,%u) ms=%.3f",
             i, singles[i].idx, e.label.c_str(), e.groupX, e.groupY, e.groupZ, singles[i].ms);
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
