/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/dispatch/LayoutContractSlot.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

extern void vulkanSetEagerCaptureHint(bool active);
extern bool vulkanDeviceDeferredActiveOnThisThread(int deviceId);
extern void vulkanFlushTransferBatchesForDevice(int deviceId);
SD_LIB_HIDDEN bool vulkanRecorderLastOpUsedGenerator();

namespace {

constexpr size_t kMaxPooledEagerHandlesPerDevice = 64u;
constexpr int kMaxFusedEagerBatchOps = 512;

struct EagerHandlePoolState {
  std::mutex mutex;
  std::unordered_map<int, std::vector<std::shared_ptr<VulkanReplayHandle>>> byDevice;
  std::atomic<int> pooledCount{0};
};

EagerHandlePoolState& eagerHandlePool() {
  static auto* state = new EagerHandlePoolState();
  return *state;
}

std::shared_ptr<VulkanReplayHandle> acquireEagerReplayHandle(int deviceId) {
  auto& pool = eagerHandlePool();
  std::lock_guard<std::mutex> lock(pool.mutex);
  auto it = pool.byDevice.find(deviceId);
  if (it != pool.byDevice.end()) {
    auto& vec = it->second;
    while (!vec.empty()) {
      auto handle = std::move(vec.back());
      vec.pop_back();
      pool.pooledCount.fetch_sub(1, std::memory_order_acq_rel);
      if (handle && !handle->isInvalidatedByTeardown() &&
          handle->getState() != ReplayState::ERRORED) {
        return handle;
      }
    }
  }
  return std::make_shared<VulkanReplayHandle>(deviceId);
}

void releaseEagerReplayHandle(int deviceId, std::shared_ptr<VulkanReplayHandle> handle) {
  if (!handle) return;
  handle->forgetRetiredReplay();
  handle->setRecorder(std::unique_ptr<VulkanSegmentRecorder>{});
  if (handle->isInvalidatedByTeardown() || handle->getState() == ReplayState::ERRORED) {
    return;
  }
  auto& pool = eagerHandlePool();
  std::lock_guard<std::mutex> lock(pool.mutex);
  auto& vec = pool.byDevice[deviceId];
  if (vec.size() < kMaxPooledEagerHandlesPerDevice) {
    vec.push_back(std::move(handle));
    pool.pooledCount.fetch_add(1, std::memory_order_release);
  }
}

struct ScopedEagerCaptureHint {
  ScopedEagerCaptureHint() { vulkanSetEagerCaptureHint(true); }
  ~ScopedEagerCaptureHint() { vulkanSetEagerCaptureHint(false); }
};

bool sameCompilationPolicy(const GraphCompilationPolicy& a, const GraphCompilationPolicy& b) {
  return a.runtimeCompilationAllowed == b.runtimeCompilationAllowed &&
         a.runtimeArtifactDirectory == b.runtimeArtifactDirectory &&
         a.artifactOutputDirectory == b.artifactOutputDirectory;
}

// Open-addressed power-of-2 pointer hash set (0 = empty). Replaces std::unordered_set
// in ActiveEagerBatch so appending 512 ops performs ~1 bulk allocation instead of
// ~2,000 per-node malloc/free pairs per warmup batch.
template <typename PtrT>
class FlatPointerSet {
 public:
  void insert(PtrT ptr) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    if (key == 0u) return;
    if (slots_.empty()) {
      slots_.assign(128u, 0u);
    } else if ((count_ + 1u) * 8u >= slots_.size() * 5u) {
      rehash(slots_.size() * 2u);
    }
    const size_t mask = slots_.size() - 1u;
    size_t pos = hashPtr(key) & mask;
    while (true) {
      const uintptr_t cur = slots_[pos];
      if (cur == key) return;
      if (cur == 0u) {
        slots_[pos] = key;
        ++count_;
        return;
      }
      pos = (pos + 1u) & mask;
    }
  }

  bool contains(PtrT ptr) const {
    if (count_ == 0u) return false;
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    if (key == 0u) return false;
    const size_t mask = slots_.size() - 1u;
    size_t pos = hashPtr(key) & mask;
    while (true) {
      const uintptr_t cur = slots_[pos];
      if (cur == key) return true;
      if (cur == 0u) return false;
      pos = (pos + 1u) & mask;
    }
  }

 private:
  static size_t hashPtr(uintptr_t x) {
    x ^= (x >> 16);
    x *= static_cast<uintptr_t>(0x9e3779b97f4a7c15ULL);
    x ^= (x >> 16);
    return static_cast<size_t>(x);
  }

  void rehash(size_t newCap) {
    std::vector<uintptr_t> next(newCap, 0u);
    const size_t mask = newCap - 1u;
    for (uintptr_t k : slots_) {
      if (k == 0u) continue;
      size_t pos = hashPtr(k) & mask;
      while (next[pos] != 0u) pos = (pos + 1u) & mask;
      next[pos] = k;
    }
    slots_.swap(next);
  }

  std::vector<uintptr_t> slots_;
  size_t count_ = 0;
};

struct ActiveEagerBatch {
  std::thread::id ownerThread;
  int deviceId = -1;
  VulkanExecutionStream* stream = nullptr;
  GraphCompilationPolicy policy = GraphCompilationPolicy::standaloneEagerOp();
  std::shared_ptr<VulkanReplayHandle> handle;
  std::unique_ptr<VulkanSegmentRecorder> recorder;
  FlatPointerSet<void*> referencedTokens;
  FlatPointerSet<const DataBuffer*> referencedBuffers;
  std::vector<const DataBuffer*> hostMirroredBuffers;
  int opCount = 0;
};

// Mirror a SHAPE_METADATA (shape_of / rank / size / size_at) output's exact
// contract values into its host primary buffer and call readPrimary() after
// markReplayOutputs() so BOTH primary and special are actual. Downstream
// shape-value / control consumers (e.g. create, reshape, pad, strided_slice)
// then read the exact host metadata immediately without triggering a
// stream.synchronize() + D2H GPU pipeline stall, while the GPU dispatch stays
// queued inside the open eager batch for any device consumer.
const DataBuffer* mirrorShapeMetadataOutputToHost(
    const kernelspec::KernelSpec* postSpec,
    const kernelspec::SlotDescriptor& described,
    NDArray* const* outputData, int numOutputs) {
  if (postSpec == nullptr ||
      postSpec->category != kernelspec::KernelCategory::CONSTANT_GENERATION ||
      postSpec->constantGenExpansion != kernelspec::ConstantGenExpansion::IOTA ||
      !kernelspec::isConstantGenIotaShapeMetadata(postSpec->constantGenIotaKind)) {
    return nullptr;
  }
  if (numOutputs != 1 || outputData == nullptr || outputData[0] == nullptr) return nullptr;
  NDArray* out = outputData[0];
  if (out->isEmpty() || out->isView() || out->offset() != 0 ||
      !kernelspec::layoutCoversDataBuffer(out)) {
    return nullptr;
  }
  auto* buf = out->dataBuffer();
  if (buf == nullptr || buf->isClosed() || !buf->isSpecialActual()) return nullptr;

  const auto sm = kernelspec::describeShapeMetadataContract(described);
  if (!sm.ok() || out->dataType() != sm.outputType) return nullptr;

  const bool isVector = sm.kind == kernelspec::ConstantGenIotaKind::SHAPE_OF;
  const size_t count = isVector ? sm.shapeValues.size() : size_t{1};
  if (static_cast<LongType>(count) != out->lengthOf() || count == 0) return nullptr;

  const size_t elemBytes = DataTypeUtils::sizeOf(sm.outputType);
  if (elemBytes == 0 || static_cast<size_t>(buf->getLenInBytes()) < count * elemBytes) return nullptr;

  if (buf->primary() == nullptr) {
    buf->allocatePrimary();
    if (buf->primary() == nullptr) return nullptr;
  }

  void* dst = buf->primary();
  auto valAt = [&](size_t idx) -> LongType {
    return isVector ? sm.shapeValues[idx] : sm.scalarValue;
  };
  auto writeTyped = [&](auto* typedDst) {
    using T = std::remove_pointer_t<decltype(typedDst)>;
    for (size_t i = 0; i < count; ++i) {
      typedDst[i] = static_cast<T>(valAt(i));
    }
  };
  switch (sm.outputType) {
    case DataType::INT64:
      writeTyped(static_cast<LongType*>(dst));
      break;
    case DataType::INT32:
      writeTyped(static_cast<int32_t*>(dst));
      break;
    case DataType::INT16:
      writeTyped(static_cast<int16_t*>(dst));
      break;
    case DataType::INT8:
      writeTyped(static_cast<int8_t*>(dst));
      break;
    case DataType::UINT64:
      writeTyped(static_cast<uint64_t*>(dst));
      break;
    case DataType::UINT32:
      writeTyped(static_cast<uint32_t*>(dst));
      break;
    case DataType::UINT16:
      writeTyped(static_cast<uint16_t*>(dst));
      break;
    case DataType::UINT8:
      writeTyped(static_cast<uint8_t*>(dst));
      break;
    case DataType::FLOAT32:
      writeTyped(static_cast<float*>(dst));
      break;
    case DataType::DOUBLE:
      writeTyped(static_cast<double*>(dst));
      break;
    case DataType::BOOL: {
      auto* typedDst = static_cast<bool*>(dst);
      for (size_t i = 0; i < count; ++i) typedDst[i] = (valAt(i) != 0);
      break;
    }
    default:
      return nullptr;
  }
  buf->readPrimary();
  return buf;
}

struct InFlightBatchRecord {
  uint64_t id = 0;
  std::thread::id holderThread;  // Thread currently recording or flushing this batch.
  std::thread::id ownerThread;   // Original owner thread of the batch.
  int deviceId = -1;
  VulkanExecutionStream* stream = nullptr;
  bool isFlushing = false;
};

struct OpenEagerBatchRegistry {
  std::mutex mutex;
  std::condition_variable cv;
  int cvWaiters = 0;
  std::vector<ActiveEagerBatch> batches;
  std::vector<InFlightBatchRecord> inFlight;
  std::atomic<int> openCount{0};
  std::atomic<int> inFlightCount{0};
  uint64_t nextInFlightId = 1;
};

struct ScopedCvWaiter {
  int& count;
  explicit ScopedCvWaiter(int& c) : count(c) { ++count; }
  ~ScopedCvWaiter() { --count; }
};

// Namespace-scope counter equal to openCount + inFlightCount (and >= it during
// open<->inFlight transitions under reg.mutex) so hot sync/copy paths can skip
// openEagerBatches()'s static-init guard + two atomic loads in a single load.
std::atomic<int> g_totalActiveEagerBatches{0};

OpenEagerBatchRegistry& openEagerBatches() {
  static auto* reg = new OpenEagerBatchRegistry();
  return *reg;
}

void releaseInFlightEagerBatchById(uint64_t id) {
  if (id == 0) return;
  auto& reg = openEagerBatches();
  bool notify = false;
  {
    std::lock_guard<std::mutex> lock(reg.mutex);
    for (auto it = reg.inFlight.begin(); it != reg.inFlight.end(); ++it) {
      if (it->id == id) {
        reg.inFlight.erase(it);
        reg.inFlightCount.fetch_sub(1, std::memory_order_acq_rel);
        g_totalActiveEagerBatches.fetch_sub(1, std::memory_order_acq_rel);
        notify = (reg.cvWaiters > 0);
        break;
      }
    }
  }
  if (notify) reg.cv.notify_all();
}

void releaseInFlightEagerBatchesByIds(const std::vector<uint64_t>& ids) {
  if (ids.empty()) return;
  auto& reg = openEagerBatches();
  bool notify = false;
  {
    std::lock_guard<std::mutex> lock(reg.mutex);
    int removed = 0;
    for (uint64_t id : ids) {
      for (auto it = reg.inFlight.begin(); it != reg.inFlight.end(); ++it) {
        if (it->id == id) {
          reg.inFlight.erase(it);
          ++removed;
          break;
        }
      }
    }
    if (removed > 0) {
      reg.inFlightCount.fetch_sub(removed, std::memory_order_acq_rel);
      g_totalActiveEagerBatches.fetch_sub(removed, std::memory_order_acq_rel);
      notify = (reg.cvWaiters > 0);
    }
  }
  if (notify) reg.cv.notify_all();
}

void markInFlightEagerBatchFlushing(uint64_t id) {
  if (id == 0) return;
  auto& reg = openEagerBatches();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (auto& rec : reg.inFlight) {
    if (rec.id == id) {
      rec.isFlushing = true;
      break;
    }
  }
}

struct ScopedInFlightEagerBatchRelease {
  uint64_t id = 0;
  bool active = false;
  ~ScopedInFlightEagerBatchRelease() {
    if (active && id != 0) releaseInFlightEagerBatchById(id);
  }
};

struct ScopedInFlightEagerBatchListRelease {
  std::vector<uint64_t> ids;
  ~ScopedInFlightEagerBatchListRelease() {
    if (!ids.empty()) releaseInFlightEagerBatchesByIds(ids);
  }
};

void publishUnreportedError(Status status, const std::string& message);

thread_local bool tlsFlushingEagerBatch = false;
thread_local bool tlsRecordingEagerBatch = false;

struct ScopedFlushingEagerBatch {
  bool prev = false;
  ScopedFlushingEagerBatch() : prev(tlsFlushingEagerBatch) { tlsFlushingEagerBatch = true; }
  ~ScopedFlushingEagerBatch() { tlsFlushingEagerBatch = prev; }
};

struct ScopedRecordingEagerBatch {
  bool prev = false;
  ScopedRecordingEagerBatch() : prev(tlsRecordingEagerBatch) { tlsRecordingEagerBatch = true; }
  ~ScopedRecordingEagerBatch() { tlsRecordingEagerBatch = prev; }
};

bool flushDetachedEagerBatch(ActiveEagerBatch&& batch, const char* reason = "unspecified") {
  if (!batch.handle || !batch.recorder || batch.stream == nullptr) return true;
  ScopedFlushingEagerBatch flushingGuard;
  const int devId = batch.deviceId;
  VulkanExecutionStream* stream = batch.stream;
  if (batch.handle->getNumDispatches() <= 0 || !stream->isActive() ||
      batch.handle->isInvalidatedByTeardown()) {
    batch.recorder.reset();
    releaseEagerReplayHandle(devId, std::move(batch.handle));
    return true;
  }
  DSP_DIAG(TIMING, "VULKAN_EAGER_BATCH_FLUSH ops=%d dispatches=%d reason=%s",
           batch.opCount, batch.handle->getNumDispatches(), reason);
  VulkanExecutionStreamGuard streamGuard(stream);
  auto reportBatchFailure = [&](const char* stage, const std::string& detail) {
    const std::string msg = std::string("Vulkan eager batch flush failed at ") + stage +
                            " (ops=" + std::to_string(batch.opCount) + ", reason=" +
                            (reason != nullptr ? reason : "unspecified") + ")" +
                            (detail.empty() ? "" : (": " + detail));
    sd_printf("ERROR: %s\n", msg.c_str());
    publishUnreportedError(Status::KERNEL_FAILURE, msg);
  };
  if (!batch.handle->endCapture(stream)) {
    reportBatchFailure("endCapture", batch.handle->lastReplayFailureReason());
    batch.recorder.reset();
    return false;
  }
  if (!batch.handle->finalize()) {
    reportBatchFailure("finalize", batch.handle->lastReplayFailureReason());
    batch.recorder.reset();
    return false;
  }
  if (!batch.recorder->prepareReplayInputs(stream)) {
    reportBatchFailure("prepareReplayInputs", batch.recorder->lastPrepareReplayInputsFailureReason());
    batch.recorder.reset();
    return false;
  }
  batch.handle->setRecorder(std::move(batch.recorder));
  if (!batch.handle->replay(stream)) {
    reportBatchFailure("replay", batch.handle->lastReplayFailureReason());
    return false;
  }
  // Re-stamp written DataBuffers AFTER replay(stream) has actually enqueued/submitted
  // the batch command buffer so DataBuffer::recordSpecialWriteEvent captures this
  // batch's true timeline value rather than the earlier submission value that was
  // active when the ops were merely buffered into the open batch.
  if (batch.handle->getRecorder() != nullptr) {
    batch.handle->getRecorder()->markReplayOutputs();
    for (const DataBuffer* mirrored : batch.hostMirroredBuffers) {
      if (mirrored != nullptr && mirrored->isSpecialActual()) {
        mirrored->readPrimary();
      }
    }
    if (batch.handle->getRecorder()->bindsKernelStatusRecord()) {
      publishVulkanKernelStatus(devId, stream);
    }
  }
  std::function<void()> release = [retired = std::move(batch.handle), devId]() mutable {
    releaseEagerReplayHandle(devId, std::move(retired));
  };
  (void)stream->releaseAfterQueuedWork(release);
  return true;
}

template <typename Pred, typename InFlightPred>
void flushMatchingEagerBatches(Pred&& pred, InFlightPred&& inFlightPred, const char* reason) {
  if (g_totalActiveEagerBatches.load(std::memory_order_acquire) == 0) return;
  auto& reg = openEagerBatches();
  if ((reg.openCount.load(std::memory_order_acquire) == 0 &&
       reg.inFlightCount.load(std::memory_order_acquire) == 0) ||
      tlsFlushingEagerBatch) {
    return;
  }
  const std::thread::id self = std::this_thread::get_id();
  const bool onlyWaitOnFlushing = tlsRecordingEagerBatch;
  std::vector<ActiveEagerBatch> toFlush;
  std::vector<uint64_t> flushInFlightIds;
  {
    std::unique_lock<std::mutex> lock(reg.mutex);
    if (!reg.inFlight.empty()) {
      ScopedCvWaiter waiterGuard(reg.cvWaiters);
      reg.cv.wait(lock, [&]() {
        for (const auto& f : reg.inFlight) {
          if (f.holderThread == self) continue;
          if (onlyWaitOnFlushing && !f.isFlushing) continue;
          if (inFlightPred(f)) return false;
        }
        return true;
      });
    }
    for (auto it = reg.batches.begin(); it != reg.batches.end();) {
      if (pred(*it)) {
        InFlightBatchRecord rec;
        rec.id = reg.nextInFlightId++;
        rec.holderThread = self;
        rec.ownerThread = it->ownerThread;
        rec.deviceId = it->deviceId;
        rec.stream = it->stream;
        rec.isFlushing = true;
        reg.inFlight.push_back(rec);
        reg.inFlightCount.fetch_add(1, std::memory_order_release);
        flushInFlightIds.push_back(rec.id);
        toFlush.push_back(std::move(*it));
        it = reg.batches.erase(it);
        reg.openCount.fetch_sub(1, std::memory_order_acq_rel);
      } else {
        ++it;
      }
    }
  }
  if (toFlush.empty()) return;
  ScopedInFlightEagerBatchListRelease flushGuard{std::move(flushInFlightIds)};
  for (auto& batch : toFlush) {
    (void)flushDetachedEagerBatch(std::move(batch), reason);
  }
}

bool checkoutEagerBatch(std::thread::id self, int deviceId, VulkanExecutionStream* stream,
                        const GraphCompilationPolicy& policy, ActiveEagerBatch& out,
                        uint64_t& outInFlightId) {
  auto& reg = openEagerBatches();
  std::vector<std::pair<ActiveEagerBatch, const char*>> mismatched;
  std::vector<uint64_t> mismatchedInFlightIds;
  bool found = false;
  {
    std::unique_lock<std::mutex> lock(reg.mutex);
    // Wait for any other thread currently recording or flushing a batch on this
    // stream or belonging to this ownerThread so a new batch can never race
    // ahead of an in-flight cross-thread flush on the same Vulkan stream.
    if (!reg.inFlight.empty()) {
      ScopedCvWaiter waiterGuard(reg.cvWaiters);
      reg.cv.wait(lock, [&]() {
        for (const auto& f : reg.inFlight) {
          if (f.holderThread != self &&
              (f.stream == stream || f.ownerThread == self)) {
            return false;
          }
        }
        return true;
      });
    }
    for (auto it = reg.batches.begin(); it != reg.batches.end();) {
      if (it->ownerThread == self || it->stream == stream) {
        if (!found && it->ownerThread == self && it->deviceId == deviceId &&
            it->stream == stream && sameCompilationPolicy(it->policy, policy)) {
          out = std::move(*it);
          found = true;
        } else {
          const char* why = "mismatched";
          if (it->ownerThread != self) why = "mismatched_thread";
          else if (it->deviceId != deviceId) why = "mismatched_device";
          else if (it->stream != stream) why = "mismatched_stream";
          else if (!sameCompilationPolicy(it->policy, policy)) why = "mismatched_policy";
          InFlightBatchRecord mrec;
          mrec.id = reg.nextInFlightId++;
          mrec.holderThread = self;
          mrec.ownerThread = it->ownerThread;
          mrec.deviceId = it->deviceId;
          mrec.stream = it->stream;
          mrec.isFlushing = true;
          reg.inFlight.push_back(mrec);
          reg.inFlightCount.fetch_add(1, std::memory_order_release);
          mismatchedInFlightIds.push_back(mrec.id);
          mismatched.emplace_back(std::move(*it), why);
        }
        it = reg.batches.erase(it);
        reg.openCount.fetch_sub(1, std::memory_order_acq_rel);
      } else {
        ++it;
      }
    }
    // Always register an in-flight record (including for op #1 / !found) so any
    // concurrent DeallocatorService dbClose / retireAllocation / synchronize
    // waits until this op either parks or flushes before touching its buffers.
    // Increment g_totalActiveEagerBatches before releasing any matched open slot
    // so it never transiently hits 0 across an open->inFlight transition.
    g_totalActiveEagerBatches.fetch_add(1, std::memory_order_release);
    if (found) {
      g_totalActiveEagerBatches.fetch_sub(1, std::memory_order_acq_rel);
    }
    InFlightBatchRecord rec;
    rec.id = reg.nextInFlightId++;
    rec.holderThread = self;
    rec.ownerThread = self;
    rec.deviceId = deviceId;
    rec.stream = stream;
    rec.isFlushing = false;
    reg.inFlight.push_back(rec);
    reg.inFlightCount.fetch_add(1, std::memory_order_release);
    outInFlightId = rec.id;
  }
  if (!mismatched.empty()) {
    ScopedInFlightEagerBatchListRelease mismatchGuard{std::move(mismatchedInFlightIds)};
    for (auto& entry : mismatched) {
      (void)flushDetachedEagerBatch(std::move(entry.first), entry.second);
    }
  }
  return found;
}

void parkOpenEagerBatch(ActiveEagerBatch&& batch, uint64_t inFlightId) {
  auto& reg = openEagerBatches();
  bool notify = false;
  {
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.batches.push_back(std::move(batch));
    reg.openCount.fetch_add(1, std::memory_order_release);
    g_totalActiveEagerBatches.fetch_add(1, std::memory_order_release);
    if (inFlightId != 0) {
      for (auto it = reg.inFlight.begin(); it != reg.inFlight.end(); ++it) {
        if (it->id == inFlightId) {
          reg.inFlight.erase(it);
          reg.inFlightCount.fetch_sub(1, std::memory_order_acq_rel);
          g_totalActiveEagerBatches.fetch_sub(1, std::memory_order_acq_rel);
          notify = (reg.cvWaiters > 0);
          break;
        }
      }
    }
  }
  if (notify) reg.cv.notify_all();
}

}  // namespace

bool vulkanEagerHasOpenBatchOnThisThread() {
  if (g_totalActiveEagerBatches.load(std::memory_order_relaxed) == 0) return false;
  return openEagerBatches().openCount.load(std::memory_order_relaxed) > 0 && !tlsFlushingEagerBatch;
}

void vulkanEagerFlushBatchesForStream(void* streamPtr) {
  flushMatchingEagerBatches(
      [streamPtr](const ActiveEagerBatch& b) { return static_cast<void*>(b.stream) == streamPtr; },
      [streamPtr](const InFlightBatchRecord& f) { return static_cast<void*>(f.stream) == streamPtr; },
      "stream");
}

void vulkanEagerFlushBatchesForDevice(int deviceId) {
  flushMatchingEagerBatches(
      [deviceId](const ActiveEagerBatch& b) { return b.deviceId == deviceId; },
      [deviceId](const InFlightBatchRecord& f) { return f.deviceId == deviceId; },
      "device");
}

void vulkanEagerFlushCurrentThreadBatches() {
  const std::thread::id self = std::this_thread::get_id();
  flushMatchingEagerBatches(
      [self](const ActiveEagerBatch& b) { return b.ownerThread == self; },
      [self](const InFlightBatchRecord& f) { return f.ownerThread == self; },
      "thread");
}

void vulkanEagerFlushBatchesReferencing(void* ptr) {
  if (ptr == nullptr) return;
  if (g_totalActiveEagerBatches.load(std::memory_order_acquire) == 0) return;
  auto& reg = openEagerBatches();
  if ((reg.openCount.load(std::memory_order_acquire) == 0 &&
       reg.inFlightCount.load(std::memory_order_acquire) == 0) ||
      tlsFlushingEagerBatch) {
    return;
  }
  flushMatchingEagerBatches(
      [ptr](const ActiveEagerBatch& b) { return b.referencedTokens.contains(ptr); },
      [](const InFlightBatchRecord&) { return true; },
      "token_ref");
}

void vulkanEagerFlushBatchesReferencingBuffer(const DataBuffer* buf) {
  if (buf == nullptr) return;
  if (g_totalActiveEagerBatches.load(std::memory_order_acquire) == 0) return;
  auto& reg = openEagerBatches();
  if ((reg.openCount.load(std::memory_order_acquire) == 0 &&
       reg.inFlightCount.load(std::memory_order_acquire) == 0) ||
      tlsFlushingEagerBatch) {
    return;
  }
  flushMatchingEagerBatches(
      [buf](const ActiveEagerBatch& b) { return b.referencedBuffers.contains(buf); },
      [](const InFlightBatchRecord&) { return true; },
      "buffer_ref");
}

void vulkanEagerFlushAllBatches() {
  flushMatchingEagerBatches(
      [](const ActiveEagerBatch&) { return true; },
      [](const InFlightBatchRecord&) { return true; },
      "all");
}

int vulkanEagerPooledHandleCount() {
  return eagerHandlePool().pooledCount.load(std::memory_order_acquire);
}

void vulkanEagerDrainHandlePool() {
  vulkanEagerFlushAllBatches();
  std::unordered_map<int, std::vector<std::shared_ptr<VulkanReplayHandle>>> drained;
  {
    auto& pool = eagerHandlePool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    drained.swap(pool.byDevice);
    pool.pooledCount.store(0, std::memory_order_release);
  }
  drained.clear();
}

namespace {

// Eager descriptor passes replayed by the calling thread (one per op call,
// whatever its chunk count). Thread-local because an eager op records and
// submits on its caller's thread, so a caller can count exactly its own passes.
thread_local uint64_t tlsEagerReplayCount = 0;

void setError(std::string* target, const std::string& message) {
  if (target != nullptr) *target = message;
}

// Why a device has no usable context: suspended, lost, or failed to initialize.
std::string unusableDeviceContextReason(int deviceId, const VulkanDeviceContext* context) {
  if (VulkanDeviceContext::isSuspended()) {
    return "Vulkan eager execution on device " + std::to_string(deviceId) +
           ": the Vulkan backend is suspended (vulkanSuspend); call vulkanResume() first";
  }
  if (context != nullptr && context->isLost()) {
    return "Vulkan eager execution on device " + std::to_string(deviceId) +
           ": the device was lost (VK_ERROR_DEVICE_LOST); call vulkanResume() to recover "
           "the backend";
  }
  return "Vulkan eager execution has no usable device context for device " +
         std::to_string(deviceId);
}

void publishUnreportedError(Status status, const std::string& message) {
  if (status == Status::OK || message.empty()) return;
  if (!LaunchContext::isInitialized()) return;
  LaunchContext::defaultContext()->errorReference()->setErrorMessage(
      "Vulkan eager execution failed: " + message);
}

std::string slotLabel(const NativeSlot& slot) {
  if (slot.legacy.legacyOpType != LEGACY_NOT_SET) {
    return "op '" + slot.ident.opName + "' (legacyType=" +
           std::to_string(slot.legacy.legacyOpType) +
           " opNum=" + std::to_string(slot.legacy.legacyOpNum) + ")";
  }
  return "op '" + slot.ident.opName + "' (descriptorHash=" +
         std::to_string(slot.ident.opHash) + ")";
}

bool outputsAreResolvedAliases(const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
  if (outputs.empty()) return false;

  for (auto* output : outputs) {
    if (output == nullptr || !output->hasValidShapeInfo()) {
      return false;
    }
    if (output->isEmpty()) {
      continue;
    }
    if (output->dataBuffer() == nullptr) {
      return false;
    }

    bool aliasesInput = false;
    for (auto* input : inputs) {
      if (input != nullptr && input->dataBuffer() == output->dataBuffer()) {
        aliasesInput = true;
        break;
      }
    }
    if (!aliasesInput) return false;
  }

  return true;
}

// A plan executing this op slot by slot lends its own classification of each
// input (Context::inputSourceTypes). Bound in place of the standalone
// SOURCE_CONSTANT default, a variable or computed input is runtime data here
// exactly as it is in the plan's segment description (describeSlot keys only
// constantSourceAdmissionReason's inputs), so its values never enter the
// carrier text -- the pipeline and SPIR-V identity -- and an equivalent plan
// with different weights reuses the same pipelines.
void bindPlanInputSources(kernelspec::EagerInvocation& call, Context& context) {
  const int8_t* lent = context.inputSourceTypes();
  if (lent == nullptr) return;
  const int width = static_cast<int>(context.width());
  if (context.numInputSourceTypes() != width || width > call.slot.wiring.numInputs)
    THROW_EXCEPTION(("Vulkan eager execution: the plan lent " + std::to_string(context.numInputSourceTypes()) +
                     " input source classes for " + std::to_string(width) + " context inputs")
                        .c_str());
  for (int i = 0; i < width; ++i) call.slot.wiring.inputSourceTypes[i] = lent[i];
}

// `call` is the central eager invocation (kernelspec::EagerInvocation): a
// single-invocation plan whose input i is external input i and whose output k
// publishes slot k. Its recorded command buffer lives for this call only, but
// the pipeline it compiles does not: VulkanPipelineCache keys it by the
// carrier text, which carries every value a SOURCE_CONSTANT operand was
// described with. The op entry points bind SOURCE_CONSTANT (an eager op's
// operands may parameterize its program, as a plan's constants do);
// executeResolvedRow takes the caller's own statement.
Status recordAndExecuteSlot(kernelspec::EagerInvocation& call,
                            VulkanExecutionStream& stream,
                            VulkanDeviceContext& deviceContext,
                            RandomGenerator* randomState,
                            const GraphCompilationPolicy& compilationPolicy,
                            std::string* errorMessage) {
  NativeSlot& slot = call.slot;
  NDArray** inputData = call.inputData();
  NDArray** outputData = call.outputData();
  const int numInputs = call.numInputs();
  const int numOutputs = call.numOutputs();

  // Every message names the op so a failure is attributable from the surefire
  // output alone. Built lazily so happy-path eager dispatches allocate nothing.
  auto opLabel = [&]() -> std::string { return slotLabel(slot); };

  // Permanent diagnostic for the "LAYOUT: raw layout copy requires bound
  // DataBuffers" family (describeLayoutBufferCopy / Vulkan eager admission):
  // that reject fires when an output NDArray reaches eager dispatch with no
  // DataBuffer, which for a standalone Nd4j.exec(op) call without an explicit
  // `out` array (e.g. bitcast) is a fresh allocation the generic op-execution
  // path was supposed to materialize before Vulkan ever sees it, not a
  // resolved view/alias (outputsAreResolvedAliases below requires a non-null
  // dataBuffer() on exactly that same ground). No sync call reads through to
  // the device here -- dataBuffer()/primary()/special() are plain pointer
  // getters -- so this is safe to leave permanently enabled behind the normal
  // DSP_DIAG gate.
  if (DSP_DIAG_ENABLED(EXECUTE)) {
    const std::string diagLabel = opLabel();
    for (int i = 0; i < numInputs; i++) {
      NDArray* in = inputData != nullptr ? inputData[i] : nullptr;
      DataBuffer* buf = in != nullptr ? in->dataBuffer() : nullptr;
      DSP_DIAG(EXECUTE,
               "eager dispatch %s input[%d]: array=%p dataBuffer=%p primary=%p special=%p",
               diagLabel.c_str(), i, static_cast<void*>(in), static_cast<void*>(buf),
               buf != nullptr ? buf->primary() : nullptr, buf != nullptr ? buf->special() : nullptr);
    }
    for (int o = 0; o < numOutputs; o++) {
      NDArray* out = outputData != nullptr ? outputData[o] : nullptr;
      DataBuffer* buf = out != nullptr ? out->dataBuffer() : nullptr;
      DSP_DIAG(EXECUTE,
               "eager dispatch %s output[%d]: array=%p dataBuffer=%p primary=%p special=%p",
               diagLabel.c_str(), o, static_cast<void*>(out), static_cast<void*>(buf),
               buf != nullptr ? buf->primary() : nullptr, buf != nullptr ? buf->special() : nullptr);
    }
  }
  // The central descriptor of this bound invocation on this exact device; the
  // recorder dispatches it and admits it on the registered Vulkan lane tables.
  // The device is described as the lanes must see it under the device-profile
  // override (kernelspec/DeviceProfileOverride.h): the context keeps the
  // hardware's own profile, and the registry read applies the override for
  // every other reader, so this path restricts its copy the same way.
  // For eager calls whose host-side admission/guard reads a CONTROL axes tensor
  // (e.g. 3-input reduce_sum_bp/reduce_mean_bp) or polygamma domain operands
  // (n >= 0, x > 0), materialize device-newest values to host before describe/guard.
  const kernelspec::KernelSpec* const eagerSpec = kernelspec::eagerRow(call);
  if (eagerSpec != nullptr && inputData != nullptr) {
    // Reject overlapping output destinations for multi-output extremum gradients:
    // stage 0 writes gradX while stage 1 still reads x and y, so aliasing an output
    // with any input or with the other output corrupts gradY.
    if ((eagerSpec->name == "maximum_bp" || eagerSpec->name == "minimum_bp") && outputData != nullptr) {
      for (int o = 0; o < numOutputs; ++o) {
        if (outputData[o] == nullptr || outputData[o]->dataBuffer() == nullptr) continue;
        DataBuffer* outBuf = outputData[o]->dataBuffer();
        for (int i = 0; i < numInputs; ++i) {
          if (inputData[i] != nullptr && inputData[i]->dataBuffer() == outBuf) {
            setError(errorMessage, eagerSpec->name + ": output " + std::to_string(o) +
                                       " aliases input " + std::to_string(i));
            return Status::VALIDATION;
          }
        }
        for (int o2 = o + 1; o2 < numOutputs; ++o2) {
          if (outputData[o2] != nullptr && outputData[o2]->dataBuffer() == outBuf) {
            setError(errorMessage, eagerSpec->name + ": outputs " + std::to_string(o) +
                                       " and " + std::to_string(o2) + " alias each other");
            return Status::VALIDATION;
          }
        }
      }
    }
    // Stage outputs into fresh C-order buffers and copy logically back when an
    // eager op reads non-local input elements while an output aliases an input's
    // storage (e.g. ORDER gathers, ROLL, LRN with overlapping shifted views),
    // or when an ORDER op writes an F-order single-operand view. In-place
    // mutators (SCATTER_INDEX, OPTIMIZER_UPDATER, KV_SCATTER) intentionally
    // update their aliased target buffer directly and must never be staged.
    const bool isInPlaceMutator =
        (eagerSpec->indexMovement.indexOperand >= 0 &&
         eagerSpec->indexMovement.direction == kernelspec::IndexDirection::SCATTER) ||
        eagerSpec->updaterKind != kernelspec::OptimizerUpdaterKind::NONE ||
        eagerSpec->kvCacheExpansion != kernelspec::KvCacheExpansion::NONE ||
        eagerSpec->tadSlotMoves;
    if (!isInPlaceMutator && outputData != nullptr && numOutputs > 0) {
      const bool isOrder = eagerSpec->category == kernelspec::KernelCategory::ORDER;
      const bool isNonLocal =
          !kernelspec::isPerElementCategory(eagerSpec->category) ||
          eagerSpec->layoutExpansion != kernelspec::LayoutExpansion::NONE;
      bool needsStaging = false;
      for (int o = 0; o < numOutputs && !needsStaging; ++o) {
        NDArray* out = outputData[o];
        if (out == nullptr || out->isEmpty() || out->dataBuffer() == nullptr) continue;
        for (int i = 0; i < numInputs; ++i) {
          NDArray* in = inputData[i];
          if (in != nullptr && in->dataBuffer() == out->dataBuffer()) {
            const bool layoutDiffers =
                in->offset() != out->offset() ||
                !shape::equalsStrict(in->shapeInfo(), out->shapeInfo());
            if (isOrder || isNonLocal || layoutDiffers) {
              needsStaging = true;
              break;
            }
          }
        }
        if (!needsStaging && isOrder && numOutputs == 1 && out->ordering() == 'f') {
          needsStaging = true;
        }
      }
      if (needsStaging) {
        // Evaluate host runtime guards (including output-input aliasing prohibitions) on the
        // original outputs BEFORE staging swaps them for fresh buffers.
        const kernelspec::HostGuardVerdict preStageVerdict = kernelspec::checkSlotRuntimeGuardsOnHost(
            &slot, 0, 1, outputData, numOutputs, inputData, numInputs);
        if (preStageVerdict.violated()) {
          setError(errorMessage, preStageVerdict.message);
          return Status::VALIDATION;
        }
        std::vector<NDArray*> origOutputs(outputData, outputData + numOutputs);
        std::vector<NDArray*> stagedOwned;
        stagedOwned.reserve(static_cast<size_t>(numOutputs));
        auto cleanupStaged = [&]() {
          for (int o = 0; o < numOutputs; ++o) outputData[o] = origOutputs[static_cast<size_t>(o)];
          for (NDArray* tmp : stagedOwned) delete tmp;
        };
        try {
          for (int o = 0; o < numOutputs; ++o) {
            NDArray* out = origOutputs[static_cast<size_t>(o)];
            if (out == nullptr || out->isEmpty()) continue;
            std::vector<LongType> outShape(out->shapeOf(), out->shapeOf() + out->rankOf());
            auto* staged = new NDArray('c', outShape, out->dataType(), out->getContext());
            stagedOwned.push_back(staged);
            outputData[o] = staged;
          }
          const Status stageStatus = recordAndExecuteSlot(call, stream, deviceContext, randomState,
                                                          compilationPolicy, errorMessage);
          if (stageStatus != Status::OK) {
            cleanupStaged();
            return stageStatus;
          }
          for (int o = 0; o < numOutputs; ++o) {
            NDArray* orig = origOutputs[static_cast<size_t>(o)];
            NDArray* staged = outputData[o];
            if (orig != nullptr && staged != nullptr && staged != orig) {
              orig->assign(staged);
            }
          }
          cleanupStaged();
          return Status::OK;
        } catch (const std::exception& err) {
          cleanupStaged();
          setError(errorMessage, "Vulkan eager alias staging failed for " + opLabel() + ": " + err.what());
          return Status::KERNEL_FAILURE;
        }
      }
    }
    bool synced = false;
    auto syncInputToHost = [&](int idx) {
      if (idx < 0 || idx >= numInputs || inputData[idx] == nullptr || inputData[idx]->isEmpty()) return;
      if (inputData[idx]->isActualOnHostSide()) return;
      if (!synced) {
        stream.synchronize();
        synced = true;
      }
      inputData[idx]->forceSyncToHost();
    };
    // Sync declared shape-value and CONTROL inputs (e.g. pad paddings, mirror_pad,
    // tile/repeat/roll/slice controls) to host before describeEager() reads them.
    // On a frozen DSP plan whose host shape pre-pass is skipped (Beat 4+), a
    // device-produced paddings/control tensor has isActualOnHostSide() == false,
    // causing describeBoundOperands -> readHostValues to leave operand.values empty.
    if (const auto* desc = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr) {
      for (int i = 0; i < numInputs; ++i) {
        if (inputData[i] == nullptr || inputData[i]->isEmpty() || inputData[i]->isS()) continue;
        const bool shapeValue =
            desc->declaresShapeValueInputs() &&
            desc->usesInputValuesForShape(i, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs);
        const bool controlInput =
            desc->inputRole(i, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs) ==
            sd::ops::InputRole::CONTROL;
        if (shapeValue || controlInput) {
          syncInputToHost(i);
          slot.wiring.inputSourceTypes[i] = SOURCE_CONSTANT;
        }
      }
    }
    if (kernelspec::isGradientMap(*eagerSpec) && numInputs == eagerSpec->numInputs + 1) {
      syncInputToHost(eagerSpec->numInputs);
    } else if (eagerSpec->name == "polygamma" && numInputs >= 2) {
      syncInputToHost(0);
      syncInputToHost(1);
    } else if (eagerSpec->name == "invert_permutation" && numInputs >= 1) {
      // The permutation guard (checkInvertPermutationOnHost) reads the input on the host, as native's own loop does.
      syncInputToHost(0);
    } else if ((eagerSpec->name == "gru" || eagerSpec->name == "gru_bp") && slot.args.bArgs != nullptr &&
               slot.args.numBArgs > 1 && slot.args.bArgs[1]) {
      // The sequence-length guard (checkGruSequenceLengthsOnHost) reads the lengths on the host, as native's
      // REQUIRE does: gru's last input, gru_bp's one before dLdh.
      syncInputToHost(numInputs - (eagerSpec->name == "gru_bp" ? 2 : 1));
    } else if (eagerSpec->sliceWindowScatter && numInputs > 2) {
      const bool masked = eagerSpec->layoutSliceArgs == kernelspec::LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
      const int ctrlStart = masked ? 2 : 1;
      const int ctrlEnd = masked ? numInputs : 3;
      for (int c = ctrlStart; c < ctrlEnd && c < numInputs; ++c) {
        syncInputToHost(c);
        slot.wiring.inputSourceTypes[c] = SOURCE_CONSTANT;
      }
    } else if ((eagerSpec->category == kernelspec::KernelCategory::REDUCTION ||
                eagerSpec->legacyFamily == LEGACY_REDUCE_FLOAT ||
                eagerSpec->legacyFamily == LEGACY_REDUCE_SAME ||
                eagerSpec->legacyFamily == LEGACY_REDUCE_BOOL ||
                eagerSpec->legacyFamily == LEGACY_REDUCE_LONG ||
                eagerSpec->legacyFamily == LEGACY_INDEX_REDUCE ||
                (eagerSpec->category == kernelspec::KernelCategory::SCAN &&
                 ((eagerSpec->traits & sd::ops::OP_TRAIT_BACKWARD) != 0 ? numInputs >= 3 : numInputs >= 2))) &&
               numInputs > 1 && inputData[1] != nullptr && !inputData[1]->isEmpty() &&
               inputData[1]->lengthOf() <= 64 && !inputData[1]->isS()) {
      syncInputToHost(1);
      slot.wiring.inputSourceTypes[1] = SOURCE_CONSTANT;
    }
    // Wave 124: Value-independent DATA operands (e.g. CONVOLUTION/MATMUL/NORM/CAST/IDENTITY weights &
    // biases, and floating-point per-element DATA inputs) are never folded as host literals by
    // dispatchSlot. Marking them SOURCE_PLACEHOLDER before describeEager() avoids copying up to
    // kMaxDescribedValues (65,536) weight floats into std::vector<double> per call and keeps
    // SlotDescriptor value-free so recordOpDispatchCache / dynamicExtentTemplateCache hit 100%.
    if (slot.wiring.inputSourceTypes != nullptr) {
      const bool valueIndependentDataCategory =
          eagerSpec->category == kernelspec::KernelCategory::CONVOLUTION ||
          eagerSpec->category == kernelspec::KernelCategory::MATMUL ||
          eagerSpec->category == kernelspec::KernelCategory::NORMALIZATION ||
          eagerSpec->category == kernelspec::KernelCategory::CAST ||
          eagerSpec->category == kernelspec::KernelCategory::IDENTITY;
      const bool valueIndependentFloatPerElem =
          kernelspec::isPerElementCategory(eagerSpec->category) &&
          eagerSpec->name != "polygamma" &&
          !kernelspec::isGradientMap(*eagerSpec);
      if (valueIndependentDataCategory || valueIndependentFloatPerElem) {
        const auto* desc = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
        for (int i = 0; i < numInputs; ++i) {
          if (inputData[i] == nullptr || inputData[i]->isEmpty()) continue;
          if (desc != nullptr) {
            const bool shapeValue =
                desc->declaresShapeValueInputs() &&
                desc->usesInputValuesForShape(i, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs);
            const bool controlInput =
                desc->inputRole(i, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs) !=
                sd::ops::InputRole::DATA;
            if (shapeValue || controlInput) continue;
          }
          if (valueIndependentDataCategory || DataTypeUtils::isR(inputData[i]->dataType())) {
            slot.wiring.inputSourceTypes[i] = SOURCE_PLACEHOLDER;
          }
        }
      }
    }
  }
  const kernelspec::DeviceProfile& baseProfile = deviceContext.profile();
  kernelspec::DeviceProfile restrictedProfile;
  const kernelspec::DeviceProfile& device =
      kernelspec::deviceProfileOverrideActive()
          ? (restrictedProfile = kernelspec::restrictDeviceProfile(baseProfile))
          : baseProfile;
  const kernelspec::SlotDescriptor described = kernelspec::describeEager(device, call);

  try {
    VulkanExecutionStreamGuard streamGuard(&stream);
    ScopedEagerCaptureHint eagerCaptureHint;
    const int replayDeviceId = stream.deviceId();
    const kernelspec::KernelSpec* const postSpec = eagerSpec;
    const bool isNmsCompaction =
        postSpec != nullptr &&
        postSpec->compactionKind == kernelspec::KernelSpec::CompactionKind::NON_MAX_SUPPRESSION;
    const bool mayUseRandomGenerator =
        postSpec == nullptr ||
        postSpec->legacyFamily == LEGACY_RANDOM ||
        postSpec->constantGenExpansion == kernelspec::ConstantGenExpansion::RNG ||
        postSpec->tokenSamplerExpansion != kernelspec::TokenSamplerExpansion::NONE ||
        postSpec->randomSeedArgument >= 0 ||
        postSpec->randomStreamRootSeed != 0 ||
        postSpec->randomLocalStreamSeedArgument >= 0;

    // Single-command-buffer fused eager batching when a deferred step submission
    // window is active on this thread (e.g. DSP slot_by_slot execution on Pi 4B V3D
    // and desktop GPUs). Collapses up to kMaxFusedEagerBatchOps consecutive
    // device-resident eager ops into one VkCommandBuffer + one VulkanSegmentRecorder
    // + one recycled VkDescriptorPool, avoiding per-op DRM CSD job submissions and
    // per-op command-buffer reset/begin/end overhead.
    // Note: executeCustomOp always forwards &context.randomGenerator(), so gate
    // on whether the op's KernelSpec row may draw from a RandomGenerator rather
    // than raw pointer non-nullness (and flush immediately if a composite row
    // unexpectedly consumes a generator).
    bool canFuseIntoBatch = vulkanDeviceDeferredActiveOnThisThread(replayDeviceId) &&
                            (!mayUseRandomGenerator || randomState == nullptr) && !isNmsCompaction;
    if (canFuseIntoBatch && inputData != nullptr) {
      for (int i = 0; i < numInputs; ++i) {
        NDArray* in = inputData[i];
        if (in != nullptr && !in->isEmpty() && !in->isActualOnDeviceSide()) {
          canFuseIntoBatch = false;
          break;
        }
      }
    }
    if (canFuseIntoBatch && outputData != nullptr) {
      for (int o = 0; o < numOutputs; ++o) {
        NDArray* out = outputData[o];
        if (out != nullptr && !out->isEmpty() && !out->isActualOnDeviceSide() &&
            !kernelspec::layoutCoversDataBuffer(out)) {
          canFuseIntoBatch = false;
          break;
        }
      }
    }

    if (canFuseIntoBatch) {
      // Flush this thread's open coalesced transfer batches into deferredCommandBuffers_
      // BEFORE publishing any op into the process-global ActiveEagerBatch registry.
      // Otherwise another thread (e.g. a GC/finalizer reclaiming a Vulkan buffer) can
      // flush and submit this eager batch via submitCompute() before this thread flushes
      // its thread-local tlOpenTransferBatches holding the H2D/D2D inputs this op reads.
      sd::graph::vulkanFlushTransferBatchesForDevice(replayDeviceId);
      const std::thread::id self = std::this_thread::get_id();
      ActiveEagerBatch batch;
      uint64_t inFlightId = 0;
      const bool reusedBatch =
          checkoutEagerBatch(self, replayDeviceId, &stream, compilationPolicy, batch, inFlightId);
      ScopedInFlightEagerBatchRelease inFlightGuard{inFlightId, inFlightId != 0};
      if (!reusedBatch) {
        batch.ownerThread = self;
        batch.deviceId = replayDeviceId;
        batch.stream = &stream;
        batch.policy = compilationPolicy;
        batch.handle = acquireEagerReplayHandle(replayDeviceId);
        if (!batch.handle->beginCapture(&stream)) {
          setError(errorMessage, "Vulkan eager command capture could not begin for " +
                                     opLabel() + ": " +
                                     batch.handle->lastReplayFailureReason());
          return Status::KERNEL_FAILURE;
        }
        batch.recorder = std::make_unique<VulkanSegmentRecorder>(batch.handle.get(), compilationPolicy);
        batch.opCount = 0;
      }
      const int prevDispatches = batch.handle->getNumDispatches();
      const size_t prevNoOps = batch.recorder->deliberateNoOpCount();
      VulkanSegmentRecorder::HostGuardArrays hostGuards;
      hostGuards.externalInputs = inputData;
      hostGuards.numExternalInputs = numInputs;
      hostGuards.outputSlots = outputData;
      hostGuards.numOutputSlots = numOutputs;
      bool recordOk = false;
      {
        ScopedRecordingEagerBatch recordingGuard;
        recordOk = batch.recorder->recordOp(described, slot, inputData, numInputs, outputData, numOutputs, randomState,
                                            &hostGuards);
      }
      if (!recordOk) {
        const std::string reason = batch.recorder->lastRecordFailureReason();
        const std::string hostGuardFailure = batch.recorder->lastHostGuardFailure();
        const bool admissionRejected = batch.recorder->lastRecordAdmissionRejected();
        if (batch.opCount > 0 && batch.handle->getNumDispatches() == prevDispatches) {
          markInFlightEagerBatchFlushing(inFlightId);
          (void)flushDetachedEagerBatch(std::move(batch));
        } else {
          batch.recorder.reset();
        }
        if (!hostGuardFailure.empty()) {
          setError(errorMessage, hostGuardFailure);
          return Status::BAD_PARAMS;
        }
        if (admissionRejected) {
          setError(errorMessage, "Vulkan eager execution does not support " +
                                     (reason.empty() ? opLabel() : reason));
          return Status::VALIDATION;
        }
        setError(errorMessage, "Vulkan eager recording failed: recordOp failed: " +
                                   (reason.empty() ? opLabel() : reason));
        return Status::KERNEL_FAILURE;
      }
      const int newDispatches = batch.handle->getNumDispatches();
      if (newDispatches <= prevDispatches) {
        if (batch.recorder->deliberateNoOpCount() > prevNoOps) {
          if (batch.opCount > 0) {
            parkOpenEagerBatch(std::move(batch), inFlightId);
            inFlightGuard.active = false;
          } else {
            batch.recorder.reset();
            releaseEagerReplayHandle(replayDeviceId, std::move(batch.handle));
          }
          return Status::OK;
        }
        if (batch.opCount > 0) {
          markInFlightEagerBatchFlushing(inFlightId);
          (void)flushDetachedEagerBatch(std::move(batch));
        } else {
          batch.recorder.reset();
        }
        setError(errorMessage,
                 "Vulkan eager recording or finalization failed: recordOp "
                 "produced zero dispatches for " + opLabel());
        return Status::KERNEL_FAILURE;
      }
      if (inputData != nullptr) {
        for (int i = 0; i < numInputs; ++i) {
          if (inputData[i] != nullptr && inputData[i]->dataBuffer() != nullptr) {
            batch.referencedBuffers.insert(inputData[i]->dataBuffer());
            if (void* tok = inputData[i]->dataBuffer()->special()) batch.referencedTokens.insert(tok);
          }
        }
      }
      if (outputData != nullptr) {
        for (int o = 0; o < numOutputs; ++o) {
          if (outputData[o] != nullptr && outputData[o]->dataBuffer() != nullptr) {
            batch.referencedBuffers.insert(outputData[o]->dataBuffer());
            if (void* tok = outputData[o]->dataBuffer()->special()) batch.referencedTokens.insert(tok);
          }
        }
      }
      const bool mayMutateInputs =
          inputData != nullptr && numInputs > 0 && postSpec != nullptr &&
          ((postSpec->indexMovement.indexOperand >= 0 &&
            postSpec->indexMovement.direction == kernelspec::IndexDirection::SCATTER) ||
           postSpec->updaterKind != kernelspec::OptimizerUpdaterKind::NONE ||
           postSpec->kvCacheExpansion != kernelspec::KvCacheExpansion::NONE ||
           postSpec->tadSlotMoves || postSpec->sliceWindowScatter);
      if (!batch.hostMirroredBuffers.empty()) {
        auto eraseMirrored = [&](const DataBuffer* target) {
          auto& hm = batch.hostMirroredBuffers;
          for (size_t idx = 0; idx < hm.size();) {
            if (hm[idx] == target) {
              hm[idx] = hm.back();
              hm.pop_back();
            } else {
              ++idx;
            }
          }
        };
        if (outputData != nullptr) {
          for (int o = 0; o < numOutputs; ++o) {
            if (outputData[o] != nullptr && outputData[o]->dataBuffer() != nullptr) {
              eraseMirrored(outputData[o]->dataBuffer());
            }
          }
        }
        if (mayMutateInputs) {
          for (int i = 0; i < numInputs; ++i) {
            if (inputData[i] != nullptr && inputData[i]->dataBuffer() != nullptr) {
              eraseMirrored(inputData[i]->dataBuffer());
            }
          }
        }
      }
      // Stamp only this op's written outputs (and mutating inputs) while the
      // batch remains open instead of rescanning all O(N) prior bindings on
      // every appended op; flushDetachedEagerBatch still calls full
      // markReplayOutputs() right after replay(stream) submits the batch.
      if (outputData != nullptr) {
        for (int o = 0; o < numOutputs; ++o) {
          if (outputData[o] != nullptr && outputData[o]->dataBuffer() != nullptr) {
            outputData[o]->dataBuffer()->writeSpecial();
          }
        }
      }
      if (mayMutateInputs) {
        for (int i = 0; i < numInputs; ++i) {
          if (inputData[i] != nullptr && inputData[i]->dataBuffer() != nullptr) {
            inputData[i]->dataBuffer()->writeSpecial();
          }
        }
      }
      if (const DataBuffer* mirrored = mirrorShapeMetadataOutputToHost(postSpec, described, outputData, numOutputs)) {
        auto& hm = batch.hostMirroredBuffers;
        if (std::find(hm.begin(), hm.end(), mirrored) == hm.end()) {
          hm.push_back(mirrored);
        }
      }
      ++tlsEagerReplayCount;
      ++batch.opCount;
      // Note: bindsKernelStatusRecord() is still published by flushDetachedEagerBatch
      // (at segment/stream/token_ref/max_ops boundaries) and the device status record
      // is monotonic (first error wins), so avoiding a premature mid-batch flush
      // eliminates 6+ tiny 1..7 op submits per Piper sentence without losing status checks.
      if (batch.opCount >= kMaxFusedEagerBatchOps || vulkanRecorderLastOpUsedGenerator()) {
        const char* flushWhy = batch.opCount >= kMaxFusedEagerBatchOps ? "max_ops" : "generator";
        markInFlightEagerBatchFlushing(inFlightId);
        if (!flushDetachedEagerBatch(std::move(batch), flushWhy)) {
          setError(errorMessage, "Vulkan eager fused batch submission failed for " + opLabel());
          return Status::KERNEL_FAILURE;
        }
      } else {
        parkOpenEagerBatch(std::move(batch), inFlightId);
        inFlightGuard.active = false;
      }
      return Status::OK;
    }

    // Non-batchable eager op: flush any open fused batch on this stream first so
    // exact FIFO stream ordering is preserved before recording this solo op.
    vulkanEagerFlushBatchesForStream(&stream);

    // Reuse an idle per-device handle (keeping its VkCommandPool + VkCommandBuffer
    // warm instead of vkCreateCommandPool/vkDestroyCommandPool on every eager op).
    auto handle = acquireEagerReplayHandle(replayDeviceId);
    if (!handle->beginCapture(&stream)) {
      setError(errorMessage, "Vulkan eager command capture could not begin for " +
                                 opLabel() + ": " +
                                 handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }

    auto recorder = std::make_unique<VulkanSegmentRecorder>(handle.get(), compilationPolicy);
    // No plan validates this call's ADR-0145 runtime operand guards (index
    // operands, a layout program's tensor bounds): the recorder checks them
    // from this single-invocation plan's own arrays before recording, so a
    // rejected call never writes its output.
    VulkanSegmentRecorder::HostGuardArrays hostGuards;
    hostGuards.externalInputs = inputData;
    hostGuards.numExternalInputs = numInputs;
    hostGuards.outputSlots = outputData;
    hostGuards.numOutputSlots = numOutputs;
    if (!recorder->recordOp(described, slot, inputData, numInputs, outputData, numOutputs, randomState,
                            &hostGuards)) {
      const std::string& reason = recorder->lastRecordFailureReason();
      if (!recorder->lastHostGuardFailure().empty()) {
        setError(errorMessage, recorder->lastHostGuardFailure());
        return Status::BAD_PARAMS;
      }
      if (recorder->lastRecordAdmissionRejected()) {
        setError(errorMessage, "Vulkan eager execution does not support " +
                                   (reason.empty() ? opLabel() : reason));
        return Status::VALIDATION;
      }
      setError(errorMessage, "Vulkan eager recording failed: recordOp failed: " +
                                 (reason.empty() ? opLabel() : reason));
      return Status::KERNEL_FAILURE;
    }
    if (handle->getNumDispatches() <= 0) {
      // An empty execution or a resolved alias records no work on purpose and
      // submits nothing; only an unexplained empty recording fails.
      if (recorder->deliberateNoOpCount() > 0) return Status::OK;
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: recordOp "
               "produced zero dispatches for " + opLabel());
      return Status::KERNEL_FAILURE;
    }
    if (!handle->endCapture(&stream)) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: endCapture "
               "failed for " + opLabel() + ": " +
                   handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }
    if (!handle->finalize()) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: finalize "
               "failed for " + opLabel() + ": " +
                   handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }
    if (!recorder->prepareReplayInputs(&stream)) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: "
               "prepareReplayInputs failed for " + opLabel() + ": " +
                   recorder->lastPrepareReplayInputsFailureReason());
      return Status::KERNEL_FAILURE;
    }

    handle->setRecorder(std::move(recorder));
    if (!handle->replay(&stream)) {
      setError(errorMessage, "Vulkan eager command submission failed for " +
                                 opLabel() + ": " +
                                 handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }

    handle->getRecorder()->markReplayOutputs();
    (void)mirrorShapeMetadataOutputToHost(postSpec, described, outputData, numOutputs);
    ++tlsEagerReplayCount;
    // Non-max suppression sizes its eager output to capacity [min(maxOut, N)] before launch and narrows
    // the view to the selected count written in compactionTotalScratch (matching nonMaxSuppressionOp).
    if (postSpec != nullptr &&
        postSpec->compactionKind == kernelspec::KernelSpec::CompactionKind::NON_MAX_SUPPRESSION &&
        numOutputs >= 1 && outputData != nullptr && outputData[0] != nullptr && !outputData[0]->isEmpty()) {
      int scratchIdx = -1;
      size_t byteOffset = 0;
      if (handle->getRecorder()->compactionTotalScratchForSlot(-1, scratchIdx, byteOffset)) {
        void* deviceToken = nullptr;
        size_t scratchBytes = 0;
        if (!handle->getRecorder()->scratchBindingAt(static_cast<size_t>(scratchIdx), deviceToken, scratchBytes) ||
            deviceToken == nullptr || byteOffset + sizeof(LongType) > scratchBytes) {
          setError(errorMessage, "Vulkan eager NMS count scratch binding invalid for " + opLabel());
          return Status::KERNEL_FAILURE;
        }
        const VkResult waitResult = handle->waitForReplayIdle();
        if (waitResult != VK_SUCCESS) {
          setError(errorMessage, "Vulkan eager NMS waitForReplayIdle failed for " + opLabel());
          return Status::KERNEL_FAILURE;
        }
        LongType trueCount = 0;
        if (!VulkanMemoryPool::getInstance().copyDeviceToHost(
                &trueCount, static_cast<uint8_t*>(deviceToken) + byteOffset, sizeof(LongType))) {
          setError(errorMessage, "Vulkan eager NMS count readback failed for " + opLabel());
          return Status::KERNEL_FAILURE;
        }
        const LongType capacity = outputData[0]->lengthOf();
        if (trueCount < 0 || trueCount > capacity) {
          setError(errorMessage, "Vulkan eager NMS reported invalid selected count " + std::to_string(trueCount) +
                                     " for capacity " + std::to_string(capacity));
          return Status::KERNEL_FAILURE;
        }
        if (trueCount < capacity) {
          std::vector<LongType> emptyShape = {0};
          outputData[0]->setShapeInfo(
              trueCount == 0
                  ? ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(DataType::INT32, emptyShape)
                  : ConstantShapeHelper::getInstance().vectorShapeInfo(trueCount, DataType::INT32));
        }
      }
    }
    // A dispatch that bound the kernel status record publishes it after its replay, like a CUDA producer, so the
    // next op on the device surfaces a refusal (DeclarableOp's surfaceKernelStatus). No host wait.
    if (handle->getRecorder()->bindsKernelStatusRecord()) publishVulkanKernelStatus(stream.deviceId(), &stream);

    // CUDA kernel launch semantics: an eager op enqueues and returns. The
    // handle's command buffer, descriptors and workspace are released when the
    // stream retires its replay (stream-ordered, like cudaFreeAsync) instead of
    // by a destructor host wait, which flushed the open deferred step batch
    // and blocked once per eager op. When the stream has nothing in flight
    // the replay already completed and `handle` is released right here.
    std::function<void()> release = [retired = handle, replayDeviceId]() mutable {
      releaseEagerReplayHandle(replayDeviceId, std::move(retired));
    };
    (void)stream.releaseAfterQueuedWork(release);
    // ADR-0145: a host-actual runtime operand is validated from the host above,
    // before the capture is submitted; a device-resident one is checked by the
    // consuming kernel, whose refusal reaches the kernel status record the
    // replay published above. Nothing reads a status word back with a wait.
  } catch (const std::exception& error) {
    setError(errorMessage, "Vulkan eager execution threw for " + opLabel() +
                               ": " + error.what());
    return Status::KERNEL_FAILURE;
  }
  return Status::OK;
}

// The stream an entry point given no explicit stream runs on: the stream
// Context::launchContext() owns when it owns one, else the default execution
// stream of that exact device. Null, with `errorMessage` set, when neither is
// usable (each caller reports that as KERNEL_FAILURE). Every context-stream
// overload resolves its stream here, so they cannot disagree on which stream
// an op runs on.
VulkanExecutionStream* contextExecutionStream(Context& context, std::string* errorMessage) {
  auto* launchContext = context.launchContext();
  if (launchContext == nullptr) {
    setError(errorMessage, "Vulkan eager execution has no launch context");
    return nullptr;
  }
  const int deviceId = launchContext->getDeviceID();
  void* contextOwnedStream = vulkanExecutionStream(launchContext);
  if (contextOwnedStream != nullptr) {
    VulkanExecutionStream* stream = VulkanExecutionStream::fromOpaque(contextOwnedStream, false);
    if (stream == nullptr || !stream->isActive() || stream->deviceId() != deviceId) {
      setError(errorMessage, "Vulkan eager execution received an invalid context-owned stream");
      return nullptr;
    }
    return stream;
  }
  VulkanExecutionStream* stream = VulkanExecutionStream::currentOrDefault(deviceId);
  if (stream == nullptr || !stream->isActive() || stream->deviceId() != deviceId) {
    setError(errorMessage, "Vulkan eager execution could not resolve the exact-device default stream");
    return nullptr;
  }
  return stream;
}

}  // namespace

uint64_t VulkanEagerExecutor::callingThreadReplayCount() {
  return tlsEagerReplayCount;
}

Status VulkanEagerExecutor::execute(LongType descriptorHash, Context& context,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    VulkanExecutionStream* stream = contextExecutionStream(context, errorMessage);
    if (stream == nullptr) return Status::KERNEL_FAILURE;
    return execute(descriptorHash, context, *stream, compilationPolicy,
                   errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::execute(LongType descriptorHash, Context& context,
                                    VulkanExecutionStream& stream,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    if (!stream.isActive()) {
      setError(errorMessage, "Vulkan eager execution received an inactive stream");
      return Status::KERNEL_FAILURE;
    }

    auto* deviceContext = VulkanDeviceContext::getContext(stream.deviceId());
    if (deviceContext == nullptr || deviceContext->isLost()) {
      setError(errorMessage, unusableDeviceContextReason(stream.deviceId(), deviceContext));
      return Status::KERNEL_FAILURE;
    }

    auto* op = ops::OpRegistrator::getInstance().getOperation(descriptorHash);
    if (op == nullptr || op->getOpDescriptor() == nullptr) {
      setError(errorMessage,
               "Vulkan eager execution could not resolve descriptor hash " +
                   std::to_string(descriptorHash));
      return Status::VALIDATION;
    }

    auto& inputs = context.fastpath_in();
    auto& contextOutputs = context.fastpath_out();
    std::vector<NDArray*> inplaceOutputs;
    bool useInplaceOutputs = false;
    // On CPU/CUDA, in-place OpContext calls with no caller-bound outputs resolve
    // their outputs lazily inside the op body via DeclarableOp::getZ(block, o)
    // (returning inputs[o] when dtypes match, or allocating and publishing a fresh
    // promoted output when the descriptor promotes the dtype). Vulkan eager
    // dispatch reads outputs directly instead of entering the op body, so resolve
    // in-place outputs through the same DeclarableOp::getZ authority here.
    auto hasStringDataOperand = [&]() -> bool {
      for (NDArray* arr : inputs) {
        if (arr != nullptr && arr->isS()) return true;
      }
      for (NDArray* arr : contextOutputs) {
        if (arr != nullptr && arr->isS()) return true;
      }
      return false;
    };
    const bool isStringDataOp = hasStringDataOperand();

    if (context.isInplace() && !isStringDataOp &&
        !op->getOpDescriptor()->hasAnyTrait(sd::ops::OP_TRAIT_NATIVE_HOST_LOOP)) {
      const int declaredOut = op->getOpDescriptor()->getNumberOfOutputs();
      const int targetOutCount =
          !contextOutputs.empty()
              ? static_cast<int>(contextOutputs.size())
              : (declaredOut > 0 ? declaredOut : (inputs.empty() ? 0 : 1));
      if (targetOutCount > 0 && static_cast<size_t>(targetOutCount) <= inputs.size()) {
        inplaceOutputs.resize(static_cast<size_t>(targetOutCount), nullptr);
        for (int o = 0; o < targetOutCount; ++o) {
          inplaceOutputs[static_cast<size_t>(o)] = op->getZ(context, o);
        }
        useInplaceOutputs = true;
      }
    }
    auto& resolvedOutputs = useInplaceOutputs ? inplaceOutputs : contextOutputs;

    // View and identity operations are metadata-only when the framework has
    // installed outputs that share their source buffers. Dispatching a writing
    // kernel against those aliases would corrupt unread input elements. CUDA and
    // the generic op bodies treat this state as complete; Vulkan follows the same
    // descriptor-trait contract, and replay records only downstream device work.
    //
    // This must come before admission: OP_TRAIT_NATIVE_HOST_LOOP ops (handled
    // below) have no lane program by design, and admission would reject them
    // with VALIDATION before ever reaching that bypass.
    if (op->getOpDescriptor()->hasAnyTrait(
            sd::ops::OP_TRAIT_VIEW_PRODUCING | sd::ops::OP_TRAIT_IDENTITY) &&
        outputsAreResolvedAliases(inputs, resolvedOutputs)) {
      return Status::OK;
    }

    // Divergent control ops (e.g. Switch: signal + condition -> branch 0/1) route
    // the signal into the selected output branch and record the branch on Context.
    // Their KernelSpec row stays a body-less CONTROL row (form=NONE).
    if (op->getOpDescriptor()->isDivergent() && inputs.size() == 2 && resolvedOutputs.size() == 2) {
      if (inputs[0] == nullptr || inputs[1] == nullptr) {
        setError(errorMessage, "Divergent control op received null input");
        return Status::BAD_INPUT;
      }
      if (DataTypeUtils::isS(inputs[1]->dataType())) {
        setError(errorMessage, "Divergent control op input [1] cannot be a string array");
        return Status::BAD_INPUT;
      }
      inputs[1]->syncToHost();
      const int branch = inputs[1]->e<int>(0) == 0 ? 0 : 1;
      context.setBranch(branch);
      NDArray* target = resolvedOutputs[static_cast<size_t>(branch)];
      if (target != nullptr) {
        target->assign(inputs[0]);
      }
      return Status::OK;
    }

    // Host-orchestrated control loops (e.g. autoregressive_decode) drive a
    // variable number of backend-owned plan replays with per-step,
    // data-dependent host branching (sampled-token readback, stop-sequence
    // matching). That control flow cannot be expressed as a single bounded
    // Vulkan catalog/SPIR-V recipe, so these ops opt out of the catalog
    // entirely via OP_TRAIT_NATIVE_HOST_LOOP and run their own
    // validateAndExecute() body directly - the same body CPU/CUDA builds
    // call for every op.
    if (op->getOpDescriptor()->hasAnyTrait(sd::ops::OP_TRAIT_NATIVE_HOST_LOOP)) {
      // validateAndExecute() runs the same generic op body CPU/CUDA call for
      // every op; on those backends DeclarableOp::execute() wraps that call in
      // its own try/catch so a REQUIRE_TRUE/THROW_EXCEPTION diagnostic reaches
      // the caller. Vulkan's execCustomOp2 reaches this bypass directly
      // (it never goes through DeclarableOp::execute()), so without an
      // equivalent catch here the exception's message never reaches the local
      // errorMessage out-param: execCustomOp2 sees status != OK with an empty
      // errorMessage and overwrites whatever safeSetErrorContext() already
      // published with its generic "...without a diagnostic" fallback. Catch
      // and publish the real message here, mirroring recordAndExecuteSlot()'s
      // established pattern below.
      try {
        // Clear any diagnostic left behind by an earlier, unrelated stage on
        // this thread (e.g. shape pre-pass/slot-recording work earlier in this
        // same execCustomOp2 call, or a prior op's exec that published onto
        // this device's ErrorReference but was otherwise non-fatal). Without
        // this, a non-OK status returned below with no fresh publish would
        // have us surface that leftover message as if it were this op's own
        // cause. This mirrors clearLastError()'s own reset (setErrorCode(0) +
        // setErrorMessage("")) - the same idiom CPU/CUDA rely on implicitly,
        // since the Java-side exec wrapper calls clearLastError() before every
        // native dispatch and DeclarableOp::execute() never outlives that
        // single dispatch on those backends.
        LaunchContext::defaultContext()->errorReference()->setErrorCode(0);
        LaunchContext::defaultContext()->errorReference()->setErrorMessage("");
        const Status hostLoopStatus = op->validateAndExecute(context);
        if (hostLoopStatus != Status::OK) {
          // validateAndExecute() can also signal failure by RETURNING a
          // non-OK status directly, with no exception thrown (e.g. a
          // REQUIRE_TRUE/safeSetErrorContext path deeper in the op body that
          // already published a diagnostic onto this device's ErrorReference
          // instead of throwing). The catch block above only helps when an
          // exception is actually thrown; without this, errorMessage stays
          // empty here and execCustomOp2 loses the real diagnostic to its
          // generic "...without a diagnostic" fallback. Pull whatever was
          // already published first, matching DeclarableOp::execute()'s
          // CPU/CUDA behavior of never losing a REQUIRE_TRUE message to a
          // status-only check.
          const char* published =
              LaunchContext::defaultContext()->errorReference()->errorMessage();
          std::string message;
          if (published != nullptr && published[0] != '\0') {
            message = published;
          } else {
            message = "op '";
            message += op->getOpName() != nullptr ? *op->getOpName()
                                                   : std::string("<unnamed>");
            message += "' returned status " +
                       std::to_string(static_cast<int>(hostLoopStatus));
          }
          setError(errorMessage, message);
        }
        return hostLoopStatus;
      } catch (const std::exception& error) {
        std::string message = "Vulkan eager execution (native host loop) threw for '";
        message += op->getOpName() != nullptr ? *op->getOpName() : std::string("<unnamed>");
        message += "': ";
        message += error.what();
        setError(errorMessage, message);
        return Status::KERNEL_FAILURE;
      }
    }

    // Op-name-free string-data execution via INT64 token-index substitution:
    // UTF8/UTF16/UTF32 tensors hold variable-length host-encoded string buffers
    // with no SPIR-V element representation. Replace each string operand with an
    // INT64 tensor of identical shape carrying ((sourceIdx + 1) << 48) | elemIdx
    // (0 reserved for empty-string fill/default; canonicalized by value when the
    // op is not pure OP_TRAIT_STRUCTURAL_MOVE so equality ops like unique/listdiff
    // compare string values accurately), run the central Vulkan KernelSpec program
    // on INT64 tokens, then materialize each string output via strings::writeMapped.
    if (isStringDataOp) {
      const std::string strOpName = op->getOpName() != nullptr ? *op->getOpName() : std::string("<unnamed>");
      LaunchContext::defaultContext()->errorReference()->setErrorCode(0);
      LaunchContext::defaultContext()->errorReference()->setErrorMessage("");
      if (op->validateDataTypes(context) != Status::OK) {
        const char* published = LaunchContext::defaultContext()->errorReference()->errorMessage();
        setError(errorMessage, (published != nullptr && published[0] != '\0')
                                   ? std::string(published)
                                   : (strOpName + ": data type validation failed"));
        return Status::VALIDATION;
      }
      {
        auto* vDesc = op->getOpDescriptor();
        const int vNumIn = static_cast<int>(inputs.size());
        const int vNumI = context.getIArguments() != nullptr ? static_cast<int>(context.getIArguments()->size()) : 0;
        const std::vector<bool> vEmptyB;
        const auto& vBArgs = context.getBArguments() != nullptr ? *context.getBArguments() : vEmptyB;
        uint32_t predicateMask = 0;
        if (const kernelspec::KernelSpec* strSpec =
                kernelspec::KernelSpecRegistry::getInstance().find(strOpName)) {
          for (const auto& sig : strSpec->signatures) predicateMask |= sig.predicateInputs;
        }
        bool hasStringData = false;
        bool hasNumericData = false;
        int firstStringDataIdx = -1;
        int firstNumericDataIdx = -1;
        for (int i = 0; i < vNumIn; ++i) {
          NDArray* arr = inputs[static_cast<size_t>(i)];
          if (arr == nullptr) continue;
          const auto role = vDesc->inputRole(i, vNumIn, vNumI, vBArgs);
          if (arr->isS() && (role == sd::ops::InputRole::CONTROL || role == sd::ops::InputRole::INDEX)) {
            setError(errorMessage, strOpName + ": STRING_READ_AS_NUMBER: input [" + std::to_string(i) +
                                       "] is a string (" + DataTypeUtils::asString(arr->dataType()) + ")");
            return Status::VALIDATION;
          }
          if ((i < 32 && (predicateMask & (1u << static_cast<uint32_t>(i))) != 0) ||
              !vDesc->checkInputMatch(i, DataType::UTF8)) {
            if (arr->isS()) {
              setError(errorMessage, strOpName + ": input " + std::to_string(i) + " is a string (" +
                                         DataTypeUtils::asString(arr->dataType()) + ") and has no truth value");
              return Status::VALIDATION;
            }
            continue;
          }
          if (role == sd::ops::InputRole::DATA) {
            if (arr->isS()) {
              hasStringData = true;
              if (firstStringDataIdx < 0) firstStringDataIdx = i;
            } else {
              hasNumericData = true;
              if (firstNumericDataIdx < 0) firstNumericDataIdx = i;
            }
          }
        }
        // Strings and numbers never convert into each other on elementwise / stack moves.
        if (vDesc->hasAnyTrait(sd::ops::OP_TRAIT_STACK | sd::ops::OP_TRAIT_BINARY_ELEMENTWISE |
                               sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE)) {
          if (hasStringData && hasNumericData) {
            setError(errorMessage, strOpName + ": input " + std::to_string(firstStringDataIdx) +
                                       " is a string and cannot be mixed with numeric input " +
                                       std::to_string(firstNumericDataIdx));
            return Status::VALIDATION;
          }
        }
        if (vDesc->hasAnyTrait(sd::ops::OP_TRAIT_STACK | sd::ops::OP_TRAIT_BINARY_ELEMENTWISE |
                               sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE | sd::ops::OP_TRAIT_DATA_MOVEMENT) &&
            (hasStringData != hasNumericData)) {
          for (size_t o = 0; o < resolvedOutputs.size(); ++o) {
            NDArray* out = resolvedOutputs[o];
            if (out != nullptr && vDesc->checkOutputMatch(static_cast<int>(o), DataType::UTF8) &&
                out->isS() != hasStringData) {
              const int idx = hasStringData ? firstStringDataIdx : firstNumericDataIdx;
              setError(errorMessage, strOpName + ": input " + std::to_string(idx) +
                                         (hasStringData ? " is a string" : " is numeric") +
                                         " and incompatible with output " + std::to_string(o) + " dtype " +
                                         DataTypeUtils::asString(out->dataType()));
              return Status::VALIDATION;
            }
          }
        }
      }
      std::vector<NDArray*> ownedTokens;
      auto cleanupTokens = [&]() {
        for (NDArray* tmp : ownedTokens) delete tmp;
      };
      try {
        const auto* desc = op->getOpDescriptor();
        const int numIn = static_cast<int>(inputs.size());
        const bool pureStructural = desc->hasAnyTrait(sd::ops::OP_TRAIT_STRUCTURAL_MOVE);

        std::vector<NDArray*> stringSources;
        std::vector<NDArray*> tokenInputs(inputs.size(), nullptr);
        std::unordered_map<std::string, LongType> canonicalToken;
        std::unordered_map<const DataBuffer*, NDArray*> bufferToTokenInput;

        for (int i = 0; i < numIn; ++i) {
          NDArray* arr = inputs[static_cast<size_t>(i)];
          if (arr == nullptr || !arr->isS()) {
            tokenInputs[static_cast<size_t>(i)] = arr;
            continue;
          }
          std::vector<LongType> shp(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
          auto* tok = new NDArray('c', shp, DataType::INT64, arr->getContext());
          ownedTokens.push_back(tok);
          tokenInputs[static_cast<size_t>(i)] = tok;
          {
            const int srcIdx = static_cast<int>(stringSources.size());
            stringSources.push_back(arr);
            if (!arr->isEmpty() && arr->lengthOf() > 0) {
              tok->dataBuffer()->allocatePrimary();
              NDArray::preparePrimaryUse({tok}, {arr});
              const LongType count = arr->lengthOf();
              auto* dst = tok->bufferAsT<LongType>();
              for (LongType elem = 0; elem < count; ++elem) {
                const LongType directTok = (static_cast<LongType>(srcIdx + 1) << 48) | elem;
                if (pureStructural) {
                  dst[elem] = directTok;
                } else {
                  const std::string val = arr->e<std::string>(elem);
                  auto ins = canonicalToken.emplace(val, directTok);
                  dst[elem] = ins.first->second;
                }
              }
              tok->tickWriteHost();
              tok->syncToDevice();
            }
            if (arr->dataBuffer() != nullptr) {
              bufferToTokenInput.emplace(arr->dataBuffer(), tok);
            }
          }
        }

        // Resolve in-place string target if the caller passed no explicit outputs.
        std::vector<NDArray*> stringOutputs = resolvedOutputs;
        if (context.isInplace() && stringOutputs.empty() && !inputs.empty()) {
          stringOutputs.push_back(inputs[0]);
        }

        std::vector<NDArray*> tokenOutputs(stringOutputs.size(), nullptr);
        for (size_t o = 0; o < stringOutputs.size(); ++o) {
          NDArray* out = stringOutputs[o];
          if (out == nullptr || !out->isS()) {
            tokenOutputs[o] = out;
            continue;
          }
          std::vector<LongType> shp(out->shapeOf(), out->shapeOf() + out->rankOf());
          auto* tokOut = new NDArray('c', shp, DataType::INT64, out->getContext());
          ownedTokens.push_back(tokOut);
          tokenOutputs[o] = tokOut;
          if (!out->isEmpty() && out->lengthOf() > 0) {
            tokOut->dataBuffer()->allocatePrimary();
            const LongType bytes = out->lengthOf() * static_cast<LongType>(sizeof(LongType));
            auto aliasIt = out->dataBuffer() != nullptr ? bufferToTokenInput.find(out->dataBuffer())
                                                        : bufferToTokenInput.end();
            if (aliasIt != bufferToTokenInput.end() && aliasIt->second->lengthOf() == out->lengthOf() &&
                aliasIt->second->buffer() != nullptr) {
              std::memcpy(tokOut->buffer(), aliasIt->second->buffer(), static_cast<size_t>(bytes));
            } else {
              std::memset(tokOut->buffer(), 0, static_cast<size_t>(bytes));
            }
            tokOut->tickWriteHost();
            tokOut->syncToDevice();
          }
        }

        Context tokenContext(context.nodeId());
        tokenContext.setInputArrays(static_cast<int>(tokenInputs.size()), tokenInputs.data(), false);
        tokenContext.setOutputArrays(static_cast<int>(tokenOutputs.size()), tokenOutputs.data(), false);
        tokenContext.markInplace(false);
        if (context.getIArguments() != nullptr && !context.getIArguments()->empty()) {
          tokenContext.setIArguments(*context.getIArguments());
        }
        if (context.getTArguments() != nullptr && !context.getTArguments()->empty()) {
          tokenContext.setTArguments(*context.getTArguments());
        }
        if (context.getBArguments() != nullptr && !context.getBArguments()->empty()) {
          tokenContext.setBArguments(*context.getBArguments());
        }
        if (context.getDArguments() != nullptr && !context.getDArguments()->empty()) {
          std::vector<DataType> dArgs = *context.getDArguments();
          for (DataType& dt : dArgs) {
            if (DataTypeUtils::isS(dt)) dt = DataType::INT64;
          }
          tokenContext.setDArguments(dArgs);
        }

        const Status tokenStatus =
            execute(descriptorHash, tokenContext, stream, compilationPolicy, errorMessage);
        if (tokenStatus != Status::OK) {
          cleanupTokens();
          return tokenStatus;
        }

        stream.synchronize();
        const char* opName = op->getOpName() != nullptr ? op->getOpName()->c_str() : "string_op";
        constexpr LongType kElemMask = (LongType{1} << 48) - 1;
        for (size_t o = 0; o < stringOutputs.size(); ++o) {
          NDArray* out = stringOutputs[o];
          if (out == nullptr || !out->isS() || out->isEmpty() || out->lengthOf() == 0) continue;
          NDArray* tokOut = tokenOutputs[o];
          tokOut->syncToHost();
          const LongType count = out->lengthOf();
          const auto* outTok = tokOut->bufferAsT<LongType>();
          std::vector<strings::SourceElement> map(static_cast<size_t>(count));
          for (LongType idx = 0; idx < count; ++idx) {
            const LongType t = outTok[idx];
            if (t == 0) {
              map[static_cast<size_t>(idx)] = strings::SourceElement{-1, 0};
            } else {
              const int src = static_cast<int>(t >> 48) - 1;
              const LongType elem = t & kElemMask;
              if (src < 0 || src >= static_cast<int>(stringSources.size())) {
                cleanupTokens();
                setError(errorMessage, std::string("Vulkan string execution produced invalid source token for op '") +
                                           opName + "'");
                return Status::KERNEL_FAILURE;
              }
              map[static_cast<size_t>(idx)] = strings::SourceElement{src, elem};
            }
          }
          strings::writeMapped(opName, stringSources, *out, map);
        }
        cleanupTokens();
        return Status::OK;
      } catch (const std::exception& error) {
        cleanupTokens();
        setError(errorMessage, std::string("Vulkan string execution threw for '") +
                                   (op->getOpName() != nullptr ? *op->getOpName() : std::string("<unnamed>")) +
                                   "': " + error.what());
        return Status::KERNEL_FAILURE;
      }
    }

    // The context generator is the framework RNG of this call (Java copies
    // Nd4j.getRandom()'s states in and back out). A slot consumes it exactly
    // when its central dispatch carries RUNTIME_STATE operands
    // (RowDispatch::runtimeState); the replay advances it by the dispatch's
    // draw count, exactly as the CPU/CUDA op body does.
    // The central eager entry binds identity (descriptor traits, structural
    // iArgs), frozen arguments (argument-gated random state resolved), the
    // one-shot wiring and any prior output a GEMM reads.
    kernelspec::EagerInvocation call(kernelspec::eagerOpIdentity(op, descriptorHash), context, resolvedOutputs,
                                     SOURCE_CONSTANT, &context.randomGenerator());
    bindPlanInputSources(call, context);
    call.slot.targetDeviceId = stream.deviceId();
    const Status execStatus = recordAndExecuteSlot(call, stream, *deviceContext, &context.randomGenerator(),
                                                   compilationPolicy, errorMessage);
    if (execStatus == Status::OK && context.isInplace()) {
      for (NDArray* out : resolvedOutputs) {
        if (out != nullptr && !out->isEmpty() && out->buffer() == nullptr) {
          out->syncToHost();
        }
      }
    }
    return execStatus;
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::execute(int legacyType, int opNum,
                                    Context& context,
                                    VulkanExecutionStream& stream,
                                    RandomGenerator* randomState,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    if (!stream.isActive()) {
      setError(errorMessage, "Vulkan eager execution received an inactive stream");
      return Status::KERNEL_FAILURE;
    }

    auto* deviceContext = VulkanDeviceContext::getContext(stream.deviceId());
    if (deviceContext == nullptr || deviceContext->isLost()) {
      setError(errorMessage, unusableDeviceContextReason(stream.deviceId(), deviceContext));
      return Status::KERNEL_FAILURE;
    }

    // The legacy tuple's one identity: its KernelSpec row or registered alias.
    const kernelspec::EagerIdentity identity = kernelspec::eagerLegacyIdentity(legacyType, opNum);
    if (!identity.rejection.empty()) {
      setError(errorMessage, "Vulkan eager execution does not support legacy type " +
                                 std::to_string(legacyType) + " opNum " + std::to_string(opNum) + ": " +
                                 identity.rejection);
      return Status::VALIDATION;
    }

    kernelspec::EagerInvocation call(identity, context, context.fastpath_out(), SOURCE_CONSTANT, randomState);
    bindPlanInputSources(call, context);
    call.slot.targetDeviceId = stream.deviceId();
    return recordAndExecuteSlot(call, stream, *deviceContext, randomState, compilationPolicy, errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::execute(int legacyType, int opNum, Context& context, RandomGenerator* randomState,
                                    const GraphCompilationPolicy& compilationPolicy, std::string* errorMessage) {
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    VulkanExecutionStream* stream = contextExecutionStream(context, errorMessage);
    if (stream == nullptr) return Status::KERNEL_FAILURE;
    return execute(legacyType, opNum, context, *stream, randomState, compilationPolicy, errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::executeResolvedRow(const kernelspec::KernelSpec* resolvedRow, Context& context,
                                               VulkanExecutionStream& stream, RandomGenerator* randomState,
                                               const GraphCompilationPolicy& compilationPolicy, int8_t inputSource,
                                               std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    if (resolvedRow == nullptr) {
      setError(errorMessage, "Vulkan eager execution received a null resolved row");
      return Status::VALIDATION;
    }
    if (!stream.isActive()) {
      setError(errorMessage, "Vulkan eager execution received an inactive stream");
      return Status::KERNEL_FAILURE;
    }

    auto* deviceContext = VulkanDeviceContext::getContext(stream.deviceId());
    if (deviceContext == nullptr || deviceContext->isLost()) {
      setError(errorMessage, unusableDeviceContextReason(stream.deviceId(), deviceContext));
      return Status::KERNEL_FAILURE;
    }

    // No descriptor hash, no legacy tuple, no ops::DeclarableOp: `resolvedRow`
    // is this call's whole identity (RowDispatch.h's dispatchSlot honors it
    // directly, never calling metaOpRow).
    kernelspec::EagerIdentity identity;
    identity.resolvedRow = resolvedRow;
    identity.opName = resolvedRow->name;
    identity.traits = resolvedRow->traits;

    if (inputSource != SOURCE_CONSTANT && inputSource != SOURCE_PLACEHOLDER) {
      setError(errorMessage, "Vulkan eager execution of '" + resolvedRow->name +
                                 "' takes SOURCE_CONSTANT or SOURCE_PLACEHOLDER operands, not source " +
                                 std::to_string(static_cast<int>(inputSource)));
      return Status::VALIDATION;
    }
    kernelspec::EagerInvocation call(identity, context, context.fastpath_out(), inputSource, randomState);
    call.slot.targetDeviceId = stream.deviceId();
    return recordAndExecuteSlot(call, stream, *deviceContext, randomState, compilationPolicy, errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::executeResolvedRow(const kernelspec::KernelSpec* resolvedRow, Context& context,
                                               RandomGenerator* randomState,
                                               const GraphCompilationPolicy& compilationPolicy, int8_t inputSource,
                                               std::string* errorMessage) {
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    VulkanExecutionStream* stream = contextExecutionStream(context, errorMessage);
    if (stream == nullptr) return Status::KERNEL_FAILURE;
    return executeResolvedRow(resolvedRow, context, *stream, randomState, compilationPolicy, inputSource,
                              errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

}  // namespace graph

namespace ops {

// Declared (forward-declared, without pulling in VulkanEagerExecutor.h) in
// op_boilerplate.h's SD_VULKAN branch of SD_DECLARABLE_OP_EXECUTION_IMPL: the
// body every *ordinary* declarable op's validateAndExecute() forwards to on
// Vulkan, instead of unconditionally throwing. Mirrors DeclarableOp.cpp's own
// SD_VULKAN branch of execute() (DeclarableOp.cpp:1207-1223) exactly, so an
// op the Vulkan catalog does not cover gets the same clean
// Status::VALIDATION rejection the sanctioned DeclarableOp::execute() path
// already produces, and any op the catalog does cover actually executes.
sd::Status vulkanRouteOrdinaryOpExecution(sd::LongType opHash, sd::graph::Context& block) {
  const sd::graph::GraphCompilationPolicy standalonePolicy =
      sd::graph::GraphCompilationPolicy::standaloneEagerOp();
  return sd::graph::VulkanEagerExecutor::execute(
      opHash, block,
      block.compilationPolicy() != nullptr ? *block.compilationPolicy() : standalonePolicy);
}

}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
