/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/ArrayOptions.h>
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <array/InteropDataBuffer.h>
#include <array/NDArray.h>
#include <dsp/NativeOpsDsp.h>
#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDiagnostics.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <legacy/impl/EagerCallAdmission.h>
#include <legacy/impl/LegacyOpExecution.h>
#include <legacy/vulkan/NativeOpsVulkan.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <vector>


namespace {

bool validDeviceId(int deviceId) {
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  return manager.initialize() && deviceId >= 0 &&
         deviceId < manager.deviceCount();
}

void setNativeError(sd::Status status, const std::string& message) {
  safeSetErrorContext(static_cast<int>(status), message.c_str());
}

sd::LongType opaqueHandleValue(VkCommandPool handle) {
  uint64_t value = 0;
  static_assert(sizeof(handle) <= sizeof(value),
                "VkCommandPool does not fit in NativeOps handle type");
  std::memcpy(&value, &handle, sizeof(handle));
  return static_cast<sd::LongType>(value);
}

bool resolveCopyOwner(void* dst, void* src, int direction, int& ownerDevice,
                      std::string& error) {
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  sd::graph::VulkanAllocRecord dstRecord;
  sd::graph::VulkanAllocRecord srcRecord;
  // The host side of a copy is read or written through its pointer, and a
  // device-local allocation's pointer is a registry token, not memory.
  switch (direction) {
    case 0:
      if (!pool.isHostAddressable(dst) || !pool.isHostAddressable(src)) {
        error = "Vulkan H2H endpoints must be host memory, not device-local allocations";
        return false;
      }
      ownerDevice = sd::graph::VulkanDeviceManager::currentDeviceId();
      return validDeviceId(ownerDevice);
    case 1:
      if (!pool.queryRecord(dst, dstRecord)) {
        error = "Vulkan H2D destination is not owned by VulkanMemoryPool";
        return false;
      }
      if (!pool.isHostAddressable(src)) {
        error = "Vulkan H2D source is a device-local allocation, not host memory";
        return false;
      }
      ownerDevice = dstRecord.deviceId;
      return true;
    case 2:
      if (!pool.queryRecord(src, srcRecord)) {
        error = "Vulkan D2H source is not owned by VulkanMemoryPool";
        return false;
      }
      if (!pool.isHostAddressable(dst)) {
        error = "Vulkan D2H destination is a device-local allocation, not host memory";
        return false;
      }
      ownerDevice = srcRecord.deviceId;
      return true;
    case 3:
      if (!pool.queryRecord(dst, dstRecord) ||
          !pool.queryRecord(src, srcRecord)) {
        error = "Vulkan D2D endpoints must both be owned by VulkanMemoryPool";
        return false;
      }
      ownerDevice = dstRecord.deviceId;
      if (srcRecord.deviceId != dstRecord.deviceId) {
        std::string reason;
        if (!sd::graph::VulkanExecutionStream::isCrossDeviceTransferAvailable(
                srcRecord.deviceId, dstRecord.deviceId, &reason)) {
          error = "Vulkan cross-device transfer is unavailable: " + reason;
          return false;
        }
      }
      return true;
    default:
      error = "undefined Vulkan copy direction (expected 0..3)";
      return false;
  }
}

sd::graph::VulkanExecutionStream* resolveStream(
    void* opaque, int ownerDevice, std::string& error) {
  auto* stream =
      opaque != nullptr
          ? sd::graph::VulkanExecutionStream::fromOpaque(opaque, false)
          : sd::graph::VulkanExecutionStream::currentOrDefault(ownerDevice);
  if (stream == nullptr || !stream->isActive()) {
    error = "Vulkan execution stream is unavailable";
    return nullptr;
  }
  if (stream->deviceId() != ownerDevice) {
    error = "Vulkan execution stream does not belong to the allocation owner";
    return nullptr;
  }
  return stream;
}

bool resolveLaunchContextBinding(
    sd::LaunchContext* launchContext, int& deviceId,
    sd::graph::VulkanExecutionStream*& contextOwnedStream) {
  deviceId = -1;
  contextOwnedStream = nullptr;
  if (launchContext == nullptr) return false;

  deviceId = launchContext->getDeviceID();
  if (!validDeviceId(deviceId)) return false;

  void* contextOwned = sd::graph::vulkanExecutionStream(launchContext);
  if (contextOwned == nullptr) return true;

  contextOwnedStream =
      sd::graph::VulkanExecutionStream::fromOpaque(contextOwned, false);
  return contextOwnedStream != nullptr && contextOwnedStream->isActive() &&
         contextOwnedStream->deviceId() == deviceId;
}

sd::graph::VulkanExecutionStream* resolveLaunchContextStream(
    sd::LaunchContext* launchContext) {
  int deviceId = -1;
  sd::graph::VulkanExecutionStream* contextOwnedStream = nullptr;
  if (!resolveLaunchContextBinding(
          launchContext, deviceId, contextOwnedStream)) {
    return nullptr;
  }
  if (contextOwnedStream != nullptr) return contextOwnedStream;

  auto* stream =
      sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
  return stream != nullptr && stream->isActive() &&
                 stream->deviceId() == deviceId
             ? stream
             : nullptr;
}

sd::graph::VulkanExecutionStream* resolveLaunchContextCopyStream(
    sd::LaunchContext* launchContext) {
  int deviceId = -1;
  sd::graph::VulkanExecutionStream* contextOwnedStream = nullptr;
  if (!resolveLaunchContextBinding(
          launchContext, deviceId, contextOwnedStream)) {
    return nullptr;
  }

  auto* stream = sd::graph::VulkanExecutionStream::defaultCopy(deviceId);
  return stream != nullptr && stream->isActive() &&
                 stream->deviceId() == deviceId
             ? stream
             : nullptr;
}

bool enqueueCopy(void* dst, void* src, VkDeviceSize bytes, int direction,
                 void* opaqueStream, bool synchronize, std::string& error) {
  int ownerDevice = -1;
  if (!resolveCopyOwner(dst, src, direction, ownerDevice, error)) return false;
  auto* stream = resolveStream(opaqueStream, ownerDevice, error);
  if (stream == nullptr) return false;

  bool queued = false;
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  switch (direction) {
    case 0: {
      const uint64_t sequence = stream->enqueueHostCallback(
          [dst, src, bytes]() {
            std::memmove(dst, src, static_cast<size_t>(bytes));
          });
      queued = sequence != 0;
      break;
    }
    case 1:
      queued = pool.copyHostToDeviceAsync(dst, src, bytes, stream);
      break;
    case 2:
      queued = pool.copyDeviceToHostAsync(dst, src, bytes, stream);
      break;
    case 3:
      queued = pool.copyDeviceToDeviceAsync(dst, src, bytes, stream);
      break;
    default:
      break;
  }
  if (!queued) {
    error = "Vulkan transfer could not be enqueued on the owning stream";
    return false;
  }
  if (synchronize && (direction == 0 || direction == 2) && !stream->synchronize()) {
    error = "Vulkan transfer stream synchronization failed";
    return false;
  }
  return true;
}

bool enqueueFill(void* dst, int value, VkDeviceSize bytes, void* opaqueStream,
                 bool /*synchronize*/, std::string& error) {
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  sd::graph::VulkanAllocRecord record;
  if (!pool.queryRecord(dst, record)) {
    error = "Vulkan memset destination is not owned by VulkanMemoryPool";
    return false;
  }
  auto* stream = resolveStream(opaqueStream, record.deviceId, error);
  if (stream == nullptr) return false;
  if (!pool.fillAsync(dst, value, bytes, stream)) {
    error = "Vulkan fill could not be enqueued on the owning stream";
    return false;
  }
  return true;
}

void destroyTemporaryStreams(
    std::vector<sd::graph::VulkanExecutionStream*>& streams) {
  for (auto* stream : streams) {
    if (stream != nullptr) {
      sd::graph::VulkanExecutionStream::retire(stream);
    }
  }
  streams.clear();
}

}  // namespace


namespace {
// The one eager execution of `op` on `opContext`: execCustomOp2 runs a registered op through it and
// execLegacyOp a legacy family's wrapper (ADR-0203 §7).
sd::Status executeEagerOnContext(sd::ops::DeclarableOp* op, OpaqueContext* opContext) {
  // The entry point CPU and CUDA use. DeclarableOp::execute validates the arguments and data
  // types and runs prepareOutputs (the shape function and the caller-output checks), then hands
  // the op to the Vulkan eager executor (executeOnDescriptorArtifact). Calling the executor
  // directly skipped every one of those checks.
  std::string errorMessage;
  sd::Status status = sd::Status::OK;
  try {
    // The eager override call's caller-owned input admission (legacy/impl/EagerCallAdmission.h), then the op.
    status = sd::ops::admitEagerOverrideCall(*op, *opContext);
    if (status == sd::Status::OK) status = op->execute(opContext);
  } catch (const std::exception& error) {
    errorMessage = error.what();
    status = sd::Status::KERNEL_FAILURE;
  }
  if (status != sd::Status::OK) {
    if (errorMessage.empty()) {
      // execute() can return a non-OK status without
      // populating its errorMessage out-param when the failure originated
      // deeper in a path that published directly onto this device's
      // ErrorReference (e.g. a REQUIRE_TRUE/safeSetErrorContext call inside
      // an OP_TRAIT_NATIVE_HOST_LOOP op body that returns a status instead of
      // throwing). Surface that already-published diagnostic instead of
      // discarding it with the generic fallback below - mirrors how
      // DeclarableOp::execute() on CPU/CUDA never loses a REQUIRE_TRUE
      // message to a status-only check.
      const char* published =
          sd::LaunchContext::defaultContext()->errorReference()->errorMessage();
      errorMessage = (published != nullptr && published[0] != '\0')
                         ? std::string(published)
                         : "Vulkan eager execution failed without a diagnostic";
    }
    setNativeError(status, errorMessage);
  }
  return status;
}
}  // namespace

sd::Status execCustomOp2(sd::Pointer* /*extraPointers*/, sd::LongType hash,
                         OpaqueContext* opContext) {
  if (opContext == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan execCustomOp2 received a null operation context");
    return sd::Status::BAD_INPUT;
  }

  auto* op = sd::ops::OpRegistrator::getInstance().getOperation(hash);
  if (op == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan execCustomOp2 could not resolve the operation for descriptor hash " +
                       std::to_string(hash));
    return sd::Status::BAD_INPUT;
  }
  return executeEagerOnContext(op, opContext);
}

// A legacy family's op on a caller-built context (ADR-0203 §7, legacy/impl/LegacyOpExecution.h).
sd::Status execLegacyOp(sd::Pointer* /*extraPointers*/, int legacyOpType, int opNum,
                        OpaqueContext* opContext, OpaqueRandomGenerator* rng) {
  if (opContext == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan execLegacyOp received a null operation context");
    return sd::Status::BAD_INPUT;
  }
  sd::ops::DeclarableOp* op = nullptr;
  try {
    op = sd::ops::legacyOpForExecution(legacyOpType, opNum);
    sd::ops::prepareLegacyExecution(legacyOpType, opNum, *op, *opContext, rng);
  } catch (const std::exception& error) {
    setNativeError(sd::Status::BAD_INPUT, std::string("Vulkan execLegacyOp: ") + error.what());
    return sd::Status::BAD_INPUT;
  }
  return executeEagerOnContext(op, opContext);
}

void setGraphContextCudaContext(OpaqueContext* ptr, void* stream,
                                void* reductionPointer,
                                void* allocationPointer) {
  if (ptr == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan graph context binding received a null context");
    return;
  }
  if (reductionPointer != nullptr || allocationPointer != nullptr) {
    setNativeError(
        sd::Status::BAD_INPUT,
        "Vulkan graph context binding does not accept CUDA workspace pointers");
    return;
  }

  try {
    // Match CUDA's ownership boundary: Context creates a LaunchContext that
    // retains the validated external stream. Binding must not mutate TLS.
    ptr->setCudaContext(stream, nullptr, nullptr);
  } catch (const std::exception& error) {
    setNativeError(
        sd::Status::BAD_INPUT,
        std::string("Vulkan graph context binding failed: ") + error.what());
  }
}

void inspectArray(sd::Pointer* /*extraPointers*/, sd::Pointer buffer,
                  sd::LongType* shapeInfo, sd::Pointer specialBuffer,
                  sd::LongType* /*specialShapeInfo*/, sd::Pointer debugInfo) {
  if (shapeInfo == nullptr || debugInfo == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan inspectArray requires host shape info and debug output");
    return;
  }

  const sd::LongType length = shape::length(shapeInfo);
  const size_t elementSize =
      sd::DataTypeUtils::sizeOfElement(sd::ArrayOptions::dataType(shapeInfo));
  if (length < 0 || elementSize == 0 ||
      static_cast<uint64_t>(length) >
          std::numeric_limits<size_t>::max() / elementSize) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan inspectArray received an invalid array extent");
    return;
  }

  const size_t bytes = static_cast<size_t>(length) * elementSize;
  void* inspectionBuffer = buffer;
  std::vector<std::max_align_t> hostStorage;

  if (specialBuffer != nullptr) {
    auto& pool = sd::graph::VulkanMemoryPool::getInstance();
    const int deviceId = pool.getDeviceId(specialBuffer);
    if (deviceId < 0) {
      setNativeError(
          sd::Status::BAD_INPUT,
          "Vulkan inspectArray received a device pointer outside the Vulkan pool");
      return;
    }

    const size_t units =
        bytes == 0 ? 0 : (bytes + sizeof(std::max_align_t) - 1) /
                              sizeof(std::max_align_t);
    hostStorage.resize(units);
    inspectionBuffer = bytes == 0 ? nullptr : hostStorage.data();

    if (bytes > 0) {
      auto* stream =
          sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
      if (stream == nullptr || stream->deviceId() != deviceId ||
          !stream->enqueueCopy(inspectionBuffer, specialBuffer,
                               static_cast<VkDeviceSize>(bytes), 2) ||
          !stream->synchronize()) {
        setNativeError(
            sd::Status::KERNEL_FAILURE,
            "Vulkan inspectArray could not copy device data on its owning stream");
        return;
      }
    }
  } else if (bytes > 0 && inspectionBuffer == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan inspectArray received no readable array buffer");
    return;
  }

  try {
    sd::NDArray array(inspectionBuffer, shapeInfo, nullptr, 0, 0);
    sd::DebugHelper::retrieveDebugStatistics(
        reinterpret_cast<sd::DebugInfo*>(debugInfo), &array);
  } catch (const std::exception& e) {
    setNativeError(sd::Status::KERNEL_FAILURE, e.what());
  }
}

sd::Pointer mallocHost(sd::LongType memorySize, int /*flags*/) {
  if (memorySize < 0 ||
      static_cast<uint64_t>(memorySize) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 8)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan mallocHost received an invalid allocation size");
    return nullptr;
  }
  void* pointer = std::malloc(static_cast<size_t>(memorySize) + 8);
  if (pointer == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan mallocHost allocation failed");
  }
  return pointer;
}

sd::Pointer mallocDevice(sd::LongType memorySize, int deviceId, int /*flags*/) {
  if (memorySize < 0 ||
      static_cast<uint64_t>(memorySize) >
          std::numeric_limits<uint64_t>::max() - 8 ||
      !validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan mallocDevice received an invalid size or device");
    return nullptr;
  }
  void* pointer = sd::graph::VulkanMemoryPool::getInstance().allocate(
      deviceId, static_cast<VkDeviceSize>(memorySize) + 8);
  if (pointer == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan device allocation failed: " +
                       sd::graph::VulkanMemoryPool::lastAllocationError());
  }
  return pointer;
}

int freeHost(sd::Pointer pointer) {
  std::free(pointer);
  return 1;
}

int freeDevice(sd::Pointer pointer, int deviceId) {
  if (pointer == nullptr) return 1;
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  // Invalidated by vulkanSuspend(): only the address reservation is left.
  if (pool.releaseInvalidated(pointer)) return 1;
  sd::graph::VulkanAllocRecord record;
  if (!pool.queryRecord(pointer, record)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan freeDevice received an unknown allocation");
    return 0;
  }
  if (deviceId >= 0 && deviceId != record.deviceId) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan freeDevice device does not own the allocation");
    return 0;
  }
  auto* stream =
      sd::graph::VulkanExecutionStream::currentOrDefault(record.deviceId);
  if (stream == nullptr || stream->deviceId() != record.deviceId ||
      !stream->retireAllocation(pointer)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan freeDevice could not enqueue the allocation retire");
    return 0;
  }
  return 1;
}

bool isMemoryPoolEnabled() { return true; }

void setMemoryPoolEnabled(bool enabled) {
  if (!enabled) {
    setNativeError(
        sd::Status::BAD_INPUT,
        "The Vulkan device memory pool is mandatory and cannot be disabled");
  }
}

void getMemoryPoolStats(int deviceId, sd::LongType* usedBytes,
                        sd::LongType* reservedBytes) {
  uint64_t used = 0;
  uint64_t reserved = 0;
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memory-pool statistics requested for an invalid device");
  } else {
    // Match CUDA's pool-statistics contract: a valid device whose pool has not
    // allocated yet reports zero used/reserved bytes. Vulkan creates pool state
    // lazily, so absence of that state is not an invalid-device condition.
    (void)sd::graph::VulkanMemoryPool::getInstance().getMemoryPoolStats(
        deviceId, used, reserved);
  }
  if (usedBytes != nullptr) *usedBytes = static_cast<sd::LongType>(used);
  if (reservedBytes != nullptr) {
    *reservedBytes = static_cast<sd::LongType>(reserved);
  }
}

void trimMemoryPool(int deviceId) {
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memory-pool trim requested for an invalid device");
    return;
  }
  sd::graph::VulkanMemoryPool::getInstance().trim(deviceId);
}

void trimMemoryPoolOnStream(int deviceId, void* opaqueStream) {
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan stream-ordered trim requested for an invalid device");
    return;
  }
  std::string error;
  auto* stream = resolveStream(opaqueStream, deviceId, error);
  if (stream == nullptr ||
      stream->enqueueHostCallback([deviceId]() {
        sd::graph::VulkanMemoryPool::getInstance().trim(deviceId);
      }) == 0) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   error.empty()
                       ? "Vulkan stream-ordered memory-pool trim enqueue failed"
                       : error);
  }
}

// Out-of-memory failover controls: VulkanMemoryPool runs the same failover
// policy as CudaMemoryPool (memory/DeviceFailoverPolicy.h).
sd::LongType getPinnedHostBytesUsed() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().getPinnedHostBytesUsed());
}

sd::LongType getPinnedHostBytesLimit() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().getPinnedHostBytesLimit());
}

void setPinnedHostBytesLimit(sd::LongType maxBytes) {
  if (maxBytes < 0) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan pinned-host failover limit must be >= 0 (0 = unlimited)");
    return;
  }
  sd::graph::VulkanMemoryPool::getInstance().setPinnedHostBytesLimit(
      static_cast<uint64_t>(maxBytes));
}

void setMemoryPoolSoftLimitPercent(int percent) {
  sd::graph::VulkanMemoryPool::getInstance().setSoftLimitPercent(percent);
}

int getMemoryPoolSoftLimitPercent() {
  return sd::graph::VulkanMemoryPool::getInstance().getSoftLimitPercent();
}

void addExcludedFailoverDevice(int deviceId) {
  sd::graph::VulkanMemoryPool::getInstance().addExcludedFailoverDevice(deviceId);
}

void removeExcludedFailoverDevice(int deviceId) {
  sd::graph::VulkanMemoryPool::getInstance().removeExcludedFailoverDevice(deviceId);
}

void clearExcludedFailoverDevices() {
  sd::graph::VulkanMemoryPool::getInstance().clearExcludedFailoverDevices();
}

bool isDeviceExcludedFromFailover(int deviceId) {
  return sd::graph::VulkanMemoryPool::getInstance().isDeviceExcludedFromFailover(deviceId);
}

sd::Pointer createContext() { return nullptr; }

sd::Pointer createStream() {
  const int deviceId = sd::graph::VulkanDeviceManager::currentDeviceId();
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan createStream has no valid current device");
    return nullptr;
  }
  auto* stream = sd::graph::VulkanExecutionStream::create(deviceId);
  if (stream == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan execution-stream creation failed");
  }
  return stream;
}

sd::Pointer createEvent() {
  auto* event = sd::graph::VulkanExecutionEvent::create();
  if (event == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan execution-event creation failed");
  }
  return event;
}

int registerEvent(sd::Pointer opaqueEvent, sd::Pointer opaqueStream) {
  auto* event = sd::graph::VulkanExecutionEvent::fromOpaque(opaqueEvent);
  auto* stream =
      sd::graph::VulkanExecutionStream::fromOpaque(opaqueStream, false);
  if (event == nullptr || stream == nullptr || !event->record(stream)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan registerEvent received an invalid event or stream");
    return 0;
  }
  return 1;
}

int destroyEvent(sd::Pointer opaqueEvent) {
  auto* event = sd::graph::VulkanExecutionEvent::fromOpaque(opaqueEvent);
  if (event == nullptr || !sd::graph::VulkanExecutionEvent::destroy(event)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan destroyEvent received an invalid event");
    return 0;
  }
  return 1;
}

int streamSynchronize(sd::Pointer opaqueStream) {
  auto* stream =
      sd::graph::VulkanExecutionStream::fromOpaque(opaqueStream, true);
  if (stream == nullptr || !stream->synchronize()) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan streamSynchronize received an invalid stream or failed");
    return 0;
  }
  return 1;
}

int eventSynchronize(sd::Pointer opaqueEvent) {
  auto* event = sd::graph::VulkanExecutionEvent::fromOpaque(opaqueEvent);
  if (event == nullptr || !event->synchronize()) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan eventSynchronize received an invalid event or failed");
    return 0;
  }
  return 1;
}

int setDevice(int deviceId) {
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  if (!manager.initialize() || !manager.setCurrentDevice(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan setDevice received an invalid device");
    return 0;
  }
  return 1;
}

void setAvailableDevices(int* devices, int size) {
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  if (!manager.initialize()) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan device enumeration is unavailable");
    return;
  }
  const int count = manager.deviceCount();
  if (size != count || (count > 0 && devices == nullptr)) {
    setNativeError(
        sd::Status::BAD_INPUT,
        "Vulkan setAvailableDevices cannot hide hardware; pass every enumerated device");
    return;
  }
  std::vector<bool> seen(static_cast<size_t>(count), false);
  for (int i = 0; i < size; ++i) {
    if (devices[i] < 0 || devices[i] >= count || seen[devices[i]]) {
      setNativeError(
          sd::Status::BAD_INPUT,
          "Vulkan setAvailableDevices requires each enumerated device exactly once");
      return;
    }
    seen[devices[i]] = true;
  }
}

int getAvailableDevices() {
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  return manager.initialize() ? manager.deviceCount() : 0;
}

bool isPeerAccessSupported(int srcDevice, int dstDevice) {
  return sd::graph::VulkanExecutionStream::isCrossDeviceCopySupported(
      srcDevice, dstDevice, nullptr);
}

sd::LongType getDeviceFreeMemoryDefault() {
  return getDeviceFreeMemory(
      sd::graph::VulkanDeviceManager::currentDeviceId());
}

sd::LongType getDeviceFreeMemory(int device) {
  if (!validDeviceId(device)) return 0;
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().getFreeMemory(device));
}

sd::LongType getDeviceTotalMemory(int device) {
  if (!validDeviceId(device)) return 0;
  const auto* info =
      sd::graph::VulkanDeviceManager::getInstance().getDeviceInfo(device);
  return info == nullptr
             ? 0
             : static_cast<sd::LongType>(info->totalMemoryBytes);
}

int getDevice() {
  return sd::graph::VulkanDeviceManager::currentDeviceId();
}

int getDeviceId(sd::Pointer ptrToDeviceId) {
  return static_cast<int>(reinterpret_cast<intptr_t>(ptrToDeviceId));
}

int getDeviceMajor(int device) {
  if (!validDeviceId(device)) return 0;
  const auto* info =
      sd::graph::VulkanDeviceManager::getInstance().getDeviceInfo(device);
  return info == nullptr ? 0 : info->vkMajor;
}

int getDeviceMinor(int device) {
  if (!validDeviceId(device)) return 0;
  const auto* info =
      sd::graph::VulkanDeviceManager::getInstance().getDeviceInfo(device);
  return info == nullptr ? 0 : info->vkMinor;
}

const char* getDeviceName(int device) {
  if (!validDeviceId(device)) return "";
  const auto* info =
      sd::graph::VulkanDeviceManager::getInstance().getDeviceInfo(device);
  return info == nullptr ? "" : info->name.c_str();
}

const char* vulkanSpirvDiskCacheAbi() { return sd::graph::VulkanSpirvDiskCache::abiVersion(); }

namespace {

// Validates and builds the Tier-1 artifact identity the test surface below addresses (INC-35b88cdc0bb9,
// INC-19b20cf1e8d7). Out-of-range inputs fail with BAD_INPUT, never truncated.
bool identityCapsKey(const char* entry, const char* mlirModule, int pushConstantBytes, int apiVersion,
                     int capabilityBits, int denormPreserveMask, int signedZeroInfNanPreserveMask, int flavor,
                     sd::graph::VulkanSpirvDiskCache::DeviceCapsKey& out) {
  const std::string name(entry);
  if (mlirModule == nullptr) {
    setNativeError(sd::Status::BAD_INPUT, name + ": the MLIR module is null");
    return false;
  }
  if (pushConstantBytes < 0 || apiVersion < 0) {
    setNativeError(sd::Status::BAD_INPUT, name + ": pushConstantBytes and apiVersion must not be negative");
    return false;
  }
  if (capabilityBits < 0 || capabilityBits > 0x3f) {
    setNativeError(sd::Status::BAD_INPUT, name + ": capabilityBits must be within 0..63");
    return false;
  }
  if (denormPreserveMask < 0 || denormPreserveMask > 7 || signedZeroInfNanPreserveMask < 0 ||
      signedZeroInfNanPreserveMask > 7) {
    setNativeError(sd::Status::BAD_INPUT, name + ": float-controls masks must be within 0..7");
    return false;
  }
  if (flavor != static_cast<int>(sd::kernelspec::SpirvFlavor::SHADER) &&
      flavor != static_cast<int>(sd::kernelspec::SpirvFlavor::KERNEL)) {
    setNativeError(sd::Status::BAD_INPUT, name + ": flavor must be 0 (SHADER) or 1 (KERNEL)");
    return false;
  }
  out = sd::graph::VulkanSpirvDiskCache::DeviceCapsKey{};
  out.apiVersion = static_cast<uint32_t>(apiVersion);
  out.fp16 = (capabilityBits & (1 << 0)) != 0;
  out.storage16 = (capabilityBits & (1 << 1)) != 0;
  out.fp64 = (capabilityBits & (1 << 2)) != 0;
  out.int64 = (capabilityBits & (1 << 3)) != 0;
  out.int8 = (capabilityBits & (1 << 4)) != 0;
  out.int16 = (capabilityBits & (1 << 5)) != 0;
  out.denormPreserveMask = static_cast<uint8_t>(denormPreserveMask);
  out.signedZeroInfNanPreserveMask = static_cast<uint8_t>(signedZeroInfNanPreserveMask);
  out.flavor = static_cast<sd::kernelspec::SpirvFlavor>(flavor);
  return true;
}

}  // namespace

const char* vulkanSpirvArtifactIdentity(const char* mlirModule, int pushConstantBytes, int apiVersion,
                                        int capabilityBits, int denormPreserveMask, int signedZeroInfNanPreserveMask,
                                        int flavor) {
  static thread_local std::string identity;
  identity.clear();
  sd::graph::VulkanSpirvDiskCache::DeviceCapsKey caps;
  if (!identityCapsKey("vulkanSpirvArtifactIdentity", mlirModule, pushConstantBytes, apiVersion, capabilityBits,
                       denormPreserveMask, signedZeroInfNanPreserveMask, flavor, caps))
    return identity.c_str();
  const std::string module(mlirModule);
  const auto push = static_cast<uint32_t>(pushConstantBytes);
  identity = sd::graph::VulkanSpirvDiskCache::computeKey(module, push, caps) + ";" +
             sd::graph::VulkanSpirvDiskCache::computeContentDigest(module, push, caps);
  return identity.c_str();
}

const char* vulkanSpirvLoweringAbi() { return sd::graph::VulkanSpirvDiskCache::loweringAbi(); }

bool vulkanSpirvStoreArtifact(const char* directory, const char* mlirModule, int pushConstantBytes, int apiVersion,
                              int capabilityBits, int denormPreserveMask, int signedZeroInfNanPreserveMask,
                              int flavor, const int* words, int wordCount, const char* loweringAbi) {
  sd::graph::VulkanSpirvDiskCache::DeviceCapsKey caps;
  if (!identityCapsKey("vulkanSpirvStoreArtifact", mlirModule, pushConstantBytes, apiVersion, capabilityBits,
                       denormPreserveMask, signedZeroInfNanPreserveMask, flavor, caps))
    return false;
  if (directory == nullptr || words == nullptr || wordCount <= 0) {
    setNativeError(sd::Status::BAD_INPUT, "vulkanSpirvStoreArtifact: directory and a non-empty word array are required");
    return false;
  }
  if (loweringAbi == nullptr || loweringAbi[0] == '\0') {
    setNativeError(sd::Status::BAD_INPUT, "vulkanSpirvStoreArtifact: loweringAbi is required");
    return false;
  }
  const std::string module(mlirModule);
  const auto push = static_cast<uint32_t>(pushConstantBytes);
  std::vector<uint32_t> bytecode(static_cast<size_t>(wordCount));
  std::memcpy(bytecode.data(), words, bytecode.size() * sizeof(uint32_t));
  const std::vector<uint32_t> descriptorBindings;
  const std::string key = sd::graph::VulkanSpirvDiskCache::computeKey(module, push, caps);
  // The caller's words came from no lowering, so no emitter read any outside fact: their tape has no records.
  const std::string emissionOracles = sd::kernelspec::EmissionOracleTape().encode();
  if (!sd::graph::VulkanSpirvDiskCache::storeToDirectory(directory, key, "vulkanSpirvStoreArtifact", bytecode,
                                                         descriptorBindings, push, caps, module,
                                                         std::string(loweringAbi), emissionOracles)) {
    setNativeError(sd::Status::KERNEL_FAILURE, "vulkanSpirvStoreArtifact: the artifact could not be written");
    return false;
  }
  return true;
}

int vulkanSpirvLoadCompatibleArtifact(const char* directory, const char* mlirModule, int pushConstantBytes,
                                      int apiVersion, int capabilityBits, int denormPreserveMask,
                                      int signedZeroInfNanPreserveMask, int flavor, int* wordsOut, int wordCapacity) {
  sd::graph::VulkanSpirvDiskCache::DeviceCapsKey caps;
  if (!identityCapsKey("vulkanSpirvLoadCompatibleArtifact", mlirModule, pushConstantBytes, apiVersion,
                       capabilityBits, denormPreserveMask, signedZeroInfNanPreserveMask, flavor, caps))
    return -2;
  if (directory == nullptr || wordsOut == nullptr || wordCapacity < 0) {
    setNativeError(sd::Status::BAD_INPUT,
                   "vulkanSpirvLoadCompatibleArtifact: directory and an output word array are required");
    return -2;
  }
  std::vector<uint32_t> bytecode;
  std::vector<uint32_t> descriptorBindings;
  if (!sd::graph::VulkanSpirvDiskCache::loadCompatibleFromDirectory(
          directory, mlirModule, static_cast<uint32_t>(pushConstantBytes), caps,
          "vulkanSpirvLoadCompatibleArtifact", bytecode, descriptorBindings))
    return -1;
  if (bytecode.size() > static_cast<size_t>(wordCapacity)) {
    setNativeError(sd::Status::BAD_INPUT, "vulkanSpirvLoadCompatibleArtifact: wordCapacity " +
                                              std::to_string(wordCapacity) + " is smaller than the artifact's " +
                                              std::to_string(bytecode.size()) + " words");
    return -2;
  }
  std::memcpy(wordsOut, bytecode.data(), bytecode.size() * sizeof(uint32_t));
  return static_cast<int>(bytecode.size());
}

int getDeviceBlockThreshold(int device) {
  if (!validDeviceId(device)) return 0;
  VkPhysicalDeviceProperties properties = {};
  vkGetPhysicalDeviceProperties(
      sd::graph::VulkanDeviceManager::getInstance().getPhysicalDevice(device),
      &properties);
  return static_cast<int>(std::min<uint32_t>(
      properties.limits.maxComputeWorkGroupInvocations,
      static_cast<uint32_t>(std::numeric_limits<int>::max())));
}

int getDeviceSharedThreshold(int device) {
  if (!validDeviceId(device)) return 0;
  VkPhysicalDeviceProperties properties = {};
  vkGetPhysicalDeviceProperties(
      sd::graph::VulkanDeviceManager::getInstance().getPhysicalDevice(device),
      &properties);
  return static_cast<int>(std::min<uint32_t>(
      properties.limits.maxComputeSharedMemorySize,
      static_cast<uint32_t>(std::numeric_limits<int>::max())));
}

int memcpySync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags,
               sd::Pointer reserved) {
  if (size < 0 || flags < 0 || flags > 3 ||
      (size > 0 && (dst == nullptr || src == nullptr)) ||
      static_cast<uint64_t>(size) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memcpySync received invalid arguments");
    return 0;
  }
  if (size == 0) return 1;
  std::string error;
  if (!enqueueCopy(dst, src, static_cast<VkDeviceSize>(size), flags, reserved,
                   true, error)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan memcpySync failed: " + error);
    return 0;
  }
  return 1;
}

int memcpyAsync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags,
                sd::Pointer reserved) {
  if (size < 0 || flags < 0 || flags > 3 ||
      (size > 0 && (dst == nullptr || src == nullptr)) ||
      static_cast<uint64_t>(size) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memcpyAsync received invalid arguments");
    return 0;
  }
  if (size == 0) return 1;
  std::string error;
  if (!enqueueCopy(dst, src, static_cast<VkDeviceSize>(size), flags, reserved,
                   false, error)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan memcpyAsync failed: " + error);
    return 0;
  }
  return 1;
}

int memsetSync(sd::Pointer dst, int value, sd::LongType size, int /*flags*/,
               sd::Pointer reserved) {
  if (size < 0 || (size > 0 && dst == nullptr)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memsetSync received invalid arguments");
    return 0;
  }
  if (size == 0) return 1;
  std::string error;
  if (!enqueueFill(dst, value, static_cast<VkDeviceSize>(size), reserved, true,
                   error)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan memsetSync failed: " + error);
    return 0;
  }
  return 1;
}

int memsetAsync(sd::Pointer dst, int value, sd::LongType size, int /*flags*/,
                sd::Pointer reserved) {
  if (size < 0 || (size > 0 && dst == nullptr)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "Vulkan memsetAsync received invalid arguments");
    return 0;
  }
  if (size == 0) return 1;
  std::string error;
  if (!enqueueFill(dst, value, static_cast<VkDeviceSize>(size), reserved, false,
                   error)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "Vulkan memsetAsync failed: " + error);
    return 0;
  }
  return 1;
}

sd::Pointer lcScalarPointer(OpaqueLaunchContext /*lc*/) { return nullptr; }

sd::Pointer lcReductionPointer(OpaqueLaunchContext /*lc*/) { return nullptr; }

sd::Pointer lcAllocationPointer(OpaqueLaunchContext /*lc*/) { return nullptr; }

sd::Pointer lcExecutionStream(OpaqueLaunchContext lc) {
  return resolveLaunchContextStream(lc);
}

sd::Pointer lcCopyStream(OpaqueLaunchContext lc) {
  return resolveLaunchContextCopyStream(lc);
}

sd::Pointer lcBlasHandle(OpaqueLaunchContext /*lc*/) { return nullptr; }

sd::Pointer lcSolverHandle(OpaqueLaunchContext /*lc*/) { return nullptr; }

void batchSyncToSpecialAsync(OpaqueDataBuffer** buffers, int bufferCount,
                             int streamCount) {
  if (bufferCount == 0) return;
  if (buffers == nullptr || bufferCount < 0 || streamCount <= 0 ||
      streamCount > 64) {
    const std::string message =
        "Vulkan batchSyncToSpecialAsync received invalid buffers or stream count";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  const int deviceId = sd::graph::VulkanDeviceManager::currentDeviceId();
  if (!validDeviceId(deviceId)) {
    const std::string message =
        "Vulkan batchSyncToSpecialAsync has no valid current device";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  std::vector<sd::graph::VulkanExecutionStream*> streams;
  streams.reserve(static_cast<size_t>(streamCount));
  try {
    for (int i = 0; i < streamCount; ++i) {
      auto* stream = sd::graph::VulkanExecutionStream::create(deviceId);
      if (stream == nullptr) {
        THROW_EXCEPTION(
            "Vulkan batchSyncToSpecialAsync could not create every requested stream");
      }
      streams.push_back(stream);
    }

    auto& pool = sd::graph::VulkanMemoryPool::getInstance();
    for (int i = 0; i < bufferCount; ++i) {
      if (buffers[i] == nullptr || buffers[i]->dataBuffer() == nullptr) {
        THROW_EXCEPTION(
            "Vulkan batchSyncToSpecialAsync received a null data buffer");
      }
      auto* dataBuffer = buffers[i]->dataBuffer();
      const size_t bytes = dataBuffer->getLenInBytes();
      if (bytes == 0) continue;
      if (dataBuffer->primary() == nullptr) {
        THROW_EXCEPTION(
            "Vulkan batchSyncToSpecialAsync requires an authoritative host buffer");
      }
      if (dataBuffer->special() == nullptr) dataBuffer->allocateSpecial();
      void* special = dataBuffer->special();
      const int owner = pool.getDeviceId(special);
      if (special == nullptr || owner != deviceId) {
        THROW_EXCEPTION(
            "Vulkan batchSyncToSpecialAsync destination has the wrong device owner");
      }

      auto* stream = streams[static_cast<size_t>(i % streamCount)];
      dataBuffer->waitForSpecialWriteEvent(stream);
      if (!pool.copyHostToDeviceAsync(
              special, dataBuffer->primary(),
              static_cast<VkDeviceSize>(bytes), stream)) {
        THROW_EXCEPTION(
            "Vulkan batchSyncToSpecialAsync could not enqueue an H2D transfer");
      }
      dataBuffer->writeSpecial();
      dataBuffer->recordSpecialWriteEvent(stream);
    }

    destroyTemporaryStreams(streams);
  } catch (const std::exception& error) {
    destroyTemporaryStreams(streams);
    setNativeError(sd::Status::KERNEL_FAILURE, error.what());
    throw;
  }
}

void dbAsyncCrossDeviceCopy(OpaqueDataBuffer* dstBuffer,
                            OpaqueDataBuffer* srcBuffer, void* dstStream) {
  if (dstBuffer == nullptr || srcBuffer == nullptr ||
      dstBuffer->dataBuffer() == nullptr ||
      srcBuffer->dataBuffer() == nullptr) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy received a null data buffer";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  auto* dst = dstBuffer->dataBuffer();
  auto* src = srcBuffer->dataBuffer();
  if (!src->isSpecialActual()) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy source device data is not authoritative";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  void* dstPointer = dst->special();
  void* srcPointer = src->special();
  const size_t bytes = src->getLenInBytes();
  if (bytes == 0) return;
  if (dstPointer == nullptr || srcPointer == nullptr ||
      dst->getLenInBytes() < bytes) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy requires allocated, non-truncating device buffers";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  const int srcDevice = pool.getDeviceId(srcPointer);
  const int dstDevice = pool.getDeviceId(dstPointer);
  if (srcDevice < 0 || dstDevice < 0) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy endpoints lack exact pool ownership";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  std::string reason;
  if (!sd::graph::VulkanExecutionStream::isCrossDeviceTransferAvailable(
          srcDevice, dstDevice, &reason)) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy capability error: " + reason;
    setNativeError(sd::Status::KERNEL_FAILURE, message);
    THROW_EXCEPTION(message.c_str());
  }

  auto* stream =
      dstStream == nullptr
          ? sd::graph::VulkanExecutionStream::currentOrDefault(dstDevice)
          : sd::graph::VulkanExecutionStream::fromOpaque(dstStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != dstDevice) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy requires a destination-owned stream";
    setNativeError(sd::Status::BAD_INPUT, message);
    THROW_EXCEPTION(message.c_str());
  }

  // A pair without a direct path is read through host staging on the source
  // device's copy queue; order that read after the source's last recorded
  // device write (DataBuffer::migrate does the same).
  sd::graph::VulkanAllocRecord sourceRecord;
  if (pool.queryRecord(srcPointer, sourceRecord) &&
      !sd::graph::VulkanExecutionStream::canReadDirectly(sourceRecord,
                                                          dstDevice)) {
    auto* sourceCopyStream =
        sd::graph::VulkanExecutionStream::defaultCopy(srcDevice);
    if (sourceCopyStream == nullptr) {
      const std::string message =
          "Vulkan dbAsyncCrossDeviceCopy source copy stream is unavailable";
      setNativeError(sd::Status::KERNEL_FAILURE, message);
      THROW_EXCEPTION(message.c_str());
    }
    src->waitForSpecialWriteEvent(sourceCopyStream);
  }

  if (!pool.copyDeviceToDeviceAsync(
          dstPointer, srcPointer, static_cast<VkDeviceSize>(bytes), stream)) {
    const std::string message =
        "Vulkan dbAsyncCrossDeviceCopy device-to-device transfer enqueue failed";
    setNativeError(sd::Status::KERNEL_FAILURE, message);
    THROW_EXCEPTION(message.c_str());
  }

  dst->writeSpecial();
  dst->recordSpecialWriteEvent(stream);
}

void dbCaptureAndReplay(OpaqueDataBuffer* dstBuffer, OpaqueDataBuffer* srcBuffer,
                        OpaqueDataBuffer* refillBuffer, int captureDevice,
                        int operation, int launches) {
  const std::string message =
      "Vulkan dbCaptureAndReplay is unsupported: it records CUDA stream capture";
  setNativeError(sd::Status::BAD_INPUT, message);
  THROW_EXCEPTION(message.c_str());
}

// CUDA's device backend has no host-ISA admission tier: once its runtime and
// device initialize, the backend itself satisfies both requirement levels.
// Vulkan has the same device-runtime contract.
int binaryLevel() { return 0; }

int optimalLevel() { return 0; }

bool isMinimalRequirementsMet() {
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  return manager.initialize() && manager.deviceCount() > 0;
}

bool isOptimalRequirementsMet() { return isMinimalRequirementsMet(); }

int dspSyncStream(sd::Pointer streamPtr) {
  const int deviceId = sd::graph::VulkanDeviceManager::currentDeviceId();
  auto* source =
      streamPtr != nullptr
          ? sd::graph::VulkanExecutionStream::fromOpaque(streamPtr, false)
          : sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
  if (source == nullptr || !source->isActive()) return -1;

  // CUDA records an event on the source stream and makes the default stream
  // wait. Vulkan streams for one logical device submit through one canonical
  // VkQueue, so submitting this marker establishes the identical ordering:
  // every later default-stream submission follows all source work queued here.
  return source->enqueueHostCallback([]() {}) != 0 ? 0 : -1;
}

sd::Pointer dspGetExecutionStream(sd::Pointer planHandle) {
  if (planHandle == nullptr) return nullptr;
  auto* plan =
      reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
  return reinterpret_cast<sd::Pointer>(plan->getExecutionStream());
}

sd::Pointer dspGetDefaultStream() {
  return sd::graph::VulkanExecutionStream::defaultExecution(
      sd::graph::VulkanDeviceManager::currentDeviceId());
}

sd::LongType vulkanGetThreadCommandPoolHandle(int deviceId) {
  if (!validDeviceId(deviceId)) return 0;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr) return 0;
  return opaqueHandleValue(context->getThreadCommandPool());
}

sd::LongType vulkanGetTimelineValue(int deviceId) {
  if (!validDeviceId(deviceId)) return 0;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr || !context->hasTimelineSemaphore()) return 0;
  return static_cast<sd::LongType>(context->queryTimeline());
}

bool vulkanHasDedicatedTransferQueue(int deviceId) {
  if (!validDeviceId(deviceId)) return false;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr) return false;
  const auto& caps = context->caps();
  return caps.transferQueueFamily != UINT32_MAX &&
         caps.transferQueueFamily != caps.computeQueueFamily;
}

bool dbIsPrimaryActual(OpaqueDataBuffer* dataBuffer) {
  if (dataBuffer == nullptr || dataBuffer->dataBuffer() == nullptr) return true;
  return dataBuffer->dataBuffer()->isPrimaryActual();
}

bool dbIsSpecialActual(OpaqueDataBuffer* dataBuffer) {
  return dataBuffer != nullptr && dataBuffer->dataBuffer() != nullptr &&
         dataBuffer->dataBuffer()->isSpecialActual();
}

void dbAllocateSpecial(OpaqueDataBuffer* dataBuffer) {
  if (dataBuffer == nullptr || dataBuffer->dataBuffer() == nullptr) {
    setNativeError(sd::Status::BAD_INPUT,
                   "dbAllocateSpecial received a null Vulkan data buffer");
    return;
  }
  try {
    dataBuffer->dataBuffer()->allocateSpecial();
  } catch (const std::exception& e) {
    setNativeError(sd::Status::KERNEL_FAILURE, e.what());
  }
}

int vulkanGetPoolBlockId(sd::Pointer ptr, int deviceId) {
  if (ptr == nullptr || !validDeviceId(deviceId)) return -1;
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  if (pool.getDeviceId(ptr) != deviceId) return -1;
  return pool.getBlockId(ptr);
}

int vulkanGetAllocationMemoryPropertyFlags(sd::Pointer pointer, int deviceId) {
  if (pointer == nullptr || !validDeviceId(deviceId)) return -1;
  return sd::graph::VulkanMemoryPool::getInstance()
      .getAllocationMemoryPropertyFlags(pointer, deviceId);
}

int vulkanGetRetireListPendingCount(int deviceId) {
  if (!validDeviceId(deviceId)) return 0;
  return sd::graph::VulkanMemoryPool::getInstance()
      .getRetireListPendingCount(deviceId);
}

int vulkanGetAllocationFailoverPlacement(sd::Pointer pointer, int deviceId) {
  if (pointer == nullptr || !validDeviceId(deviceId)) return -1;
  return sd::graph::VulkanMemoryPool::getInstance()
      .getAllocationFailoverPlacement(pointer, deviceId);
}

const char* vulkanGetLastAllocationError() {
  // Thread-local like the pool's own report, so it stays valid for the caller.
  thread_local std::string report;
  report = sd::graph::VulkanMemoryPool::lastAllocationError();
  return report.c_str();
}

bool vulkanIsUnifiedMemoryDevice(int deviceId) {
  if (!validDeviceId(deviceId)) return false;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  return context != nullptr && context->caps().uma;
}

namespace {

// Shared body of the enabled-feature probes: 1/0 from the caps of the device's
// logical device (VulkanDeviceContext sets every numeric caps flag from exactly
// the feature it enabled in VkDeviceCreateInfo, so these report ENABLED state,
// not mere physical-device support), or -1 with the NativeOps error set for an
// invalid id or a device whose context cannot be created. A probe failure is
// never reported as "unsupported".
template <typename Predicate>
int vulkanEnabledFeatureProbe(int deviceId, const char* exportName,
                              Predicate predicate) {
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   std::string(exportName) + ": invalid Vulkan device id " +
                       std::to_string(deviceId));
    return -1;
  }
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   std::string(exportName) +
                       ": no Vulkan device context for device " +
                       std::to_string(deviceId));
    return -1;
  }
  return predicate(context->caps()) ? 1 : 0;
}

}  // namespace

int vulkanIsFp16Supported(int deviceId) {
  // Same predicate VulkanReplayHandle::isFp16Supported() applies to the replay
  // device: shaderFloat16 AND storageBuffer16BitAccess enabled on the logical device.
  return vulkanEnabledFeatureProbe(
      deviceId, "vulkanIsFp16Supported",
      [](const sd::graph::VulkanDeviceCaps& caps) {
        return caps.fp16 && caps.storage16;
      });
}

int vulkanIsFp64Supported(int deviceId) {
  // shaderFloat64 enabled on the logical device: the gate VulkanFloatType<double>
  // and the pipeline target env (Float64 capability) apply to DOUBLE operands.
  return vulkanEnabledFeatureProbe(
      deviceId, "vulkanIsFp64Supported",
      [](const sd::graph::VulkanDeviceCaps& caps) { return caps.fp64; });
}

int vulkanIsInt64Supported(int deviceId) {
  // shaderInt64 enabled on the logical device: the gate for 64-bit integer
  // storage, 64-bit kernel indexing and the f64 math expansion's bit casts.
  return vulkanEnabledFeatureProbe(
      deviceId, "vulkanIsInt64Supported",
      [](const sd::graph::VulkanDeviceCaps& caps) { return caps.int64; });
}

sd::LongType vulkanGetEagerReplayCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanEagerExecutor::callingThreadReplayCount());
}

int vulkanGetMaxStorageBuffersPerDispatch(int deviceId) {
  if (!validDeviceId(deviceId)) return -1;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr) return -1;
  const uint32_t limit =
      sd::graph::vulkanMaxStorageBuffersPerDispatch(context->caps());
  if (limit == 0) return -1;
  return limit > static_cast<uint32_t>(std::numeric_limits<int>::max())
             ? std::numeric_limits<int>::max()
             : static_cast<int>(limit);
}

bool vulkanHasBufferDeviceAddress(int deviceId) {
  if (!validDeviceId(deviceId)) return false;
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  return context != nullptr && context->caps().bufferDeviceAddress;
}

bool vulkanGetBufferAddressPreference() {
  return sd::graph::VulkanSegmentRecorder::bufferAddressPreference();
}

void vulkanSetBufferAddressPreference(bool enabled) {
  sd::graph::VulkanSegmentRecorder::setBufferAddressPreference(enabled);
}

// ── Backend suspension and device loss ─────────────────────────────────────────

namespace sd {
// Defined in array/vulkan/DataBuffer.cpp.
SD_LIB_EXPORT int vulkanSuspendDataBuffers(std::string& error, uint64_t& hostSynced,
                                           uint64_t& released, uint64_t& lostNow);
SD_LIB_EXPORT uint64_t vulkanLostDataBufferCount();
}  // namespace sd

namespace {

std::mutex& lifecycleMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

bool anyDeviceLost(int deviceCount) {
  for (int device = 0; device < deviceCount; ++device) {
    auto* context = sd::graph::VulkanDeviceContext::existingContext(device);
    if (context != nullptr && context->isLost()) return true;
  }
  return false;
}

// Host-wait accounting of the most recent suspend teardown (the
// vulkanGetLastSuspend* exports). Written under lifecycleMutex().
struct LastSuspendRecord {
  std::atomic<sd::LongType> hostWaits{0};
  std::atomic<sd::LongType> teardownHostWaits{0};
  std::atomic<sd::LongType> drainedContexts{0};
  std::atomic<sd::LongType> hostSynced{0};
};

LastSuspendRecord& lastSuspendRecord() {
  static auto* record = new LastSuspendRecord();
  return *record;
}

// Scope of one suspend teardown: every host wait the suspending thread makes
// (stream drains, the per-device idle drain, DataBuffer host copies, replay
// idle waits, stream and context destruction) is teardown-attributed, and the
// process-wide deltas are published when the teardown ends, whatever its
// outcome. The contexts it destroys take their own counters with them, so the
// deltas come from the process-wide counters.
class SuspendWaitAccounting {
 public:
  SuspendWaitAccounting()
      : hostBefore_(sd::graph::VulkanDeviceContext::processHostWaitCount()),
        teardownBefore_(sd::graph::VulkanDeviceContext::processTeardownHostWaitCount()) {}
  ~SuspendWaitAccounting() {
    auto& record = lastSuspendRecord();
    record.hostWaits.store(static_cast<sd::LongType>(
        sd::graph::VulkanDeviceContext::processHostWaitCount() - hostBefore_));
    record.teardownHostWaits.store(static_cast<sd::LongType>(
        sd::graph::VulkanDeviceContext::processTeardownHostWaitCount() - teardownBefore_));
    record.drainedContexts.store(drainedContexts_);
    record.hostSynced.store(hostSynced_);
  }
  SuspendWaitAccounting(const SuspendWaitAccounting&) = delete;
  SuspendWaitAccounting& operator=(const SuspendWaitAccounting&) = delete;

  void noteDrainedContext() { ++drainedContexts_; }
  void setHostSynced(uint64_t hostSynced) { hostSynced_ = static_cast<sd::LongType>(hostSynced); }

 private:
  sd::graph::VulkanTeardownWaitScope teardownScope_;
  const uint64_t hostBefore_;
  const uint64_t teardownBefore_;
  sd::LongType drainedContexts_ = 0;
  sd::LongType hostSynced_ = 0;
};

// The vulkanSuspend() teardown (NativeOpsVulkan.h documents the contract).
// Caller holds lifecycleMutex().
int suspendVulkanBackendLocked() {
  SuspendWaitAccounting waitAccounting;
  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  if (!manager.isInitialized()) {
    // Nothing device-side exists yet; suspension only gates context creation.
    sd::graph::VulkanDeviceContext::setSuspended(true);
    return 0;
  }
  const int deviceCount = manager.deviceCount();

  // 1. Drain every existing context. Never create one: a device nobody used
  //    has nothing to drain.
  for (int device = 0; device < deviceCount; ++device) {
    auto* context = sd::graph::VulkanDeviceContext::existingContext(device);
    if (context == nullptr || context->isLost()) continue;
    waitAccounting.noteDrainedContext();
    const bool streamsDrained = sd::graph::VulkanExecutionStream::synchronizeDevice(device);
    const VkResult idle = context->waitDeviceIdleForTeardown();
    if (idle == VK_ERROR_DEVICE_LOST || context->isLost()) continue;
    if (idle != VK_SUCCESS || !streamsDrained) {
      setNativeError(sd::Status::KERNEL_FAILURE,
                     "vulkanSuspend: draining Vulkan device " + std::to_string(device) +
                         " failed (vkDeviceWaitIdle VkResult " +
                         std::to_string(static_cast<int>(idle)) + ", streams drained=" +
                         (streamsDrained ? "true" : "false") + "); nothing was released");
      return 1;
    }
  }

  // 2. Host-authoritative DataBuffers. On failure nothing has been released
  //    and the backend stays usable.
  std::string error;
  uint64_t hostSynced = 0;
  uint64_t released = 0;
  uint64_t lostNow = 0;
  const int dataBufferStatus = sd::vulkanSuspendDataBuffers(error, hostSynced, released, lostNow);
  waitAccounting.setHostSynced(hostSynced);
  if (dataBufferStatus != 0) {
    setNativeError(sd::Status::KERNEL_FAILURE, error);
    return 1;
  }

  // 3. Replay handles borrow the device contexts: release them first.
  const int invalidatedHandles = sd::graph::VulkanReplayHandle::invalidateAllForDeviceTeardown();
  sd::graph::VulkanDeviceContext::releaseResidentCaches();

  // 3b. The device kernel status records: their words are pool memory step 5
  //     releases and their publication owners streams step 4 destroys. Each
  //     record re-allocates on its next bind after vulkanResume().
  sd::graph::resetAllVulkanKernelStatusRecords();

  // 4. Streams (and every LaunchContext binding to one). Events survive,
  //    detached and complete, so their holders keep valid handles.
  const size_t droppedBindings = sd::graph::releaseAllVulkanExecutionStreamBindings();
  sd::graph::VulkanExecutionStream::destroyAll();

  // 5. Every remaining pool allocation, while its VkDevice still exists.
  const uint64_t invalidatedAllocations =
      sd::graph::VulkanMemoryPool::getInstance().suspendRelease();

  // 6. Gate context creation, then destroy every context (generation bump).
  sd::graph::VulkanDeviceContext::setSuspended(true);
  sd::graph::VulkanDeviceContext::destroyAll();

  DSP_DIAG(MEMORY,
           "vulkanSuspend: hostSynced=%llu released=%llu lost=%llu replayHandles=%d "
           "streamBindings=%zu invalidatedAllocations=%llu",
           static_cast<unsigned long long>(hostSynced),
           static_cast<unsigned long long>(released),
           static_cast<unsigned long long>(lostNow), invalidatedHandles, droppedBindings,
           static_cast<unsigned long long>(invalidatedAllocations));
  (void)hostSynced;
  (void)released;
  (void)lostNow;
  (void)invalidatedHandles;
  (void)droppedBindings;
  (void)invalidatedAllocations;
  return 0;
}

}  // namespace

int vulkanSuspend() {
  try {
    std::lock_guard<std::mutex> lock(lifecycleMutex());
    if (sd::graph::VulkanDeviceContext::isSuspended()) return 0;
    return suspendVulkanBackendLocked();
  } catch (const std::exception& e) {
    setNativeError(sd::Status::KERNEL_FAILURE, std::string("vulkanSuspend: ") + e.what());
    return 1;
  }
}

int vulkanResume() {
  try {
    std::lock_guard<std::mutex> lock(lifecycleMutex());
    if (!sd::graph::VulkanDeviceContext::isSuspended()) {
      auto& manager = sd::graph::VulkanDeviceManager::getInstance();
      if (!manager.isInitialized() || !anyDeviceLost(manager.deviceCount())) return 0;
      // A lost device recovers only through the full teardown.
      const int status = suspendVulkanBackendLocked();
      if (status != 0) return status;
    }
    sd::graph::VulkanDeviceContext::setSuspended(false);
    return 0;
  } catch (const std::exception& e) {
    setNativeError(sd::Status::KERNEL_FAILURE, std::string("vulkanResume: ") + e.what());
    return 1;
  }
}

bool vulkanIsSuspended() { return sd::graph::VulkanDeviceContext::isSuspended(); }

bool vulkanIsDeviceLost(int deviceId) {
  auto* context = sd::graph::VulkanDeviceContext::existingContext(deviceId);
  return context != nullptr && context->isLost();
}

int vulkanInjectDeviceLost(int deviceId) {
  if (sd::graph::VulkanDeviceContext::isSuspended()) {
    setNativeError(sd::Status::BAD_INPUT,
                   "vulkanInjectDeviceLost: the Vulkan backend is suspended");
    return 1;
  }
  if (!validDeviceId(deviceId)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "vulkanInjectDeviceLost: invalid Vulkan device " + std::to_string(deviceId));
    return 1;
  }
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "vulkanInjectDeviceLost: no Vulkan context for device " +
                       std::to_string(deviceId));
    return 1;
  }
  context->markLost();
  return 0;
}

sd::LongType vulkanGetContextGeneration() {
  return static_cast<sd::LongType>(sd::graph::VulkanDeviceContext::generation());
}

sd::LongType vulkanGetLiveAllocationCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().liveAllocationCount());
}

sd::LongType vulkanGetInvalidatedAllocationCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().invalidatedAllocationCount());
}

sd::LongType vulkanGetLostDataBufferCount() {
  return static_cast<sd::LongType>(sd::vulkanLostDataBufferCount());
}

int vulkanGetLiveReplayHandleCount() {
  return sd::graph::VulkanReplayHandle::liveHandleCount();
}

sd::LongType vulkanGetHostWaitCount() {
  return static_cast<sd::LongType>(sd::graph::VulkanDeviceContext::processHostWaitCount());
}

sd::LongType vulkanGetTeardownHostWaitCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanDeviceContext::processTeardownHostWaitCount());
}

sd::LongType vulkanGetLastSuspendHostWaitCount() {
  return lastSuspendRecord().hostWaits.load();
}

sd::LongType vulkanGetLastSuspendTeardownHostWaitCount() {
  return lastSuspendRecord().teardownHostWaits.load();
}

sd::LongType vulkanGetLastSuspendDrainedContextCount() {
  return lastSuspendRecord().drainedContexts.load();
}

sd::LongType vulkanGetLastSuspendHostSyncedCount() {
  return lastSuspendRecord().hostSynced.load();
}

sd::LongType vulkanGetAllocationGeneration(sd::Pointer pointer) {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().allocationGeneration(pointer));
}

int vulkanFreeDeviceGeneration(sd::Pointer pointer, sd::LongType generation) {
  if (pointer == nullptr) return 1;
  if (generation <= 0) {
    setNativeError(sd::Status::BAD_INPUT,
                   "vulkanFreeDeviceGeneration: generation must be positive (it comes from "
                   "vulkanGetAllocationGeneration)");
    return 0;
  }
  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  const uint64_t identity = static_cast<uint64_t>(generation);
  // Invalidated with this identity (tombstone consumed) or a stale identity
  // (counted no-op): either way the caller's free is complete.
  if (pool.consumeStaleOrInvalidated(pointer, identity)) return 1;
  sd::graph::VulkanAllocRecord record;
  if (!pool.queryRecord(pointer, record)) {
    setNativeError(sd::Status::BAD_INPUT,
                   "vulkanFreeDeviceGeneration received an unknown allocation");
    return 0;
  }
  auto* stream = sd::graph::VulkanExecutionStream::currentOrDefault(record.deviceId);
  if (stream == nullptr || stream->deviceId() != record.deviceId ||
      !stream->retireAllocation(pointer, identity)) {
    setNativeError(sd::Status::KERNEL_FAILURE,
                   "vulkanFreeDeviceGeneration could not enqueue the allocation retire");
    return 0;
  }
  return 1;
}

sd::LongType vulkanGetStaleGenerationFreeCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().staleGenerationFreeCount());
}

sd::LongType vulkanGetTombstoneCollisionCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().tombstoneCollisionCount());
}

sd::LongType vulkanGetQuarantinedAllocationCount() {
  return static_cast<sd::LongType>(
      sd::graph::VulkanMemoryPool::getInstance().quarantinedAllocationCount());
}

void vulkanShutdown() {
  // Prevent concurrent threads from creating new device contexts during teardown
  // and release all live replay handles (command pools, query pools, recorders,
  // pipeline pins) while their borrowed VkDevice handles are still live.
  sd::graph::VulkanDeviceContext::setSuspended(true);
  (void)sd::graph::VulkanReplayHandle::invalidateAllForDeviceTeardown();
  // Process-wide caches of device-resident arrays (e.g. the token sampler's
  // scratch / sentinel / no-history buffers) are freed while streams, the
  // pool and the device contexts that own their memory are still alive.
  sd::graph::VulkanDeviceContext::releaseResidentCaches();
  sd::graph::resetAllVulkanKernelStatusRecords();
  (void)sd::graph::releaseAllVulkanExecutionStreamBindings();
  // Drain and tear down streams while execution events are still valid:
  // VulkanExecutionStream::destroyAll() detaches live events and marks them
  // completed before pool teardown and final event destruction.
  sd::graph::VulkanExecutionStream::destroyAll();
  sd::graph::VulkanMemoryPool::getInstance().shutdown();
  sd::graph::VulkanExecutionEvent::destroyAll();
  sd::graph::VulkanDeviceContext::destroyAll();
  sd::graph::VulkanDeviceManager::getInstance().shutdown();
}


#endif  // SD_VULKAN && HAVE_VULKAN
