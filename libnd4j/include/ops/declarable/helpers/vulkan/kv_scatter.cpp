/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <ops/declarable/helpers/kv_scatter.h>

#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

graph::VulkanExecutionStream* resolveExecutionStream(LaunchContext* context,
                                                     int deviceId) {
  if (context == nullptr || context->getDeviceID() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan KV scatter requires an exact-device launch context");
  }

  const auto contextStream = graph::vulkanExecutionStream(context);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::currentOrDefault(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream,
                                                                false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan KV scatter could not resolve the exact-device execution stream");
  }
  return stream;
}

VkDeviceSize checkedProduct(LongType left, LongType right,
                            const char* description) {
  if (left < 0 || right < 0) {
    std::ostringstream message;
    message << "Vulkan KV scatter received a negative " << description;
    THROW_EXCEPTION(message.str().c_str());
  }

  const auto unsignedLeft = static_cast<uint64_t>(left);
  const auto unsignedRight = static_cast<uint64_t>(right);
  if (unsignedRight != 0 &&
      unsignedLeft > std::numeric_limits<uint64_t>::max() / unsignedRight) {
    std::ostringstream message;
    message << "Vulkan KV scatter overflowed " << description;
    THROW_EXCEPTION(message.str().c_str());
  }
  return static_cast<VkDeviceSize>(unsignedLeft * unsignedRight);
}

VkDeviceSize checkedAdd(VkDeviceSize left, VkDeviceSize right,
                        const char* description) {
  if (left > std::numeric_limits<VkDeviceSize>::max() - right) {
    std::ostringstream message;
    message << "Vulkan KV scatter overflowed " << description;
    THROW_EXCEPTION(message.str().c_str());
  }
  return left + right;
}

void validateRange(const graph::VulkanAllocRecord& record,
                   VkDeviceSize offset, VkDeviceSize bytes,
                   const char* role) {
  if (offset > record.logicalSize || bytes > record.logicalSize - offset) {
    std::ostringstream message;
    message << "Vulkan KV scatter " << role
            << " range exceeds its device allocation";
    THROW_EXCEPTION(message.str().c_str());
  }
}

}  // namespace

void kvScatterBatched(const KvScatterEntry* entries, int numEntries,
                      DataType dtype, LaunchContext* context) {
  if (numEntries < 0) {
    THROW_EXCEPTION("Vulkan KV scatter received a negative entry count");
  }
  if (numEntries == 0) return;
  if (entries == nullptr) {
    THROW_EXCEPTION("Vulkan KV scatter received a null entry array");
  }

  // This ABI takes host-known positions (manual decode scatter), unlike the
  // plan-owned dynamic path below. It performs only device-to-device copies.
  const size_t elementSize = DataTypeUtils::sizeOfElement(dtype);
  if (elementSize == 0) {
    THROW_EXCEPTION("Vulkan KV scatter received an unsupported data type");
  }

  const int deviceId = context == nullptr ? -1 : context->getDeviceID();
  auto* stream = resolveExecutionStream(context, deviceId);
  auto& pool = graph::VulkanMemoryPool::getInstance();
  for (int entryIndex = 0; entryIndex < numEntries; ++entryIndex) {
    const auto& entry = entries[entryIndex];
    const LongType cachePosition = entry.cachePos;
    if (entry.srcPtr == nullptr || entry.dstPtr == nullptr) {
      THROW_EXCEPTION("Vulkan KV scatter received a null device buffer");
    }
    if (entry.heads < 0 || entry.srcSeqLen < 0 || entry.dstSeqLen < 0 ||
        entry.dim < 0 || entry.lastPos < 0 ||
        entry.lastPos >= entry.srcSeqLen ||
        cachePosition < 0 || cachePosition >= entry.dstSeqLen) {
      THROW_EXCEPTION("Vulkan KV scatter received invalid tensor metadata");
    }
    if (entry.heads == 0 || entry.dim == 0) continue;

    graph::VulkanAllocRecord sourceRecord;
    graph::VulkanAllocRecord destinationRecord;
    if (!pool.queryRecord(const_cast<void*>(entry.srcPtr), sourceRecord) ||
        !pool.queryRecord(entry.dstPtr, destinationRecord)) {
      THROW_EXCEPTION(
          "Vulkan KV scatter requires Vulkan-owned device allocations");
    }
    if (sourceRecord.deviceId != deviceId ||
        destinationRecord.deviceId != deviceId) {
      THROW_EXCEPTION(
          "Vulkan KV scatter buffers must reside on the execution device");
    }

    const VkDeviceSize rowBytes =
        checkedProduct(entry.dim, static_cast<LongType>(elementSize),
                       "row byte count");
    const VkDeviceSize sourceHeadStride =
        checkedProduct(entry.srcSeqLen, entry.dim,
                       "source head stride");
    const VkDeviceSize destinationHeadStride =
        checkedProduct(entry.dstSeqLen, entry.dim,
                       "destination head stride");
    const VkDeviceSize sourcePosition =
        checkedProduct(entry.lastPos, entry.dim,
                       "source position offset");
    const VkDeviceSize destinationPosition =
        checkedProduct(cachePosition, entry.dim,
                       "destination position offset");

    for (LongType head = 0; head < entry.heads; ++head) {
      const VkDeviceSize sourceElements =
          checkedAdd(checkedProduct(head,
                                    static_cast<LongType>(sourceHeadStride),
                                    "source head offset"),
                     sourcePosition, "source element offset");
      const VkDeviceSize destinationElements =
          checkedAdd(checkedProduct(head,
                                    static_cast<LongType>(destinationHeadStride),
                                    "destination head offset"),
                     destinationPosition, "destination element offset");
      const VkDeviceSize sourceOffset =
          checkedProduct(static_cast<LongType>(sourceElements),
                         static_cast<LongType>(elementSize),
                         "source byte offset");
      const VkDeviceSize destinationOffset =
          checkedProduct(static_cast<LongType>(destinationElements),
                         static_cast<LongType>(elementSize),
                         "destination byte offset");

      validateRange(sourceRecord, sourceOffset, rowBytes, "source");
      validateRange(destinationRecord, destinationOffset, rowBytes,
                    "destination");
      if (!stream->enqueueCopy(entry.dstPtr, entry.srcPtr, rowBytes, 3,
                               destinationOffset, sourceOffset)) {
        THROW_EXCEPTION(
            "Vulkan KV scatter device-to-device copy submission failed");
      }
    }
  }
}

namespace {

void dispatchDynamic(NDArray* position, NDArray* status, NDArray** statics,
                     NDArray** presents, int numPairs, LongType mode,
                     LaunchContext* context,
                     const graph::GraphCompilationPolicy& policy = graph::GraphCompilationPolicy::standaloneEagerOp()) {
  if (context == nullptr || position == nullptr || status == nullptr || statics == nullptr ||
      presents == nullptr || numPairs <= 0) {
    THROW_EXCEPTION("Vulkan checked KV scatter requires position, status and every KV pair");
  }
  auto* stream = resolveExecutionStream(context, context->getDeviceID());
  std::vector<NDArray*> inputs;
  inputs.reserve(3 * numPairs);
  for (int i = 0; i < numPairs; ++i) {
    if (statics[i] == nullptr || presents[i] == nullptr) {
      THROW_EXCEPTION("Vulkan checked KV scatter received a missing KV buffer");
    }
    inputs.insert(inputs.end(), {statics[i], presents[i], position});
  }
  auto* descriptor = OpRegistrator::getInstance().getOperation("kv_scatter_dynamic");
  if (descriptor == nullptr) {
    THROW_EXCEPTION("Vulkan checked KV scatter descriptor is not installed");
  }
  graph::Context block(0);
  block.setInputArrays(static_cast<int>(inputs.size()), inputs.data(), false);
  block.setOutputArray(0, status, false);
  block.setIArguments(std::vector<LongType>{mode});
  std::string error;
  const Status result = graph::VulkanEagerExecutor::execute(
      descriptor->getOpHash(), block, *stream, policy, &error);
  if (result != Status::OK) {
    if (error.empty()) error = "Vulkan checked KV scatter descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }
}

}  // namespace

void kvScatterDynamic(NDArray* position, NDArray* status, NDArray** statics,
                      NDArray** presents, int numPairs, LaunchContext* context) {
  dispatchDynamic(position, status, statics, presents, numPairs, 0, context);
}

void kvScatterAdvance(NDArray* position, LaunchContext* context) {
  if (position == nullptr || context == nullptr) {
    THROW_EXCEPTION("Vulkan KV position advance requires position and launch context");
  }
  auto* stream = resolveExecutionStream(context, context->getDeviceID());
  // Keep setup exception-safe until the stream-ordered callback owns both arrays.
  std::unique_ptr<NDArray> statusOwner(
      NDArrayFactory::create(DataType::FLOAT32, 'c', {KV_SCATTER_STATUS_WORDS}, context));
  // Keep the descriptor's floating rank-4 operand ABI even though mode 1
  // never accesses these operands. Plan-owned runtime uses its actual pair.
  std::unique_ptr<NDArray> dummyOwner(
      NDArrayFactory::create(DataType::FLOAT32, 'c', {1, 1, 1, 1}, context));
  auto* status = statusOwner.get();
  auto* dummy = dummyOwner.get();
  std::function<void()> release = [status, dummy]() { delete dummy; delete status; };
  NDArray* pair[] = {dummy};
  statusOwner.release();
  dummyOwner.release();
  try {
    dispatchDynamic(position, status, pair, pair, 1, 1, context);
  } catch (...) {
    if (!stream->releaseAfterQueuedWork(release)) release();
    throw;
  }
  if (!stream->releaseAfterQueuedWork(release)) release();
}

// The device scalar is borrowed; only status storage and its host mirror are
// plan-owned. Async status publication is sticky and never reads the position.
struct KvScatterRuntime {
  NDArray* position = nullptr;
  NDArray* status = nullptr;
  int deviceId = -1;
  graph::GraphCompilationPolicy policy;
  graph::VulkanExecutionStream* stream = nullptr;  // publication owner
  graph::VulkanExecutionStream* workStream = nullptr;
  uint64_t streamId = 0;
  uint64_t workStreamId = 0;
  uint64_t done = 0;
  uint64_t published = 0;
  int32_t words[KV_SCATTER_STATUS_WORDS] = {};
  KvScatterStatusReport last;
  std::mutex mutex;
};

namespace {

graph::VulkanExecutionStream* recordedStream(graph::VulkanExecutionStream* address, uint64_t identity) {
  auto* live = graph::VulkanExecutionStream::fromOpaque(address, false);
  return live != nullptr && live->uniqueId() == identity ? live : nullptr;
}

void consumeStatus(KvScatterRuntime* runtime) {
  if (runtime->published == 0) return;
  auto* stream = recordedStream(runtime->stream, runtime->streamId);
  // A destroyed stream was drained; a retired/reused stream only changes its
  // identity after all its old work completed. Never dereference a dead owner.
  if (stream != nullptr && !stream->isComplete(runtime->published)) return;
  runtime->published = 0;
  const auto report = kvScatterDecodeStatus(runtime->words);
  if (runtime->last.code == KV_SCATTER_STATUS_OK && report.code != KV_SCATTER_STATUS_OK) runtime->last = report;
}

graph::VulkanExecutionStream* runtimeStream(KvScatterRuntime* runtime, LaunchContext* context) {
  auto* stream = resolveExecutionStream(context, runtime->deviceId);
  // All streams of this exact device use its canonical queue. The prior
  // publication still retires against the stream that owns its host copy.
  consumeStatus(runtime);
  if (runtime->stream != stream && runtime->published != 0) {
    // Keep the outstanding mirror alive/owned by its original stream; don't
    // overwrite it with another publication. Queue ordering needs no host wait.
    return stream;
  }
  runtime->stream = stream;
  runtime->streamId = stream->uniqueId();
  return stream;
}

}  // namespace

KvScatterRuntime* kvScatterRuntimeCreate(LongType* position, LaunchContext* context, std::string& error,
                                         const graph::GraphCompilationPolicy& policy) {
  graph::VulkanAllocRecord record;
  VkDeviceSize interior = 0;
  if (position == nullptr || reinterpret_cast<uintptr_t>(position) % alignof(LongType) != 0 ||
      !graph::VulkanMemoryPool::getInstance().resolveRecord(position, record, interior) ||
      context == nullptr || record.deviceId != context->getDeviceID() ||
      interior > record.logicalSize || sizeof(LongType) > record.logicalSize - interior) {
    error = "Vulkan KV position must be an aligned int64 scalar on the execution device";
    return nullptr;
  }
  auto* runtime = new KvScatterRuntime();
  runtime->deviceId = record.deviceId;
  runtime->policy = policy;
  try {
    runtime->stream = resolveExecutionStream(context, record.deviceId);
    runtime->streamId = runtime->stream->uniqueId();
    runtime->position = new NDArray(nullptr, position,
        ConstantShapeHelper::getInstance().vectorShapeInfo(1, DataType::INT64), context, false, false, 0);
    runtime->position->dataBuffer()->writeSpecial();
    runtime->status = NDArrayFactory::create(DataType::FLOAT32, 'c', {KV_SCATTER_STATUS_WORDS}, context);
    if (!runtime->stream->enqueueFill(runtime->status->specialBuffer(), 0, sizeof(runtime->words))) {
      THROW_EXCEPTION("Vulkan KV scatter status initialization failed");
    }
    runtime->status->dataBuffer()->writeSpecial();
    runtime->workStream = runtime->stream;
    runtime->workStreamId = runtime->streamId;
    runtime->done = runtime->stream->lastSequence();
  } catch (const std::exception& failure) {
    error = failure.what();
    kvScatterRuntimeDestroy(runtime);
    return nullptr;
  }
  return runtime;
}

void kvScatterRuntimeDestroy(KvScatterRuntime* runtime) {
  if (runtime == nullptr) return;
  // Teardown only: the status/mirror and borrowed scalar wrapper must outlive
  // their last recorded dispatch and asynchronous download.
  auto* workStream = recordedStream(runtime->workStream, runtime->workStreamId);
  auto* publishStream = recordedStream(runtime->stream, runtime->streamId);
  if (workStream != nullptr && runtime->done != 0) workStream->waitThrough(runtime->done);
  if (publishStream != nullptr && runtime->published != 0) publishStream->waitThrough(runtime->published);
  delete runtime->status;
  delete runtime->position;
  delete runtime;
}

void kvScatterRuntimeScatter(KvScatterRuntime* runtime, NDArray** statics, NDArray** presents,
                             int numPairs, LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  auto* stream = runtimeStream(runtime, context);
  try {
    dispatchDynamic(runtime->position, runtime->status, statics, presents, numPairs, 0, context, runtime->policy);
    // Separate dispatch, so every scatter chunk consumes the old position and
    // finishes its writes before the sole advance runs on the device queue.
    dispatchDynamic(runtime->position, runtime->status, statics, presents, 1, 1, context, runtime->policy);
    if (runtime->published == 0) {
      if (!stream->enqueueCopy(runtime->words, runtime->status->specialBuffer(), sizeof(runtime->words), 2)) {
        THROW_EXCEPTION("Vulkan KV scatter status publication failed");
      }
      runtime->stream = stream;
      runtime->streamId = stream->uniqueId();
      runtime->published = stream->lastSequence();
    }
    runtime->workStream = stream;
    runtime->workStreamId = stream->uniqueId();
    runtime->done = stream->lastSequence();
  } catch (...) {
    // Keep partial submissions alive even if the subsequent advance/status
    // publication failed. Teardown waits the actual last owner, not an old one.
    runtime->workStream = stream;
    runtime->workStreamId = stream->uniqueId();
    runtime->done = stream->lastSequence();
    throw;
  }
}

bool kvScatterRuntimePoll(KvScatterRuntime* runtime, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  consumeStatus(runtime);
  report = runtime->last;
  return report.code != KV_SCATTER_STATUS_OK;
}

void kvScatterRuntimeReset(KvScatterRuntime* runtime, LongType position, LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  auto* stream = runtimeStream(runtime, context);
  // A reset is an explicit control boundary. Retire a pre-reset mirror before
  // clearing it; the ordinary scatter path never waits.
  if (runtime->published != 0 && !runtime->stream->waitThrough(runtime->published)) {
    THROW_EXCEPTION("Vulkan KV scatter pre-reset publication wait failed");
  }
  if (!stream->enqueueCopy(runtime->position->specialBuffer(), &position, sizeof(position), 1) ||
      !stream->enqueueFill(runtime->status->specialBuffer(), 0, sizeof(runtime->words))) {
    THROW_EXCEPTION("Vulkan KV scatter reset submission failed");
  }
  runtime->position->dataBuffer()->writeSpecial();
  runtime->status->dataBuffer()->writeSpecial();
  runtime->last = KvScatterStatusReport{};
  runtime->published = 0;
  runtime->stream = stream;
  runtime->streamId = stream->uniqueId();
  runtime->workStream = stream;
  runtime->workStreamId = stream->uniqueId();
  runtime->done = stream->lastSequence();
}

LongType kvScatterRuntimeRead(KvScatterRuntime* runtime, LaunchContext* context, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  auto* stream = runtimeStream(runtime, context);
  // If an older mirror copy is still pending, enqueue the new copies on its
  // owner. One wait then retires both mirror writes in order; no extra drain.
  if (runtime->published != 0) stream = runtime->stream;
  LongType position = 0;
  if (!stream->enqueueCopy(&position, runtime->position->specialBuffer(), sizeof(position), 2) ||
      !stream->enqueueCopy(runtime->words, runtime->status->specialBuffer(), sizeof(runtime->words), 2) ||
      !stream->waitThrough(stream->lastSequence())) {
    THROW_EXCEPTION("Vulkan KV scatter position/status read failed");
  }
  runtime->stream = stream;
  runtime->streamId = stream->uniqueId();
  runtime->workStream = stream;
  runtime->workStreamId = stream->uniqueId();
  runtime->done = stream->lastSequence();
  runtime->published = runtime->done;
  consumeStatus(runtime);
  report = runtime->last;
  return position;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
