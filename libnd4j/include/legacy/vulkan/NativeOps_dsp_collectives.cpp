/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <dsp/NativeOpsDsp.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <legacy/NativeOps.h>

#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>


namespace {

constexpr int kCollectiveSuccess = 0;
constexpr int kCollectiveInvalidArgument = -1;
constexpr int kCollectiveCapabilityUnavailable = -2;
constexpr int kCollectiveSubmissionFailed = -3;

struct VulkanCollectiveCommunicator {
  int worldSize;
  int rank;
  int deviceId;
};

void collectiveError(int code, const std::string& message) {
  const auto status = code == kCollectiveInvalidArgument
                          ? sd::Status::BAD_INPUT
                          : sd::Status::KERNEL_FAILURE;
  safeSetErrorContext(static_cast<int>(status), message.c_str());
}

bool validSingletonParameters(int numRanks, int rankId, int deviceId,
                              std::string& error) {
  if (numRanks != 1 || rankId != 0) {
    error =
        "Vulkan collective capability unavailable: this backend exposes no "
        "shared multi-physical-device Vulkan device-group transport; only "
        "worldSize=1, rank=0 is supported";
    return false;
  }

  auto& manager = sd::graph::VulkanDeviceManager::getInstance();
  if (!manager.initialize()) {
    error = "Vulkan collective initialization failed: Vulkan is unavailable";
    return false;
  }
  if (deviceId < 0 || deviceId >= manager.deviceCount()) {
    error = "Vulkan collective initialization failed: deviceId is outside the "
            "enumerated Vulkan device range";
    return false;
  }
  auto* context = sd::graph::VulkanDeviceContext::getContext(deviceId);
  if (context == nullptr || context->isLost()) {
    error =
        "Vulkan collective initialization failed: device context is unavailable or lost";
    return false;
  }
  return true;
}

VulkanCollectiveCommunicator* communicator(sd::Pointer handle,
                                           const char* operation) {
  if (handle == nullptr) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: communicator handle is null");
    return nullptr;
  }
  auto* comm = reinterpret_cast<VulkanCollectiveCommunicator*>(handle);
  if (comm->worldSize != 1 || comm->rank != 0) {
    collectiveError(
        kCollectiveCapabilityUnavailable,
        std::string("Vulkan ") + operation +
            " capability unavailable: communicator is not a supported "
            "world-size-one communicator");
    return nullptr;
  }
  return comm;
}

// The collective dataType argument is the NCCL datatype code, not an
// sd::DataType ordinal: NcclCommunicator.dataTypeToNative writes these codes
// and CUDA's toNcclDataType (legacy/cuda/NativeOps_dsp.cu) reads them. Read as
// sd::DataType they name other widths (7 = DOUBLE would be INT8, 9 = INT64
// would be INT32), so a transfer would move only part of the buffer. CUDA maps
// an unknown code to float32; here an unknown code is rejected, because any
// width chosen for it would be a guess.
bool elementSize(int dataType, uint64_t& size) {
  switch (dataType) {
    case 1:   // HALF     -> ncclFloat16
    case 16:  // BFLOAT16 -> ncclBfloat16
      size = 2;
      return true;
    case 5:  // FLOAT -> ncclFloat32
    case 3:  // INT32 -> ncclInt32
      size = 4;
      return true;
    case 7:  // DOUBLE -> ncclFloat64
    case 9:  // INT64  -> ncclInt64
      size = 8;
      return true;
    case 2:  // INT8  -> ncclInt8
    case 6:  // UINT8 -> ncclUint8
      size = 1;
      return true;
    default:
      return false;
  }
}

bool checkedByteCount(sd::LongType count, int dataType, VkDeviceSize& bytes,
                      const char* operation) {
  if (count < 0) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: element count is negative");
    return false;
  }

  uint64_t width = 0;
  if (!elementSize(dataType, width)) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: unsupported collective data type code " +
                        std::to_string(dataType) +
                        " (NCCL codes: 1 HALF, 2 INT8, 3 INT32, 5 FLOAT, "
                        "6 UINT8, 7 DOUBLE, 9 INT64, 16 BFLOAT16)");
    return false;
  }

  const uint64_t elements = static_cast<uint64_t>(count);
  if (elements > std::numeric_limits<uint64_t>::max() / width) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: byte count overflow");
    return false;
  }
  bytes = static_cast<VkDeviceSize>(elements * width);
  return true;
}

sd::graph::VulkanExecutionStream* resolveCollectiveStream(
    sd::Pointer streamHandle, int deviceId, const char* operation) {
  auto* stream =
      streamHandle == nullptr
          ? sd::graph::VulkanExecutionStream::currentOrDefault(deviceId)
          : sd::graph::VulkanExecutionStream::fromOpaque(streamHandle, false);
  if (stream == nullptr || !stream->isActive()) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: execution stream is unavailable");
    return nullptr;
  }
  if (stream->deviceId() != deviceId) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: stream does not belong to the communicator "
                        "device");
    return nullptr;
  }
  return stream;
}

// Enqueues the world-size-one data movement on the receive stream. A paired
// Send/Recv names a second stream (the Send's); its earlier work, which may
// still be writing the send buffer, is ordered before the copy the way NCCL
// orders both sides of a self send/recv pair.
int enqueueSingletonCopy(VulkanCollectiveCommunicator* comm,
                         sd::Pointer sendBuffer, sd::Pointer receiveBuffer,
                         sd::LongType count, int dataType,
                         sd::Pointer streamHandle, const char* operation,
                         sd::Pointer producerStreamHandle = nullptr,
                         bool producerStreamNamed = false) {
  if (sendBuffer == nullptr || receiveBuffer == nullptr) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: send or receive buffer is null");
    return kCollectiveInvalidArgument;
  }

  VkDeviceSize bytes = 0;
  if (!checkedByteCount(count, dataType, bytes, operation)) {
    return kCollectiveInvalidArgument;
  }
  if (bytes == 0) return kCollectiveSuccess;

  auto& pool = sd::graph::VulkanMemoryPool::getInstance();
  sd::graph::VulkanAllocRecord source;
  sd::graph::VulkanAllocRecord destination;
  if (!pool.queryRecord(sendBuffer, source) ||
      !pool.queryRecord(receiveBuffer, destination)) {
    collectiveError(
        kCollectiveInvalidArgument,
        std::string("Vulkan ") + operation +
            " failed: buffers must be VulkanMemoryPool device allocations");
    return kCollectiveInvalidArgument;
  }
  if (source.deviceId != comm->deviceId ||
      destination.deviceId != comm->deviceId) {
    collectiveError(
        kCollectiveInvalidArgument,
        std::string("Vulkan ") + operation +
            " failed: buffer ownership does not match the communicator device");
    return kCollectiveInvalidArgument;
  }
  if (bytes > source.logicalSize || bytes > destination.logicalSize) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: requested transfer exceeds a buffer");
    return kCollectiveInvalidArgument;
  }

  auto* stream =
      resolveCollectiveStream(streamHandle, comm->deviceId, operation);
  if (stream == nullptr) return kCollectiveInvalidArgument;
  if (producerStreamNamed) {
    auto* producer = resolveCollectiveStream(producerStreamHandle,
                                             comm->deviceId, operation);
    if (producer == nullptr) return kCollectiveInvalidArgument;
    if (producer != stream) {
      auto* ready = sd::graph::VulkanExecutionEvent::create();
      const bool ordered = ready != nullptr && ready->record(producer) &&
                           stream->waitEvent(*ready);
      if (ready != nullptr) sd::graph::VulkanExecutionEvent::destroy(ready);
      if (!ordered) {
        collectiveError(kCollectiveSubmissionFailed,
                        std::string("Vulkan ") + operation +
                            " failed: ordering the receive stream after the "
                            "send stream failed");
        return kCollectiveSubmissionFailed;
      }
    }
  }
  if (sendBuffer == receiveBuffer) return kCollectiveSuccess;

  if (!pool.copyDeviceToDeviceAsync(receiveBuffer, sendBuffer, bytes, stream)) {
    collectiveError(kCollectiveSubmissionFailed,
                    std::string("Vulkan ") + operation +
                        " failed: device-local transfer submission failed");
    return kCollectiveSubmissionFailed;
  }
  return kCollectiveSuccess;
}

enum class PendingKind { kCollective, kSend, kRecv };

struct PendingCollective {
  PendingKind kind;
  VulkanCollectiveCommunicator* communicator;
  sd::Pointer sendBuffer;
  sd::Pointer receiveBuffer;
  sd::LongType count;
  int dataType;
  sd::Pointer stream;
  const char* operation;
};

// NCCL groups nest: ncclGroupStart increments a per-thread depth and only the
// outermost ncclGroupEnd launches the deferred operations.
thread_local int collectiveGroupDepth = 0;
thread_local std::vector<PendingCollective> pendingCollectives;

int enqueueOrGroup(VulkanCollectiveCommunicator* comm,
                   sd::Pointer sendBuffer, sd::Pointer receiveBuffer,
                   sd::LongType count, int dataType, sd::Pointer stream,
                   const char* operation) {
  if (collectiveGroupDepth == 0) {
    return enqueueSingletonCopy(comm, sendBuffer, receiveBuffer, count,
                                dataType, stream, operation);
  }
  pendingCollectives.push_back({PendingKind::kCollective, comm, sendBuffer,
                                receiveBuffer, count, dataType, stream,
                                operation});
  return kCollectiveSuccess;
}

// Point-to-point on a world-size-one communicator: the only peer is rank 0,
// this rank. NCCL completes a send to self only against the matching receive
// from self posted in the same group (outside a group the send waits forever
// for a receive that can never be posted), and the k-th send matches the k-th
// receive with the same count and datatype. The same contract is enforced
// here, with a diagnostic instead of a hang for an ungrouped call.
int postPointToPoint(PendingKind kind, sd::Pointer commHandle,
                     sd::Pointer buffer, sd::LongType count, int dataType,
                     int peerRank, sd::Pointer stream, const char* operation) {
  auto* comm = communicator(commHandle, operation);
  if (comm == nullptr) return kCollectiveInvalidArgument;
  if (peerRank < 0 || peerRank >= comm->worldSize) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation + " failed: peer rank " +
                        std::to_string(peerRank) +
                        " is outside the communicator's world of size " +
                        std::to_string(comm->worldSize));
    return kCollectiveInvalidArgument;
  }
  if (buffer == nullptr) {
    collectiveError(kCollectiveInvalidArgument,
                    std::string("Vulkan ") + operation +
                        " failed: buffer is null");
    return kCollectiveInvalidArgument;
  }
  VkDeviceSize bytes = 0;
  if (!checkedByteCount(count, dataType, bytes, operation)) {
    return kCollectiveInvalidArgument;
  }
  if (collectiveGroupDepth == 0) {
    collectiveError(
        kCollectiveInvalidArgument,
        std::string("Vulkan ") + operation +
            " failed: a send/receive with rank " + std::to_string(peerRank) +
            " (this rank) completes only against its matching receive/send "
            "in the same ncclGroupStart/ncclGroupEnd group");
    return kCollectiveInvalidArgument;
  }
  pendingCollectives.push_back(
      {kind, comm, kind == PendingKind::kSend ? buffer : nullptr,
       kind == PendingKind::kRecv ? buffer : nullptr, count, dataType, stream,
       operation});
  return kCollectiveSuccess;
}

struct PointToPointPair {
  const PendingCollective* send;
  const PendingCollective* receive;
};

// Pairs the group's sends and receives per communicator in posting order.
// Returns false, with the error set, when any side is left unmatched or a pair
// disagrees on count or datatype; nothing in the group is launched then.
bool matchPointToPoint(const std::vector<PendingCollective>& operations,
                       std::vector<PointToPointPair>& pairs) {
  std::vector<const PendingCollective*> sends;
  std::vector<const PendingCollective*> receives;
  for (const auto& operation : operations) {
    if (operation.kind == PendingKind::kSend) sends.push_back(&operation);
    if (operation.kind == PendingKind::kRecv) receives.push_back(&operation);
  }
  std::vector<bool> receiveUsed(receives.size(), false);
  for (const auto* send : sends) {
    const PendingCollective* match = nullptr;
    for (size_t i = 0; i < receives.size(); ++i) {
      if (receiveUsed[i] || receives[i]->communicator != send->communicator) {
        continue;
      }
      receiveUsed[i] = true;
      match = receives[i];
      break;
    }
    if (match == nullptr) {
      collectiveError(kCollectiveInvalidArgument,
                      "Vulkan ncclGroupEnd failed: a Send has no matching "
                      "Recv on the same communicator in this group");
      return false;
    }
    if (match->count != send->count || match->dataType != send->dataType) {
      collectiveError(
          kCollectiveInvalidArgument,
          "Vulkan ncclGroupEnd failed: a Send/Recv pair disagrees on count "
          "or datatype (send " +
              std::to_string(send->count) + " x code " +
              std::to_string(send->dataType) + ", recv " +
              std::to_string(match->count) + " x code " +
              std::to_string(match->dataType) + ")");
      return false;
    }
    pairs.push_back({send, match});
  }
  for (size_t i = 0; i < receives.size(); ++i) {
    if (!receiveUsed[i]) {
      collectiveError(kCollectiveInvalidArgument,
                      "Vulkan ncclGroupEnd failed: a Recv has no matching "
                      "Send on the same communicator in this group");
      return false;
    }
  }
  return true;
}

}  // namespace

sd::Pointer ncclCommInit(int numRanks, int rankId, int deviceId) {
  std::string error;
  if (!validSingletonParameters(numRanks, rankId, deviceId, error)) {
    const int code =
        numRanks == 1 && rankId == 0 ? kCollectiveInvalidArgument
                                     : kCollectiveCapabilityUnavailable;
    collectiveError(code, error);
    return nullptr;
  }

  auto* comm = new VulkanCollectiveCommunicator{1, 0, deviceId};
  return reinterpret_cast<sd::Pointer>(comm);
}

sd::Pointer ncclCommInitWithId(int numRanks, int rankId,
                               sd::Pointer uniqueId) {
  (void)uniqueId;
  if (numRanks == 1 && rankId == 0) {
    collectiveError(
        kCollectiveCapabilityUnavailable,
        "Vulkan ncclCommInitWithId capability unavailable: unique-ID bootstrap "
        "is a multi-process transport operation and no Vulkan transport is "
        "configured");
  } else {
    collectiveError(
        kCollectiveCapabilityUnavailable,
        "Vulkan ncclCommInitWithId capability unavailable: no shared Vulkan "
        "device-group or external transport is configured");
  }
  return nullptr;
}

sd::Pointer ncclGetUniqueId() {
  collectiveError(
      kCollectiveCapabilityUnavailable,
      "Vulkan ncclGetUniqueId capability unavailable: unique-ID bootstrap "
      "requires a configured multi-process transport");
  return nullptr;
}

void ncclCommDestroy(sd::Pointer commHandle) {
  delete reinterpret_cast<VulkanCollectiveCommunicator*>(commHandle);
}

int ncclDoAllReduce(sd::Pointer commHandle, sd::Pointer sendBuf,
                    sd::Pointer recvBuf, sd::LongType numElements,
                    int dataType, int reduceOp, sd::Pointer stream) {
  auto* comm = communicator(commHandle, "AllReduce");
  if (comm == nullptr) return kCollectiveInvalidArgument;
  if (reduceOp < 0 || reduceOp > 4) {
    collectiveError(kCollectiveInvalidArgument,
                    "Vulkan AllReduce failed: unsupported reduction operation");
    return kCollectiveInvalidArgument;
  }
  return enqueueOrGroup(comm, sendBuf, recvBuf, numElements, dataType,
                        stream, "AllReduce");
}

int ncclDoAllGather(sd::Pointer commHandle, sd::Pointer sendBuf,
                    sd::Pointer recvBuf, sd::LongType sendCount,
                    int dataType, sd::Pointer stream) {
  auto* comm = communicator(commHandle, "AllGather");
  if (comm == nullptr) return kCollectiveInvalidArgument;
  return enqueueOrGroup(comm, sendBuf, recvBuf, sendCount, dataType,
                        stream, "AllGather");
}

int ncclDoReduceScatter(sd::Pointer commHandle, sd::Pointer sendBuf,
                        sd::Pointer recvBuf, sd::LongType recvCount,
                        int dataType, int reduceOp, sd::Pointer stream) {
  auto* comm = communicator(commHandle, "ReduceScatter");
  if (comm == nullptr) return kCollectiveInvalidArgument;
  if (reduceOp < 0 || reduceOp > 4) {
    collectiveError(
        kCollectiveInvalidArgument,
        "Vulkan ReduceScatter failed: unsupported reduction operation");
    return kCollectiveInvalidArgument;
  }
  return enqueueOrGroup(comm, sendBuf, recvBuf, recvCount, dataType,
                        stream, "ReduceScatter");
}

int ncclDoSend(sd::Pointer commHandle, sd::Pointer sendBuf,
               sd::LongType numElements, int dataType, int peerRank,
               sd::Pointer stream) {
  return postPointToPoint(PendingKind::kSend, commHandle, sendBuf, numElements,
                          dataType, peerRank, stream, "Send");
}

int ncclDoRecv(sd::Pointer commHandle, sd::Pointer recvBuf,
               sd::LongType numElements, int dataType, int peerRank,
               sd::Pointer stream) {
  return postPointToPoint(PendingKind::kRecv, commHandle, recvBuf, numElements,
                          dataType, peerRank, stream, "Recv");
}

int ncclGroupStart() {
  if (collectiveGroupDepth == 0) pendingCollectives.clear();
  ++collectiveGroupDepth;
  return kCollectiveSuccess;
}

int ncclGroupEnd() {
  if (collectiveGroupDepth == 0) {
    collectiveError(kCollectiveInvalidArgument,
                    "Vulkan ncclGroupEnd failed: no group is open on this "
                    "thread");
    return kCollectiveInvalidArgument;
  }
  if (--collectiveGroupDepth > 0) return kCollectiveSuccess;

  auto operations = std::move(pendingCollectives);
  pendingCollectives.clear();

  std::vector<PointToPointPair> pairs;
  if (!matchPointToPoint(operations, pairs)) return kCollectiveInvalidArgument;

  int firstError = kCollectiveSuccess;
  auto note = [&firstError](int status) {
    if (status != kCollectiveSuccess && firstError == kCollectiveSuccess) {
      firstError = status;
    }
  };
  for (const auto& operation : operations) {
    if (operation.kind != PendingKind::kCollective) continue;
    note(enqueueSingletonCopy(
        operation.communicator, operation.sendBuffer, operation.receiveBuffer,
        operation.count, operation.dataType, operation.stream,
        operation.operation));
  }
  for (const auto& pair : pairs) {
    note(enqueueSingletonCopy(pair.receive->communicator,
                              pair.send->sendBuffer,
                              pair.receive->receiveBuffer, pair.receive->count,
                              pair.receive->dataType, pair.receive->stream,
                              "Send/Recv", pair.send->stream, true));
  }
  return firstError;
}


#endif  // SD_VULKAN && HAVE_VULKAN
