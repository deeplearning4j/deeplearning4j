/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// Vulkan implementation of the three per-decode-step bookkeeping operations
// declared in ops/declarable/helpers/decode_token_step.h. See that header's
// class comment for the shared contract. This file performs exactly one
// device-to-host copy per decode step (the 8-byte sampled-token readback in
// readSampledTokenId) and zero full-logits-row host syncs.

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/DataTypeUtils.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <ops/declarable/helpers/decode_token_step.h>

#include <sstream>

namespace sd {
namespace ops {
namespace helpers {
namespace {

graph::VulkanExecutionStream* resolveStream(LaunchContext* context, int deviceId) {
  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream,
                                                                false);
  if (stream == nullptr || !stream->isActive() || stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step could not resolve the exact-device execution "
        "stream");
  }
  return stream;
}

int resolveDeviceId(LaunchContext* context) {
  return context == nullptr ? -1 : context->getDeviceID();
}

graph::VulkanAllocRecord requireRecord(void* ptr, int deviceId, const char* role) {
  graph::VulkanAllocRecord record;
  auto& pool = graph::VulkanMemoryPool::getInstance();
  if (!pool.queryRecord(ptr, record)) {
    std::ostringstream message;
    message << "Vulkan decode-token-step requires a Vulkan-owned " << role
            << " allocation";
    THROW_EXCEPTION(message.str().c_str());
  }
  if (record.deviceId != deviceId) {
    std::ostringstream message;
    message << "Vulkan decode-token-step " << role
            << " buffer does not reside on the execution device";
    THROW_EXCEPTION(message.str().c_str());
  }
  return record;
}

}  // namespace

void* beginDecodeSubmissionScope(LaunchContext* context) {
  const int deviceId = resolveDeviceId(context);
  if (deviceId < 0) return nullptr;
  auto* deviceContext = graph::VulkanDeviceContext::getContext(deviceId);
  if (deviceContext == nullptr || !deviceContext->beginDeferredSubmission()) {
    // No submission timeline, a lost device, or another thread owns the
    // window: submissions go straight to the queue (still without host waits).
    return nullptr;
  }
  return deviceContext;
}

void endDecodeSubmissionScope(void* state) {
  if (state == nullptr) return;
  auto* deviceContext = static_cast<graph::VulkanDeviceContext*>(state);
  const VkResult result = deviceContext->endDeferredSubmission();
  if (result != VK_SUCCESS) {
    // Runs from a destructor: report here; every entry of the failed batch
    // already reports failure to whoever waits on it.
    sd_printf("Vulkan decode submission scope: final step submission failed "
              "(VkResult=%d)\n",
              static_cast<int>(result));
  }
}

LongType readSampledTokenId(NDArray* sampledToken, LaunchContext* context) {
  if (sampledToken == nullptr) {
    THROW_EXCEPTION("Vulkan decode-token-step received a null sampledToken array");
  }
  const int deviceId = resolveDeviceId(context);
  auto* stream = resolveStream(context, deviceId);

  NDArray::prepareSpecialUse({}, {sampledToken});
  void* srcPtr = sd::graph::dspBuffer(sampledToken);
  requireRecord(srcPtr, deviceId, "sampledToken");

  LongType value = 0;
  if (!stream->enqueueCopy(&value, srcPtr, sizeof(value), /*direction=*/2) ||
      !stream->synchronize()) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step could not read the sampled token id back to "
        "host");
  }
  NDArray::registerSpecialUse({}, {sampledToken});
  return value;
}

void writeGeneratedToken(NDArray* generatedTokenIds, LongType step, LongType tokenId,
                         LaunchContext* context) {
  if (generatedTokenIds == nullptr) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step received a null generatedTokenIds array");
  }
  if (step < 0) {
    THROW_EXCEPTION("Vulkan decode-token-step received a negative step index");
  }
  const int deviceId = resolveDeviceId(context);
  auto* stream = resolveStream(context, deviceId);

  NDArray::prepareSpecialUse({generatedTokenIds}, {});
  void* dstPtr = sd::graph::dspBuffer(generatedTokenIds);
  const auto record = requireRecord(dstPtr, deviceId, "generatedTokenIds");

  const size_t elementSize = DataTypeUtils::sizeOfElement(generatedTokenIds->dataType());
  if (elementSize != sizeof(LongType)) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step requires an INT64 generatedTokenIds array");
  }
  const VkDeviceSize offset = static_cast<VkDeviceSize>(step) * elementSize;
  if (offset + elementSize > record.logicalSize) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step write offset exceeds the generatedTokenIds "
        "allocation");
  }

  // enqueueCopy snapshots the host value into staging at enqueue time, so the
  // upload is stream-ordered like cudaMemcpyAsync and needs no host wait: the
  // next consumer (the next step's readback, or a D2H of generatedTokenIds)
  // waits on a later point of the same queue.
  LongType value = tokenId;
  if (!stream->enqueueCopy(dstPtr, &value, elementSize, /*direction=*/1, offset,
                           /*srcOffset=*/0)) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step could not write the generated token id");
  }
  NDArray::registerSpecialUse({generatedTokenIds}, {});
}

void gatherEmbeddingForToken(NDArray* embeddingTable, LongType tokenId,
                             NDArray* destEmbeddingRow, LaunchContext* context) {
  if (embeddingTable == nullptr || destEmbeddingRow == nullptr) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step received a null embedding table or "
        "destination row");
  }
  if (tokenId < 0 || tokenId >= embeddingTable->sizeAt(0)) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step received an out-of-range token id for "
        "embedding gather");
  }
  const int deviceId = resolveDeviceId(context);
  auto* stream = resolveStream(context, deviceId);

  NDArray::prepareSpecialUse({destEmbeddingRow}, {embeddingTable});
  void* srcPtr = sd::graph::dspBuffer(embeddingTable);
  void* dstPtr = sd::graph::dspBuffer(destEmbeddingRow);
  const auto srcRecord = requireRecord(srcPtr, deviceId, "embeddingTable");
  const auto dstRecord = requireRecord(dstPtr, deviceId, "destEmbeddingRow");

  const LongType hidden = embeddingTable->sizeAt(1);
  // Element stride of dimension 0, matching cpu/decode_token_step.cpp's
  // tableRowStride usage exactly -- NOT necessarily == hidden for a
  // non-contiguous view, though embedding tables are c-ordered in practice.
  const LongType tableRowStride = embeddingTable->strideAt(0);
  const size_t elementSize = DataTypeUtils::sizeOfElement(embeddingTable->dataType());

  const VkDeviceSize rowBytes = static_cast<VkDeviceSize>(hidden) * elementSize;
  const VkDeviceSize srcOffset =
      static_cast<VkDeviceSize>(tokenId) * static_cast<VkDeviceSize>(tableRowStride) *
      elementSize;
  if (srcOffset + rowBytes > srcRecord.logicalSize) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step embedding gather source range exceeds its "
        "device allocation");
  }
  if (rowBytes > dstRecord.logicalSize) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step embedding gather destination range exceeds "
        "its device allocation");
  }

  // Device-to-device and stream-ordered: the next step's plan replay on the
  // same queue reads destEmbeddingRow after it (no host wait).
  if (!stream->enqueueCopy(dstPtr, srcPtr, rowBytes, /*direction=*/3, /*dstOffset=*/0,
                           srcOffset)) {
    THROW_EXCEPTION(
        "Vulkan decode-token-step embedding gather device-to-device copy "
        "submission failed");
  }
  NDArray::registerSpecialUse({destEmbeddingRow}, {embeddingTable});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
