/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/image_suppression.h>

#include <string>
#include <vector>

#if NOT_EXCLUDED(OP_non_max_suppression) || NOT_EXCLUDED(OP_non_max_suppression_v3) || \
    NOT_EXCLUDED(OP_non_max_suppression_overlaps)
namespace sd {
namespace ops {
namespace helpers {
namespace {

graph::VulkanExecutionStream* resolveStream(LaunchContext* context, int deviceId) {
  const auto opaque =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream = opaque == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(opaque, false);
  if (stream == nullptr || !stream->isActive() || stream->deviceId() != deviceId) {
    THROW_EXCEPTION(opaque == nullptr
                        ? "Vulkan NMS could not resolve the exact-device default execution stream"
                        : "Vulkan NMS received an invalid context-owned execution stream");
  }
  return stream;
}

// Runs the op descriptor's Vulkan lowering with outputs {selected indices, selected count}.
// No NMS lowering is registered yet, so the executor reports the missing lowering and this throws.
template <typename Op>
void executeNms(Op& descriptor, LaunchContext* context, NDArray* boxes, NDArray* scores,
                double overlapThreshold, double scoreThreshold, NDArray* output, NDArray* count) {
  if (boxes == nullptr || scores == nullptr || output == nullptr || count == nullptr ||
      boxes->getDataBuffer() == nullptr || scores->getDataBuffer() == nullptr ||
      output->getDataBuffer() == nullptr || count->getDataBuffer() == nullptr) {
    THROW_EXCEPTION("Vulkan NMS received an invalid tensor buffer");
  }

  const int deviceId = boxes->getDataBuffer()->deviceId();
  if (deviceId < 0 || scores->getDataBuffer()->deviceId() != deviceId ||
      output->getDataBuffer()->deviceId() != deviceId ||
      count->getDataBuffer()->deviceId() != deviceId ||
      (context != nullptr && context->getDeviceID() != deviceId)) {
    THROW_EXCEPTION("Vulkan NMS tensors and launch context must use one device");
  }

  std::vector<NDArray*> inputs{boxes, scores};
  std::vector<NDArray*> outputs{output, count};
  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(), false);
  opContext.setIArguments(std::vector<LongType>{output->lengthOf()});
  opContext.setTArguments(std::vector<double>{overlapThreshold, scoreThreshold});

  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *resolveStream(context, deviceId),
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status != Status::OK) {
    if (error.empty()) error = "Vulkan NMS descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }

  NDArray::registerSpecialUse(outputs, inputs);
}

}  // namespace

void nonMaxSuppression(LaunchContext* context, NmsVariant variant, NDArray* boxes, NDArray* scores,
                       double overlapThreshold, double scoreThreshold, NDArray* output, NDArray* count) {
  switch (variant) {
    case NmsVariant::V2: {
#if NOT_EXCLUDED(OP_non_max_suppression)
      sd::ops::non_max_suppression descriptor;
      executeNms(descriptor, context, boxes, scores, overlapThreshold, scoreThreshold, output, count);
      return;
#else
      THROW_EXCEPTION("Vulkan non_max_suppression is excluded from this build");
#endif
    }
    case NmsVariant::V3: {
#if NOT_EXCLUDED(OP_non_max_suppression_v3)
      sd::ops::non_max_suppression_v3 descriptor;
      executeNms(descriptor, context, boxes, scores, overlapThreshold, scoreThreshold, output, count);
      return;
#else
      THROW_EXCEPTION("Vulkan non_max_suppression_v3 is excluded from this build");
#endif
    }
    case NmsVariant::OVERLAPS: {
#if NOT_EXCLUDED(OP_non_max_suppression_overlaps)
      sd::ops::non_max_suppression_overlaps descriptor;
      executeNms(descriptor, context, boxes, scores, overlapThreshold, scoreThreshold, output, count);
      return;
#else
      THROW_EXCEPTION("Vulkan non_max_suppression_overlaps is excluded from this build");
#endif
    }
  }
  THROW_EXCEPTION("Vulkan NMS received an unknown variant");
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif

#endif  // SD_VULKAN && HAVE_VULKAN
