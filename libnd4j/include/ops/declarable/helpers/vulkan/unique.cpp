/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN && \
    (NOT_EXCLUDED(OP_unique) || NOT_EXCLUDED(OP_unique_with_counts))

#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/unique.h>

#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {

// The descriptor hash of whichever unique op this build includes; the count
// and the plain values/indices form share unique's carrier stages.
LongType vulkanUniqueDescriptorHash(bool withCounts) {
#if NOT_EXCLUDED(OP_unique) && NOT_EXCLUDED(OP_unique_with_counts)
  if (withCounts) {
    sd::ops::unique_with_counts descriptor;
    return descriptor.getOpHash();
  }
  sd::ops::unique descriptor;
  return descriptor.getOpHash();
#elif NOT_EXCLUDED(OP_unique)
  (void)withCounts;
  sd::ops::unique descriptor;
  return descriptor.getOpHash();
#else
  (void)withCounts;
  sd::ops::unique_with_counts descriptor;
  return descriptor.getOpHash();
#endif
}

// One eager Vulkan execution of the unique carrier stages over `outputs`
// (VulkanSegmentRecorder::recordGeneralOpStages, GeneralOpToSpirv COMPACT +
// UNIQUE_INDICES). `error` receives the recorder's cause on failure.
Status runVulkanUnique(LaunchContext* context, NDArray* input,
                       std::vector<NDArray*>& outputs, bool withCounts,
                       std::string& error) {
  std::vector<NDArray*> inputs{input};
  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);

  const int deviceId = input->getDataBuffer()->deviceId();
  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream =
      contextStream == nullptr
          ? graph::VulkanExecutionStream::defaultExecution(deviceId)
          : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    error = "no active Vulkan execution stream on device " +
            std::to_string(deviceId);
    return Status::VALIDATION;
  }

  const Status status = graph::VulkanEagerExecutor::execute(
      vulkanUniqueDescriptorHash(withCounts), opContext, *stream,
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status == Status::OK) NDArray::registerSpecialUse(outputs, inputs);
  return status;
}

}  // namespace

// CUDA uniqueCount counts first occurrences on the device; Vulkan runs the
// same unique carrier in count-only form (one rank-0 INT64 output, the
// COMPACT stage's nd4j.compact_count_only) and reads back that one scalar.
LongType uniqueCount(LaunchContext* context, NDArray* input) {
  if (input == nullptr) THROW_EXCEPTION("uniqueCount: null input");
  if (input->lengthOf() == 0) return 0;
  std::unique_ptr<NDArray> count(NDArrayFactory::create<LongType>(
      0, context != nullptr ? context : LaunchContext::defaultContext()));
  std::vector<NDArray*> outputs{count.get()};
  std::string error;
  const Status status = runVulkanUnique(context, input, outputs, false, error);
  if (status != Status::OK) {
    THROW_EXCEPTION(("Vulkan uniqueCount failed: " +
                     (error.empty() ? std::string("unknown cause") : error))
                        .c_str());
  }
  count->syncToHost();
  return count->e<LongType>(0);
}

Status uniqueFunctor(LaunchContext* context, NDArray* input, NDArray* values,
                     NDArray* indices, NDArray* counts) {
  std::vector<NDArray*> outputs{values, indices};
  if (counts != nullptr) outputs.push_back(counts);
  std::string error;
  return runVulkanUnique(context, input, outputs, counts != nullptr, error);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
