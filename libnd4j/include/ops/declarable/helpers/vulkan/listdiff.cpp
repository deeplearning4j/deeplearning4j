/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_listdiff)

#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/listdiff.h>

#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {

// One eager Vulkan execution of the listdiff carrier stage over `outputs`
// (VulkanSegmentRecorder::recordGeneralOpStages, GeneralOpToSpirv COMPACT).
Status runVulkanListDiff(LaunchContext* context, NDArray* values, NDArray* keep,
                         std::vector<NDArray*>& outputs, std::string& error) {
  std::vector<NDArray*> inputs{values, keep};
  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);

  const int deviceId = values->getDataBuffer()->deviceId();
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

  sd::ops::listdiff descriptor;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *stream,
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status == Status::OK) NDArray::registerSpecialUse(outputs, inputs);
  return status;
}

}  // namespace

// CUDA listDiffCount counts the values absent from `keep` on the device;
// Vulkan runs the listdiff carrier in count-only form (one rank-0 INT64
// output, the COMPACT stage's nd4j.compact_count_only) and reads back that
// one scalar.
LongType listDiffCount(LaunchContext* context, NDArray* values, NDArray* keep) {
  if (values == nullptr || keep == nullptr) {
    THROW_EXCEPTION("listDiffCount: null input");
  }
  if (values->lengthOf() == 0) return 0;
  if (keep->lengthOf() == 0) return values->lengthOf();
  std::unique_ptr<NDArray> count(NDArrayFactory::create<LongType>(
      0, context != nullptr ? context : LaunchContext::defaultContext()));
  std::vector<NDArray*> outputs{count.get()};
  std::string error;
  const Status status = runVulkanListDiff(context, values, keep, outputs, error);
  if (status != Status::OK) {
    THROW_EXCEPTION(("Vulkan listDiffCount failed: " +
                     (error.empty() ? std::string("unknown cause") : error))
                        .c_str());
  }
  count->syncToHost();
  return count->e<LongType>(0);
}

Status listDiffFunctor(LaunchContext* context, NDArray* values, NDArray* keep,
                       NDArray* output1, NDArray* output2) {
  std::vector<NDArray*> outputs{output1, output2};
  std::string error;
  return runVulkanListDiff(context, values, keep, outputs, error);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
