/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_choose)

#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/helpers/choose.h>
#include <system/op_enums.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

void countChooseMatchesOnDevice(LaunchContext* launchContext,
                                const std::vector<NDArray*>& inputs, int mode,
                                const std::vector<double>& tArgs,
                                NDArray* numResults) {
  if (inputs.empty() || inputs[0] == nullptr || numResults == nullptr) {
    THROW_EXCEPTION("Vulkan choose count requires non-null input and numResults");
  }
  LaunchContext* ctx =
      launchContext != nullptr ? launchContext : LaunchContext::defaultContext();

  // Helper to run LEGACY_REDUCE_LONG MatchCondition on the Vulkan GPU.
  const auto countScalarMatch = [&](NDArray* data, double compare) {
    if (data->isEmpty() || data->lengthOf() == 0) {
      numResults->p(0, static_cast<LongType>(0));
      numResults->tickWriteHost();
      numResults->syncToDevice();
      return;
    }
    graph::VulkanLegacyInvocation inv(graph::LEGACY_REDUCE_LONG,
                                      static_cast<int>(reduce::MatchCondition));
    inv.inputs.emplace_back(graph::vulkanLegacyTensor(data));
    inv.outputs.emplace_back(graph::vulkanLegacyTensor(numResults));
    inv.booleanArguments.emplace_back(false);
    inv.floatingArguments = {compare, static_cast<double>(SD_EPSILON),
                             static_cast<double>(mode)};
    graph::requireVulkanLegacyExecution(ctx, inv);
  };

  if (inputs.size() == 1) {
    const double scalar = tArgs.empty() ? 0.0 : tArgs[0];
    countScalarMatch(inputs[0], scalar);
    return;
  }

  NDArray* arg = inputs[0];
  NDArray* comp = inputs[1];
  if (comp == nullptr) {
    const double scalar = tArgs.empty() ? 0.0 : tArgs[0];
    countScalarMatch(arg, scalar);
    return;
  }
  if (arg->isScalar() || comp->isScalar()) {
    NDArray* data = arg->isScalar() ? comp : arg;
    NDArray* scalarArr = arg->isScalar() ? arg : comp;
    scalarArr->syncToHost();
    countScalarMatch(data, scalarArr->e<double>(0));
    return;
  }
  if (arg->isEmpty() || arg->lengthOf() == 0) {
    numResults->p(0, static_cast<LongType>(0));
    numResults->tickWriteHost();
    numResults->syncToDevice();
    return;
  }

  // Two non-scalar inputs: evaluate pairwise MatchCondition into a BOOL mask
  // on the Vulkan GPU, then count true entries with CountNonZero on-device
  // (mirroring helpers/vulkan/compare_elem.cpp).
  std::vector<LongType> shape(arg->shapeOf(), arg->shapeOf() + arg->rankOf());
  NDArray* matched =
      NDArrayFactory::create(DataType::BOOL, arg->ordering(), shape, ctx);
  try {
    graph::VulkanLegacyInvocation pairInv(
        graph::LEGACY_PAIRWISE_BOOL, static_cast<int>(pairwise::MatchCondition));
    pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(arg));
    pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(comp));
    pairInv.outputs.emplace_back(graph::vulkanLegacyTensor(matched));
    pairInv.floatingArguments = {static_cast<double>(SD_EPSILON),
                                 static_cast<double>(mode)};
    graph::requireVulkanLegacyExecution(ctx, pairInv);

    graph::VulkanLegacyInvocation countInv(
        graph::LEGACY_REDUCE_LONG, static_cast<int>(reduce::CountNonZero));
    countInv.inputs.emplace_back(graph::vulkanLegacyTensor(matched));
    countInv.outputs.emplace_back(graph::vulkanLegacyTensor(numResults));
    countInv.booleanArguments.emplace_back(false);
    graph::requireVulkanLegacyExecution(ctx, countInv);
  } catch (...) {
    delete matched;
    throw;
  }
  delete matched;
}

void executeChoose(LaunchContext* launchContext,
                   const std::vector<NDArray*>& inputs, int mode,
                   const std::vector<double>& tArgs, NDArray* result,
                   NDArray* numResults) {
  if (result == nullptr) {
    countChooseMatchesOnDevice(launchContext, inputs, mode, tArgs, numResults);
    return;
  }

  std::vector<NDArray*> outputs{result, numResults};
  NDArray::prepareSpecialUse(outputs, inputs);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()),
                           const_cast<NDArray**>(inputs.data()), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);
  opContext.setIArguments(std::vector<LongType>{mode});
  if (!tArgs.empty()) opContext.setTArguments(tArgs);

  const int deviceId = inputs.front()->getDataBuffer()->deviceId();
  const auto contextStream =
      launchContext == nullptr ? nullptr
                               : graph::vulkanExecutionStream(launchContext);
  auto* stream =
      contextStream == nullptr
          ? graph::VulkanExecutionStream::defaultExecution(deviceId)
          : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION("Vulkan choose received an invalid execution stream");
  }

  sd::ops::choose descriptor;
  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *stream,
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status != Status::OK) {
    if (error.empty()) error = "Vulkan choose descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }

  NDArray::registerSpecialUse(outputs, inputs);
}

}  // namespace

void chooseFunctorArray(LaunchContext* context, NDArray* arg, NDArray* comp,
                        int mode, NDArray* result, NDArray* numResults) {
  executeChoose(context, std::vector<NDArray*>{arg, comp}, mode, {}, result,
                numResults);
}

void chooseFunctorScalar(LaunchContext* context, NDArray* arg, double scalar,
                         int mode, NDArray* result, NDArray* numResults) {
  executeChoose(context, std::vector<NDArray*>{arg}, mode,
                std::vector<double>{scalar}, result, numResults);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
