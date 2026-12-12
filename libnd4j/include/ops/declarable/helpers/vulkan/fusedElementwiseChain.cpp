/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
void fusedElementwiseChain(NDArray* input, NDArray* output,
                           const FusedElemOp* ops, int numOps,
                           NDArray** secondaryInputs, const double* clipMin,
                           const double* clipMax, LaunchContext* context,
                           const bool* secondaryIsConstant,
                           const double* secondaryConstants,
                           const int8_t* operandSourceTypes) {
  const std::string reason = fusedChainUnsupportedReason(
      input, output, ops, numOps, secondaryInputs, clipMin, clipMax,
      secondaryIsConstant, secondaryConstants);
  if (!reason.empty()) {
    THROW_EXCEPTION(("fused_elementwise_chain: " + reason).c_str());
  }
  if (output->isEmpty()) return;
  struct OwnedScalars {
    std::vector<NDArray*> items;
    ~OwnedScalars() {
      for (NDArray* arr : items) delete arr;
    }
  } ownedScalars;

  std::vector<NDArray*> inputs;
  inputs.reserve(static_cast<size_t>(numOps) + 1);
  inputs.push_back(input);
  // The caller's source class of each context input, in the same order as
  // inputs (see fusedElementwiseChain.h's operandSourceTypes).
  std::vector<int8_t> inputSources;
  if (operandSourceTypes != nullptr) {
    inputSources.reserve(static_cast<size_t>(numOps) + 1);
    inputSources.push_back(operandSourceTypes[0]);
  }

  std::vector<LongType> opCodes;
  opCodes.reserve(static_cast<size_t>(numOps));

  bool hasClip = false;
  for (int index = 0; index < numOps; ++index) {
    opCodes.push_back(static_cast<LongType>(ops[index]));
    hasClip = hasClip || ops[index] == FUSED_CLIP;

    if (!isBinaryFusedOp(ops[index])) continue;
    if (secondaryIsConstant != nullptr && secondaryIsConstant[index]) {
      if (secondaryConstants == nullptr) {
        THROW_EXCEPTION(
            "Vulkan fused element-wise execution requires a constant value "
            "for every constant-secondary binary chain step");
      }
      LaunchContext* allocCtx = context != nullptr ? context : LaunchContext::defaultContext();
      // Rank-0 scalar [] broadcasts into any chain shape (including rank-0 [] inputs),
      // whereas a rank-1 [1] tensor fails TRAILING broadcast into [].
      NDArray* constantScalar =
          NDArrayFactory::create(input->dataType(), secondaryConstants[index], allocCtx);
      constantScalar->syncToDevice();
      ownedScalars.items.push_back(constantScalar);
      inputs.push_back(constantScalar);
      if (operandSourceTypes != nullptr) inputSources.push_back(static_cast<int8_t>(graph::SOURCE_CONSTANT));
      continue;
    }
    if (secondaryInputs == nullptr || secondaryInputs[index] == nullptr) {
      THROW_EXCEPTION(
          "Vulkan fused element-wise execution requires a secondary input "
          "for every binary chain step");
    }
    NDArray* secondaryInput = secondaryInputs[index];
    if (input->rankOf() == 0 && secondaryInput->rankOf() > 0 && secondaryInput->lengthOf() == 1) {
      std::vector<LongType> scalarShape;
      NDArray* scalarView = secondaryInput->reshape('c', scalarShape, false);
      ownedScalars.items.push_back(scalarView);
      secondaryInput = scalarView;
    }
    inputs.push_back(secondaryInput);
    if (operandSourceTypes != nullptr)
      inputSources.push_back(operandSourceTypes[1 + index]);
  }

  std::vector<NDArray*> outputs{output};
  for (auto* array : inputs) {
    if (array == nullptr || array->getDataBuffer() == nullptr) {
      THROW_EXCEPTION(
          "Vulkan fused element-wise execution received an invalid input "
          "buffer");
    }
  }
  for (auto* array : outputs) {
    if (array == nullptr || array->getDataBuffer() == nullptr) {
      THROW_EXCEPTION(
          "Vulkan fused element-wise execution received an invalid output "
          "buffer");
    }
  }

  NDArray::prepareSpecialUse(outputs, inputs);

  const int deviceId = input->getDataBuffer()->deviceId();
  if (deviceId < 0 ||
      (context != nullptr && context->getDeviceID() != deviceId)) {
    THROW_EXCEPTION(
        "Vulkan fused element-wise execution received an invalid device "
        "context");
  }

  for (auto* array : inputs) {
    if (array->getDataBuffer()->deviceId() != deviceId) {
      THROW_EXCEPTION(
          "Vulkan fused element-wise inputs must reside on one device");
    }
  }
  if (output->getDataBuffer()->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan fused element-wise output must reside on the input device");
  }

  const auto contextStream =
      context == nullptr ? nullptr : graph::vulkanExecutionStream(context);
  auto* stream =
      contextStream == nullptr
          ? graph::VulkanExecutionStream::defaultExecution(deviceId)
          : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        contextStream == nullptr
            ? "Vulkan fused element-wise execution could not resolve the "
              "exact-device default execution stream"
            : "Vulkan fused element-wise execution received an invalid "
              "context-owned execution stream");
  }

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(),
                           false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);
  opContext.setIArguments(opCodes);
  // Borrowed by the eager executor for this call only (inputSources outlives
  // it). Without it every operand is described as a standalone constant, so a
  // plan's variable values would key the pipeline cache.
  if (!inputSources.empty())
    opContext.setInputSourceTypes(inputSources.data(),
                                  static_cast<int>(inputSources.size()));
  if (hasClip) {
    opContext.setTArguments(std::vector<double>{
        clipMin == nullptr ? 0.0 : *clipMin,
        clipMax == nullptr ? 0.0 : *clipMax});
  }

  sd::ops::fused_elementwise_chain descriptor;
  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), opContext, *stream,
      graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status != Status::OK) {
    if (error.empty()) {
      error = "Vulkan fused element-wise descriptor execution failed";
    }
    THROW_EXCEPTION(error.c_str());
  }
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
