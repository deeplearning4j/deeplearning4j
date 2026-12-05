/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArray.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <ops/declarable/headers/activations.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/transforms.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

void executeVulkanUnaryOrBoundOp(LaunchContext* launchContext, LongType opHash, const char* opName,
                                 const std::vector<NDArray*>& inputs, const std::vector<double>& tArgs,
                                 NDArray* output) {
  if (inputs.empty() || inputs.front() == nullptr || output == nullptr) {
    THROW_EXCEPTION((std::string("Vulkan ") + opName + " received a null operand").c_str());
  }
  if (inputs.front()->isEmpty() || output->isEmpty()) return;

  std::vector<NDArray*> outputs{output};
  NDArray::prepareSpecialUse(outputs, inputs);

  const int deviceId = inputs.front()->getDataBuffer()->deviceId();
  const auto contextStream = launchContext == nullptr ? nullptr : graph::vulkanExecutionStream(launchContext);
  auto* stream = contextStream == nullptr
                     ? graph::VulkanExecutionStream::defaultExecution(deviceId)
                     : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() || stream->deviceId() != deviceId) {
    THROW_EXCEPTION((std::string("Vulkan ") + opName + " received an invalid execution stream").c_str());
  }

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), const_cast<NDArray**>(inputs.data()), false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(), false);
  std::vector<int8_t> inputSources(inputs.size(), static_cast<int8_t>(graph::SOURCE_PLACEHOLDER));
  opContext.setInputSourceTypes(inputSources.data(), static_cast<int>(inputSources.size()));
  if (!tArgs.empty()) opContext.setTArguments(tArgs);

  std::string error;
  const Status status = graph::VulkanEagerExecutor::execute(
      opHash, opContext, *stream, graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  if (status != Status::OK) {
    if (error.empty()) error = std::string("Vulkan ") + opName + " descriptor execution failed";
    THROW_EXCEPTION(error.c_str());
  }

  NDArray::registerSpecialUse(outputs, inputs);
}

}  // namespace

#if NOT_EXCLUDED(OP_clipbyvalue)
void clipByValue(LaunchContext* context, NDArray* input, double leftBound, double rightBound, NDArray* output) {
  sd::ops::clipbyvalue descriptor;
  executeVulkanUnaryOrBoundOp(context, descriptor.getOpHash(), "clipByValue", {input}, {leftBound, rightBound},
                              output);
}

void clipByValue(LaunchContext* context, NDArray* input, NDArray* leftBound, NDArray* rightBound, NDArray* output) {
  sd::ops::clipbyvalue descriptor;
  executeVulkanUnaryOrBoundOp(context, descriptor.getOpHash(), "clipByValue", {input, leftBound, rightBound}, {},
                              output);
}
#endif

#if NOT_EXCLUDED(OP_thresholdedrelu)
void thresholdRelu(LaunchContext* context, NDArray* input, double threshold, NDArray* output) {
  sd::ops::thresholdedrelu descriptor;
  executeVulkanUnaryOrBoundOp(context, descriptor.getOpHash(), "thresholdRelu", {input}, {threshold}, output);
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
