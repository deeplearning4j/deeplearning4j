/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

// Selective rendering must precede NativeOpExecutioner.h.
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>

#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/RandomGenerator.h>
#include <graph/kernelspec/LegacyExtraParams.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <helpers/helper_generator.h>
#include <helpers/shape.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <loops/legacy_ops.h>
#include <loops/random.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include <cstdint>
#include <vector>

namespace sd {
namespace {

graph::VulkanLegacyTensor randomInputTensor(
    const void* hostData, const void* deviceData,
    const sd::LongType* hostShapeInfo,
    const sd::LongType* deviceShapeInfo) {
  return {const_cast<void*>(hostData), const_cast<void*>(deviceData),
          hostShapeInfo, deviceShapeInfo};
}

graph::VulkanLegacyTensor randomOutputTensor(
    void* hostData, void* deviceData,
    const sd::LongType* hostShapeInfo,
    const sd::LongType* deviceShapeInfo) {
  return {hostData, deviceData, hostShapeInfo, deviceShapeInfo};
}

bool sharesStorage(const graph::VulkanLegacyTensor& a,
                   const graph::VulkanLegacyTensor& b) {
  if (a.array != nullptr && b.array != nullptr) {
    auto* aa = const_cast<NDArray*>(a.array);
    auto* ba = const_cast<NDArray*>(b.array);
    // Match the raw CPU/CUDA pointer identity convention, not allocation identity alone.
    const auto aOffset = sd::LegacyTensorArg::withShape(
        a.array, a.hostShapeInfo, a.deviceShapeInfo, a.relativeElementOffset).absoluteElementOffset();
    const auto bOffset = sd::LegacyTensorArg::withShape(
        b.array, b.hostShapeInfo, b.deviceShapeInfo, b.relativeElementOffset).absoluteElementOffset();
    return aa->getDataBuffer() == ba->getDataBuffer() && aOffset == bOffset;
  }
  return (a.hostData != nullptr && a.hostData == b.hostData) ||
         (a.deviceData != nullptr && a.deviceData == b.deviceData);
}

// The invocation carries what the native op reads, as decided by the central legacy
// wiring (kernelspec::requireRandomGenerationWiring, shared with the CPU/CUDA execRandom
// host entry points): x when the op reads x; y when the op reads y, except that a
// sampler reading y alone takes a y that shares z's storage to mean "no y"; and the
// op's extra arguments, in z's type: callers encode them with ExtraArguments::argumentsAsT(
// z->dataType()) (RandomLauncher), so an integer UniformDistribution's bounds arrive in z's
// integer type for the central RandomStageHooks integerUniformPlan. They are decoded by the
// shared kernelspec::legacyExtraParamsPrefix (any numeric dtype), sized by the wiring's count --
// the same decoder the TPU lane's execRandom uses. An unrecognized op or an operand set short of
// the op's required inputs is refused there with the same text on every backend.
// Only the extra arguments are read by type; the operands' dtypes are the central
// lowering's to admit (Choice's source/z take any common type beside float probabilities).
void executeRandom(
    sd::LaunchContext* launchContext, int opNum, sd::Pointer state,
    const graph::VulkanLegacyTensor* x, const graph::VulkanLegacyTensor* y,
    const graph::VulkanLegacyTensor& output, void* extraArguments) {
  const auto wiring = kernelspec::requireRandomGenerationWiring(
      opNum, x != nullptr, y != nullptr, y != nullptr && sharesStorage(*y, output));

  graph::VulkanLegacyInvocation invocation(
      graph::LEGACY_RANDOM, opNum);
  if (wiring.passX) invocation.inputs.emplace_back(*x);
  if (wiring.passY) invocation.inputs.emplace_back(*y);
  invocation.outputs.emplace_back(output);
  invocation.randomState = state;
  invocation.randomExtraArguments = extraArguments;
  if (wiring.extraArguments > 0) {
    if (extraArguments == nullptr) {
      THROW_EXCEPTION("Vulkan random execution requires the op's extra arguments");
    }
    const void* hostExtraArguments = extraArguments;
    std::vector<uint8_t> stagedHost;
    graph::VulkanAllocRecord record;
    if (graph::VulkanMemoryPool::getInstance().queryRecord(extraArguments, record)) {
      const size_t bytes = static_cast<size_t>(record.logicalSize);
      if (bytes > 0) {
        if (auto* stream = graph::VulkanExecutionStream::currentOrDefault(record.deviceId);
            stream != nullptr && stream->isActive()) {
          stream->synchronize();
        }
        stagedHost.resize(bytes);
        if (!graph::VulkanMemoryPool::getInstance().copyDeviceToHost(stagedHost.data(), extraArguments, bytes)) {
          THROW_EXCEPTION("Vulkan random execution: failed to read device-owned extraArguments");
        }
        hostExtraArguments = stagedHost.data();
      }
    }
    const auto zType = sd::ArrayOptions::dataType(output.hostShapeInfo);
    const std::vector<double> tArgs = kernelspec::legacyExtraParamsPrefix(
        hostExtraArguments, zType, static_cast<size_t>(wiring.extraArguments));
    invocation.floatingArguments.insert(invocation.floatingArguments.end(), tArgs.begin(), tArgs.end());
  }

  graph::requireVulkanLegacyExecution(launchContext, invocation);
}

void requireRandomState(sd::Pointer state) {
  if (state == nullptr) {
    THROW_EXCEPTION(
        "execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
  }
}

}  // namespace

namespace graph {

// Bridges the flat legacy inputs[]/inputCount ABI (used by the raw-pointer
// NativeOpExecutioner entry points below, and by NativeOps_random.cpp's
// NDArray-based wrappers) onto executeRandom<X> above.
void executeVulkanLegacyRandom(sd::LaunchContext* launchContext, int opNum,
                               sd::Pointer state,
                               const VulkanLegacyTensor* inputs,
                               size_t inputCount, const VulkanLegacyTensor& z,
                               void* extraArguments) {
  requireRandomState(state);
  const VulkanLegacyTensor* x = inputCount >= 1 ? &inputs[0] : nullptr;
  const VulkanLegacyTensor* y = inputCount >= 2 ? &inputs[1] : nullptr;
  executeRandom(launchContext, opNum, state, x, y, z, extraArguments);
}

}  // namespace graph

void NativeOpExecutioner::execRandom(
    sd::LaunchContext* lc, int opNum, sd::Pointer state, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraArguments) {
  graph::executeVulkanLegacyRandom(
      lc, opNum, state, nullptr, 0,
      randomOutputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraArguments);
}

void NativeOpExecutioner::execRandom(
    sd::LaunchContext* lc, int opNum, sd::Pointer state, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraArguments) {
  requireRandomState(state);
  if (hXShapeInfo != nullptr && hZShapeInfo != nullptr &&
      sd::ArrayOptions::dataType(hXShapeInfo) != sd::ArrayOptions::dataType(hZShapeInfo)) {
    THROW_EXCEPTION("execRandom: x must have the output's data type");
  }
  const graph::VulkanLegacyTensor inputs[] = {
      randomInputTensor(hX, dX, hXShapeInfo, dXShapeInfo)};
  graph::executeVulkanLegacyRandom(
      lc, opNum, state, inputs, 1,
      randomOutputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraArguments);
}

void NativeOpExecutioner::execRandom(
    sd::LaunchContext* lc, int opNum, sd::Pointer state, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, const void* hY,
    const sd::LongType* hYShapeInfo, const void* dY,
    const sd::LongType* dYShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraArguments) {
  requireRandomState(state);
  if (hZShapeInfo != nullptr) {
    const auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
    const bool xBad = hXShapeInfo != nullptr && sd::ArrayOptions::dataType(hXShapeInfo) != zType;
    const bool yBad = opNum != sd::random::Choice && hYShapeInfo != nullptr &&
                      sd::ArrayOptions::dataType(hYShapeInfo) != zType;
    if (xBad || yBad) {
      THROW_EXCEPTION("execRandom: x and y must have the output's data type");
    }
  }
  const graph::VulkanLegacyTensor inputs[] = {
      randomInputTensor(hX, dX, hXShapeInfo, dXShapeInfo),
      randomInputTensor(hY, dY, hYShapeInfo, dYShapeInfo)};
  graph::executeVulkanLegacyRandom(
      lc, opNum, state, inputs, 2,
      randomOutputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraArguments);
}

void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer state,
    const sd::LegacyTensorArg& z, void* extraArguments) {
  requireRandomState(state);
  const auto output = graph::VulkanLegacyTensor::fromArg(z);
  executeRandom(lc, opNum, state, nullptr, nullptr, output, extraArguments);
}

void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer state,
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z, void* extraArguments) {
  requireRandomState(state);
  const auto input = graph::VulkanLegacyTensor::fromArg(x);
  const auto output = graph::VulkanLegacyTensor::fromArg(z);
  const auto zType = sd::ArrayOptions::dataType(z.hostShapeInfo);
  if (sd::ArrayOptions::dataType(x.hostShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: x must have the output's data type");
  executeRandom(lc, opNum, state, &input, nullptr, output, extraArguments);
}

void NativeOpExecutioner::execRandom(sd::LaunchContext* lc, int opNum, sd::Pointer state,
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y,
    const sd::LegacyTensorArg& z, void* extraArguments) {
  requireRandomState(state);
  const auto inputX = graph::VulkanLegacyTensor::fromArg(x);
  const auto inputY = graph::VulkanLegacyTensor::fromArg(y);
  const auto output = graph::VulkanLegacyTensor::fromArg(z);
  const auto zType = sd::ArrayOptions::dataType(z.hostShapeInfo);
  if (sd::ArrayOptions::dataType(x.hostShapeInfo) != zType ||
      sd::ArrayOptions::dataType(y.hostShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: x and y must have the output's data type");
  executeRandom(lc, opNum, state, &inputX, &inputY, output, extraArguments);
}

}  // namespace sd

// Choice (loops/random.h): source/z of any common type beside float probabilities. Vulkan
// runs it through the same central LEGACY_RANDOM lowering as every other random op
// (KernelSpecOpTable's Choice row, RandomGenerationContract's CHOICE schedule); the executor
// owns the generator draw and advance, as it does for every Vulkan random op.
namespace functions {
namespace random {

void execChoice(sd::LaunchContext* context, sd::graph::RandomGenerator& rng, sd::NDArray* source,
                sd::NDArray* probabilities, sd::NDArray* z) {
  sd::NDArray::prepareSpecialUse({z}, {source, probabilities});
  const sd::graph::VulkanLegacyTensor inputs[] = {
      sd::graph::VulkanLegacyTensor::fromArg(sd::LegacyTensorArg::fromArray(source)),
      sd::graph::VulkanLegacyTensor::fromArg(sd::LegacyTensorArg::fromArray(probabilities))};
  sd::graph::executeVulkanLegacyRandom(context, sd::random::Choice, reinterpret_cast<sd::Pointer>(&rng), inputs, 2,
                                       sd::graph::VulkanLegacyTensor::fromArg(sd::LegacyTensorArg::fromArray(z)),
                                       nullptr);
  sd::NDArray::registerSpecialUse({z}, {source, probabilities});
}

}  // namespace random
}  // namespace functions

#endif  // SD_VULKAN && HAVE_VULKAN
