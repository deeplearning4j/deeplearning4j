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

#include <graph/RandomGenerator.h>
#include <helpers/helper_generator.h>
#include <helpers/shape.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <loops/legacy_ops.h>
#include <loops/random.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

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

template <typename RandomOp>
void freezeRandomArguments(RandomOp*, sd::Pointer, void*,
                           graph::VulkanLegacyInvocation&) {}

template <typename X>
void freezeRandomArguments(randomOps::UniformDistribution<X>*,
                           sd::Pointer, void* extraArguments,
                           graph::VulkanLegacyInvocation& invocation) {
  if (extraArguments == nullptr) {
    THROW_EXCEPTION("Vulkan uniform random execution requires range arguments");
  }
  auto* range = reinterpret_cast<X*>(extraArguments);
  invocation.floatingArguments = {
      static_cast<double>(range[0]), static_cast<double>(range[1])};
}

// Leading extraArguments slots each RANDOM_OPS entry reads on CPU/CUDA
// (ops/random_ops.h, ops/special_random_ops.h). The generic Vulkan random
// recipe receives exactly these as tArgs (nd4j.random_argN), so the
// distribution parameters reach the kernel instead of the lowering's
// placeholder defaults.
int randomArgumentCount(int opNum) {
  switch (opNum) {
    case 0:   // UniformDistribution [from, to]
    case 6:   // GaussianDistribution [mean, stddev]
    case 8:   // BinomialDistribution [trials, p]
    case 9:   // BinomialDistributionEx [trials, p]
    case 10:  // LogNormalDistribution [mean, stddev]
    case 11:  // TruncatedNormalDistribution [mean, stddev]
    case 16:  // GammaDistribution [alpha, beta]
      return 2;
    case 1:   // DropOut [p]
    case 2:   // DropOutInverted [p]
    case 3:   // ProbablisticMerge [threshold]
    case 7:   // BernoulliDistribution [p]
    case 13:  // ExponentialDistribution [lambda]
    case 14:  // ExponentialDistributionInv [lambda]
    case 15:  // PoissonDistribution [lambda]
      return 1;
    case 4:   // Linspace [from, to, step]
      return 3;
    case 12:  // AlphaDropOut [p, a, b, alphaPrime]
      return 4;
    default:  // Choice reads no extraArguments.
      return 0;
  }
}

// The special distributions take their per-element mean/probability from y
// only when y is a different array than z (special_random_ops.h compares the
// pointers: `y == z ? mean : y[...]`). x is never read by them.
bool isPerElementParameterDistribution(int opNum) {
  return opNum == 6 || opNum == 8 || opNum == 9 || opNum == 10 ||
         opNum == 11;
}

// CPU/CUDA's `y == z` is a pointer comparison of the offset-applied buffers.
bool sameRandomStorage(const graph::VulkanLegacyTensor& a,
                       const graph::VulkanLegacyTensor& b) {
  if (a.dataBuffer != nullptr || b.dataBuffer != nullptr) {
    return a.dataBuffer == b.dataBuffer && a.offset == b.offset;
  }
  return a.hostData == b.hostData && a.deviceData == b.deviceData;
}

template <typename RandomOp>
void executeRandomTyped(
    sd::LaunchContext* launchContext, int opNum, sd::Pointer state,
    const graph::VulkanLegacyTensor* inputs, size_t inputCount,
    const graph::VulkanLegacyTensor& output, void* extraArguments,
    const std::vector<double>& frozenArguments) {
  graph::VulkanLegacyInvocation invocation(
      graph::VulkanLegacyOpFamily::RANDOM, opNum);
  if (inputCount != 0) invocation.inputs.assign(inputs, inputs + inputCount);
  invocation.outputs.emplace_back(output);
  invocation.randomState = state;
  invocation.randomExtraArguments = extraArguments;
  invocation.floatingArguments = frozenArguments;
  freezeRandomArguments(static_cast<RandomOp*>(nullptr), state,
                        extraArguments, invocation);

  graph::requireVulkanLegacyExecution(launchContext, invocation);
}

template <typename X>
void executeRandom(
    sd::LaunchContext* launchContext, int opNum, sd::Pointer state,
    const graph::VulkanLegacyTensor* inputs, size_t inputCount,
    const graph::VulkanLegacyTensor& output, void* extraArguments) {
  using namespace randomOps;

  if (graph::VulkanLegacyOpCatalog::lookup(
          graph::VulkanLegacyOpFamily::RANDOM, opNum) == nullptr) {
    THROW_EXCEPTION("Vulkan execRandom received a non-canonical opNum");
  }

  // Freeze the X-typed parameter block exactly as CPU/CUDA read it.
  std::vector<double> frozenArguments;
  if (extraArguments != nullptr) {
    const auto* typed = reinterpret_cast<const X*>(extraArguments);
    const int count = randomArgumentCount(opNum);
    frozenArguments.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      frozenArguments.push_back(static_cast<double>(typed[i]));
    }
  }

  // Gaussian/Binomial/LogNormal/TruncatedNormal: forward only a y that is a
  // distinct per-element parameter array; an aliased (or absent) y means the
  // scalar extraArguments parameter, so the kernel receives no tensor.
  const graph::VulkanLegacyTensor* effectiveInputs = inputs;
  size_t effectiveCount = inputCount;
  if (isPerElementParameterDistribution(opNum)) {
    if (inputCount >= 2 && !sameRandomStorage(inputs[1], output)) {
      effectiveInputs = inputs + 1;
      effectiveCount = 1;
    } else {
      effectiveInputs = nullptr;
      effectiveCount = 0;
    }
  }

  DISPATCH_BY_OPNUM_T(
      executeRandomTyped,
      PARAMS(launchContext, opNum, state, effectiveInputs, effectiveCount,
             output, extraArguments, frozenArguments),
      RANDOM_OPS);
}

}  // namespace

namespace graph {

void executeVulkanLegacyRandom(sd::LaunchContext* launchContext, int opNum,
                               sd::Pointer state,
                               const VulkanLegacyTensor* inputs,
                               size_t inputCount, const VulkanLegacyTensor& z,
                               void* extraArguments) {
  if (state == nullptr) {
    THROW_EXCEPTION(
        "execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
  }

  const auto zType = sd::ArrayOptions::dataType(z.hostShapeInfo);
  BUILD_SINGLE_SELECTOR(
      zType, executeRandom,
      (launchContext, opNum, state, inputs, inputCount, z, extraArguments),
      SD_FLOAT_TYPES);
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
  const graph::VulkanLegacyTensor inputs[] = {
      randomInputTensor(hX, dX, hXShapeInfo, dXShapeInfo),
      randomInputTensor(hY, dY, hYShapeInfo, dYShapeInfo)};
  graph::executeVulkanLegacyRandom(
      lc, opNum, state, inputs, 2,
      randomOutputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraArguments);
}

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
