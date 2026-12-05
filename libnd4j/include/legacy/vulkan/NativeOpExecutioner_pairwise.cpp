/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/ArrayOptions.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>

namespace sd {
namespace {

graph::VulkanLegacyTensor inputTensor(const void* hostData, const void* deviceData,
                                      const sd::LongType* hostShapeInfo,
                                      const sd::LongType* deviceShapeInfo) {
  return {const_cast<void*>(hostData), const_cast<void*>(deviceData), hostShapeInfo,
          deviceShapeInfo};
}

graph::VulkanLegacyTensor outputTensor(void* hostData, void* deviceData,
                                       const sd::LongType* hostShapeInfo,
                                       const sd::LongType* deviceShapeInfo) {
  return {hostData, deviceData, hostShapeInfo, deviceShapeInfo};
}

void execPairwiseVulkan(
    sd::LaunchContext* launchContext, int family, int opNum,
    const void* hX, const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, const void* hY, const sd::LongType* hYShapeInfo,
    const void* dY, const sd::LongType* dYShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams) {
  // executeVulkanLegacyPairwise (below) builds the invocation through
  // appendVulkanLegacyFloatingArguments, which forwards the extraParams the
  // tuple's KernelSpec row reads. The LegacyTensorArg overloads below share
  // the same path.
  graph::executeVulkanLegacyPairwise(
      launchContext, family, opNum, inputTensor(hX, dX, hXShapeInfo, dXShapeInfo),
      inputTensor(hY, dY, hYShapeInfo, dYShapeInfo),
      outputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraParams);
}

}  // namespace

namespace graph {

void executeVulkanLegacyPairwise(sd::LaunchContext* launchContext,
                                 int family, int opNum,
                                 const VulkanLegacyTensor& x,
                                 const VulkanLegacyTensor& y,
                                 const VulkanLegacyTensor& z, void* extraParameters) {
  VulkanLegacyInvocation invocation(family, opNum);
  invocation.inputs.emplace_back(x);
  invocation.inputs.emplace_back(y);
  invocation.outputs.emplace_back(z);
  // extraParams is allocated by the caller to match the shared pairwise
  // operand dtype (X and Y are always the same dtype for a pairwise op).
  appendVulkanLegacyFloatingArguments(
      family, opNum, extraParameters,
      sd::ArrayOptions::dataType(x.hostShapeInfo), invocation);
  requireVulkanLegacyExecution(launchContext, invocation);
}

}  // namespace graph

void NativeOpExecutioner::execPairwiseTransform(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, const void* hY,
    const sd::LongType* hYShapeInfo, const void* dY, const sd::LongType* dYShapeInfo,
    void* hZ, const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraParams) {
  execPairwiseVulkan(lc, graph::LEGACY_PAIRWISE_TRANSFORM, opNum, hX, hXShapeInfo,
                     dX, dXShapeInfo, hY, hYShapeInfo, dY, dYShapeInfo, hZ, hZShapeInfo,
                     dZ, dZShapeInfo, extraParams);
}

void NativeOpExecutioner::execPairwiseBoolTransform(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, const void* hY,
    const sd::LongType* hYShapeInfo, const void* dY, const sd::LongType* dYShapeInfo,
    void* hZ, const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraParams) {
  execPairwiseVulkan(lc, graph::LEGACY_PAIRWISE_BOOL, opNum, hX,
                     hXShapeInfo, dX, dXShapeInfo, hY, hYShapeInfo, dY, dYShapeInfo, hZ,
                     hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

void NativeOpExecutioner::execPairwiseIntTransform(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, const void* hY,
    const sd::LongType* hYShapeInfo, const void* dY, const sd::LongType* dYShapeInfo,
    void* hZ, const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, void* extraParams) {
  execPairwiseVulkan(lc, graph::LEGACY_PAIRWISE_INT, opNum, hX,
                     hXShapeInfo, dX, dXShapeInfo, hY, hYShapeInfo, dY, dYShapeInfo, hZ,
                     hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

// Metadata entry points never decompose the original array into raw pointers.
#define SD_VULKAN_PAIRWISE(NAME, FAMILY) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y, \
    const sd::LegacyTensorArg& z, void* extraParams) { \
  graph::executeVulkanLegacyPairwise(lc, graph::LEGACY_##FAMILY, opNum, \
      graph::VulkanLegacyTensor::fromArg(x), graph::VulkanLegacyTensor::fromArg(y), \
      graph::VulkanLegacyTensor::fromArg(z), extraParams); \
}
SD_VULKAN_PAIRWISE(execPairwiseTransform, PAIRWISE_TRANSFORM)
SD_VULKAN_PAIRWISE(execPairwiseBoolTransform, PAIRWISE_BOOL)
SD_VULKAN_PAIRWISE(execPairwiseIntTransform, PAIRWISE_INT)
#undef SD_VULKAN_PAIRWISE

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
