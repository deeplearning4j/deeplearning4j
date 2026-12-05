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

void execUnaryVulkan(sd::LaunchContext* launchContext, int family,
                     int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                     const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
                     const sd::LongType* hZShapeInfo, void* dZ,
                     const sd::LongType* dZShapeInfo, void* extraParams,
                     const sd::LongType* tadShapeInfo = nullptr,
                     const sd::LongType* tadOffsets = nullptr) {
  // executeVulkanLegacyTransform (below) builds the invocation through
  // appendVulkanLegacyFloatingArguments, which forwards the extraParams the
  // tuple's KernelSpec row reads, and rejects explicit TAD metadata. The
  // LegacyTensorArg overloads below share the same path.
  graph::executeVulkanLegacyTransform(
      launchContext, family, opNum, inputTensor(hX, dX, hXShapeInfo, dXShapeInfo),
      outputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraParams, tadShapeInfo,
      tadOffsets);
}

}  // namespace

namespace graph {

void executeVulkanLegacyTransform(sd::LaunchContext* launchContext,
                                  int family, int opNum,
                                  const VulkanLegacyTensor& x,
                                  const VulkanLegacyTensor& z, void* extraParameters,
                                  const sd::LongType* tadShapeInfo,
                                  const sd::LongType* tadOffsets) {
  if (tadShapeInfo != nullptr || tadOffsets != nullptr) {
    THROW_EXCEPTION(
        "Vulkan legacy transform descriptor execution does not yet support "
        "explicit TAD shape/offset metadata");
  }
  VulkanLegacyInvocation invocation(family, opNum);
  invocation.inputs.emplace_back(x);
  invocation.outputs.emplace_back(z);
  // extraParams is allocated by the caller to match X's dtype.
  appendVulkanLegacyFloatingArguments(
      family, opNum, extraParameters,
      sd::ArrayOptions::dataType(x.hostShapeInfo), invocation);
  requireVulkanLegacyExecution(launchContext, invocation);
}

}  // namespace graph

void NativeOpExecutioner::execTransformSame(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams, const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets) {
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_SAME, opNum, hX,
                  hXShapeInfo, dX, dXShapeInfo, hZ, hZShapeInfo, dZ,
                  dZShapeInfo, extraParams, tadShapeInfo, tadOffsets);
}

void NativeOpExecutioner::execTransformFloat(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams) {
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_FLOAT, opNum, hX, hXShapeInfo,
                  dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

void NativeOpExecutioner::execTransformAny(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams, bool allowParallelism) {
  (void)allowParallelism;
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_ANY, opNum, hX, hXShapeInfo,
                  dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

void NativeOpExecutioner::execTransformStrict(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams) {
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_STRICT, opNum, hX, hXShapeInfo,
                  dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

void NativeOpExecutioner::execTransformBool(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
    void* extraParams) {
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_BOOL, opNum, hX, hXShapeInfo,
                  dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, extraParams);
}

namespace {
void execUnaryVulkan(sd::LaunchContext* lc, int family,
                     int opNum, const sd::LegacyTensorArg& x,
                     const sd::LegacyTensorArg& z, void* extraParams,
                     const sd::LongType* tadShapeInfo = nullptr,
                     const sd::LongType* tadOffsets = nullptr) {
  graph::executeVulkanLegacyTransform(
      lc, family, opNum, graph::VulkanLegacyTensor::fromArg(x),
      graph::VulkanLegacyTensor::fromArg(z), extraParams, tadShapeInfo, tadOffsets);
}
}  // namespace

#define SD_VULKAN_UNARY(NAME, FAMILY) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z, void* extraParams) { \
  execUnaryVulkan(lc, graph::LEGACY_##FAMILY, opNum, x, z, extraParams); \
}
SD_VULKAN_UNARY(execTransformFloat, TRANSFORM_FLOAT)
SD_VULKAN_UNARY(execTransformStrict, TRANSFORM_STRICT)
SD_VULKAN_UNARY(execTransformBool, TRANSFORM_BOOL)
#undef SD_VULKAN_UNARY

void NativeOpExecutioner::execTransformAny(sd::LaunchContext* lc, int opNum,
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z,
    void* extraParams, bool allowParallelism) {
  (void)allowParallelism;
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_ANY, opNum, x, z, extraParams);
}

void NativeOpExecutioner::execTransformSame(sd::LaunchContext* lc, int opNum,
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z,
    void* extraParams, const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets) {
  execUnaryVulkan(lc, graph::LEGACY_TRANSFORM_SAME, opNum, x, z, extraParams,
                  tadShapeInfo, tadOffsets);
}

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
