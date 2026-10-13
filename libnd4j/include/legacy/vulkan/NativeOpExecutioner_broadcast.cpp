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

graph::VulkanLegacyTensor inputTensor(const void* h, const void* d, const sd::LongType* hs,
                                      const sd::LongType* ds) {
  return {const_cast<void*>(h), const_cast<void*>(d), hs, ds};
}

graph::VulkanLegacyTensor outputTensor(void* h, void* d, const sd::LongType* hs,
                                       const sd::LongType* ds) {
  return {h, d, hs, ds};
}

void validateDerivedTadPair(const sd::LongType* tadShapeInfo,
                            const sd::LongType* tadOffsets) {
  if ((tadShapeInfo == nullptr) != (tadOffsets == nullptr)) {
    THROW_EXCEPTION(
        "Vulkan legacy broadcast received incomplete derived TAD metadata");
  }
  // TAD shape/offset buffers are backend indexing caches. Vulkan reconstructs
  // indexing from canonical operand shapes and semantic dimensions.
}

void execBroadcastVulkan(
    sd::LaunchContext* lc, graph::VulkanLegacyOpFamily family, int opNum,
    const void* hX, const sd::LongType* hXS, const void* dX, const sd::LongType* dXS,
    const void* hY, const sd::LongType* hYS, const void* dY, const sd::LongType* dYS,
    void* hZ, const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    void* extraParams, const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  graph::executeVulkanLegacyBroadcast(
      lc, family, opNum, inputTensor(hX, dX, hXS, dXS),
      inputTensor(hY, dY, hYS, dYS), outputTensor(hZ, dZ, hZS, dZS), extraParams,
      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ);
}

}  // namespace

namespace graph {

void executeVulkanLegacyBroadcast(
    sd::LaunchContext* lc, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParams,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  if (dimensionLength < 0) {
    THROW_EXCEPTION(
        "Vulkan legacy broadcast descriptor execution requires a non-negative "
        "dimension length");
  }
  if (dimensionLength > 0 && dimensions == nullptr) {
    THROW_EXCEPTION(
        "Vulkan legacy broadcast descriptor execution received a null dimension "
        "array with a non-zero length");
  }
  validateDerivedTadPair(tadShape, tadOffsets);
  validateDerivedTadPair(tadShapeZ, tadOffsetsZ);

  VulkanLegacyInvocation invocation(family, opNum);
  invocation.inputs.emplace_back(x);
  invocation.inputs.emplace_back(y);
  invocation.outputs.emplace_back(z);
  if (dimensionLength > 0) {
    invocation.integerArguments.assign(dimensions, dimensions + dimensionLength);
  }
  // extraParams is allocated by the caller to match the shared broadcast
  // operand dtype (X and Y are always the same dtype for a broadcast op).
  appendVulkanLegacyFloatingArguments(
      family, opNum, extraParams, sd::ArrayOptions::dataType(x.hostShapeInfo),
      invocation);
  requireVulkanLegacyExecution(lc, invocation);
}

}  // namespace graph

void NativeOpExecutioner::execBroadcast(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST, opNum, hX, hXS, dX,
                      dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr, dimensions,
                      dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcast(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST, opNum, hX, hXS, dX,
                      dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr, nullptr, 0,
                      nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execInverseBroadcast(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST, opNum, hX, hXS, dX,
                      dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr, dimensions,
                      dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcastBool(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS, void* extraParams,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_BOOL, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, extraParams,
                      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ,
                      tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcastBool(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    void* extraParams) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_BOOL, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, extraParams,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execInverseBroadcastBool(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    void* extraParams, sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_BOOL, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, extraParams,
                      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ,
                      tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcastInt(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_INT, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr,
                      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ,
                      tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcastInt(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_INT, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execInverseBroadcastInt(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::VulkanLegacyOpFamily::BROADCAST_INT, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr,
                      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ,
                      tadOffsetsZ);
}

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
