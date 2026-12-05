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
    sd::LaunchContext* lc, int family, int opNum,
    const void* hX, const sd::LongType* hXS, const void* dX, const sd::LongType* dXS,
    const void* hY, const sd::LongType* hYS, const void* dY, const sd::LongType* dYS,
    void* hZ, const sd::LongType* hZS, void* dZ, const sd::LongType* dZS,
    void* extraParams, const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ,
    bool inverse = false) {
  graph::executeVulkanLegacyBroadcast(
      lc, family, opNum, inputTensor(hX, dX, hXS, dXS),
      inputTensor(hY, dY, hYS, dYS), outputTensor(hZ, dZ, hZS, dZS), extraParams,
      dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ,
      inverse);
}

}  // namespace

namespace graph {

void executeVulkanLegacyBroadcast(
    sd::LaunchContext* lc, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParams,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ,
    bool inverse) {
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
  // Operand order remains op(X, Y); only the operand projected onto TAD axes
  // changes (CPU/CUDA's inverse broadcast swaps which operand the TAD
  // dimensions describe, not X/Y's position in the invocation).
  invocation.booleanArguments.emplace_back(inverse);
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
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST, opNum, hX, hXS, dX,
                      dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr, dimensions,
                      dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ);
}

void NativeOpExecutioner::execBroadcast(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS) {
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST, opNum, hX, hXS, dX,
                      dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr, nullptr, 0,
                      nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execBroadcastBool(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS, void* extraParams,
    sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) {
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST_BOOL, opNum, hX, hXS,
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
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST_BOOL, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, extraParams,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execBroadcastInt(
    sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXS,
    const void* dX, const sd::LongType* dXS, const void* hY,
    const sd::LongType* hYS, const void* dY, const sd::LongType* dYS, void* hZ,
    const sd::LongType* hZS, void* dZ, const sd::LongType* dZS) {
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST_INT, opNum, hX, hXS,
                      dX, dXS, hY, hYS, dY, dYS, hZ, hZS, dZ, dZS, nullptr,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr);
}

namespace {
void execBroadcastVulkan(sd::LaunchContext* lc, int family,
    int opNum, const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y,
    const sd::LegacyTensorArg& z, void* extraParams,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShape, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ,
    bool inverse = false) {
  // Same path as the raw-pointer overloads, including the opNum-specific
  // extraParams translation (MatchCondition's (eps, mode), ...).
  graph::executeVulkanLegacyBroadcast(
      lc, family, opNum, graph::VulkanLegacyTensor::fromArg(x),
      graph::VulkanLegacyTensor::fromArg(y), graph::VulkanLegacyTensor::fromArg(z),
      extraParams, dimensions, dimensionLength, tadShape, tadOffsets, tadShapeZ,
      tadOffsetsZ, inverse);
}
}  // namespace

#define SD_VULKAN_BROADCAST(NAME, FAMILY, INVERSE) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y, const sd::LegacyTensorArg& z, \
    sd::LongType* dimension, sd::LongType dimensionLength, \
    const sd::LongType* tadShape, const sd::LongType* tadOffsets, \
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) { \
  execBroadcastVulkan(lc, graph::LEGACY_##FAMILY, opNum, x, y, z, nullptr, \
      dimension, dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ, INVERSE); \
}
SD_VULKAN_BROADCAST(execBroadcast, BROADCAST, false)
#undef SD_VULKAN_BROADCAST
#define SD_VULKAN_BROADCAST_SIMPLE(NAME, FAMILY) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y, const sd::LegacyTensorArg& z) { \
  execBroadcastVulkan(lc, graph::LEGACY_##FAMILY, opNum, x, y, z, nullptr, \
      nullptr, 0, nullptr, nullptr, nullptr, nullptr); \
}
SD_VULKAN_BROADCAST_SIMPLE(execBroadcast, BROADCAST)
SD_VULKAN_BROADCAST_SIMPLE(execBroadcastInt, BROADCAST_INT)
#undef SD_VULKAN_BROADCAST_SIMPLE
#define SD_VULKAN_BROADCAST_BOOL(NAME, INVERSE) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y, const sd::LegacyTensorArg& z, \
    void* extraParams, sd::LongType* dimension, sd::LongType dimensionLength, \
    const sd::LongType* tadShape, const sd::LongType* tadOffsets, \
    const sd::LongType* tadShapeZ, const sd::LongType* tadOffsetsZ) { \
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST_BOOL, opNum, x, y, z, extraParams, \
      dimension, dimensionLength, tadShape, tadOffsets, tadShapeZ, tadOffsetsZ, INVERSE); \
}
SD_VULKAN_BROADCAST_BOOL(execBroadcastBool, false)
#undef SD_VULKAN_BROADCAST_BOOL
void NativeOpExecutioner::execBroadcastBool(sd::LaunchContext* lc, int opNum,
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& y, const sd::LegacyTensorArg& z,
    void* extraParams) {
  execBroadcastVulkan(lc, graph::LEGACY_BROADCAST_BOOL, opNum, x, y, z, extraParams,
      nullptr, 0, nullptr, nullptr, nullptr, nullptr);
}

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
