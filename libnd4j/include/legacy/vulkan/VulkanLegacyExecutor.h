/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_LEGACY_EXECUTOR_H
#define LIBND4J_VULKAN_LEGACY_EXECUTOR_H

#include <config.h>
#include <system/common.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/LegacyOpTypeCodes.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {

class DataBuffer;
class LaunchContext;
class NDArray;
struct LegacyTensorArg;

namespace graph {

/**
 * Non-owning tensor ABI used by NativeOpExecutioner entry points.
 *
 * A Vulkan device pointer is the unshifted identity of its pool allocation, so
 * unlike CUDA it cannot carry a view's element offset by itself. Metadata
 * operands therefore preserve the borrowed original NDArray (and, through it,
 * its DataBuffer and coherence state) plus a relative element offset checked
 * against that array's own backing span; execution addresses the view through
 * them. The raw hostData/deviceData/shape fields remain available only for
 * explicitly raw, allocation-base APIs that have no NDArray to borrow: they
 * cannot represent an NDArray view offset or shared coherence state at all,
 * and wrapping them for descriptor execution never transfers allocation
 * ownership.
 */
struct SD_LIB_EXPORT VulkanLegacyTensor {
  void* hostData = nullptr;
  void* deviceData = nullptr;
  const sd::LongType* hostShapeInfo = nullptr;
  const sd::LongType* deviceShapeInfo = nullptr;
  const sd::NDArray* array = nullptr;
  sd::LongType relativeElementOffset = 0;

#ifndef __JAVACPP_HACK__
  static VulkanLegacyTensor fromArg(const sd::LegacyTensorArg& tensor);
#endif
};

/**
 * Operand for an NDArray, keeping its DataBuffer and view offset. The shape
 * overload serves callers that pass an equivalent shape over the same storage,
 * such as a reduction output with its unit dimensions removed.
 */
SD_LIB_EXPORT VulkanLegacyTensor vulkanLegacyTensor(sd::NDArray* array);
SD_LIB_EXPORT VulkanLegacyTensor vulkanLegacyTensor(
    sd::NDArray* array, const sd::LongType* hostShapeInfo,
    const sd::LongType* deviceShapeInfo);

/**
 * Common non-owning operand and argument payload consumed by the Vulkan
 * descriptor recorder. Identity is deliberately kept out of this base so
 * generated legacy keys and direct descriptor hashes cannot be confused.
 */
struct SD_LIB_EXPORT VulkanInvocationArguments {
  std::vector<VulkanLegacyTensor> inputs;
  std::vector<VulkanLegacyTensor> outputs;
  std::vector<sd::LongType> integerArguments;
  std::vector<double> floatingArguments;
  std::vector<bool> booleanArguments;

  // Random execution ABI. Both pointers are caller-owned and remain non-owning.
  // They are meaningful only for generated legacy random operations.
  sd::Pointer randomState = nullptr;
  void* randomExtraArguments = nullptr;
};

/**
 * One typed legacy operation invocation identified by its (family, opNum)
 * tuple: `family` is a LEGACY_* code (graph/LegacyOpTypeCodes.h), resolved to
 * its KernelSpec row by KernelSpecRegistry::findLegacy. Operation names never
 * participate in routing.
 */
struct SD_LIB_EXPORT VulkanLegacyInvocation : VulkanInvocationArguments {
  int family;
  int opNum;

  VulkanLegacyInvocation(int familyValue, int opNumValue)
      : family(familyValue), opNum(opNumValue) {}
};

/**
 * Direct canonical descriptor invocation for NativeOps utilities that are not
 * members of a generated legacy family. This avoids inventing fake legacy op
 * numbers while preserving the same eager/DSP recorder path.
 */
struct SD_LIB_EXPORT VulkanDescriptorInvocation : VulkanInvocationArguments {
  sd::LongType descriptorHash;

  explicit VulkanDescriptorInvocation(sd::LongType descriptorHashValue)
      : descriptorHash(descriptorHashValue) {}
};

/**
 * Execute a legacy tuple through the same Vulkan recorder used by eager
 * custom operations and DSP replay.
 *
 * Returns VALIDATION when the tuple has no KernelSpec row or the lane tables
 * do not translate its program. No CPU execution path exists here.
 */
SD_LIB_EXPORT Status executeVulkanLegacy(
    sd::LaunchContext* launchContext,
    const VulkanLegacyInvocation& invocation,
    std::string* errorMessage = nullptr);

/** Execute a canonical descriptor hash through the same Vulkan recorder. */
SD_LIB_EXPORT Status executeVulkanDescriptor(
    sd::LaunchContext* launchContext,
    const VulkanDescriptorInvocation& invocation,
    std::string* errorMessage = nullptr);

/** Execute or throw a diagnostic containing the exact typed legacy identity. */
SD_LIB_EXPORT void requireVulkanLegacyExecution(
    sd::LaunchContext* launchContext,
    const VulkanLegacyInvocation& invocation);

/** Execute or throw a diagnostic containing the exact descriptor hash. */
SD_LIB_EXPORT void requireVulkanDescriptorExecution(
    sd::LaunchContext* launchContext,
    const VulkanDescriptorInvocation& invocation);

/**
 * Translates a non-null legacy extraParams buffer into the invocation's
 * floatingArguments ("Context TArgs"): the prefix the (legacyType, opNum)
 * tuple's KernelSpec row reads (its scalars' tArg indices and tArg groups),
 * which is exactly what the native functor reads, so nothing past what the
 * caller allocated is read. A null extraParams is a no-op.
 * extraParamsDataType is the dtype the caller allocated the buffer in (the
 * shared operand dtype; reduce3's output dtype), and is used to interpret the
 * raw bytes. Throws, naming the tuple, when it has no KernelSpec row.
 */
SD_LIB_EXPORT void appendVulkanLegacyFloatingArguments(
    int legacyType, int opNum, const void* extraParams,
    sd::DataType extraParamsDataType, VulkanInvocationArguments& invocation);

/*
 * Typed legacy families shared by the raw NativeOpExecutioner ABI and the
 * NDArray-based NativeOps entries, which keep view offsets. Derived TAD buffers
 * are validated as complete pairs but never dereferenced. Each throws on
 * failure.
 */
SD_LIB_EXPORT void executeVulkanLegacyScalar(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& scalars,
    const VulkanLegacyTensor& z, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ);

/** Explicit TAD metadata is rejected rather than validated. */
SD_LIB_EXPORT void executeVulkanLegacyTransform(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& z,
    void* extraParameters, const sd::LongType* tadShapeInfo = nullptr,
    const sd::LongType* tadOffsets = nullptr);

SD_LIB_EXPORT void executeVulkanLegacyPairwise(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParameters);

/**
 * inverse swaps which operand (x or y) the TAD dimensions describe; it never
 * changes operand order in the invocation (op(x, y) stays op(x, y)). Every
 * current NativeOpExecutioner entry point passes false.
 */
SD_LIB_EXPORT void executeVulkanLegacyBroadcast(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ,
    bool inverse = false);

/** Unary reductions, index reductions and summary statistics. */
SD_LIB_EXPORT void executeVulkanLegacyReduce(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, void* extraParameters,
    const VulkanLegacyTensor& z, const sd::LongType* dimensions,
    sd::LongType dimensionLength, const bool* biasCorrected = nullptr);

/** allPairs selects reduce3's all-pairs TAD combination (execReduce3All). */
SD_LIB_EXPORT void executeVulkanLegacyReduce3(
    sd::LaunchContext* launchContext, int opNum, const VulkanLegacyTensor& x,
    void* extraParameters, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, const sd::LongType* dimensions,
    sd::LongType dimensionLength, bool allPairs = false);

SD_LIB_EXPORT void executeVulkanLegacyRandom(
    sd::LaunchContext* launchContext, int opNum, sd::Pointer state,
    const VulkanLegacyTensor* inputs, size_t inputCount,
    const VulkanLegacyTensor& z, void* extraArguments);

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_LEGACY_EXECUTOR_H
