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

#include <graph/vulkan/VulkanLegacyOpCatalog.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {

class DataBuffer;
class LaunchContext;
class NDArray;

namespace graph {

/**
 * Non-owning tensor ABI used by NativeOpExecutioner entry points.
 *
 * hostData/deviceData and both shape pointers remain owned by the caller.
 * Wrapping them for descriptor execution never transfers allocation ownership.
 *
 * A Vulkan device pointer is the unshifted identity of its pool allocation, so
 * unlike CUDA it cannot carry a view's element offset. An operand taken from an
 * NDArray therefore also carries that array's DataBuffer and view offset, and
 * execution addresses the view through them. The raw pointer ABI has neither:
 * its operands always start at element zero of deviceData.
 */
struct SD_LIB_EXPORT VulkanLegacyTensor {
  void* hostData = nullptr;
  void* deviceData = nullptr;
  const sd::LongType* hostShapeInfo = nullptr;
  const sd::LongType* deviceShapeInfo = nullptr;
  sd::DataBuffer* dataBuffer = nullptr;
  sd::LongType offset = 0;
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
 * One typed legacy operation invocation identified by the generated
 * (family, opNum) key from legacy_ops.h. Operation names never participate in
 * routing.
 */
struct SD_LIB_EXPORT VulkanLegacyInvocation : VulkanInvocationArguments {
  VulkanLegacyOpFamily family;
  int opNum;

  VulkanLegacyInvocation(VulkanLegacyOpFamily familyValue, int opNumValue)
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
 * Execute a canonical legacy key through the same descriptor-driven Vulkan
 * recorder used by eager custom operations and DSP replay.
 *
 * Returns VALIDATION when the canonical legacy operation has no exact
 * descriptor bridge or its operand metadata is not supported. No CPU execution
 * path exists here.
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
 * floatingArguments ("Context TArgs"), honoring exactly the CPU extraParams
 * read-count contract for the given (family, opNum) pair. A null
 * extraParams is a no-op. extraParamsDataType is the dtype the caller
 * allocated the buffer in (the shared operand dtype for every
 * non-reduce3 legacy family), and is used to interpret the raw bytes.
 *
 * Throws an explicit diagnostic naming the family and opNum when the policy
 * does not know a safe, CPU-matching translation for that pair, rather than
 * guessing a count or silently dropping values: a device-only backend must
 * never read past what Java actually allocated, nor silently diverge from
 * CPU semantics.
 */
SD_LIB_EXPORT void appendVulkanLegacyFloatingArguments(
    VulkanLegacyOpFamily family, int opNum, const void* extraParams,
    sd::DataType extraParamsDataType, VulkanInvocationArguments& invocation);

/**
 * Reduce3-specific translation: CPU's reduce3 execScalar always reads
 * exactly three elements, cast to the output/compute dtype Z, from a
 * non-null extraParams buffer regardless of opNum. Index 0/1 are the
 * running norm accumulators; CUDA's reduce3 kernels start them at zero and
 * never read the caller's values, and Vulkan does the same (CPU counts a
 * seed once per worker thread, which has no thread-independent meaning).
 * Index 2 is EqualsWithEps's eps threshold (opNum 4) and is
 * forwarded as the sole floatingArgument; every other opNum's CPU postProcess
 * never reads index 2, so it is dropped the same way CPU ignores it.
 */
SD_LIB_EXPORT void appendVulkanLegacyReduce3FloatingArguments(
    int opNum, const void* extraParams, sd::DataType extraParamsDataType,
    VulkanInvocationArguments& invocation);

/*
 * Typed legacy families shared by the raw NativeOpExecutioner ABI and the
 * NDArray-based NativeOps entries, which keep view offsets. Derived TAD buffers
 * are validated as complete pairs but never dereferenced. Each throws on
 * failure.
 */
SD_LIB_EXPORT void executeVulkanLegacyScalar(
    sd::LaunchContext* launchContext, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& scalars,
    const VulkanLegacyTensor& z, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ);

/** Explicit TAD metadata is rejected rather than validated. */
SD_LIB_EXPORT void executeVulkanLegacyTransform(
    sd::LaunchContext* launchContext, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& z,
    void* extraParameters, const sd::LongType* tadShapeInfo = nullptr,
    const sd::LongType* tadOffsets = nullptr);

SD_LIB_EXPORT void executeVulkanLegacyPairwise(
    sd::LaunchContext* launchContext, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParameters);

SD_LIB_EXPORT void executeVulkanLegacyBroadcast(
    sd::LaunchContext* launchContext, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ);

/** Unary reductions, index reductions and summary statistics. */
SD_LIB_EXPORT void executeVulkanLegacyReduce(
    sd::LaunchContext* launchContext, VulkanLegacyOpFamily family, int opNum,
    const VulkanLegacyTensor& x, void* extraParameters,
    const VulkanLegacyTensor& z, const sd::LongType* dimensions,
    sd::LongType dimensionLength, const bool* biasCorrected = nullptr);

SD_LIB_EXPORT void executeVulkanLegacyReduce3(
    sd::LaunchContext* launchContext, int opNum, const VulkanLegacyTensor& x,
    void* extraParameters, const VulkanLegacyTensor& y,
    const VulkanLegacyTensor& z, const sd::LongType* dimensions,
    sd::LongType dimensionLength);

SD_LIB_EXPORT void executeVulkanLegacyRandom(
    sd::LaunchContext* launchContext, int opNum, sd::Pointer state,
    const VulkanLegacyTensor* inputs, size_t inputCount,
    const VulkanLegacyTensor& z, void* extraArguments);

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_LEGACY_EXECUTOR_H
