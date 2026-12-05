/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_EAGER_EXECUTOR_H
#define LIBND4J_VULKAN_EAGER_EXECUTOR_H

#include <system/common.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <graph/GraphBackend.h>

#include <cstdint>
#include <string>

namespace sd {
namespace kernelspec {
struct KernelSpec;
}  // namespace kernelspec
namespace graph {

class Context;
class RandomGenerator;
class VulkanExecutionStream;

/**
 * Descriptor-hash and legacy-identity entry point for one-op Vulkan execution.
 *
 * The executor shares VulkanSegmentRecorder with DSP replay, so eager and
 * captured execution have one admission (the central dispatcher over the
 * registered Vulkan lane tables), one emission path and one binding
 * implementation. Unsupported operations fail explicitly; there is no host or
 * slot-by-slot execution path here.
 */
class SD_LIB_EXPORT VulkanEagerExecutor {
 public:
  /**
   * Every entry point takes the caller's artifact policy explicitly: plans and
   * decode sessions pass their own (a precompiled-only policy never lowers MLIR
   * here), standalone op entry points pass
   * GraphCompilationPolicy::standaloneEagerOp().
   */
  static Status execute(LongType descriptorHash, Context& context,
                        VulkanExecutionStream& stream,
                        const GraphCompilationPolicy& compilationPolicy,
                        std::string* errorMessage = nullptr);

  /**
   * A legacy (family, opNum) identity: `legacyType` is a LEGACY_* code
   * (graph/LegacyOpTypeCodes.h) resolved through KernelSpecRegistry::findLegacy.
   */
  static Status execute(int legacyType, int opNum,
                        Context& context, VulkanExecutionStream& stream,
                        RandomGenerator* randomState,
                        const GraphCompilationPolicy& compilationPolicy,
                        std::string* errorMessage = nullptr);

  /**
   * Execute on the stream owned by Context::launchContext().  If the context
   * has no explicit stream, resolve the default stream for that exact device.
   */
  static Status execute(LongType descriptorHash, Context& context,
                        const GraphCompilationPolicy& compilationPolicy,
                        std::string* errorMessage = nullptr);

  /**
   * The legacy (family, opNum) identity on the stream Context::launchContext()
   * owns, resolved exactly like the descriptor-hash overload above. This is
   * the entry DeclarableOp::execute() takes for a legacy wrapper
   * (graph::newLegacySlotOp): the wrapper's descriptor hash is
   * legacyOpIdentityHash(family, opNum), which names no registered operation,
   * so the descriptor-hash overloads cannot resolve it.
   */
  static Status execute(int legacyType, int opNum, Context& context, RandomGenerator* randomState,
                        const GraphCompilationPolicy& compilationPolicy,
                        std::string* errorMessage = nullptr);

  /**
   * Dispatch-by-row-pointer entry point: `resolvedRow` is a KernelSpec the
   * caller already holds (e.g. TransientElementwiseRow.h's transient,
   * unregistered row) and resolves no further -- no descriptor hash, no
   * legacy (family, opNum) tuple, no ops::DeclarableOp. Reuses the exact
   * capture/record/replay lifecycle the two execute() overloads above do
   * (recordAndExecuteSlot), so this is the SAME production Vulkan lowering,
   * never a second, simplified path. See kernelspec::EagerIdentity::resolvedRow.
   *
   * `inputSource` is the caller's statement about its operands
   * (kernelspec::bindEagerWiring's contract): SOURCE_CONSTANT when the
   * operands parameterize this call's program (an axis, a fill value) and may
   * be baked into it, SOURCE_PLACEHOLDER when they are data the program must
   * not depend on. The compiled pipeline outlives the call
   * (VulkanPipelineCache, keyed by the carrier text, and the SPIR-V disk
   * cache), so a caller that passes ever-changing data as SOURCE_CONSTANT
   * lowers a new pipeline for every distinct small input.
   */
  static Status executeResolvedRow(const kernelspec::KernelSpec* resolvedRow, Context& context,
                                   VulkanExecutionStream& stream, RandomGenerator* randomState,
                                   const GraphCompilationPolicy& compilationPolicy, int8_t inputSource,
                                   std::string* errorMessage = nullptr);

  /**
   * Same, resolving the stream from Context::launchContext() exactly like
   * the descriptor-hash execute(LongType, Context&, ...) overload above
   * (the context-owned stream if one is set, else the exact-device default).
   */
  static Status executeResolvedRow(const kernelspec::KernelSpec* resolvedRow, Context& context,
                                   RandomGenerator* randomState, const GraphCompilationPolicy& compilationPolicy,
                                   int8_t inputSource, std::string* errorMessage = nullptr);

  /**
   * Eager descriptor passes the calling thread has replayed: one per op call
   * (a single recorded capture).
   */
  static uint64_t callingThreadReplayCount();
};

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_EAGER_EXECUTOR_H
