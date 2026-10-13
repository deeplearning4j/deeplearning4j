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
#include <graph/vulkan/VulkanLegacyOpCatalog.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

class Context;
class RandomGenerator;
class VulkanExecutionStream;
struct NativeSlot;
struct VulkanDeviceCaps;

/** One contiguous slice of a slot's inputs recorded as its own sub-dispatch. */
struct VulkanRecordedInputChunk {
  int offset;
  int count;
};

/**
 * Plan how a slot's inputs are recorded. A descriptor records as ONE chunk
 * whenever its bindings (inputs + outputs) fit the device's storage-buffer
 * descriptor limit (vulkanMaxStorageBuffersPerDispatch), and always when the
 * limit is unknown or the descriptor is not split-safe. Only a descriptor
 * whose emitter declares independent input groups (kv_scatter's
 * (static, present) pairs) and whose bindings exceed the device limit splits,
 * into balanced whole-group chunks that each fill at most the device limit
 * together with the slot's outputs. Balancing keeps every chunk above half
 * the per-chunk group capacity, so a chunk never degenerates into a different
 * arity mode. Eager and DSP recording share this one plan.
 */
SD_LIB_EXPORT std::vector<VulkanRecordedInputChunk> vulkanRecordedInputChunks(
    const NativeSlot& slot, const VulkanDeviceCaps& caps);

/**
 * Narrows a slot's input wiring (count, source indices, source types) to one
 * recorded chunk for the lifetime of the object and restores it on scope
 * exit, so the recorder admits and records the chunk as the same descriptor
 * over its slice of the inputs with correct external/internal input tags.
 */
class SD_LIB_EXPORT VulkanSlotInputWindow {
 public:
  VulkanSlotInputWindow(NativeSlot& slot, const VulkanRecordedInputChunk& chunk);
  ~VulkanSlotInputWindow();
  VulkanSlotInputWindow(const VulkanSlotInputWindow&) = delete;
  VulkanSlotInputWindow& operator=(const VulkanSlotInputWindow&) = delete;

 private:
  NativeSlot& slot_;
  int numInputs_;
  int* inputSourceIndices_;
  int8_t* inputSourceTypes_;
};

/**
 * Descriptor-hash entry point for one-op Vulkan execution.
 *
 * The executor deliberately shares VulkanSegmentRecorder with DSP replay so
 * eager and captured execution have one capability gate, one MLIR emitter path,
 * and one descriptor binding implementation. Unsupported descriptors fail
 * explicitly; there is no host or slot-by-slot execution path here.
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

  static Status execute(VulkanLegacyOpFamily family, int opNum,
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
   * Eager descriptor passes the calling thread has replayed: one per op call
   * (a single recorded capture, whatever its input-chunk count).
   */
  static uint64_t callingThreadReplayCount();
};

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
#endif  // LIBND4J_VULKAN_EAGER_EXECUTOR_H
