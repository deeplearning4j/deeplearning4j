/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_LAUNCH_CONTEXT_H
#define LIBND4J_VULKAN_LAUNCH_CONTEXT_H

#if !defined(SD_VULKAN)
#error "VulkanLaunchContext is only available in SD_VULKAN builds"
#endif

#include <execution/KernelStatusRecord.h>
#include <system/common.h>
#include <system/op_boilerplate.h>

namespace sd {

class LaunchContext;

namespace graph {

/** Bind an externally owned Vulkan stream to one LaunchContext instance. */
SD_LIB_EXPORT void bindVulkanExecutionStream(LaunchContext* context,
                                             Pointer stream);

/** Return the externally owned stream bound to this context, if any. */
SD_LIB_EXPORT Pointer vulkanExecutionStream(const LaunchContext* context);

/** Remove a context binding without taking ownership of the stream. */
SD_LIB_EXPORT void releaseVulkanExecutionStream(const LaunchContext* context);

/**
 * Drop every LaunchContext -> stream binding (vulkanSuspend: the bound
 * streams are destroyed with the device contexts). Returns how many bindings
 * were dropped; a context re-binds a stream it creates after vulkanResume().
 */
SD_LIB_EXPORT size_t releaseAllVulkanExecutionStreamBindings();

/**
 * The device's kernel status record words (execution/KernelStatusRecord.h): INT32 [KERNEL_STATUS_WORDS] of
 * pool memory, allocated and cleared (stream-ordered) on first use and kept for the process, until a suspend.
 * VulkanSegmentRecorder binds them at DispatchKernel::statusRecordInput. Throws when they cannot be allocated.
 */
SD_LIB_EXPORT void* vulkanKernelStatusWords(int deviceId);

/**
 * Non-blocking consume of device `deviceId`'s record, as consumeKernelStatus: true with `report` filled when a
 * landed publication carries a failure; the record is then cleared, ordered on `stream` (a VulkanExecutionStream*,
 * or nullptr / another device's stream for the device's current stream). False when no record exists, nothing
 * was published, the publication is in flight, or it carries no failure.
 */
SD_LIB_EXPORT bool consumeVulkanKernelStatus(int deviceId, void* stream, KernelStatusReport& report);

/**
 * Queue one download of device `deviceId`'s record to its host mirror on `stream` (as consumeVulkanKernelStatus).
 * No host wait. Skipped when no dispatch ever bound the record or the previous publication is in flight (the
 * record is sticky, so a later publication carries a failure).
 */
SD_LIB_EXPORT void publishVulkanKernelStatus(int deviceId, void* stream);

/**
 * vulkanSuspend: every record's words are pool memory VulkanMemoryPool::suspendRelease releases and its
 * publication owner a stream the suspend destroys. Each record forgets both and re-allocates on its next bind.
 */
SD_LIB_EXPORT void resetAllVulkanKernelStatusRecords();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_LAUNCH_CONTEXT_H
