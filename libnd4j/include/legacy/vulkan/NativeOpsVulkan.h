/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_NATIVE_OPS_H
#define LIBND4J_VULKAN_NATIVE_OPS_H

#if !defined(SD_VULKAN)
#error "legacy/vulkan/NativeOpsVulkan.h is only valid for SD_VULKAN"
#endif

#include <legacy/NativeOps.h>

/**
 * Vulkan-only execution, coherence, allocation, and shutdown introspection.
 *
 * These declarations live in the Vulkan source tree so JavaCPP never exposes
 * them through the CPU or CUDA presets. They use the same exported NativeOps
 * ABI as the established CPU and CUDA backends.
 */

/** Return the calling thread's command-pool handle for a device, or 0. */
SD_LIB_EXPORT sd::LongType vulkanGetThreadCommandPoolHandle(int deviceId);

/** Return the current timeline-semaphore value for a device, or 0. */
SD_LIB_EXPORT sd::LongType vulkanGetTimelineValue(int deviceId);

/** Return whether a device exposes a dedicated transfer queue. */
SD_LIB_EXPORT bool vulkanHasDedicatedTransferQueue(int deviceId);

/** Return whether the host-side contents are current. */
SD_LIB_EXPORT bool dbIsPrimaryActual(OpaqueDataBuffer* dataBuffer);

/** Return whether the device-side contents are current. */
SD_LIB_EXPORT bool dbIsSpecialActual(OpaqueDataBuffer* dataBuffer);

/** Allocate the Vulkan special buffer eagerly. */
SD_LIB_EXPORT void dbAllocateSpecial(OpaqueDataBuffer* dataBuffer);

/** Return the Vulkan memory-pool block id for a device pointer, or -1. */
SD_LIB_EXPORT int vulkanGetPoolBlockId(sd::Pointer ptr, int deviceId);

/** Return the VkMemoryPropertyFlags for a device allocation, or -1. */
SD_LIB_EXPORT int vulkanGetAllocationMemoryPropertyFlags(sd::Pointer pointer,
                                                         int deviceId);

/** Return the number of pending Vulkan retire-list entries for a device. */
SD_LIB_EXPORT int vulkanGetRetireListPendingCount(int deviceId);

/**
 * Return an allocation's out-of-memory failover placement: 0 = the device's
 * own memory, 1 = host-resident (failover Step 2), 2 = pinned host (Step 3),
 * or -1 when deviceId does not own the pointer.
 */
SD_LIB_EXPORT int vulkanGetAllocationFailoverPlacement(sd::Pointer pointer,
                                                       int deviceId);

/**
 * Return the calling thread's last Vulkan device-allocation report: the cause
 * of a failed allocation, or the trigger and CHOSEN placement of one the
 * failover policy or a soft-limit/budget route placed. Empty after an
 * ordinary allocation. Valid until the thread's next call.
 */
SD_LIB_EXPORT const char* vulkanGetLastAllocationError();

/** Return whether a device is unified-memory (UMA), or false for an invalid id. */
SD_LIB_EXPORT bool vulkanIsUnifiedMemoryDevice(int deviceId);

/**
 * Return 1 when a device's logical device has fp16 compute enabled
 * (shaderFloat16 AND storageBuffer16BitAccess, the predicate
 * VulkanReplayHandle::isFp16Supported applies), 0 when it does not, or -1 with
 * the NativeOps error set for an invalid id or a device whose context cannot be
 * created. A probe failure is never reported as "unsupported".
 */
SD_LIB_EXPORT int vulkanIsFp16Supported(int deviceId);

/**
 * Return 1 when a device's logical device has shaderFloat64 enabled (the gate
 * every DOUBLE Vulkan operand and the Float64 SPIR-V capability use), 0 when it
 * does not, or -1 with the NativeOps error set for an invalid id or a device
 * whose context cannot be created. A probe failure is never reported as
 * "unsupported".
 */
SD_LIB_EXPORT int vulkanIsFp64Supported(int deviceId);

/**
 * Return 1 when a device's logical device has shaderInt64 enabled (the gate for
 * 64-bit integer storage, 64-bit kernel indexing and the f64 math expansion),
 * 0 when it does not, or -1 with the NativeOps error set for an invalid id or a
 * device whose context cannot be created. A probe failure is never reported as
 * "unsupported".
 */
SD_LIB_EXPORT int vulkanIsInt64Supported(int deviceId);

/**
 * Return how many eager descriptor passes the calling thread has run: one
 * recorded capture replayed per op call, whatever its input-chunk count.
 */
SD_LIB_EXPORT sd::LongType vulkanGetEagerReplayCount();

/**
 * Return the storage-buffer bindings one compute dispatch may carry on a
 * device (min of maxPerStageDescriptorStorageBuffers and
 * maxDescriptorSetStorageBuffers), or -1 for an invalid id or unqueried caps.
 */
SD_LIB_EXPORT int vulkanGetMaxStorageBuffersPerDispatch(int deviceId);

SD_LIB_EXPORT bool vulkanHasBufferDeviceAddress(int deviceId);
SD_LIB_EXPORT bool vulkanGetBufferAddressPreference();
SD_LIB_EXPORT void vulkanSetBufferAddressPreference(bool enabled);

/**
 * Enabled target capabilities/limits that can change sampler recording, for
 * provider cache identity: 16 colon-separated fields, the first being the
 * normalized Vulkan API band (VulkanSpirvDiskCache::normalizeApiVersion, so a
 * driver patch update never changes the key), the fourth the fp64 flag, and
 * the last two the float-controls masks (denormPreserveMask,
 * signedZeroInfNanPreserveMask; INC-35b88cdc0bb9).
 * Empty for an invalid or lost device. Callers detect the Vulkan backend
 * through this export: non-Vulkan NativeOps do not implement it.
 */
SD_LIB_EXPORT const char* vulkanTokenSamplerTargetKey(int deviceId);

/**
 * Test surface for the Tier-1 SPIR-V artifact identity (INC-35b88cdc0bb9, INC-19b20cf1e8d7).
 * capabilityBits uses loadCompatibleFromDirectory's availableMask encoding: bit0 fp16, 1 storage16, 2 fp64,
 * 3 int64, 4 int8, 5 int16. Masks are 0..7 (bits 0/1/2 = 16/32/64-bit), flavor is 0 (SHADER) or 1 (KERNEL).
 * Anything else fails with the NativeOps error set; nothing is truncated.
 * Returns `"<key>;<contentDigest>"`, or "" with the error set.
 */
SD_LIB_EXPORT const char* vulkanSpirvArtifactIdentity(const char* mlirModule, int pushConstantBytes, int apiVersion,
                                                      int capabilityBits, int denormPreserveMask,
                                                      int signedZeroInfNanPreserveMask, int flavor);
/** This runtime's Vulkan lowering ABI (LIBND4J_VULKAN_LOWERING_ABI). */
SD_LIB_EXPORT const char* vulkanSpirvLoweringAbi();
/** Test surface: VulkanSpirvDiskCache::storeToDirectory under that identity. `loweringAbi` is the ABI recorded in
 *  .meta. It is required and non-empty: the caller states which lowering produced `words`, never this runtime. */
SD_LIB_EXPORT bool vulkanSpirvStoreArtifact(const char* directory, const char* mlirModule, int pushConstantBytes,
                                           int apiVersion, int capabilityBits, int denormPreserveMask,
                                           int signedZeroInfNanPreserveMask, int flavor, const int* words,
                                           int wordCount, const char* loweringAbi);
/**
 * Test surface: VulkanSpirvDiskCache::loadCompatibleFromDirectory for those runtime caps. Returns the number of
 * words copied, -1 on a miss, -2 (error set) on bad input or when wordCapacity is too small.
 */
SD_LIB_EXPORT int vulkanSpirvLoadCompatibleArtifact(const char* directory, const char* mlirModule,
                                                    int pushConstantBytes, int apiVersion, int capabilityBits,
                                                    int denormPreserveMask, int signedZeroInfNanPreserveMask,
                                                    int flavor, int* wordsOut, int wordCapacity);

/** Offline generation (true) or strict read-only bundle qualification (false).
 * The returned per-session sampler must be deleted. Ordinary runtime plans do
 * not set GraphCompilationPolicy::artifactOutputDirectory.
 */
SD_LIB_EXPORT sd::Pointer vulkanCreateDecodeTokenSampler(const char* artifactDirectory,
                                                       bool compilationAllowed);
SD_LIB_EXPORT void vulkanDeleteDecodeTokenSampler(sd::Pointer sampler);
/**
 * Scalar session config: exactly ten doubles (valueCount must be 10)
 * [temperature,topP,minP,rep,freq,pres,typicalP,xtcProbability,xtcThreshold,
 * lengthPenalty]; integers
 * [strategy,topK,seed,minNewTokens,generatedOffset,stopCount,stopIds...].
 * `history` is an optional sd::NDArray* (null = no history), passed as a raw
 * pointer because JavaCPP cannot express a null by-value OpaqueNDArray. The
 * step's submissions join one queue submit flushed by its single readback wait.
 * Returns -2 and publishes NativeOps error on failure, never a fallback token.
 */
SD_LIB_EXPORT sd::LongType vulkanDecodeTokenSamplerStep(
    sd::Pointer sampler, OpaqueNDArray logits, sd::Pointer history,
    const double* values, int valueCount, const sd::LongType* integers, int integerCount,
    sd::LongType step);
/**
 * Sampler stages: 0 token_sample, 1 sampling_penalties, 2 typical_p_filter,
 * 3 xtc_filter. Arguments use the declarable op ABI, including its stop tail.
 * Optional packed INT32 mask is an input of the recorded stage, not host math.
 * `history` (required by stage 1) and `mask` are optional sd::NDArray* raw
 * pointers, null = absent.
 */
SD_LIB_EXPORT bool vulkanExecuteTokenSamplerStage(
    int stage, OpaqueNDArray logits, sd::Pointer history, sd::Pointer mask,
    OpaqueNDArray output, const double* tArgs, int numTArgs,
    const sd::LongType* iArgs, int numIArgs, const char* artifactDirectory,
    bool compilationAllowed);

/** Shut down Vulkan resources in dependency order. Safe to call repeatedly. */
SD_LIB_EXPORT void vulkanShutdown();

/*
 * ── Backend suspension and device loss (Android pause/resume) ──────────────
 *
 * vulkanSuspend() releases every device-side resource while keeping the
 * process-wide device enumeration (VulkanDeviceManager) alive:
 *   1. drains every existing device context's queues (a device that reports
 *      VK_ERROR_DEVICE_LOST while draining is marked lost);
 *   2. makes every DataBuffer that holds a device copy host-authoritative:
 *      device-only contents are copied to the host, then the device copy is
 *      released; the next device use re-allocates and uploads. A buffer whose
 *      only valid copy was on a LOST device is not zero-filled or left stale:
 *      it is recorded as lost and every later data access (host read, upload,
 *      device allocation, use as a copy source) throws "DataBuffer contents
 *      were lost with Vulkan device N (VK_ERROR_DEVICE_LOST)" until it is
 *      destroyed. Buffers whose host copy was current are unaffected by a loss;
 *   3. invalidates every live replay handle (VulkanReplayHandle) and releases
 *      the process-wide resident caches;
 *   4. destroys every execution stream and every device context (VkDevice),
 *      bumping the context generation;
 *   5. releases every pool allocation still registered. Pointers still held by
 *      caches (shape/TAD/constant buffers, workspaces) become invalidated: they
 *      keep their address reservation so they never alias a new allocation,
 *      freeing them later is a no-op, and ConstantHelper re-creates its device
 *      constants on next use. Workspaces must be re-created after resume.
 * Native dynamic-shape plans must be released before suspension (Java's
 * DeviceLifecycle.suspend() clears every SameDiff plan cache first); a buffer
 * pinned by a frozen plan aborts the suspension before anything is released.
 * The caller must hold the backend quiescent (no concurrent ops).
 * While suspended, every device-context request fails, so device work hard
 * fails with a "suspended" error. Idempotent. Returns 0 on success; non-zero
 * with the NativeOps error set otherwise.
 */
SD_LIB_EXPORT int vulkanSuspend();

/**
 * Ends a suspension; device contexts are re-created lazily on next use. When
 * the backend is not suspended but a device is lost, runs the full
 * vulkanSuspend() teardown first: after a loss, only vulkanResume() recovers.
 * Returns 0 on success; non-zero with the NativeOps error set otherwise.
 */
SD_LIB_EXPORT int vulkanResume();

/** Return whether the backend is suspended (between vulkanSuspend and vulkanResume). */
SD_LIB_EXPORT bool vulkanIsSuspended();

/**
 * Return whether a device's current context is lost (VK_ERROR_DEVICE_LOST or
 * vulkanInjectDeviceLost). False for an invalid id or a device without a live
 * context.
 */
SD_LIB_EXPORT bool vulkanIsDeviceLost(int deviceId);

/**
 * Test hook: marks a device's context lost exactly as a VK_ERROR_DEVICE_LOST
 * would, so every later submission or wait on it fails with
 * VK_ERROR_DEVICE_LOST and its memory can no longer be read back, until
 * vulkanResume(). Returns 0 on success; non-zero (error set) for an invalid
 * device or while suspended.
 */
SD_LIB_EXPORT int vulkanInjectDeviceLost(int deviceId);

/** Return the device-context generation (incremented by every context teardown). */
SD_LIB_EXPORT sd::LongType vulkanGetContextGeneration();

/** Return how many pool allocations are live (registered) across all devices. */
SD_LIB_EXPORT sd::LongType vulkanGetLiveAllocationCount();

/** Return how many allocations a suspension invalidated whose owners have not released them. */
SD_LIB_EXPORT sd::LongType vulkanGetInvalidatedAllocationCount();

/** Return how many live DataBuffers lost their only valid copy to a device loss. */
SD_LIB_EXPORT sd::LongType vulkanGetLostDataBufferCount();

/** Return how many replay handles (VulkanReplayHandle) are alive. */
SD_LIB_EXPORT int vulkanGetLiveReplayHandleCount();

/*
 * Host-wait accounting. Every host-side blocking wait on Vulkan queue work
 * (fence/timeline waits, queue- and device-idle waits) is counted
 * process-wide; the counters survive context destruction. A wait made inside
 * a teardown scope (plan/segment release, replay-handle and stream
 * destruction, context destruction, and the whole vulkanSuspend() teardown)
 * is also counted as a teardown wait.
 */

/** Host waits on every Vulkan device since process start. */
SD_LIB_EXPORT sd::LongType vulkanGetHostWaitCount();

/** The teardown-attributed part of vulkanGetHostWaitCount(). */
SD_LIB_EXPORT sd::LongType vulkanGetTeardownHostWaitCount();

/**
 * Host waits made while the most recent suspend teardown (vulkanSuspend, or
 * vulkanResume recovering a lost device) ran: per drained context one
 * device-idle drain plus one device-idle wait at context destruction, plus the
 * waits for work still in flight (stream drains, replay-idle waits, host
 * copies of device-only DataBuffers). 0 before the first suspend.
 */
SD_LIB_EXPORT sd::LongType vulkanGetLastSuspendHostWaitCount();

/**
 * The teardown-attributed part of vulkanGetLastSuspendHostWaitCount(); equal
 * to it when no other thread waited during the teardown.
 */
SD_LIB_EXPORT sd::LongType vulkanGetLastSuspendTeardownHostWaitCount();

/** Device contexts (existing, not lost) the most recent suspend teardown drained. */
SD_LIB_EXPORT sd::LongType vulkanGetLastSuspendDrainedContextCount();

/** DataBuffers the most recent suspend teardown copied device-to-host. */
SD_LIB_EXPORT sd::LongType vulkanGetLastSuspendHostSyncedCount();

/*
 * Allocation identity. A pool allocation is identified by its base address
 * plus a generation stamped when it was made (kept by its tombstone after
 * vulkanSuspend). No live allocation ever overlaps an outstanding tombstone,
 * and a generation-checked free acts only on exactly its identity.
 */

/** Generation of the live or invalidated allocation at this base pointer; 0 when none. */
SD_LIB_EXPORT sd::LongType vulkanGetAllocationGeneration(sd::Pointer pointer);

/**
 * freeDevice() of exactly (pointer, generation). Returns 1 when the free is
 * complete: the live allocation of that identity was retired, its tombstone
 * was consumed, or the identity is stale (a no-op counted by
 * vulkanGetStaleGenerationFreeCount(); a later allocation at the same address
 * is never touched). Returns 0 with the error set otherwise.
 */
SD_LIB_EXPORT int vulkanFreeDeviceGeneration(sd::Pointer pointer, sd::LongType generation);

/** Generation-checked frees that were no-ops because their identity was stale. */
SD_LIB_EXPORT sd::LongType vulkanGetStaleGenerationFreeCount();

/** Fresh placements withheld because they overlapped an outstanding tombstone. */
SD_LIB_EXPORT sd::LongType vulkanGetTombstoneCollisionCount();

/** Withheld placements not yet reclaimed. */
SD_LIB_EXPORT sd::LongType vulkanGetQuarantinedAllocationCount();

#endif  // LIBND4J_VULKAN_NATIVE_OPS_H
