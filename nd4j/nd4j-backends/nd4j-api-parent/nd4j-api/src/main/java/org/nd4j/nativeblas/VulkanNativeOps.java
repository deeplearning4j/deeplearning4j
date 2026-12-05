/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.nativeblas;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;

/**
 * The Vulkan backend's native exports beyond the shared {@link NativeOps} ABI: device
 * and allocation probes, the suspend/resume lifecycle, and decode sampler bundles
 * ({@code libnd4j/include/legacy/vulkan/NativeOpsVulkan.h}). Only the Vulkan binding
 * implements this interface; obtain it with {@link NativeOpsHolder#getVulkanNativeOps()}
 * or {@link #of(NativeOps)}.
 */
public interface VulkanNativeOps extends NativeOps {

 /**
  * {@code nativeOps} as the Vulkan binding.
  *
  * @throws IllegalArgumentException when {@code nativeOps} is not the Vulkan binding
  */
 static VulkanNativeOps of(NativeOps nativeOps) {
     if (!(nativeOps instanceof VulkanNativeOps)) {
         throw new IllegalArgumentException("Not the Vulkan native binding: "
                 + (nativeOps == null ? "null" : nativeOps.getClass().getName()));
     }
     return (VulkanNativeOps) nativeOps;
 }

 // DataBuffer coherence probes.
 /** True when the host (primary) copy of the buffer is current. */
 boolean dbIsPrimaryActual(OpaqueDataBuffer dataBuffer);
 /** True when the device (special) copy of the buffer is current. */
 boolean dbIsSpecialActual(OpaqueDataBuffer dataBuffer);

 // Device and allocation probes.

 /** Return the calling thread's Vulkan command-pool handle for a device, or 0. */
 long vulkanGetThreadCommandPoolHandle(int deviceId);

 /** Return the current Vulkan timeline-semaphore value for a device, or 0. */
 long vulkanGetTimelineValue(int deviceId);

 /** Return whether a Vulkan device exposes a dedicated transfer queue family (false for an invalid id). */
 boolean vulkanHasDedicatedTransferQueue(int deviceId);

 /**
  * Return 1 when a Vulkan device's logical device has fp16 compute enabled (shaderFloat16 and
  * storageBuffer16BitAccess), 0 when it does not, or -1 with the last error set for an invalid
  * id or a device whose context cannot be created. A probe failure is never reported as 0.
  */
 int vulkanIsFp16Supported(int deviceId);

 /**
  * Return 1 when a Vulkan device's logical device has shaderFloat64 enabled (DOUBLE compute), 0
  * when it does not, or -1 with the last error set for an invalid id or a device whose context
  * cannot be created. A probe failure is never reported as 0.
  */
 int vulkanIsFp64Supported(int deviceId);

 /**
  * Return 1 when a Vulkan device's logical device has shaderInt64 enabled (64-bit integer storage
  * and indexing), 0 when it does not, or -1 with the last error set for an invalid id or a device
  * whose context cannot be created. A probe failure is never reported as 0.
  */
 int vulkanIsInt64Supported(int deviceId);

 /** Return the Vulkan memory-pool block id for a device pointer, or -1. */
 int vulkanGetPoolBlockId(Pointer ptr, int deviceId);

 /** Return the VkMemoryPropertyFlags of a Vulkan device allocation, or -1 when deviceId does not own it. */
 int vulkanGetAllocationMemoryPropertyFlags(Pointer pointer, int deviceId);

 /** Return the number of pending Vulkan retire-list entries for a device. */
 int vulkanGetRetireListPendingCount(int deviceId);

 // Vulkan backend lifecycle (legacy/vulkan/NativeOpsVulkan.h documents the full contract).
 // Use org.nd4j.linalg.factory.DeviceLifecycle rather than calling these directly: it
 // clears the Java-owned DSP plan caches before suspending.

 /**
  * Suspend the Vulkan backend (Android onPause, surface/device teardown): drain every
  * queue, copy device-only array contents to host memory, release resident caches,
  * invalidate replay handles and destroy every device context. Returns 0 on success;
  * non-zero leaves the backend usable and sets the last error message.
  */
 int vulkanSuspend();

 /**
  * Leave the suspended state (contexts re-initialize lazily on next use). After a device
  * loss this is the only recovery: it runs the suspend teardown first. Returns 0 on success.
  */
 int vulkanResume();

 /** Return whether the Vulkan backend is suspended. */
 boolean vulkanIsSuspended();

 /** Return whether a Vulkan device's live context reported VK_ERROR_DEVICE_LOST. */
 boolean vulkanIsDeviceLost(int deviceId);

 /** Test hook: mark a Vulkan device lost exactly as a VK_ERROR_DEVICE_LOST would. Returns 0 on success. */
 int vulkanInjectDeviceLost(int deviceId);

 /** Return the Vulkan device-context generation; every suspend (context teardown) bumps it. */
 long vulkanGetContextGeneration();

 /** Return the number of live Vulkan memory-pool allocations across all devices. */
 long vulkanGetLiveAllocationCount();

 /** Return the number of allocations invalidated by a suspend whose owners have not yet freed them. */
 long vulkanGetInvalidatedAllocationCount();

 /** Return the number of live DataBuffers whose only valid copy was lost with a device. */
 long vulkanGetLostDataBufferCount();

 /** Return the number of live Vulkan replay handles (captured DSP plans). */
 int vulkanGetLiveReplayHandleCount();

 /** Host waits on every Vulkan device since process start (survives context teardown). */
 long vulkanGetHostWaitCount();

 /** The teardown-attributed part of {@link #vulkanGetHostWaitCount()}. */
 long vulkanGetTeardownHostWaitCount();

 /**
  * Host waits made while the most recent suspend teardown ran: per drained context one
  * device-idle drain plus one device-idle wait at context destruction, plus waits for work
  * still in flight (stream drains, replay-idle waits, host copies of device-only buffers).
  */
 long vulkanGetLastSuspendHostWaitCount();

 /** The teardown-attributed part of {@link #vulkanGetLastSuspendHostWaitCount()}. */
 long vulkanGetLastSuspendTeardownHostWaitCount();

 /** Device contexts (existing, not lost) the most recent suspend teardown drained. */
 long vulkanGetLastSuspendDrainedContextCount();

 /** DataBuffers the most recent suspend teardown copied device-to-host. */
 long vulkanGetLastSuspendHostSyncedCount();

 /**
  * Generation (allocation identity) of the live or suspend-invalidated Vulkan pool
  * allocation whose base is {@code pointer}; 0 when there is none.
  */
 long vulkanGetAllocationGeneration(Pointer pointer);

 /**
  * freeDevice of exactly ({@code pointer}, {@code generation}). Returns 1 when the free is
  * complete (retired, tombstone consumed, or a stale identity: a counted no-op that never
  * touches a later allocation at the same address); 0 with the native error set otherwise.
  */
 int vulkanFreeDeviceGeneration(Pointer pointer, long generation);

 /** Generation-checked Vulkan frees that were no-ops because their identity was stale. */
 long vulkanGetStaleGenerationFreeCount();

 /** Vulkan placements withheld because they overlapped a suspend-invalidated allocation. */
 long vulkanGetTombstoneCollisionCount();

 /** Withheld Vulkan placements not yet reclaimed. */
 long vulkanGetQuarantinedAllocationCount();

 /**
  * Return a Vulkan allocation's out-of-memory failover placement: 0 = the device's own
  * memory, 1 = host-resident (failover Step 2), 2 = pinned host (Step 3), or -1 when
  * deviceId does not own the pointer.
  */
 int vulkanGetAllocationFailoverPlacement(Pointer pointer, int deviceId);

 /**
  * Return the calling thread's last Vulkan device-allocation report: the cause of a failed
  * allocation, or the trigger and CHOSEN placement of one the failover policy or a
  * soft-limit/budget route placed. Empty after an ordinary allocation.
  */
 String vulkanGetLastAllocationError();

 /** Return whether a Vulkan device is unified-memory (UMA), or false for an invalid id. */
 boolean vulkanIsUnifiedMemoryDevice(int deviceId);

 /**
  * Return how many Vulkan eager descriptor passes the calling thread has run: one recorded
  * capture replayed per op call, whatever its input-chunk count.
  */
 long vulkanGetEagerReplayCount();

 /**
  * Return the storage-buffer bindings one Vulkan compute dispatch may carry on a device
  * (min of maxPerStageDescriptorStorageBuffers and maxDescriptorSetStorageBuffers), or -1.
  */
 int vulkanGetMaxStorageBuffersPerDispatch(int deviceId);

 boolean vulkanHasBufferDeviceAddress(int deviceId);

 boolean vulkanGetBufferAddressPreference();

 void vulkanSetBufferAddressPreference(boolean enabled);

 /**
  * Sampler target capability key of a Vulkan device (empty for an invalid or lost
  * device).
  */
 String vulkanTokenSamplerTargetKey(int deviceId);

 /**
  * Test surface for the Tier-1 SPIR-V artifact identity (INC-35b88cdc0bb9, INC-19b20cf1e8d7):
  * {@code "<key>;<contentDigest>"}, or empty with the NativeOps error set. {@code capabilityBits}: bit0 fp16,
  * 1 storage16, 2 fp64, 3 int64, 4 int8, 5 int16. Masks are 0..7, flavor 0 (SHADER) or 1 (KERNEL).
  */
 String vulkanSpirvArtifactIdentity(String mlirModule, int pushConstantBytes, int apiVersion, int capabilityBits,
         int denormPreserveMask, int signedZeroInfNanPreserveMask, int flavor);

 /** This runtime's Vulkan lowering ABI (LIBND4J_VULKAN_LOWERING_ABI). */
 String vulkanSpirvLoweringAbi();

 /**
  * Test surface: stores {@code words} under that identity through the real Tier-1 writer.
  * {@code loweringAbi} is the ABI recorded in .meta; it is required and non-empty, since the caller states which
  * lowering produced {@code words}, never this runtime.
  */
 boolean vulkanSpirvStoreArtifact(String directory, String mlirModule, int pushConstantBytes, int apiVersion,
         int capabilityBits, int denormPreserveMask, int signedZeroInfNanPreserveMask, int flavor,
         IntPointer words, int wordCount, String loweringAbi);

 /**
  * Test surface: the compatible-target loader for those runtime caps. Returns the words copied, -1 on a miss,
  * -2 (error set) on bad input or a too-small {@code wordCapacity}.
  */
 int vulkanSpirvLoadCompatibleArtifact(String directory, String mlirModule, int pushConstantBytes, int apiVersion,
         int capabilityBits, int denormPreserveMask, int signedZeroInfNanPreserveMask, int flavor,
         IntPointer wordsOut, int wordCapacity);

 /** Explicit-policy sampler transport. */
 Pointer vulkanCreateDecodeTokenSampler(BytePointer artifactDirectory, boolean compilationAllowed);
 void vulkanDeleteDecodeTokenSampler(Pointer sampler);
 /**
  * One session step (native ABI). {@code history} is an optional RAW
  * {@code sd::NDArray*} value (null = no history), never an {@link OpaqueNDArray}
  * wrapper: use the {@link OpaqueNDArray} overload, which resolves the wrapper.
  * {@code valueCount} must be exactly 10.
  */
 long vulkanDecodeTokenSamplerStep(Pointer sampler, OpaqueNDArray logits,
         Pointer history, DoublePointer values, int valueCount, LongPointer integers,
         int integerCount, long step);
 /**
  * One session step with an optional history array (null = no history). The
  * wrapper's address is the JavaCPP slot holding the {@code sd::NDArray*}, so it is
  * resolved to the array pointer the native {@code sd::Pointer} parameter expects.
  */
 default long vulkanDecodeTokenSamplerStep(Pointer sampler, OpaqueNDArray logits,
         OpaqueNDArray history, DoublePointer values, int valueCount, LongPointer integers,
         int integerCount, long step) {
     return vulkanDecodeTokenSamplerStep(sampler, logits, OpaqueNDArray.rawNDArrayPointer(history),
             values, valueCount, integers, integerCount, step);
 }
 /**
  * Native ABI: {@code history} and {@code mask} are optional RAW {@code sd::NDArray*}
  * values (null = absent), never {@link OpaqueNDArray} wrappers: use the
  * {@link OpaqueNDArray} overload, which resolves the wrappers.
  */
 boolean vulkanExecuteTokenSamplerStage(int stage, OpaqueNDArray logits,
         Pointer history, Pointer mask, OpaqueNDArray output,
         DoublePointer tArgs, int numTArgs, LongPointer iArgs, int numIArgs,
         BytePointer artifactDirectory, boolean compilationAllowed);
 /** Optional {@code history} / {@code mask} arrays (null = absent), resolved to raw array pointers. */
 default boolean vulkanExecuteTokenSamplerStage(int stage, OpaqueNDArray logits,
         OpaqueNDArray history, OpaqueNDArray mask, OpaqueNDArray output,
         DoublePointer tArgs, int numTArgs, LongPointer iArgs, int numIArgs,
         BytePointer artifactDirectory, boolean compilationAllowed) {
     return vulkanExecuteTokenSamplerStage(stage, logits, OpaqueNDArray.rawNDArrayPointer(history),
             OpaqueNDArray.rawNDArrayPointer(mask), output, tArgs, numTArgs, iArgs, numIArgs,
             artifactDirectory, compilationAllowed);
 }
}
