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
package org.nd4j.linalg.factory;

import lombok.Builder;
import lombok.Value;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.NativePlanCacheRegistry;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeBufferOwner;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.ArrayList;
import java.util.List;

/**
 * Backend suspend/resume and device-loss handling (Android onPause/onResume, surface loss,
 * VK_ERROR_DEVICE_LOST recovery). Currently implemented by the Vulkan backend.
 *
 * <h3>Contract</h3>
 * <ul>
 *   <li>{@link #suspend()} first drops every compiled DSP plan of every live SameDiff
 *   ({@link NativePlanCacheRegistry#clearAll()}: sessions closed, native plan caches cleared),
 *   then calls the native suspend, which drains every queue, copies the contents of every
 *   array whose only valid copy is device-resident to host memory, releases the
 *   device-resident caches, invalidates every replay handle and destroys every device
 *   context. Arrays stay valid: their host copy is authoritative and is uploaded again on
 *   next device use. Device pointers taken before the suspend (workspaces, raw
 *   {@code specialBuffer()} addresses) are invalid afterwards; workspaces must be
 *   re-created. Suspend requires quiescence: no other thread may execute on the backend
 *   while it runs. A failed suspend throws and leaves the backend usable.</li>
 *   <li>While suspended no device context exists; device work fails with a clear
 *   "backend is suspended" error until {@link #resume()}.</li>
 *   <li>{@link #resume()} leaves the suspended state; contexts re-initialize lazily on next
 *   use and plans recompile on the next execution.</li>
 *   <li>After a device loss (real or {@link #injectDeviceLost(int)}), every later device
 *   operation on that device fails with an exception naming VK_ERROR_DEVICE_LOST. Only an
 *   explicit {@link #resume()} recovers: it runs the suspend teardown and then resumes.
 *   Arrays whose only valid copy was on the lost device are reported as LOST (every later
 *   read or device use throws "DataBuffer contents were lost"), never silently zeroed;
 *   arrays with a valid host copy survive. {@link Stats#getLostDataBuffers()} counts the
 *   live lost buffers.</li>
 *   <li>Failure contract (matches the CUDA backend: native code records the error, Java
 *   throws an exception carrying the native message). On a healthy backend a plan cache
 *   that cannot be cleared aborts {@link #suspend()} before anything native is torn down.
 *   On a lost device the teardown cannot be skipped, so {@link #suspend()} and
 *   {@link #resume()} run every step they can (plan-cache clearing, then the native
 *   teardown/resume) and afterwards throw one {@link IllegalStateException} that lists every
 *   failure: its message carries each failure's text (a buffer still pinned by a plan is
 *   named by the native error, with the plans pinning it), the first failure is the cause
 *   and the others are suppressed. A recovery never reports success while a failure is
 *   outstanding.</li>
 *   <li>Allocation identity: memory-pool frees are keyed by address plus the allocation's
 *   generation, so a free issued by the stale owner of an allocation invalidated by a
 *   suspend can never release a newer allocation that reuses its address
 *   ({@link Stats#getStaleGenerationFrees()} counts such ignored frees).</li>
 * </ul>
 */
@Slf4j
public final class DeviceLifecycle {

    private static final Object LOCK = new Object();

    private final VulkanNativeOps nativeOps;
    private final NativeBufferOwner owner;

    private DeviceLifecycle(VulkanNativeOps nativeOps, NativeBufferOwner owner) {
        this.nativeOps = nativeOps;
        this.owner = owner;
    }

    /** Whether the Vulkan backend is loaded in this process. */
    public static boolean isVulkanAvailable() {
        return MultiBackendNativeOpsHolder.getInstance().isBackendAvailable(DeviceType.VULKAN_GPU);
    }

    /**
     * Lifecycle control for the Vulkan backend.
     *
     * @throws IllegalStateException if the Vulkan backend is not loaded
     */
    public static DeviceLifecycle vulkan() {
        MultiBackendNativeOpsHolder holder = MultiBackendNativeOpsHolder.getInstance();
        VulkanNativeOps ops = VulkanNativeOps.of(holder.getOpsForDeviceType(DeviceType.VULKAN_GPU));
        return new DeviceLifecycle(ops, holder.getOwnerForDeviceType(DeviceType.VULKAN_GPU));
    }

    /**
     * Lifecycle control bound to an exact Vulkan NativeOps instance.
     *
     * @throws IllegalArgumentException if {@code nativeOps} is not the Vulkan binding
     */
    public static DeviceLifecycle forNativeOps(NativeOps nativeOps) {
        VulkanNativeOps vulkanOps = VulkanNativeOps.of(nativeOps);
        NativeBufferOwner owner = MultiBackendNativeOpsHolder.getInstance().getOwnerForNativeOps(vulkanOps);
        return new DeviceLifecycle(vulkanOps, owner);
    }

    /**
     * Suspend the backend. Idempotent.
     *
     * @throws IllegalStateException on a healthy backend: a plan cache could not be cleared
     *                               or the native suspend failed (the backend stays usable).
     *                               After a device loss: the teardown ran as far as it could
     *                               and at least one step failed; the message lists every
     *                               failure (see the class failure contract)
     */
    public void suspend() {
        synchronized (LOCK) {
            if (nativeOps.vulkanIsSuspended()) return;
            boolean lost = anyDeviceLost();
            if (!lost) {
                // Queued Java-side work first; the native suspend drains every device queue.
                owner.commit();
            }
            List<RuntimeException> failures = new ArrayList<>();
            int clearedOwners = 0;
            try {
                clearedOwners = NativePlanCacheRegistry.clearAll();
            } catch (RuntimeException e) {
                // Healthy backend: abort before anything native is torn down.
                if (!lost) throw e;
                failures.add(e);
            }
            nativeOps.clearLastError();
            int status = nativeOps.vulkanSuspend();
            if (status != 0) {
                IllegalStateException nativeFailure = new IllegalStateException(
                        "Backend suspend failed (status " + status + "): " + nativeError());
                if (failures.isEmpty()) throw nativeFailure;
                failures.add(nativeFailure);
            }
            throwIfFailed("Backend suspend after a device loss", failures);
            log.debug("Backend suspended after clearing {} SameDiff plan cache(s)", clearedOwners);
        }
    }

    /**
     * Resume the backend. After a device loss this is the recovery path: the backend is torn
     * down (as by {@link #suspend()}) and then resumed. A no-op when neither suspended nor lost.
     *
     * <p>Recovery runs every step it can: a plan cache that cannot be cleared does not stop
     * the native teardown and resume. Any failure is then rethrown, aggregated, after the
     * recovery: resume never returns normally while a failure is outstanding.</p>
     *
     * @throws IllegalStateException if the recovery teardown or the native resume failed;
     *                               the message lists every failure, the first is the cause
     *                               and the others are suppressed
     */
    public void resume() {
        synchronized (LOCK) {
            List<RuntimeException> failures = new ArrayList<>();
            if (!nativeOps.vulkanIsSuspended() && anyDeviceLost()) {
                // The recovery teardown releases every plan that pins device memory. A plan
                // that cannot be released here is reported by the native teardown (which
                // names every buffer it still pins) and by the aggregated failure below.
                try {
                    NativePlanCacheRegistry.clearAll();
                } catch (RuntimeException e) {
                    failures.add(e);
                }
            }
            nativeOps.clearLastError();
            int status = nativeOps.vulkanResume();
            if (status != 0) {
                failures.add(new IllegalStateException(
                        "Backend resume failed (status " + status + "): " + nativeError()));
            }
            throwIfFailed("Backend resume", failures);
        }
    }

    /** Whether the backend is suspended. */
    public boolean isSuspended() {
        return nativeOps.vulkanIsSuspended();
    }

    /** Whether {@code deviceId}'s live context reported a device loss. */
    public boolean isDeviceLost(int deviceId) {
        return nativeOps.vulkanIsDeviceLost(deviceId);
    }

    /** Whether any device of this backend reported a device loss. */
    public boolean anyDeviceLost() {
        int devices = deviceCount();
        for (int device = 0; device < devices; device++) {
            if (nativeOps.vulkanIsDeviceLost(device)) return true;
        }
        return false;
    }

    /** Number of devices of this backend. */
    public int deviceCount() {
        return owner.deviceCount();
    }

    /**
     * Test hook: mark {@code deviceId} lost exactly as a VK_ERROR_DEVICE_LOST result would
     * (creating its context if needed).
     *
     * @throws IllegalStateException if the backend is suspended or the device is invalid
     */
    public void injectDeviceLost(int deviceId) {
        synchronized (LOCK) {
            int status = nativeOps.vulkanInjectDeviceLost(deviceId);
            if (status != 0) {
                throw new IllegalStateException("Injecting a device loss on device " + deviceId
                        + " failed (status " + status + "): " + nativeError());
            }
        }
    }

    /** Snapshot of the lifecycle and allocation counters. */
    public Stats stats() {
        return Stats.builder()
                .contextGeneration(nativeOps.vulkanGetContextGeneration())
                .liveAllocations(nativeOps.vulkanGetLiveAllocationCount())
                .invalidatedAllocations(nativeOps.vulkanGetInvalidatedAllocationCount())
                .lostDataBuffers(nativeOps.vulkanGetLostDataBufferCount())
                .liveReplayHandles(nativeOps.vulkanGetLiveReplayHandleCount())
                .planCacheOwners(NativePlanCacheRegistry.liveOwnerCount())
                .staleGenerationFrees(nativeOps.vulkanGetStaleGenerationFreeCount())
                .tombstoneCollisions(nativeOps.vulkanGetTombstoneCollisionCount())
                .quarantinedAllocations(nativeOps.vulkanGetQuarantinedAllocationCount())
                .build();
    }

    /**
     * Throws one exception listing every failure of a lifecycle operation that ran to the end:
     * the message carries each failure's text (including its causes' messages), the first
     * failure is the cause and the others are suppressed. Returns normally only when
     * {@code failures} is empty.
     */
    private static void throwIfFailed(String operation, List<RuntimeException> failures) {
        if (failures.isEmpty()) return;
        StringBuilder message = new StringBuilder(operation).append(" ran to completion with ")
                .append(failures.size()).append(" failure(s):");
        for (int i = 0; i < failures.size(); i++) {
            message.append("\n[").append(i + 1).append("] ");
            appendMessages(message, failures.get(i));
        }
        IllegalStateException aggregated = new IllegalStateException(message.toString(), failures.get(0));
        for (int i = 1; i < failures.size(); i++) {
            aggregated.addSuppressed(failures.get(i));
        }
        throw aggregated;
    }

    private static void appendMessages(StringBuilder out, Throwable failure) {
        Throwable current = failure;
        for (int depth = 0; current != null && depth < 8; depth++) {
            if (depth > 0) out.append(" <- caused by ");
            out.append(current.getClass().getSimpleName()).append(": ").append(current.getMessage());
            if (current.getCause() == current) break;
            current = current.getCause();
        }
    }

    private String nativeError() {
        String message = nativeOps.lastErrorMessage();
        return message == null || message.isEmpty() ? "<no native error message>" : message;
    }

    /** Lifecycle and allocation counters (see {@link #stats()}). */
    @Value
    @Builder
    public static class Stats {
        /** Device-context generation; every suspend bumps it. */
        long contextGeneration;
        /** Live memory-pool allocations across all devices. */
        long liveAllocations;
        /** Allocations invalidated by a suspend whose owners have not freed them yet. */
        long invalidatedAllocations;
        /** Live DataBuffers whose only valid copy was lost with a device. */
        long lostDataBuffers;
        /** Live replay handles (captured DSP plans). */
        int liveReplayHandles;
        /** Live SameDiff instances owning a native plan cache. */
        int planCacheOwners;
        /**
         * Frees ignored because their allocation identity (address plus generation) was older
         * than the allocation now at that address: a stale owner's free that could otherwise
         * have released a newer allocation reusing the address.
         */
        long staleGenerationFrees;
        /**
         * Pool placements that overlapped an outstanding invalidated allocation and were
         * quarantined instead of handed out (address reuse made impossible by construction).
         */
        long tombstoneCollisions;
        /** Quarantined placements currently held back until their tombstones are consumed. */
        long quarantinedAllocations;
    }
}
