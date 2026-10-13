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

package org.nd4j.linalg.api.memory.abstracts;

import lombok.Getter;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

/**
 * Java wrapper for the C++ MultiBackendWorkspace.
 *
 * <p>Provides multi-device workspace management with coherence tracking
 * and cross-device transfers. Delegates to C++ via NativeOps.</p>
 *
 * <p>This class implements {@link AutoCloseable} for proper cleanup.
 * Use try-with-resources or explicit {@link #close()} to free native memory.</p>
 *
 * <h2>Device Types:</h2>
 * <ul>
 *   <li>0 = CPU</li>
 *   <li>1 = CUDA GPU</li>
 *   <li>2 = ROCm GPU</li>
 *   <li>3 = TPU</li>
 *   <li>4 = Vulkan GPU</li>
 * </ul>
 *
 * <h2>Coherence States:</h2>
 * <ul>
 *   <li>0 = INVALID (stale/not present)</li>
 *   <li>1 = SHARED (valid, shared with other devices)</li>
 *   <li>2 = EXCLUSIVE (valid, only copy)</li>
 *   <li>3 = MODIFIED (modified, only valid copy)</li>
 * </ul>
 */
public class NativeMultiBackendWorkspace implements AutoCloseable {

    public static final int DEVICE_TYPE_CPU = 0;
    public static final int DEVICE_TYPE_CUDA = 1;
    public static final int DEVICE_TYPE_ROCM = 2;
    public static final int DEVICE_TYPE_TPU = 3;
    public static final int DEVICE_TYPE_VULKAN = 4;

    public static final int COHERENCE_INVALID = 0;
    public static final int COHERENCE_SHARED = 1;
    public static final int COHERENCE_EXCLUSIVE = 2;
    public static final int COHERENCE_MODIFIED = 3;

    @Getter
    private Pointer nativeHandle;
    private final NativeOps nativeOps;
    private volatile boolean closed = false;

    /**
     * Create a multi-backend workspace.
     *
     * @param initialSize        initial allocation size in bytes
     * @param primaryDeviceType  native workspace device type (see {@code DEVICE_TYPE_*} constants)
     * @param primaryDeviceIndex device index within the selected backend
     */
    public NativeMultiBackendWorkspace(long initialSize, int primaryDeviceType, int primaryDeviceIndex) {
        this(initialSize, primaryDeviceType, primaryDeviceIndex, Nd4j.getNativeOps());
    }

    /**
     * Create a multi-backend workspace owned by an exact native backend.
     *
     * <p>The supplied {@link NativeOps} instance is retained for every operation on the
     * resulting handle, including destruction. This is required when several native
     * backends are loaded in one JVM: a handle must never cross its creating ABI.</p>
     *
     * @param initialSize        initial allocation size in bytes
     * @param primaryDeviceType  native workspace device type
     * @param primaryDeviceIndex device index within the selected backend
     * @param nativeOps          exact backend that owns the native handle
     */
    public NativeMultiBackendWorkspace(long initialSize, int primaryDeviceType,
                                       int primaryDeviceIndex, NativeOps nativeOps) {
        if (nativeOps == null) {
            throw new IllegalArgumentException("NativeOps owner cannot be null");
        }
        this.nativeOps = nativeOps;
        this.nativeHandle = nativeOps.createNativeMultiBackendWorkspace(
                initialSize, primaryDeviceType, primaryDeviceIndex);
        if (nativeHandle == null || nativeHandle.isNull()) {
            throw new IllegalStateException("Failed to create native multi-backend workspace");
        }
    }

    /**
     * Create a multi-backend workspace with full configuration, including
     * {@code crossDeviceMirroring}: when true, allocating on one device keeps every other
     * device that already holds a valid copy SHARED instead of invalidating it; when false
     * (the default used by the other constructors), a new allocation claims its device
     * EXCLUSIVE and invalidates the rest.
     *
     * @param initialSize          initial allocation size in bytes
     * @param maxSize              maximum allocation size in bytes across all devices
     * @param crossDeviceMirroring whether allocations keep other valid copies SHARED instead
     *                             of invalidating them
     * @param asyncTransfers       whether cross-device transfers may run asynchronously
     * @param primaryDeviceType    native workspace device type (see {@code DEVICE_TYPE_*})
     * @param primaryDeviceIndex   device index within the selected backend
     * @param id                   optional workspace identifier, may be {@code null}
     */
    public NativeMultiBackendWorkspace(long initialSize, long maxSize, boolean crossDeviceMirroring,
                                       boolean asyncTransfers, int primaryDeviceType, int primaryDeviceIndex,
                                       String id) {
        this(initialSize, maxSize, crossDeviceMirroring, asyncTransfers, primaryDeviceType, primaryDeviceIndex,
                id, Nd4j.getNativeOps());
    }

    /**
     * Create a multi-backend workspace with full configuration, owned by an exact native
     * backend. See {@link #NativeMultiBackendWorkspace(long, long, boolean, boolean, int, int, String)}.
     *
     * @param nativeOps exact backend that owns the native handle
     */
    public NativeMultiBackendWorkspace(long initialSize, long maxSize, boolean crossDeviceMirroring,
                                       boolean asyncTransfers, int primaryDeviceType, int primaryDeviceIndex,
                                       String id, NativeOps nativeOps) {
        if (nativeOps == null) {
            throw new IllegalArgumentException("NativeOps owner cannot be null");
        }
        this.nativeOps = nativeOps;
        this.nativeHandle = nativeOps.createNativeMultiBackendWorkspaceWithConfig(
                initialSize, maxSize, crossDeviceMirroring, asyncTransfers,
                primaryDeviceType, primaryDeviceIndex, id);
        if (nativeHandle == null || nativeHandle.isNull()) {
            throw new IllegalStateException("Failed to create native multi-backend workspace");
        }
    }

    /**
     * Allocate bytes from the primary device workspace.
     */
    public Pointer allocateBytes(long numBytes) {
        checkNotClosed();
        return nativeOps.nativeMbwAllocateBytes(nativeHandle, numBytes);
    }

    /**
     * Enter workspace scope. Resets offsets for fresh allocation cycle.
     */
    public void scopeIn() {
        checkNotClosed();
        nativeOps.nativeMbwScopeIn(nativeHandle);
    }

    /**
     * Exit workspace scope. Resets offsets, making memory reusable.
     */
    public void scopeOut() {
        checkNotClosed();
        nativeOps.nativeMbwScopeOut(nativeHandle);
    }

    /**
     * Transfer data from source device to target device.
     */
    public void transferTo(int srcDeviceType, int srcDeviceIndex,
                           int dstDeviceType, int dstDeviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwTransferTo(nativeHandle, srcDeviceType, srcDeviceIndex,
                dstDeviceType, dstDeviceIndex);
    }

    /**
     * Get coherence state for a device.
     *
     * @return coherence state (0=INVALID, 1=SHARED, 2=EXCLUSIVE, 3=MODIFIED)
     */
    public int getCoherenceState(int deviceType, int deviceIndex) {
        checkNotClosed();
        return nativeOps.nativeMbwGetCoherenceState(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Set coherence state for a device directly. Callers are expected to only claim SHARED,
     * EXCLUSIVE or MODIFIED for a device that actually holds an allocation (see
     * {@link #hasDeviceAllocation}); marking a device INVALID is always safe, including for a
     * device with no allocation (a no-op).
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwSetCoherenceState}.
     */
    public void setCoherenceState(int deviceType, int deviceIndex, int state) {
        checkNotClosed();
        nativeOps.nativeMbwSetCoherenceState(nativeHandle, deviceType, deviceIndex, state);
    }

    /**
     * Enable or disable crossDeviceMirroring after construction. Takes effect on the next
     * allocation; it does not retroactively change the coherence state of copies that already
     * exist.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwSetCrossDeviceMirroring}.
     */
    public void setCrossDeviceMirroring(boolean enabled) {
        checkNotClosed();
        nativeOps.nativeMbwSetCrossDeviceMirroring(nativeHandle, enabled);
    }

    /**
     * Get total allocated size across all devices.
     */
    public long getTotalAllocatedSize() {
        checkNotClosed();
        return nativeOps.nativeMbwGetTotalAllocatedSize(nativeHandle);
    }

    /**
     * Allocate bytes on a specific device.
     *
     * @param numBytes   bytes to allocate
     * @param deviceType device type (see {@code DEVICE_TYPE_*} constants)
     * @param deviceIndex device index
     * @return pointer to allocated memory
     */
    public Pointer allocateBytesOnDevice(long numBytes, int deviceType, int deviceIndex) {
        checkNotClosed();
        return nativeOps.nativeMbwAllocateBytesOnDevice(nativeHandle, numBytes, deviceType, deviceIndex);
    }

    /**
     * Synchronize a specific device through its native backend.
     */
    public void syncDevice(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwSyncDevice(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Synchronize all devices.
     */
    public void syncAllDevices() {
        checkNotClosed();
        nativeOps.nativeMbwSyncAllDevices(nativeHandle);
    }

    /**
     * Get allocated size on a specific device.
     */
    public long getAllocatedSizeOnDevice(int deviceType, int deviceIndex) {
        checkNotClosed();
        return nativeOps.nativeMbwGetAllocatedSizeOnDevice(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Get current offset on primary device.
     */
    public long getCurrentOffset() {
        checkNotClosed();
        return nativeOps.nativeMbwGetCurrentOffset(nativeHandle);
    }

    /**
     * Get current offset on a specific device.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwGetCurrentOffsetOnDevice}.
     */
    public long getCurrentOffsetOnDevice(int deviceType, int deviceIndex) {
        checkNotClosed();
        return nativeOps.nativeMbwGetCurrentOffsetOnDevice(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Release the allocation on a specific device (freeing its region entirely, not merely
     * invalidating it). The primary device's allocation must not be released this way; destroy the
     * whole workspace instead.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwReleaseOnDevice}.
     */
    public void releaseOnDevice(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwReleaseOnDevice(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Get the number of devices that currently hold an allocation.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwGetActiveDeviceCount}.
     */
    public int getActiveDeviceCount() {
        checkNotClosed();
        return nativeOps.nativeMbwGetActiveDeviceCount(nativeHandle);
    }

    /**
     * Check whether a specific device currently holds an allocation.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwHasDeviceAllocation}.
     */
    public boolean hasDeviceAllocation(int deviceType, int deviceIndex) {
        checkNotClosed();
        return nativeOps.nativeMbwHasDeviceAllocation(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Make the data valid on a device, transferring from the newest valid device when needed.
     */
    public void ensureValidOn(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwEnsureValidOn(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Make the data valid ahead of use on a device: a no-op if the device already holds a
     * valid copy, otherwise mirrors the newest valid copy onto it (the same restore that
     * {@link #ensureValidOn} performs). This is the "prefetch" entry point: warm a device
     * before switching to it without naming ensureValidOn's restore-from-loss contract
     * explicitly.
     */
    public void prefetchTo(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwEnsureValidOn(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Test-only fault injection: make the next cross-device transfer on this workspace fail
     * after the target is marked INVALID and before any byte moves, leaving the target
     * INVALID and the source untouched. Consumed by the first transfer attempt that follows.
     * CPU is single-device and never reaches the check, so this is a documented no-op there.
     */
    public void setFailNextTransfer(boolean fail) {
        checkNotClosed();
        nativeOps.nativeMbwSetFailNextTransfer(nativeHandle, fail);
    }

    /**
     * Make sure a device has a workspace of at least minSize bytes. An empty region grows; a region
     * that holds allocations keeps its storage, since reallocation does not copy. A new workspace
     * holds no data: it is INVALID while another device holds a valid copy, and EXCLUSIVE otherwise.
     */
    public void ensureWorkspaceOnDevice(int deviceType, int deviceIndex, long minSize) {
        checkNotClosed();
        nativeOps.nativeMbwEnsureWorkspaceOnDevice(nativeHandle, deviceType, deviceIndex, minSize);
    }

    /**
     * Record a write to a device's copy: it becomes the newest copy and every other device's copy
     * becomes stale. A device with no allocations is left alone.
     */
    public void markModified(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwMarkModified(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Mark a device's copy stale.
     */
    public void invalidateDevice(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwInvalidateDevice(nativeHandle, deviceType, deviceIndex);
    }

    /**
     * Invalidate every device's copy except the one given.
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwInvalidateAllExcept}.
     */
    public void invalidateAllExcept(int deviceType, int deviceIndex) {
        checkNotClosed();
        nativeOps.nativeMbwInvalidateAllExcept(nativeHandle, deviceType, deviceIndex);
    }

    private void checkNotClosed() {
        if (closed) {
            throw new IllegalStateException("NativeMultiBackendWorkspace has been closed");
        }
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        if (nativeHandle != null && !nativeHandle.isNull()) {
            nativeOps.destroyNativeMultiBackendWorkspace(nativeHandle);
            nativeHandle = null;
        }
        closed = true;
    }
}
