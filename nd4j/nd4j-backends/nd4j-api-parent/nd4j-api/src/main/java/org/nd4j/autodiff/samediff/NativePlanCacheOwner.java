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

package org.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.memory.Deallocatable;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Phantom-reachability owner of one SameDiff's native plan cache.
 *
 * <p>The native plan cache owns every compiled DSP plan of its SameDiff together with
 * the plans' device resources (per-plan cuBLAS workspace, CUDA graphs, intermediates).
 * {@link SameDiff#close()} frees it explicitly. A SameDiff that is dropped without
 * {@code close()} used to leak the cache and everything in it for the life of the
 * process. This object is referenced only by its SameDiff, so it becomes unreachable
 * exactly when the SameDiff does; the {@link DeallocatorService} then runs
 * {@link NativeOps#releaseOrphanedNativePlanCache(Pointer)}, which tears the plans down
 * through the same path as an explicit close.</p>
 *
 * <p>Every executor holding a lease on the cache reaches the SameDiff strongly, so when
 * this owner is collected no live borrower of the cache remains.</p>
 */
@Slf4j
final class NativePlanCacheOwner implements Deallocatable {
    /** Owners whose cache was neither freed explicitly nor released by the deallocator. */
    private static final AtomicInteger ARMED = new AtomicInteger();

    private final long uniqueId;
    private final int targetDevice;
    private final CacheDeallocator deallocator;

    NativePlanCacheOwner(Pointer cache, NativeOps nativeOps, DeallocatorService service, int targetDevice) {
        this.uniqueId = service.nextValue();
        this.targetDevice = targetDevice;
        this.deallocator = new CacheDeallocator(cache, nativeOps);
        // Armed before registration: a registered reference may be processed at any time.
        ARMED.incrementAndGet();
        if (service.pickObject(this) < 0) {
            // Pointer GC disabled (noPointerGc): only an explicit close() frees the cache.
            deallocator.disarm();
        }
    }

    /**
     * Called after the cache was freed explicitly; the deallocator must not touch it again.
     */
    void disarm() {
        deallocator.disarm();
    }

    /**
     * Cold-path reclamation, run before a SameDiff creates its native plan cache.
     *
     * <p>Device memory held by the plans of dropped SameDiffs is invisible to the Java heap,
     * so heap-driven GC may never run while the device fills up (one cuBLAS workspace per
     * plan, {@code dspCublasWorkspaceMb} each). When other plan caches are still armed and
     * the device has less than {@code RESERVE_WORKSPACES} workspaces free, collect and
     * release the unreachable ones now, before the new cache's first workspace allocation
     * fails. Runs once per cache creation, never on the execute path, and issues no device
     * synchronization.</p>
     */
    static void reclaimUnreachableUnderDevicePressure(NativeOps nativeOps, DeallocatorService service,
                                                      int deviceId) {
        if (ARMED.get() == 0) return;
        long workspaceBytes = (long) Nd4j.getEnvironment().dspCublasWorkspaceMb() * 1024L * 1024L;
        if (workspaceBytes <= 0) return;
        long free = nativeOps.getDeviceFreeMemory(deviceId);
        if (free < 0 || free >= RESERVE_WORKSPACES * workspaceBytes) return;
        int armedBefore = ARMED.get();
        Nd4j.getMemoryManager().invokeGc();
        int flushed = service.flushCollectedReferences();
        if (log.isDebugEnabled()) {
            log.debug("Device {} had {} bytes free (< {} workspaces of {} bytes): reclaimed {} collected "
                            + "references, armed plan caches {} -> {}",
                    deviceId, free, RESERVE_WORKSPACES, workspaceBytes, flushed, armedBefore, ARMED.get());
        }
    }

    /** Free-memory floor, in configured cuBLAS workspaces, below which reclamation runs. */
    private static final int RESERVE_WORKSPACES = 4;

    @Override
    public long getUniqueId() {
        return uniqueId;
    }

    @Override
    public Deallocator deallocator() {
        return deallocator;
    }

    @Override
    public int targetDevice() {
        return targetDevice;
    }

    /** Cleanup action retained by the phantom reference; it never references the owner or SameDiff. */
    private static final class CacheDeallocator implements Deallocator {
        private final Pointer cache;
        private final NativeOps nativeOps;
        private final AtomicBoolean done = new AtomicBoolean(false);

        private CacheDeallocator(Pointer cache, NativeOps nativeOps) {
            // Detached copy of the address: no Java path back to the SameDiff's Pointer field.
            this.cache = new Pointer(cache);
            this.nativeOps = nativeOps;
        }

        private void disarm() {
            if (done.compareAndSet(false, true)) ARMED.decrementAndGet();
        }

        @Override
        public void deallocate() {
            // Single attempt: a failed teardown is not retried on a half-released cache.
            if (!done.compareAndSet(false, true)) return;
            ARMED.decrementAndGet();
            try {
                nativeOps.releaseOrphanedNativePlanCache(cache);
            } catch (UnsupportedOperationException notBound) {
                // Backend bindings generated before this entry point existed.
                log.debug("releaseOrphanedNativePlanCache is not bound in this backend: {}",
                        notBound.getMessage());
                return;
            }
            if (nativeOps.lastErrorCode() != 0) {
                log.warn("Releasing the native plan cache of an unreachable SameDiff failed: {}",
                        nativeOps.lastErrorMessage());
            }
        }

        @Override
        public boolean isConstant() {
            return false;
        }
    }
}
