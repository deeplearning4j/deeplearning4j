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

package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * AutoCloseable scope for deterministic, small-allocation multi-GPU memory-pressure testing
 * across both CUDA and Vulkan backends.
 *
 * <p>Captures the calling thread's device affinity, per-device native {@code MemoryCounter}
 * limits ({@link Environment#setDeviceLimit(int, long)}), {@link DeviceMemoryManager} caps and
 * simulation state, pinned-host fallback limit, soft-limit threshold, and failover exclusions,
 * and restores every modified knob in {@link #close()}.</p>
 */
public final class SimulatedMultiGpuMemoryScope implements AutoCloseable {

    private final NativeOps nativeOps;
    private final Environment env;
    private final AffinityManager affinity;
    private final DeviceMemoryManager memoryManager;

    private final int originalDevice;
    private final long originalPinnedLimit;
    private final int originalSoftLimit;
    private final Map<Integer, Long> originalDeviceLimits = new LinkedHashMap<>();
    private final Map<DeviceDescriptor, Long> originalManagerCaps = new LinkedHashMap<>();
    private final List<Integer> addedExclusions = new ArrayList<>();
    private boolean modifiedMaxDeviceMemory = false;
    private boolean modifiedPinnedLimit = false;
    private boolean modifiedSoftLimit = false;
    private boolean modifiedJavaSimulation = false;
    private boolean closed = false;

    private SimulatedMultiGpuMemoryScope() {
        this.nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        this.env = Nd4j.getEnvironment();
        this.affinity = Nd4j.getAffinityManager();
        this.memoryManager = DeviceMemoryManager.getInstance();
        this.originalDevice = affinity.getDeviceForCurrentThread();
        this.originalPinnedLimit = safeGetPinnedHostLimit();
        this.originalSoftLimit = safeGetSoftLimitPercent();
    }

    /** Capture current memory-simulation and cap state so {@link #close()} restores it cleanly. */
    public static SimulatedMultiGpuMemoryScope capture() {
        return new SimulatedMultiGpuMemoryScope();
    }

    /**
     * Set an absolute native per-device cap via {@link Environment#setDeviceLimit(int, long)}
     * (and mirror it on {@link DeviceMemoryManager} when registered). Pass {@code 0} for unlimited.
     */
    public SimulatedMultiGpuMemoryScope capDevice(int deviceId, long maxBytes) {
        originalDeviceLimits.computeIfAbsent(deviceId, env::getDeviceLimit);
        env.setDeviceLimit(deviceId, maxBytes);
        DeviceDescriptor desc = memoryManager.getRegisteredDevice(deviceId);
        if (desc != null) {
            originalManagerCaps.computeIfAbsent(desc, memoryManager::getMemoryCap);
            memoryManager.setMemoryCap(desc, maxBytes);
        }
        return this;
    }

    /**
     * Cap {@code deviceId} to its current live native {@code MemoryCounter} usage plus
     * {@code headroomBytes}, so tests can trigger exact MB-scale overflow regardless of
     * whatever baseline buffers already live on the GPU.
     */
    public SimulatedMultiGpuMemoryScope capDeviceHeadroom(int deviceId, long headroomBytes) {
        long currentAllocated = Math.max(0L, env.getDeviceCounter(deviceId));
        long targetLimit = Math.max(1L, currentAllocated + Math.max(0L, headroomBytes));
        return capDevice(deviceId, targetLimit);
    }

    /** Set the per-process device pool budget ({@code -1} restores unbounded default). */
    public SimulatedMultiGpuMemoryScope setMaxDeviceMemory(long budgetBytes) {
        modifiedMaxDeviceMemory = true;
        env.setMaxDeviceMemory(budgetBytes);
        return this;
    }

    /** Set the Step-3 pinned-host failover limit in bytes ({@code 0} = unlimited). */
    public SimulatedMultiGpuMemoryScope setPinnedHostLimit(long maxBytes) {
        modifiedPinnedLimit = true;
        nativeOps.setPinnedHostBytesLimit(maxBytes);
        return this;
    }

    /** Cap Step-3 pinned-host fallback to current pinned usage plus {@code headroomBytes}. */
    public SimulatedMultiGpuMemoryScope capPinnedHostHeadroom(long headroomBytes) {
        long currentPinned = Math.max(0L, nativeOps.getPinnedHostBytesUsed());
        return setPinnedHostLimit(Math.max(1L, currentPinned + Math.max(0L, headroomBytes)));
    }

    /** Set the pool proactive soft-limit percentage ({@code 0} = disabled). */
    public SimulatedMultiGpuMemoryScope setSoftLimitPercent(int percent) {
        modifiedSoftLimit = true;
        nativeOps.setMemoryPoolSoftLimitPercent(percent);
        return this;
    }

    /** Exclude a device from failover Step 2 for the duration of this scope. */
    public SimulatedMultiGpuMemoryScope excludeFromFailover(int deviceId) {
        if (!nativeOps.isDeviceExcludedFromFailover(deviceId)) {
            nativeOps.addExcludedFailoverDevice(deviceId);
            addedExclusions.add(deviceId);
        }
        return this;
    }

    /** Configure Java-level {@link DeviceMemoryManager} simulated free memory. */
    public SimulatedMultiGpuMemoryScope simulateFreeMemory(int deviceId, long freeBytes) {
        modifiedJavaSimulation = true;
        memoryManager.setMemorySimulationEnabled(true);
        memoryManager.setSimulatedFreeMemory(deviceId, freeBytes);
        return this;
    }

    /** Switch the calling thread to {@code deviceId} (restored automatically on close). */
    public SimulatedMultiGpuMemoryScope selectDevice(int deviceId) {
        affinity.setDeviceForCurrentThread(deviceId);
        return this;
    }

    public long currentDeviceCounter(int deviceId) {
        return Math.max(0L, env.getDeviceCounter(deviceId));
    }

    public long currentPinnedHostUsed() {
        return Math.max(0L, nativeOps.getPinnedHostBytesUsed());
    }

    private long safeGetPinnedHostLimit() {
        try {
            return nativeOps.getPinnedHostBytesLimit();
        } catch (Exception ignored) {
            return 0L;
        }
    }

    private int safeGetSoftLimitPercent() {
        try {
            return nativeOps.getMemoryPoolSoftLimitPercent();
        } catch (Exception ignored) {
            return 0;
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        if (modifiedJavaSimulation) {
            memoryManager.clearAllMemorySimulation();
        }
        for (Map.Entry<DeviceDescriptor, Long> entry : originalManagerCaps.entrySet()) {
            memoryManager.setMemoryCap(entry.getKey(), entry.getValue());
        }
        for (Map.Entry<Integer, Long> entry : originalDeviceLimits.entrySet()) {
            env.setDeviceLimit(entry.getKey(), entry.getValue());
        }
        if (modifiedMaxDeviceMemory) {
            env.setMaxDeviceMemory(-1L);
        }
        if (modifiedPinnedLimit) {
            nativeOps.setPinnedHostBytesLimit(originalPinnedLimit);
        }
        if (modifiedSoftLimit) {
            nativeOps.setMemoryPoolSoftLimitPercent(originalSoftLimit);
        }
        for (int deviceId : addedExclusions) {
            nativeOps.removeExcludedFailoverDevice(deviceId);
        }
        if (originalDevice >= 0 && affinity.getDeviceForCurrentThread() != originalDevice) {
            affinity.setDeviceForCurrentThread(originalDevice);
        }
        nativeOps.clearLastError();
    }
}
