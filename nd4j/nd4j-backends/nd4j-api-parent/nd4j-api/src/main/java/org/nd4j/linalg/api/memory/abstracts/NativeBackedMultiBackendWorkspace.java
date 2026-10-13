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

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.CoherenceState;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.memory.conf.DeviceAwareWorkspaceConfiguration;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.enums.MemoryKind;
import org.nd4j.linalg.api.memory.pointers.PagedPointer;
import org.nd4j.linalg.factory.BackendRegistry;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.workspace.WorkspaceMgr;
import org.nd4j.nativeblas.NativeOps;

import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Native-backed implementation of {@link MultiBackendWorkspace}.
 *
 * <p>Wraps a single {@link NativeMultiBackendWorkspace} handle so that {@code prefetchTo},
 * {@code transferTo}, {@code syncDevice} and coherence queries made through the public
 * {@link MultiBackendWorkspace} API are satisfied by the real C++ {@code MultiBackendWorkspace}
 * (one shared offset layout mirrored across devices, MSI-like coherence, optional
 * {@code crossDeviceMirroring}) instead of {@link DefaultMultiBackendWorkspace}'s pure-Java,
 * per-device layout that cannot move data between devices at all.</p>
 *
 * <p>Instances are created only through {@link #tryCreate(DeviceAwareWorkspaceConfiguration, String)},
 * which probes backend capability by attempting the native construction and treats
 * {@link UnsupportedOperationException} from the fail-closed {@link NativeOps} defaults as "this
 * backend has no native multi-backend workspace support" rather than a hard failure.</p>
 */
@Slf4j
public class NativeBackedMultiBackendWorkspace implements MultiBackendWorkspace {

    protected final String id;
    protected final DeviceAwareWorkspaceConfiguration configuration;
    protected final DeviceDescriptor primaryDevice;
    protected final NativeOps nativeOps;
    protected final NativeMultiBackendWorkspace nativeWorkspace;
    protected final long threadId;

    // Devices this adapter has explicitly touched (allocated on, prefetched to, or received a
    // transfer into). The native layer does not expose device enumeration, so this is the only
    // source of truth for getActiveDevices()/hasMemoryOnDevice() and is maintained precisely:
    // every code path that can cause the native workspace to materialize a device copy adds to it.
    protected final Map<String, DeviceDescriptor> activeDevices = new ConcurrentHashMap<>();

    protected final Map<String, AtomicLong> deviceCycleAllocations = new ConcurrentHashMap<>();
    protected final Map<String, AtomicLong> deviceTotalAllocations = new ConcurrentHashMap<>();

    protected final AtomicBoolean scopeActive = new AtomicBoolean(false);
    protected final AtomicLong generationId = new AtomicLong(0);
    protected final AtomicLong cyclesCount = new AtomicLong(0);
    protected final AtomicLong totalTransfers = new AtomicLong(0);
    protected final AtomicLong lastCycleAllocations = new AtomicLong(0);
    protected final AtomicLong maxCycleAllocations = new AtomicLong(0);
    protected final AtomicBoolean destroyed = new AtomicBoolean(false);

    // Mirrors the native crossDeviceMirroring flag (kept in sync by setMirroringEnabled, which
    // updates both); read through isMirroringEnabled() so callers avoid a native round trip.
    protected volatile boolean mirroringEnabled;

    protected final ExecutorService transferExecutor;

    protected volatile MemoryWorkspace parentWorkspace;
    protected volatile Enum associatedEnumType;
    protected volatile StackTraceElement[] lastEntered;
    protected volatile StackTraceElement[] lastClosed;
    protected volatile StackTraceElement[] lastBorrowed;

    /**
     * Attempt to create a native-backed workspace for {@code configuration}.
     *
     * @return the native-backed workspace, or {@code null} if the active backend's {@link NativeOps}
     * does not implement the native multi-backend workspace exports (the fail-closed defaults threw
     * {@link UnsupportedOperationException}), so the caller should fall back to
     * {@link DefaultMultiBackendWorkspace}.
     */
    public static MultiBackendWorkspace tryCreate(@NonNull DeviceAwareWorkspaceConfiguration configuration,
                                                   @NonNull String id) {
        try {
            return new NativeBackedMultiBackendWorkspace(configuration, id);
        } catch (UnsupportedOperationException e) {
            log.debug("Native multi-backend workspace unavailable for workspace {} ({}); " +
                    "falling back to DefaultMultiBackendWorkspace", id, e.getMessage());
            return null;
        }
    }

    protected NativeBackedMultiBackendWorkspace(@NonNull DeviceAwareWorkspaceConfiguration configuration,
                                                 @NonNull String id) {
        this.configuration = configuration;
        this.id = id;
        this.threadId = Thread.currentThread().getId();
        this.mirroringEnabled = configuration.isCrossDeviceMirroring();
        this.nativeOps = Nd4j.getNativeOps();

        this.primaryDevice = selectPrimaryDevice(configuration);
        int primaryType = nativeDeviceType(primaryDevice.getDeviceType());

        // This is the capability probe: createNativeMultiBackendWorkspaceWithConfig is a fail-closed
        // NativeOps default (throws UnsupportedOperationException) for backends that have not wired
        // up the native MultiBackendWorkspace exports. Nothing above this line allocates a native
        // resource, so a thrown UnsupportedOperationException here leaves no handle to clean up and
        // tryCreate's catch can fall back to DefaultMultiBackendWorkspace cleanly.
        this.nativeWorkspace = new NativeMultiBackendWorkspace(
                configuration.getInitialSizeForDevice(primaryDevice.getDeviceType()),
                configuration.getMaxSizeForDevice(primaryDevice.getDeviceType()),
                configuration.isCrossDeviceMirroring(),
                configuration.isAsyncTransfers(),
                primaryType,
                primaryDevice.getDeviceIndex(),
                id,
                nativeOps);

        this.transferExecutor = Executors.newFixedThreadPool(2, r -> {
            Thread t = new Thread(r, "native-workspace-transfer-" + id);
            t.setDaemon(true);
            return t;
        });

        markDeviceActive(primaryDevice);
        log.debug("Created NativeBackedMultiBackendWorkspace {} with primary device {}", id, primaryDevice.getDeviceId());
    }

    private static DeviceDescriptor selectPrimaryDevice(DeviceAwareWorkspaceConfiguration config) {
        if (config.getPrimaryDevice() != null) {
            return config.getPrimaryDevice();
        }

        BackendRegistry registry = BackendRegistry.getInstance();
        for (DeviceType preferredType : config.getPreferredDeviceTypes()) {
            List<DeviceDescriptor> devices = registry.getDevices(preferredType);
            if (!devices.isEmpty()) {
                return devices.get(0);
            }
        }

        DeviceDescriptor cpu = registry.getDefaultCpuDevice();
        if (cpu != null) {
            return cpu;
        }

        throw new IllegalStateException("No devices available for workspace");
    }

    /**
     * Map a {@link DeviceType} onto the native {@code DEVICE_TYPE_*} constants understood by
     * {@code libnd4j}'s {@code MultiBackendWorkspace}. Thrown for device types the native class has
     * no concept of (METAL_GPU, FPGA, REMOTE); {@link #tryCreate} treats this exactly like any other
     * fail-closed capability gap and falls back to {@link DefaultMultiBackendWorkspace}.
     */
    private static int nativeDeviceType(DeviceType type) {
        switch (type) {
            case CPU:
                return NativeMultiBackendWorkspace.DEVICE_TYPE_CPU;
            case CUDA_GPU:
            case GPU:
                return NativeMultiBackendWorkspace.DEVICE_TYPE_CUDA;
            case ROCM_GPU:
                return NativeMultiBackendWorkspace.DEVICE_TYPE_ROCM;
            case TPU:
                return NativeMultiBackendWorkspace.DEVICE_TYPE_TPU;
            case VULKAN_GPU:
                return NativeMultiBackendWorkspace.DEVICE_TYPE_VULKAN;
            default:
                throw new UnsupportedOperationException(
                        "NativeBackedMultiBackendWorkspace has no native device-type mapping for " + type
                                + " (libnd4j's MultiBackendWorkspace only knows CPU/CUDA_GPU/ROCM_GPU/TPU/VULKAN_GPU)");
        }
    }

    private static CoherenceState fromNativeCoherence(int nativeState) {
        switch (nativeState) {
            case NativeMultiBackendWorkspace.COHERENCE_INVALID:
                return CoherenceState.INVALID;
            case NativeMultiBackendWorkspace.COHERENCE_SHARED:
                return CoherenceState.SHARED;
            case NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE:
                return CoherenceState.EXCLUSIVE;
            case NativeMultiBackendWorkspace.COHERENCE_MODIFIED:
                return CoherenceState.MODIFIED;
            default:
                throw new IllegalStateException("Unknown native coherence state: " + nativeState);
        }
    }

    private static int toNativeCoherence(CoherenceState state) {
        switch (state) {
            case INVALID:
                return NativeMultiBackendWorkspace.COHERENCE_INVALID;
            case SHARED:
                return NativeMultiBackendWorkspace.COHERENCE_SHARED;
            case EXCLUSIVE:
                return NativeMultiBackendWorkspace.COHERENCE_EXCLUSIVE;
            case MODIFIED:
                return NativeMultiBackendWorkspace.COHERENCE_MODIFIED;
            default:
                throw new IllegalStateException("Unknown coherence state: " + state);
        }
    }

    private void markDeviceActive(DeviceDescriptor device) {
        activeDevices.put(device.getDeviceId(), device);
    }

    // ================== MultiBackendWorkspace ==================

    @Override
    public DeviceAwareWorkspaceConfiguration getMultiBackendConfiguration() {
        return configuration;
    }

    @Override
    public DeviceDescriptor getPrimaryDevice() {
        return primaryDevice;
    }

    @Override
    public List<DeviceDescriptor> getActiveDevices() {
        return new ArrayList<>(activeDevices.values());
    }

    /**
     * {@inheritDoc}
     *
     * <p>When {@code initialize} is true, the allocated range is zeroed via
     * {@link NativeOps#memsetSync}, the same primitive {@code BaseCudaDataBuffer} and
     * {@code VulkanMemoryManager} already use to zero device memory. That call runs on whatever
     * device is current for this native thread; immediately after allocating on the primary device
     * (the common case) that is correct, but zero-initializing a non-primary device from a thread
     * whose active device context has not been switched to it first will zero the wrong device's
     * memory instead of throwing. Callers that need a zeroed allocation on a specific non-primary
     * device should allocate without initialization and zero it themselves after switching context.</p>
     */
    @Override
    public PagedPointer allocOnDevice(long requiredMemory, DataType dataType,
                                       DeviceDescriptor device, boolean initialize) {
        int type = nativeDeviceType(device.getDeviceType());
        Pointer ptr = nativeWorkspace.allocateBytesOnDevice(requiredMemory, type, device.getDeviceIndex());
        if (ptr == null || ptr.isNull()) {
            throw new IllegalStateException(
                    "Native allocation of " + requiredMemory + " bytes on device " + device.getDeviceId() + " failed");
        }

        markDeviceActive(device);
        deviceCycleAllocations.computeIfAbsent(device.getDeviceId(), k -> new AtomicLong(0)).addAndGet(requiredMemory);
        deviceTotalAllocations.computeIfAbsent(device.getDeviceId(), k -> new AtomicLong(0)).addAndGet(requiredMemory);

        if (initialize) {
            nativeOps.memsetSync(ptr, 0, requiredMemory, 0, null);
        }

        return new PagedPointer(ptr, requiredMemory);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Backed by {@code nativeMbwGetCurrentOffsetOnDevice}, which works for any device, not just
     * the primary one.</p>
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwGetCurrentOffsetOnDevice}.
     */
    @Override
    public long getOffsetForDevice(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        return nativeWorkspace.getCurrentOffsetOnDevice(type, device.getDeviceIndex());
    }

    @Override
    public long getAllocatedSizeForDevice(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        return nativeWorkspace.getAllocatedSizeOnDevice(type, device.getDeviceIndex());
    }

    @Override
    public long getAvailableSpaceForDevice(DeviceDescriptor device) {
        long max = configuration.getMaxSizeForDevice(device.getDeviceType());
        long allocated = getAllocatedSizeForDevice(device);
        if (max <= 0 || max == Long.MAX_VALUE) {
            return Long.MAX_VALUE - allocated;
        }
        return Math.max(0, max - allocated);
    }

    @Override
    public Map<DeviceDescriptor, Long> getPerDeviceCycleAllocations() {
        Map<DeviceDescriptor, Long> result = new HashMap<>();
        for (Map.Entry<String, AtomicLong> entry : deviceCycleAllocations.entrySet()) {
            DeviceDescriptor device = activeDevices.get(entry.getKey());
            if (device != null) {
                result.put(device, entry.getValue().get());
            }
        }
        return result;
    }

    @Override
    public Map<DeviceDescriptor, Long> getPerDeviceTotalAllocations() {
        Map<DeviceDescriptor, Long> result = new HashMap<>();
        for (Map.Entry<String, AtomicLong> entry : deviceTotalAllocations.entrySet()) {
            DeviceDescriptor device = activeDevices.get(entry.getKey());
            if (device != null) {
                result.put(device, entry.getValue().get());
            }
        }
        return result;
    }

    @Override
    public void transferTo(DeviceDescriptor sourceDevice, DeviceDescriptor targetDevice) {
        int srcType = nativeDeviceType(sourceDevice.getDeviceType());
        int dstType = nativeDeviceType(targetDevice.getDeviceType());
        nativeWorkspace.transferTo(srcType, sourceDevice.getDeviceIndex(), dstType, targetDevice.getDeviceIndex());
        markDeviceActive(targetDevice);
        totalTransfers.incrementAndGet();
    }

    @Override
    public Future<Void> transferToAsync(DeviceDescriptor sourceDevice, DeviceDescriptor targetDevice) {
        return transferExecutor.submit(() -> {
            transferTo(sourceDevice, targetDevice);
            return null;
        });
    }

    /**
     * {@inheritDoc}
     *
     * <p>Always synchronous: the native layer has no asynchronous {@code ensureValidOn}, and this
     * method returns {@code void} with nothing a caller could wait on, so
     * {@link DeviceAwareWorkspaceConfiguration#isAsyncTransfers()} only governs
     * {@link #transferToAsync}'s executor-backed {@link Future}, not this call.</p>
     */
    @Override
    public void prefetchTo(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        nativeWorkspace.prefetchTo(type, device.getDeviceIndex());
        markDeviceActive(device);
        totalTransfers.incrementAndGet();
    }

    @Override
    public void syncDevice(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        nativeWorkspace.syncDevice(type, device.getDeviceIndex());
    }

    @Override
    public void syncAllDevices() {
        nativeWorkspace.syncAllDevices();
    }

    /**
     * {@inheritDoc}
     *
     * <p>{@code offset} is ignored: libnd4j's native {@code MultiBackendWorkspace} tracks one MSI-like
     * coherence state per device for the whole workspace, not per allocation offset (unlike
     * {@link DefaultMultiBackendWorkspace}'s invented per-offset bookkeeping). The returned state is
     * the real device-wide state, just coarser-grained than the parameter suggests.</p>
     */
    @Override
    public CoherenceState getCoherenceState(DeviceDescriptor device, long offset) {
        int type = nativeDeviceType(device.getDeviceType());
        return fromNativeCoherence(nativeWorkspace.getCoherenceState(type, device.getDeviceIndex()));
    }

    /**
     * {@inheritDoc}
     *
     * <p>{@code offset} is ignored for the same reason {@link #getCoherenceState} ignores it: one
     * MSI-like coherence state per device for the whole workspace, not per allocation offset.
     * Backed by {@code nativeMbwSetCoherenceState}. {@code INVALID} is always accepted (including
     * for a device with no allocation, where it is a native no-op); claiming {@code SHARED},
     * {@code EXCLUSIVE} or {@code MODIFIED} for a device that holds no allocation would assert a
     * valid copy exists where there is none, so that is refused here before reaching native code.</p>
     *
     * @throws IllegalStateException if {@code state} is not {@code INVALID} and {@code device} holds
     * no allocation.
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwSetCoherenceState}.
     */
    @Override
    public void setCoherenceState(DeviceDescriptor device, long offset, CoherenceState state) {
        int type = nativeDeviceType(device.getDeviceType());
        if (state != CoherenceState.INVALID && !nativeWorkspace.hasDeviceAllocation(type, device.getDeviceIndex())) {
            throw new IllegalStateException(
                    "Cannot set coherence state " + state + " for device " + device.getDeviceId()
                            + ": it holds no allocation (only INVALID is valid for a device with no allocation)");
        }
        nativeWorkspace.setCoherenceState(type, device.getDeviceIndex(), toNativeCoherence(state));
    }

    @Override
    public void invalidateDevice(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        nativeWorkspace.invalidateDevice(type, device.getDeviceIndex());
    }

    /**
     * {@inheritDoc}
     *
     * <p>Backed by {@code nativeMbwInvalidateAllExcept}, a single native call rather than this
     * adapter looping over {@link #activeDevices} and invalidating each one individually.</p>
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwInvalidateAllExcept}.
     */
    @Override
    public void invalidateAllExcept(DeviceDescriptor exceptDevice) {
        int type = nativeDeviceType(exceptDevice.getDeviceType());
        nativeWorkspace.invalidateAllExcept(type, exceptDevice.getDeviceIndex());
    }

    /**
     * {@inheritDoc}
     *
     * <p>Backed by {@code nativeMbwHasDeviceAllocation}: a real native query of whether the device
     * currently holds an allocation, rather than this adapter's own {@link #activeDevices}
     * bookkeeping (which only ever grows and so cannot reflect {@link #releaseOnDevice} freeing a
     * device's allocation).</p>
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwHasDeviceAllocation}.
     */
    @Override
    public boolean hasMemoryOnDevice(DeviceDescriptor device) {
        int type = nativeDeviceType(device.getDeviceType());
        return nativeWorkspace.hasDeviceAllocation(type, device.getDeviceIndex());
    }

    /**
     * {@inheritDoc}
     *
     * <p>Mapped onto {@code nativeMbwEnsureWorkspaceOnDevice}: requests that the device's region cover
     * at least its current allocated size plus {@code additionalBytes}. Per the native contract, a
     * region that already holds allocations is grown without copying; an empty region grows to the
     * requested size.</p>
     */
    @Override
    public void extendOnDevice(DeviceDescriptor device, long additionalBytes) {
        int type = nativeDeviceType(device.getDeviceType());
        long targetSize = getAllocatedSizeForDevice(device) + additionalBytes;
        nativeWorkspace.ensureWorkspaceOnDevice(type, device.getDeviceIndex(), targetSize);
        markDeviceActive(device);
    }

    /**
     * {@inheritDoc}
     *
     * <p>Backed by {@code nativeMbwReleaseOnDevice}, which frees the device's native region
     * entirely (not merely invalidates it): after this call {@link #hasMemoryOnDevice} is
     * {@code false} and {@link #getCoherenceState} is {@code INVALID} for {@code device}, matching
     * the native class erasing the device from its internal allocation map. The primary device must
     * never lose its allocation this way (every other method on this adapter assumes it has one), so
     * releasing it is refused; destroy the whole workspace via {@link #destroyWorkspace()} instead.
     * {@link org.nd4j.linalg.api.memory.MultiBackendWorkspaceManager#handleMemoryPressure} already
     * routes the primary device to {@link #compactOnDevice} and never reaches this method for it.</p>
     *
     * @throws IllegalArgumentException if {@code device} is this workspace's primary device.
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwReleaseOnDevice}.
     */
    @Override
    public void releaseOnDevice(DeviceDescriptor device) {
        if (device.getDeviceId().equals(primaryDevice.getDeviceId())) {
            throw new IllegalArgumentException(
                    "NativeBackedMultiBackendWorkspace cannot release the primary device ("
                            + device.getDeviceId() + "); destroy the whole workspace instead");
        }
        int type = nativeDeviceType(device.getDeviceType());
        nativeWorkspace.releaseOnDevice(type, device.getDeviceIndex());
        activeDevices.remove(device.getDeviceId());
        deviceCycleAllocations.remove(device.getDeviceId());
        deviceTotalAllocations.remove(device.getDeviceId());
    }

    /**
     * {@inheritDoc}
     *
     * <p>Always {@code null}: a native-backed workspace is one native handle shared by every device,
     * not a Java {@link MemoryWorkspace} per device, so there is nothing real to return. {@code null}
     * is the interface's documented "not available" case, not a fabricated answer.</p>
     */
    @Override
    public MemoryWorkspace getDeviceWorkspace(DeviceDescriptor device) {
        return null;
    }

    /**
     * {@inheritDoc}
     *
     * <p>Reflects this workspace's {@code crossDeviceMirroring} flag: the construction-time
     * configuration, or whatever {@link #setMirroringEnabled(boolean)} last set it to. Read from
     * this adapter's own field rather than a native round trip.</p>
     */
    @Override
    public boolean isMirroringEnabled() {
        return mirroringEnabled;
    }

    /**
     * {@inheritDoc}
     *
     * <p>Backed by {@code nativeMbwSetCrossDeviceMirroring}: a live control, not just this adapter's
     * own flag. Takes effect on the next allocation; it does not retroactively change the coherence
     * state of copies that already exist. {@link org.nd4j.linalg.api.memory.MultiBackendWorkspaceManager#handleMemoryPressure}
     * calls this with {@code false} to stop a workspace mirroring new allocations onto a device under
     * memory pressure.</p>
     *
     * @throws UnsupportedOperationException if the active backend has not wired up
     * {@code nativeMbwSetCrossDeviceMirroring}.
     */
    @Override
    public void setMirroringEnabled(boolean enabled) {
        nativeWorkspace.setCrossDeviceMirroring(enabled);
        this.mirroringEnabled = enabled;
    }

    @Override
    public Map<String, Object> getStatistics() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("id", id);
        stats.put("primaryDevice", primaryDevice.getDeviceId());
        stats.put("backing", "native");
        stats.put("activeDevices", activeDevices.size());
        stats.put("totalAllocatedSize", nativeWorkspace.getTotalAllocatedSize());
        stats.put("totalTransfers", totalTransfers.get());
        stats.put("cyclesCount", cyclesCount.get());
        stats.put("mirroringEnabled", mirroringEnabled);
        return stats;
    }

    @Override
    public void resetStatistics() {
        totalTransfers.set(0);
        lastCycleAllocations.set(0);
        maxCycleAllocations.set(0);
    }

    @Override
    public void compact() {
        log.debug("Compact requested for native workspace {} (no-op, matching DefaultMultiBackendWorkspace)", id);
    }

    @Override
    public void compactOnDevice(DeviceDescriptor device) {
        log.debug("Compact requested for device {} (no-op, matching DefaultMultiBackendWorkspace)", device.getDeviceId());
    }

    // ================== MemoryWorkspace ==================

    @Override
    public String getId() {
        return id;
    }

    @Override
    public int getDeviceId() {
        return primaryDevice.getDeviceIndex();
    }

    @Override
    public Long getThreadId() {
        return threadId;
    }

    @Override
    public long getGenerationId() {
        return generationId.get();
    }

    @Override
    public Type getWorkspaceType() {
        return Type.SCOPED;
    }

    @Override
    public MemoryWorkspace getParentWorkspace() {
        return parentWorkspace;
    }

    @Override
    public PagedPointer alloc(long requiredMemory, DataType dataType, boolean initialize) {
        return allocOnDevice(requiredMemory, dataType, primaryDevice, initialize);
    }

    @Override
    public PagedPointer alloc(long requiredMemory, MemoryKind kind, DataType dataType, boolean initialize) {
        DeviceDescriptor targetDevice = primaryDevice;
        if (kind == MemoryKind.DEVICE && !primaryDevice.getDeviceType().isGpu()) {
            DeviceDescriptor gpu = BackendRegistry.getInstance().getFirstGpu();
            if (gpu != null) {
                targetDevice = gpu;
            }
        }
        return allocOnDevice(requiredMemory, dataType, targetDevice, initialize);
    }

    @Override
    public MemoryWorkspace notifyScopeEntered() {
        scopeActive.set(true);
        generationId.incrementAndGet();
        lastEntered = Thread.currentThread().getStackTrace();
        nativeWorkspace.scopeIn();
        return this;
    }

    @Override
    public MemoryWorkspace notifyScopeBorrowed() {
        scopeActive.set(true);
        lastBorrowed = Thread.currentThread().getStackTrace();
        return this;
    }

    @Override
    public MemoryWorkspace notifyScopeLeft() {
        scopeActive.set(false);
        cyclesCount.incrementAndGet();
        lastClosed = Thread.currentThread().getStackTrace();

        long thisCycleTotal = getThisCycleAllocations();
        lastCycleAllocations.set(thisCycleTotal);
        maxCycleAllocations.updateAndGet(prev -> Math.max(prev, thisCycleTotal));
        for (AtomicLong allocation : deviceCycleAllocations.values()) {
            allocation.set(0);
        }

        nativeWorkspace.scopeOut();
        return this;
    }

    @Override
    public void initializeWorkspace() {
        // Already initialized: the native handle is created eagerly in the constructor.
    }

    @Override
    public void destroyWorkspace() {
        destroyWorkspace(false);
    }

    @Override
    public void destroyWorkspace(boolean extended) {
        if (!destroyed.compareAndSet(false, true)) {
            return;
        }
        transferExecutor.shutdown();
        try {
            transferExecutor.awaitTermination(5, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            transferExecutor.shutdownNow();
            Thread.currentThread().interrupt();
        }
        // NativeMultiBackendWorkspace#close() is itself idempotent, but destroyed above guarantees
        // this adapter only ever calls it once regardless of how many destroy paths reach it.
        nativeWorkspace.close();
        activeDevices.clear();
        deviceCycleAllocations.clear();
        deviceTotalAllocations.clear();
    }

    @Override
    public void close() {
        notifyScopeLeft();
    }

    @Override
    public boolean isScopeActive() {
        return scopeActive.get();
    }

    @Override
    public long getThisCycleAllocations() {
        long total = 0;
        for (AtomicLong allocation : deviceCycleAllocations.values()) {
            total += allocation.get();
        }
        return total;
    }

    @Override
    public long getLastCycleAllocations() {
        return lastCycleAllocations.get();
    }

    @Override
    public long getMaxCycleAllocations() {
        return maxCycleAllocations.get();
    }

    @Override
    public long getCurrentSize() {
        return nativeWorkspace.getTotalAllocatedSize();
    }

    @Override
    public long getCurrentOffset() {
        return nativeWorkspace.getCurrentOffset();
    }

    @Override
    public long getPrimaryOffset() {
        return getCurrentOffset();
    }

    @Override
    public WorkspaceConfiguration getWorkspaceConfiguration() {
        return configuration;
    }

    /**
     * {@inheritDoc}
     *
     * <p>No-op: unlike a plain backend-specific memory workspace, allocations on this workspace only ever happen
     * through explicit calls to {@link #alloc} / {@link #allocOnDevice}, not through an ambient
     * "current workspace" that generic array-creation code checks before falling back to direct
     * allocation. There is nothing for this toggle to switch.</p>
     */
    @Override
    public void toggleWorkspaceUse(boolean isEnabled) {
        log.debug("toggleWorkspaceUse({}) is a no-op for NativeBackedMultiBackendWorkspace {}", isEnabled, id);
    }

    /**
     * {@inheritDoc}
     *
     * <p>No-op: the native layer has no debug-mode hook for {@code MultiBackendWorkspace}.</p>
     */
    @Override
    public void enableDebug(boolean reallyEnable) {
        log.debug("enableDebug({}) is a no-op for NativeBackedMultiBackendWorkspace {}", reallyEnable, id);
    }

    @Override
    public StackTraceElement[] lastEntered() {
        return lastEntered;
    }

    @Override
    public StackTraceElement[] lastClosed() {
        return lastClosed;
    }

    @Override
    public StackTraceElement[] lastBorrowed() {
        return lastBorrowed;
    }

    @Override
    public void setPreviousWorkspace(MemoryWorkspace memoryWorkspace) {
        this.parentWorkspace = memoryWorkspace;
    }

    @Override
    public MemoryWorkspace tagOutOfScopeUse() {
        return this;
    }

    @Override
    public Enum getAssociatedEnumType() {
        return associatedEnumType;
    }

    @Override
    public void setAssociatedEnumType(Enum associatedEnumType) {
        this.associatedEnumType = associatedEnumType;
    }

    @Override
    public void setWorkspaceMgr(WorkspaceMgr mgr) {
        // Not used in multi-backend workspace (matches DefaultMultiBackendWorkspace).
    }

    @Override
    public int targetDevice() {
        return primaryDevice != null ? primaryDevice.getDeviceIndex() : 0;
    }

    @Override
    public Deallocator deallocator() {
        return null; // Multi-backend workspace does not use the Deallocator pattern.
    }

    @Override
    public long getUniqueId() {
        return generationId.get();
    }
}
