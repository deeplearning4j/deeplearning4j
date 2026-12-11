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

import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceRoutingConfiguration;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.linalg.api.memory.deallocation.OpaqueDataBufferDeallocator;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.MappedByteBuffer;
import java.util.Arrays;
import java.util.Collection;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * OpaqueDataBuffer is a JavaCPP wrapper for the native InteropDataBuffer.
 * This class manages lifecycle of native DataBuffer allocations.
 *
 * <p><b>Memory Management:</b> As of this version, OpaqueDataBuffer is integrated 
 * with {@link DeallocatorService} for reliable memory cleanup. Previously relied on 
 * JavaCPP finalizers which were unreliable. Now uses {@link OpaqueDataBufferDeallocator} 
 * for deterministic cleanup.</p>
 *
 * @see DeallocatorService
 * @see OpaqueDataBufferDeallocator
 */
@Slf4j
public class OpaqueDataBuffer extends Pointer {
    private static final int MAX_TRIES = 5;
    private static final ThreadLocal<Integer> CPU_SPILLOVER_ALLOCATION_DEPTH = ThreadLocal.withInitial(() -> 0);
    private static final ThreadLocal<MappedByteBuffer> MMAP_HOST_BACKING = new ThreadLocal<>();
    private String allocationTrace = null;
    public static AtomicBoolean currentlyExecuting = new AtomicBoolean(false);

    /**
     * Scope that binds a {@link MappedByteBuffer} on the current thread so pointer-backed
     * DataBuffer constructors create zero-copy, zero-VRAM, CPU-owned mmap buffers while
     * strongly retaining the mapping until the buffer closes or is collected.
     */
    public interface MmapHostScope extends AutoCloseable {
        @Override
        void close();
    }

    public static MmapHostScope enterMmapHostScope(@NonNull MappedByteBuffer mapping) {
        MappedByteBuffer previous = MMAP_HOST_BACKING.get();
        MMAP_HOST_BACKING.set(mapping);
        return () -> {
            if (previous == null) {
                MMAP_HOST_BACKING.remove();
            } else {
                MMAP_HOST_BACKING.set(previous);
            }
        };
    }

    public static MappedByteBuffer currentMmapHostBacking() {
        return MMAP_HOST_BACKING.get();
    }

    /**
     * Scope that routes non-constant buffer allocations on the current thread to host-only
     * CPU-owned buffers without touching GPU VRAM (used while executing ops spilled to the
     * secondary CPU backend).
     */
    public interface CpuSpilloverScope extends AutoCloseable {
        @Override
        void close();
    }

    public static CpuSpilloverScope enterCpuSpilloverAllocationScope() {
        int prev = CPU_SPILLOVER_ALLOCATION_DEPTH.get();
        CPU_SPILLOVER_ALLOCATION_DEPTH.set(prev + 1);
        return () -> {
            int cur = CPU_SPILLOVER_ALLOCATION_DEPTH.get();
            if (cur <= 1) {
                CPU_SPILLOVER_ALLOCATION_DEPTH.remove();
            } else {
                CPU_SPILLOVER_ALLOCATION_DEPTH.set(cur - 1);
            }
        };
    }

    public static boolean isCpuSpilloverAllocationActive() {
        return CPU_SPILLOVER_ALLOCATION_DEPTH.get() > 0;
    }

    // Track the deallocator and exact backend owner for this instance.
    private OpaqueDataBufferDeallocator deallocator;
    private NativeBufferOwner backendOwner;
    private DeviceDescriptor allocationDevice;

    // Track if buffer has been explicitly closed to prevent double-free
    private volatile boolean explicitlyClosed = false;

    // Atomic flag to coordinate between multiple deallocators (CudaDeallocator and OpaqueDataBufferDeallocator)
    // Only the first deallocator to claim this flag should perform the actual deallocation
    private final AtomicBoolean markedForDeallocation = new AtomicBoolean(false);

    /**
     * Record the current allocation stack trace.
     * This is mainly used when {@link NativeOps#isFuncTrace()}
     * is true. A build of the c++ library has to be generated with the library
     * in order for this to return true.
     *
     * Please do not use this in production. Only use func trace with debug builds.
     */
    public void captureTrace() {
        if(currentlyExecuting.get())
            return;
        
        try {
            currentlyExecuting.set(true);
            allocationTrace = currentTrace();
        } finally {
            // LEAK FIX: Always reset the flag
            currentlyExecuting.set(false);
        }
    }

    public void printNativeAllocationTrace() {
        // Placeholder for native trace printing
    }

    private String currentTrace() {
        return Arrays.toString(Thread.currentThread().getStackTrace()).replace(',', '\n');
    }

    /**
     * Only invoke System.gc() if Java heap usage exceeds 75% of max.
     * GPU OOM is not helped by Java GC — calling System.gc() unconditionally
     * on every native allocation retry causes massive GC pressure (1000+ Full GCs)
     * while providing zero benefit for GPU memory recovery.
     */
    private static void gcIfHeapPressured() {
        Runtime rt = Runtime.getRuntime();
        long used = rt.totalMemory() - rt.freeMemory();
        long max = rt.maxMemory();
        if (used > max * 3 / 4) {
            System.gc();
        }
    }

    /**
     * Constructor for wrapping native pointers.
     * IMPORTANT: This constructor does NOT register with DeallocatorService.
     * Caller is responsible for cleanup via closeBuffer() or the buffer must
     * be registered manually.
     *
     * Consider using factory methods (allocateDataBuffer, externalizedDataBuffer, createView)
     * which handle registration automatically.
     */
    public OpaqueDataBuffer(Pointer p) {
        super(p);
        // Native factories attach their exact owner before first use. Legacy callers
        // that wrap a raw pointer resolve the process-primary owner lazily.
        // WARNING: Not registered with DeallocatorService - caller must manage lifecycle.
    }

    /**
     * Internal constructor that optionally registers with DeallocatorService.
     * Use this for buffers that should be automatically cleaned up.
     */
    private OpaqueDataBuffer(Pointer p, boolean autoRegister) {
        super(p);
        NativeBufferOwner owner = primaryBackendOwner();
        attachOwner(owner, null);
        if (autoRegister && p != null && !((OpaqueDataBuffer)p).isNull()) {
            try {
                allocationDevice = resolveAllocationDevice(owner, this);
                registerWithDeallocatorService(this);
                if(owner.nativeOps().isFuncTrace()) {
                    captureTrace();
                }
            } catch (Exception e) {
                // Clean up if registration fails
                owner.nativeOps().dbClose(this);
                throw e;
            }
        }
    }

    /**
     * Attaches the backend authority that created this buffer.
     *
     * <p>This is intentionally explicit: a missing owner is an error, never a
     * request to consult the process-primary backend.</p>
     */
    public OpaqueDataBuffer attachOwner(@NonNull NativeBufferOwner owner, DeviceDescriptor device) {
        if (backendOwner != null && backendOwner != owner) {
            if (deallocator != null || allocationDevice != null) {
                throw new IllegalStateException("OpaqueDataBuffer already belongs to a different backend");
            }
            // JavaCPP may invoke the public pointer constructor before a native factory
            // can attach the backend that actually produced the pointer. Replacement is
            // legal only while the wrapper has no established allocation lifecycle.
            allocationDevice = null;
        }
        backendOwner = owner;
        if (device != null || allocationDevice == null) {
            allocationDevice = device;
        }
        return this;
    }

    public NativeBufferOwner backendOwner() {
        return requireBackendOwner();
    }

    public DeviceDescriptor allocationDevice() {
        return allocationDevice;
    }

    private NativeBufferOwner requireBackendOwner() {
        NativeBufferOwner owner = backendOwner;
        if (owner == null) {
            synchronized (this) {
                owner = backendOwner;
                if (owner == null) {
                    owner = primaryBackendOwner();
                    backendOwner = owner;
                }
            }
        }
        return owner;
    }

    private NativeOps nativeOps() {
        return requireBackendOwner().nativeOps();
    }

    public static void tracingSetExecuting(boolean executing) {
        currentlyExecuting.set(executing);
    }

    /**
     * Registers this OpaqueDataBuffer with the DeallocatorService for automatic cleanup.
     *
     * @param buffer The buffer to register
     * @throws RuntimeException if registration fails (buffer must be cleaned up by caller)
     */
    private static void registerWithDeallocatorService(OpaqueDataBuffer buffer) {
        registerWithDeallocatorService(buffer, false, 0L);
    }

    /**
     * Registers this OpaqueDataBuffer with the DeallocatorService for automatic cleanup.
     *
     * This overload allows marking the buffer as constant before the deallocator is registered,
     * preventing the race condition where GC could trigger deallocation between buffer
     * creation and setConstant() being called.
     *
     * @param buffer The buffer to register
     * @param isConstant If true, marks the deallocator as constant immediately to prevent deallocation
     * @throws RuntimeException if registration fails (buffer must be cleaned up by caller)
     */
    private static void registerWithDeallocatorService(OpaqueDataBuffer buffer, boolean isConstant, long allocationBytes) {
        registerWithDeallocatorService(buffer, isConstant, allocationBytes, null);
    }

    private static void registerWithDeallocatorService(OpaqueDataBuffer buffer, boolean isConstant,
                                                       long allocationBytes, Pointer ownedHostPointer) {
        registerWithDeallocatorService(buffer, isConstant, allocationBytes, ownedHostPointer, null);
    }

    private static void registerWithDeallocatorService(OpaqueDataBuffer buffer, boolean isConstant,
                                                       long allocationBytes, Pointer ownedHostPointer,
                                                       Object retainedHostBacking) {
        try {
            NativeBufferOwner owner = buffer.requireBackendOwner();
            DeallocatorService service = owner.deallocatorService();
            long uniqueId = service.nextValue();
            DeviceDescriptor allocationDevice = buffer.allocationDevice;
            int targetDevice = allocationDevice != null && allocationDevice.getDeviceType() != DeviceType.CPU
                    ? allocationDevice.getDeviceIndex()
                    : owner.currentDevice();

            OpaqueDataBufferDeallocator deallocator = new OpaqueDataBufferDeallocator(
                    buffer, uniqueId, targetDevice, allocationBytes, owner, allocationDevice,
                    ownedHostPointer, retainedHostBacking);

            if (isConstant) {
                deallocator.setConstant(true);
                // Also set on native side immediately - MUST check return value!
                // If this fails, the buffer was already closed (use-after-free race condition)
                boolean nativeSuccess = owner.nativeOps().dbSetConstant(buffer, true);
                if (!nativeSuccess) {
                    throw new IllegalStateException(
                        "RACE CONDITION DETECTED in registerWithDeallocatorService: Failed to set constant flag on buffer at " +
                        buffer.address() + " because the native buffer was already closed. " +
                        "This indicates a timing issue where the buffer was freed before it could be marked constant. " +
                        "Buffer allocation trace: " + (buffer.allocationTrace != null ? buffer.allocationTrace : "trace not available"));
                }
                buffer.retainReference();
            }

            buffer.deallocator = deallocator;

            // Only register with DeallocatorService if not constant
            // Constants should never be deallocated by GC
            if (!isConstant) {
                service.pickObject(deallocator);
            }

            if (log.isTraceEnabled()) {
                log.trace("Registered OpaqueDataBuffer {} with DeallocatorService, isConstant={}", uniqueId, isConstant);
            }
        } catch (Exception e) {
            // LEAK FIX: If registration fails, caller must clean up the buffer
            log.error("Failed to register OpaqueDataBuffer with DeallocatorService - buffer must be manually cleaned", e);
            throw new RuntimeException("Failed to register buffer with DeallocatorService", e);
        }
    }

    public static OpaqueDataBuffer externalizedDataBuffer(long numElements, @NonNull DataType dataType, Pointer primary, Pointer special) {
        return externalizedDataBuffer(numElements, dataType, primary, special, false, primaryBackendOwner());
    }

    public static OpaqueDataBuffer externalizedDataBuffer(long numElements, @NonNull DataType dataType,
                                                          Pointer primary, Pointer special,
                                                          @NonNull NativeBufferOwner owner) {
        return externalizedDataBuffer(numElements, dataType, primary, special, false, owner);
    }

    /**
     * Creates an externalized data buffer that wraps existing native pointers.
     * The buffer is automatically registered with DeallocatorService for cleanup.
     *
     * @param numElements Number of elements
     * @param dataType Data type
     * @param primary Primary (host) pointer
     * @param special Special (device) pointer
     * @param isConstant If true, marks as constant immediately to prevent GC deallocation
     * @return Externalized buffer with appropriate constant protection
     */
    public static OpaqueDataBuffer externalizedDataBuffer(long numElements, @NonNull DataType dataType,
                                                          Pointer primary, Pointer special,
                                                          boolean isConstant) {
        return externalizedDataBuffer(
                numElements, dataType, primary, special, isConstant, primaryBackendOwner());
    }

    public static OpaqueDataBuffer externalizedDataBuffer(long numElements, @NonNull DataType dataType,
                                                          Pointer primary, Pointer special,
                                                          boolean isConstant,
                                                          @NonNull NativeBufferOwner owner) {
        owner.currentDevice();
        NativeOps ops = owner.nativeOps();
        OpaqueDataBuffer ret = isConstant
                ? ops.dbCreateConstantExternalDataBuffer(numElements, dataType.toInt(), primary, special)
                : ops.dbCreateExternalDataBuffer(numElements, dataType.toInt(), primary, special);

        if (ret == null || ret.isNull()) {
            throw new IllegalStateException("Failed to allocate external data buffer with "
                    + numElements + " elements of type " + dataType);
        }

        ret.attachOwner(owner, resolveAllocationDevice(owner, ret));
        ret.retainReference();
        if (ops.isFuncTrace()) {
            ret.captureTrace();
        }

        long bytes = isConstant ? 0L : allocationBytes(numElements, dataType);
        try {
            registerWithDeallocatorService(ret, isConstant, bytes);
            if (!isConstant && ret.allocationDevice != null) {
                owner.recordAllocation(ret.allocationDevice, bytes);
            }
        } catch (Exception e) {
            if (!isConstant) {
                ops.dbClose(ret);
            }
            throw e;
        }

        return ret;
    }

    /**
     * Creates a workspace-backed data buffer. The workspace owns the memory lifecycle; the
     * buffer must not outlive the workspace scope. The native wrapper does not own that memory,
     * so its DeallocatorService registration frees only the wrapper.
     */
    public static OpaqueDataBuffer workspaceDataBuffer(long numElements, @NonNull DataType dataType,
                                                       Pointer primary, Pointer special) {
        return workspaceDataBuffer(
                numElements, dataType, primary, special, primaryBackendOwner());
    }

    public static OpaqueDataBuffer workspaceDataBuffer(long numElements, @NonNull DataType dataType,
                                                       Pointer primary, Pointer special,
                                                       @NonNull NativeBufferOwner owner) {
        owner.currentDevice();
        NativeOps ops = owner.nativeOps();
        OpaqueDataBuffer ret =
                ops.dbCreateExternalDataBuffer(numElements, dataType.toInt(), primary, special);

        if (ret == null || ret.isNull()) {
            throw new IllegalStateException("Failed to allocate workspace data buffer with "
                    + numElements + " elements of type " + dataType);
        }

        ret.attachOwner(owner, resolveAllocationDevice(owner, ret));
        ret.retainReference();
        if (ops.isFuncTrace()) {
            ret.captureTrace();
        }
        // No allocation size: the workspace accounts for its memory, and the cleanup action
        // only frees the native wrapper once this buffer is unreachable
        try {
            registerWithDeallocatorService(ret, false, 0L);
        } catch (RuntimeException e) {
            ops.deleteDataBuffer(ret);
            throw e;
        }
        return ret;
    }

    /**
     * Allocates a new InteropDataBuffer on the GPU with the most free memory.
     * The buffer is automatically registered with DeallocatorService for cleanup.
     *
     * @param numElements Number of elements
     * @param dataType Data type
     * @param allocateBoth Whether to allocate both host and device buffers
     * @return Allocated buffer registered with DeallocatorService
     */
    public static OpaqueDataBuffer allocateDataBuffer(long numElements, @NonNull DataType dataType, boolean allocateBoth) {
        NativeBufferOwner owner = primaryBackendOwner();
        if (shouldAllocateHostOnlySpillover(allocationBytes(numElements, dataType), false, DeviceMemoryManager.getInstance())) {
            return allocateHostOnlyDataBuffer(numElements, dataType, false, owner);
        }
        NativeOps ops = owner.nativeOps();
        OpaqueDataBuffer buffer = null;
        int ec = 0;
        String em = null;
        long bytes = allocationBytes(numElements, dataType);
        DeviceDescriptor selectedDevice = null;

        DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();

        // Select the best GPU based on free memory before allocating.
        // This ensures allocations route to a device that can actually fit them,
        // e.g., after a large model has consumed most memory on the primary GPU.
        // Save and restore CUDA context — switchDevice changes the active device
        // for ALL CUDA calls on this thread, which would corrupt DSP streams/graphs.
        int savedDevice = -1;
        selectedDevice = selectDeviceForAllocation(bytes, memoryManager);
        if (selectedDevice != null && selectedDevice.getDeviceType().isGpu()) {
            int targetDevice = selectedDevice.getDeviceIndex();
            int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            if (targetDevice >= 0 && currentDevice != targetDevice) {
                savedDevice = currentDevice;
                // Auto-install device-aware op executioner on first cross-device allocation
                // so that subsequent ops handle cross-device data correctly
                if (!DeviceAwareOpExecutioner.isInstalled()) {
                    DeviceAwareOpExecutioner.install();
                }
                DeviceMemoryManager.getInstance().switchDevice(targetDevice, "OpaqueDataBuffer", "allocate");
            }
        }

        // Tracks whether this allocation has already failed an OOM over to another GPU.
        boolean failedOver = false;

        try {
            for (int t = 0; t < MAX_TRIES; t++) {
                try {
                    long pinnedBefore = bytes > 0 ? safePinnedHostUsed(ops) : -1L;

                    // try to allocate data buffer
                    buffer = ops.allocateDataBuffer(numElements, dataType.toInt(), allocateBoth);

                    // Check if allocation succeeded
                    if(buffer != null && !buffer.isNull()) {
                        boolean landedInPinnedHost = pinnedBefore >= 0L && safePinnedHostUsed(ops) > pinnedBefore;
                        DeviceDescriptor ownedDevice = landedInPinnedHost && shouldRouteHostSpilloverToCpu()
                                ? DeviceDescriptor.cpu()
                                : (selectedDevice != null
                                        ? selectedDevice
                                        : resolveAllocationDevice(owner, buffer));
                        buffer.attachOwner(owner, ownedDevice);
                        buffer.retainReference();

                        // Register with DeallocatorService
                        try {
                            registerWithDeallocatorService(buffer, false, bytes);

                            // Track only an actual backend device allocation. Host memory has
                            // no compute-device descriptor and must not be synthesized as CPU.
                            if (buffer.allocationDevice != null) {
                                memoryManager.recordAllocation(buffer.allocationDevice, bytes);
                            }

                            // Capture trace if needed
                            if(ops.isFuncTrace())
                                buffer.captureTrace();

                            // Success - return the buffer
                            return buffer;
                        } catch (Exception regEx) {
                            // LEAK FIX: Clean up buffer if registration fails
                            ops.dbClose(buffer);
                            throw regEx;
                        }
                    }

                    // check error code
                    ec = ops.lastErrorCode();
                    if (ec != 0) {
                        em = ops.lastErrorMessage();

                        // Only invoke GC if Java heap is under pressure — GPU OOM is not helped by Java GC
                        gcIfHeapPressured();

                        // sleeping for 50ms to let any pending async frees complete
                        Thread.sleep(50);

                        // FAILOVER: the current GPU is out of memory. Instead of spinning on the
                        // same full device for MAX_TRIES and then throwing, ask DeviceMemoryManager
                        // (live, pool-aware) for the GPU with the most reclaimable free memory and
                        // retry there. This is the automatic "one GPU full -> use the other"
                        // failover; it fires only on the slow OOM path, so the common case is
                        // unaffected. Cross-device data is handled by DeviceAwareOpExecutioner.
                        if (!failedOver) {
                            int failedDevice = (selectedDevice != null && selectedDevice.getDeviceType().isGpu())
                                    ? selectedDevice.getDeviceIndex()
                                    : memoryManager.getCurrentDeviceId();
                            DeviceDescriptor failoverTarget = memoryManager.selectFailoverDevice(bytes, failedDevice);
                            if (failoverTarget != null && failoverTarget.getDeviceType().isGpu()
                                    && failoverTarget.getDeviceIndex() != failedDevice) {
                                if (savedDevice < 0) savedDevice = failedDevice; // restore original in finally
                                if (!DeviceAwareOpExecutioner.isInstalled()) DeviceAwareOpExecutioner.install();
                                memoryManager.switchDevice(failoverTarget.getDeviceIndex(), "OpaqueDataBuffer", "oom-failover");
                                selectedDevice = failoverTarget;
                                failedOver = true;
                            } else if (failoverTarget != null && failoverTarget.getDeviceType() == DeviceType.CPU
                                    && DeviceAwareOpExecutioner.isCpuExecutionAvailable()
                                    && safePinnedHostLimit(ops) <= 0L) {
                                log.debug("All GPUs full for {} bytes — spilling allocation to CPU host-only buffer", bytes);
                                return allocateHostOnlyDataBuffer(numElements, dataType, false, owner);
                            }
                        }
                    } else {
                        // Buffer is null but no error - shouldn't happen, but break to avoid infinite loop
                        break;
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new RuntimeException("Allocation interrupted", e);
                }
            }

            // if MAX_TRIES is over, we'll just throw an exception
            throw new RuntimeException("Allocation failed: [" + em + "] for amount of memory " + numElements * dataType.width() + " bytes");
        } finally {
            // Restore CUDA context to the original device — leaving it on a different
            // device would corrupt DSP streams, CUDA graphs, and all subsequent ops.
            if (savedDevice >= 0) {
                DeviceMemoryManager.getInstance().switchDevice(savedDevice, "OpaqueDataBuffer", "restore");
            }
        }
    }

    /**
     * Allocates a new InteropDataBuffer on the GPU with the most free memory,
     * and optionally marks it as constant to prevent deallocation before
     * DeallocatorService registration.
     *
     * @param numElements Number of elements
     * @param dataType Data type
     * @param allocateBoth Whether to allocate both host and device buffers
     * @param isConstant If true, marks the buffer as constant immediately to prevent deallocation
     * @return Allocated buffer with appropriate constant protection
     */
    public static OpaqueDataBuffer allocateDataBuffer(long numElements, @NonNull DataType dataType, boolean allocateBoth, boolean isConstant) {
        NativeBufferOwner owner = primaryBackendOwner();
        if (shouldAllocateHostOnlySpillover(allocationBytes(numElements, dataType), isConstant, DeviceMemoryManager.getInstance())) {
            return allocateHostOnlyDataBuffer(numElements, dataType, isConstant, owner);
        }
        NativeOps ops = owner.nativeOps();
        OpaqueDataBuffer buffer = null;
        int ec = 0;
        String em = null;
        long bytes = allocationBytes(numElements, dataType);
        DeviceDescriptor selectedDevice = null;

        DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();

        // Select the best GPU based on free memory before allocating.
        // Save and restore CUDA context around allocation.
        int savedDevice = -1;
        selectedDevice = selectDeviceForAllocation(bytes, memoryManager);
        if (selectedDevice != null && selectedDevice.getDeviceType().isGpu()) {
            int targetDevice = selectedDevice.getDeviceIndex();
            int currentDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            if (targetDevice >= 0 && currentDevice != targetDevice) {
                savedDevice = currentDevice;
                // Auto-install device-aware op executioner on first cross-device allocation
                // so that subsequent ops handle cross-device data correctly
                if (!DeviceAwareOpExecutioner.isInstalled()) {
                    DeviceAwareOpExecutioner.install();
                }
                DeviceMemoryManager.getInstance().switchDevice(targetDevice, "OpaqueDataBuffer", "allocate");
            }
        }

        // Tracks whether this allocation has already failed an OOM over to another GPU.
        boolean failedOver = false;

        try {
            for (int t = 0; t < MAX_TRIES; t++) {
                try {
                    long pinnedBefore = !isConstant && bytes > 0 ? safePinnedHostUsed(ops) : -1L;

                    // try to allocate data buffer
                    buffer = ops.allocateDataBuffer(numElements, dataType.toInt(), allocateBoth);

                    // Check if allocation succeeded
                    if(buffer != null && !buffer.isNull()) {
                        boolean landedInPinnedHost = pinnedBefore >= 0L && safePinnedHostUsed(ops) > pinnedBefore;
                        DeviceDescriptor ownedDevice = landedInPinnedHost && shouldRouteHostSpilloverToCpu()
                                ? DeviceDescriptor.cpu()
                                : (selectedDevice != null
                                        ? selectedDevice
                                        : resolveAllocationDevice(owner, buffer));
                        buffer.attachOwner(owner, ownedDevice);
                        buffer.retainReference();

                        // Register with DeallocatorService, marking as constant if requested
                        try {
                            registerWithDeallocatorService(buffer, isConstant, isConstant ? 0L : bytes);

                            // Track only an actual backend device allocation. Host memory has
                            // no compute-device descriptor and must not be synthesized as CPU.
                            if (!isConstant && buffer.allocationDevice != null) {
                                memoryManager.recordAllocation(buffer.allocationDevice, bytes);
                            }

                            // Capture trace if needed
                            if(ops.isFuncTrace())
                                buffer.captureTrace();

                            // Success - return the buffer
                            return buffer;
                        } catch (Exception regEx) {
                            // LEAK FIX: Clean up buffer if registration fails
                            ops.dbClose(buffer);
                            throw regEx;
                        }
                    }

                    // check error code
                    ec = ops.lastErrorCode();
                    if (ec != 0) {
                        em = ops.lastErrorMessage();

                        // Only invoke GC if Java heap is under pressure — GPU OOM is not helped by Java GC
                        gcIfHeapPressured();

                        // sleeping for 50ms to let any pending async frees complete
                        Thread.sleep(50);

                        // FAILOVER: the current GPU is out of memory. Instead of spinning on the
                        // same full device for MAX_TRIES and then throwing, ask DeviceMemoryManager
                        // (live, pool-aware) for the GPU with the most reclaimable free memory and
                        // retry there. This is the automatic "one GPU full -> use the other"
                        // failover; it fires only on the slow OOM path, so the common case is
                        // unaffected. Cross-device data is handled by DeviceAwareOpExecutioner.
                        if (!failedOver) {
                            int failedDevice = (selectedDevice != null && selectedDevice.getDeviceType().isGpu())
                                    ? selectedDevice.getDeviceIndex()
                                    : memoryManager.getCurrentDeviceId();
                            DeviceDescriptor failoverTarget = memoryManager.selectFailoverDevice(bytes, failedDevice);
                            if (failoverTarget != null && failoverTarget.getDeviceType().isGpu()
                                    && failoverTarget.getDeviceIndex() != failedDevice) {
                                if (savedDevice < 0) savedDevice = failedDevice; // restore original in finally
                                if (!DeviceAwareOpExecutioner.isInstalled()) DeviceAwareOpExecutioner.install();
                                memoryManager.switchDevice(failoverTarget.getDeviceIndex(), "OpaqueDataBuffer", "oom-failover");
                                selectedDevice = failoverTarget;
                                failedOver = true;
                            } else if (!isConstant && failoverTarget != null
                                    && failoverTarget.getDeviceType() == DeviceType.CPU
                                    && DeviceAwareOpExecutioner.isCpuExecutionAvailable()
                                    && safePinnedHostLimit(ops) <= 0L) {
                                log.debug("All GPUs full for {} bytes — spilling allocation to CPU host-only buffer", bytes);
                                return allocateHostOnlyDataBuffer(numElements, dataType, false, owner);
                            }
                        }
                    } else {
                        // Buffer is null but no error - shouldn't happen, but break to avoid infinite loop
                        break;
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new RuntimeException("Allocation interrupted", e);
                }
            }

            // if MAX_TRIES is over, we'll just throw an exception
            throw new RuntimeException("Allocation failed: [" + em + "] for amount of memory " + numElements * dataType.width() + " bytes");
        } finally {
            if (savedDevice >= 0) {
                DeviceMemoryManager.getInstance().switchDevice(savedDevice, "OpaqueDataBuffer", "restore");
            }
        }
    }

    public static OpaqueDataBuffer allocateDataBuffer(long numElements, @NonNull DataType dataType,
                                                      boolean allocateBoth,
                                                      @NonNull NativeBufferOwner owner) {
        return allocateOwnedDataBuffer(numElements, dataType, allocateBoth, false, owner);
    }

    public static OpaqueDataBuffer allocateDataBuffer(long numElements, @NonNull DataType dataType,
                                                      boolean allocateBoth, boolean isConstant,
                                                      @NonNull NativeBufferOwner owner) {
        return allocateOwnedDataBuffer(numElements, dataType, allocateBoth, isConstant, owner);
    }

    private static OpaqueDataBuffer allocateOwnedDataBuffer(long numElements, DataType dataType,
                                                            boolean allocateBoth, boolean isConstant,
                                                            NativeBufferOwner owner) {
        long bytes = allocationBytes(numElements, dataType);
        DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        if (shouldAllocateHostOnlySpillover(bytes, isConstant, memoryManager)) {
            return allocateHostOnlyDataBuffer(numElements, dataType, isConstant, owner);
        }
        owner.currentDevice();
        NativeOps ops = owner.nativeOps();
        String errorMessage = null;
        boolean failedOver = false;

        for (int attempt = 0; attempt < MAX_TRIES; attempt++) {
            long pinnedBefore = !isConstant && bytes > 0 ? safePinnedHostUsed(ops) : -1L;
            OpaqueDataBuffer buffer =
                    ops.allocateDataBuffer(numElements, dataType.toInt(), allocateBoth);
            if (buffer != null && !buffer.isNull()) {
                boolean landedInPinnedHost = pinnedBefore >= 0L && safePinnedHostUsed(ops) > pinnedBefore;
                DeviceDescriptor allocDev = landedInPinnedHost && shouldRouteHostSpilloverToCpu()
                        ? DeviceDescriptor.cpu()
                        : resolveAllocationDevice(owner, buffer);
                buffer.attachOwner(owner, allocDev);
                buffer.retainReference();
                try {
                    registerWithDeallocatorService(
                            buffer, isConstant, isConstant ? 0L : bytes);
                    if (!isConstant && buffer.allocationDevice != null) {
                        owner.recordAllocation(buffer.allocationDevice, bytes);
                    }
                    if (ops.isFuncTrace()) {
                        buffer.captureTrace();
                    }
                    return buffer;
                } catch (RuntimeException registrationFailure) {
                    ops.dbClose(buffer);
                    throw registrationFailure;
                }
            }

            int errorCode = ops.lastErrorCode();
            if (errorCode == 0) {
                break;
            }
            errorMessage = ops.lastErrorMessage();
            gcIfHeapPressured();
            if (!failedOver && !isConstant) {
                int failedDevice = owner.currentDevice();
                DeviceDescriptor failoverTarget = memoryManager.selectFailoverDevice(bytes, failedDevice);
                if (failoverTarget != null && failoverTarget.getDeviceType() == DeviceType.CPU
                        && DeviceAwareOpExecutioner.isCpuExecutionAvailable()
                        && safePinnedHostLimit(ops) <= 0L) {
                    log.debug("All accelerator devices full for {} bytes — spilling owned allocation to CPU host-only buffer", bytes);
                    return allocateHostOnlyDataBuffer(numElements, dataType, false, owner);
                }
                failedOver = true;
            }
            try {
                Thread.sleep(50);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Allocation interrupted", interrupted);
            }
        }

        throw new RuntimeException("Allocation failed: [" + errorMessage + "] for amount of memory "
                + bytes + " bytes");
    }

    /**
     * Allocates a host-only primary-backend {@link OpaqueDataBuffer} backed by native host memory
     * ({@code mallocHost}) wrapped via {@code dbCreateExternalDataBuffer(..., hostPtr, null)} with
     * {@code allocationDevice = DeviceDescriptor.cpu()}.
     *
     * <p>Zero GPU VRAM is allocated. If a GPU op later needs this buffer, {@code syncToSpecial()}
     * lazily stages it on the GPU; if a CPU spillover op consumes it, host pointers are bridged
     * directly with zero copy.</p>
     */
    public static OpaqueDataBuffer allocateHostOnlyDataBuffer(long numElements, @NonNull DataType dataType,
                                                              boolean isConstant, @NonNull NativeBufferOwner owner) {
        NativeOps ops = owner.nativeOps();
        long bytes = allocationBytes(numElements, dataType);
        Pointer hostPtr = null;
        if (bytes > 0) {
            hostPtr = ops.mallocHost(bytes, 0);
            if (hostPtr == null || hostPtr.isNull()) {
                throw new RuntimeException("Host-only CPU spillover allocation failed for " + bytes + " bytes");
            }
        }

        OpaqueDataBuffer buffer = null;
        boolean registered = false;
        boolean recordedAllocation = false;
        DeviceDescriptor cpuDevice = DeviceDescriptor.cpu();
        try {
            buffer = ops.dbCreateExternalDataBuffer(numElements, dataType.toInt(), hostPtr, null);
            if (buffer == null || buffer.isNull()) {
                throw new RuntimeException("dbCreateExternalDataBuffer failed for host-only spillover buffer of "
                        + bytes + " bytes: " + ops.lastErrorMessage());
            }
            buffer.attachOwner(owner, cpuDevice);
            buffer.retainReference();
            if (!isConstant && bytes > 0) {
                owner.recordAllocation(cpuDevice, bytes);
                recordedAllocation = true;
            }
            registerWithDeallocatorService(buffer, isConstant, isConstant ? 0L : bytes, hostPtr);
            registered = true;
            if (ops.isFuncTrace()) {
                buffer.captureTrace();
            }
            return buffer;
        } catch (RuntimeException e) {
            if (registered && buffer != null && !buffer.isNull()) {
                // Buffer and owned host pointer are already tracked by DeallocatorService:
                // release through closeBuffer() so claimRelease() and releaseOwnedHostMemory()
                // run at most once and GC can never double-free them.
                try {
                    buffer.closeBuffer();
                } catch (Throwable ignored) {
                }
            } else {
                if (recordedAllocation) {
                    try {
                        owner.recordDeallocation(cpuDevice, bytes);
                    } catch (Throwable ignored) {
                    }
                }
                if (buffer != null && !buffer.isNull()) {
                    try {
                        ops.dbClose(buffer);
                    } catch (Throwable ignored) {
                    }
                }
                if (hostPtr != null && !hostPtr.isNull()) {
                    try {
                        ops.freeHost(hostPtr);
                    } catch (Throwable ignored) {
                    }
                }
            }
            throw e;
        }
    }

    public static OpaqueDataBuffer mmapHostDataBuffer(@NonNull MappedByteBuffer mapping, Pointer mappedPointer,
                                                      long numElements, @NonNull DataType dataType,
                                                      boolean isConstant) {
        return mmapHostDataBuffer(mapping, mappedPointer, numElements, dataType, isConstant, primaryBackendOwner());
    }

    /**
     * Wraps an OS memory-mapped file region ({@link MappedByteBuffer}) as a zero-copy, zero-VRAM,
     * CPU-owned {@link OpaqueDataBuffer}.
     *
     * <p>Zero GPU memory is allocated. The {@link MappedByteBuffer} is strongly retained by
     * {@link OpaqueDataBufferDeallocator} until this buffer is explicitly closed or garbage-collected
     * (so the OS mapping is never unmapped while native code references it), and {@code freeHost}
     * is never invoked on the mapped address.</p>
     */
    public static OpaqueDataBuffer mmapHostDataBuffer(@NonNull MappedByteBuffer mapping, Pointer mappedPointer,
                                                      long numElements, @NonNull DataType dataType,
                                                      boolean isConstant, @NonNull NativeBufferOwner owner) {
        NativeOps ops = owner.nativeOps();
        long bytes = allocationBytes(numElements, dataType);
        if (bytes > mapping.capacity()) {
            throw new IllegalArgumentException("MappedByteBuffer capacity (" + mapping.capacity()
                    + " bytes) is smaller than required " + bytes + " bytes for "
                    + numElements + " elements of " + dataType);
        }
        Pointer primaryPtr = mappedPointer != null && !mappedPointer.isNull()
                ? mappedPointer
                : new BytePointer(mapping);
        if (bytes > 0 && (primaryPtr == null || primaryPtr.isNull())) {
            throw new IllegalStateException("Failed to obtain native address for MappedByteBuffer");
        }

        OpaqueDataBuffer buffer = null;
        boolean registered = false;
        boolean recordedAllocation = false;
        DeviceDescriptor cpuDevice = DeviceDescriptor.cpu();
        try {
            buffer = isConstant
                    ? ops.dbCreateConstantExternalDataBuffer(numElements, dataType.toInt(), primaryPtr, null)
                    : ops.dbCreateExternalDataBuffer(numElements, dataType.toInt(), primaryPtr, null);
            if (buffer == null || buffer.isNull()) {
                throw new RuntimeException("dbCreateExternalDataBuffer failed for mmap host buffer of "
                        + bytes + " bytes: " + ops.lastErrorMessage());
            }
            buffer.attachOwner(owner, cpuDevice);
            buffer.retainReference();
            ops.dbTickHostWrite(buffer);
            if (!isConstant && bytes > 0) {
                owner.recordAllocation(cpuDevice, bytes);
                recordedAllocation = true;
            }
            registerWithDeallocatorService(buffer, isConstant, isConstant ? 0L : bytes, null, mapping);
            registered = true;
            if (ops.isFuncTrace()) {
                buffer.captureTrace();
            }
            return buffer;
        } catch (RuntimeException e) {
            if (registered && buffer != null && !buffer.isNull()) {
                try {
                    buffer.closeBuffer();
                } catch (Throwable ignored) {
                }
            } else {
                if (recordedAllocation) {
                    try {
                        owner.recordDeallocation(cpuDevice, bytes);
                    } catch (Throwable ignored) {
                    }
                }
                if (buffer != null && !buffer.isNull()) {
                    try {
                        ops.dbClose(buffer);
                    } catch (Throwable ignored) {
                    }
                }
            }
            throw e;
        }
    }

    private static boolean shouldAllocateHostOnlySpillover(long bytes, boolean isConstant,
                                                           DeviceMemoryManager memoryManager) {
        return !isConstant && isCpuSpilloverAllocationActive();
    }

    private static boolean shouldRouteHostSpilloverToCpu() {
        if (!DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
            return false;
        }
        DeviceRoutingConfiguration routing = DeviceRoutingConfiguration.current();
        return routing != null && routing.isAutoFallbackEnabled();
    }

    private static long safePinnedHostUsed(NativeOps ops) {
        try {
            return ops.getPinnedHostBytesUsed();
        } catch (Throwable ignored) {
            return -1L;
        }
    }

    private static long safePinnedHostLimit(NativeOps ops) {
        try {
            return ops.getPinnedHostBytesLimit();
        } catch (Throwable ignored) {
            return 0L;
        }
    }

    /**
     * This method expands buffer, and copies content to the new buffer
     *
     * PLEASE NOTE: if InteropDataBuffer doesn't own actual buffers - original pointers won't be released
     * @param numElements
     */
    public void expand(long numElements) {
        NativeOps ops = nativeOps();
        int ec = 0;
        String em = null;

        for (int t = 0; t < MAX_TRIES; t++) {
            try {
                // try to expand the buffer
                ops.dbExpand(this, numElements);

                // check error code
                ec = ops.lastErrorCode();
                if (ec == 0) {
                    // Success
                    return;
                }
                
                em = ops.lastErrorMessage();

                // Only invoke GC if Java heap is under pressure — GPU OOM is not helped by Java GC
                gcIfHeapPressured();

                Thread.sleep(50);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Expansion interrupted", e);
            }
        }

        // if MAX_TRIES is over, we'll just throw an exception
        throw new RuntimeException("DataBuffer expansion failed: [" + em + "]");
    }

    /**
     * This method creates a view out of this InteropDataBuffer
     *
     * MEMORY LEAK FIX: Clean up failed view buffers in retry loop
     *
     * @param bytesLength Length in bytes
     * @return View buffer registered with DeallocatorService
     */
    public OpaqueDataBuffer createView(long bytesLength) {
        NativeOps ops = nativeOps();
        OpaqueDataBuffer buffer = null;
        int ec = 0;
        String em = null;

        for (int t = 0; t < MAX_TRIES; t++) {
            try {
                buffer = ops.dbCreateView(this, bytesLength);

                // Check if view creation succeeded
                if(buffer != null && !buffer.isNull()) {
                    buffer.attachOwner(requireBackendOwner(), allocationDevice);
                    // Prevent JavaCPP's NativeDeallocator from running on this buffer.
                    // Without retainReference(), BOTH JavaCPP's DeallocatorThread AND our
                    // DeallocatorService would try to free this buffer, causing a double-free
                    // that corrupts glibc heap metadata (manifests as "corrupted size vs.
                    // prev_size in fastbins" or SIGSEGV in _int_free).
                    // retainReference() does NOT prevent GC - it only disables JavaCPP's
                    // own deallocator. Our DeallocatorService (PhantomReference-based) still works.
                    buffer.retainReference();

                    // Register with DeallocatorService
                    try {
                        registerWithDeallocatorService(buffer);
                        
                        if(ops.isFuncTrace())
                            buffer.captureTrace();
                        
                        // Success - return the buffer
                        return buffer;
                    } catch (Exception regEx) {
                        // LEAK FIX: Clean up buffer if registration fails
                        ops.dbClose(buffer);
                        throw regEx;
                    }
                }
                
                // check error code
                ec = ops.lastErrorCode();

                if (ec != 0) {
                    em = ops.lastErrorMessage();

                    // Only invoke GC if Java heap is under pressure — GPU OOM is not helped by Java GC
                    gcIfHeapPressured();

                    // sleeping to let any pending async frees complete
                    Thread.sleep(50);
                } else {
                    // Buffer is null but no error - shouldn't happen, but break to avoid infinite loop
                    break;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("View creation interrupted", e);
            }
        }

        // if MAX_TRIES is over, we'll just throw an exception
        throw new RuntimeException("DataBuffer view creation failed: [" + em + "]");
    }

    public long numElements() {
        return nativeOps().dbBufferLength(this);
    }

    /**
     * This method returns pointer to linear buffer, primary one.
     * @return
     */
    public Pointer primaryBuffer() {
        return nativeOps().dbPrimaryBuffer(this);
    }

    /**
     * This method returns pointer to special buffer, device one, if any.
     * @return
     */
    public Pointer specialBuffer() {
        return nativeOps().dbSpecialBuffer(this);
    }

    /**
     * This method returns deviceId of this DataBuffer
     * @return
     */
    public int deviceId() {
        return nativeOps().dbDeviceId(this);
    }

    /**
     * This method allows to set external pointer as primary buffer.
     *
     * PLEASE NOTE: if InteropDataBuffer owns current memory buffer, it will be released
     * @param ptr
     * @param numElements
     */
    public void setPrimaryBuffer(Pointer ptr, long numElements) {
        //note we call print here because dbSetPrimaryBuffer can deallocate on the c++ side
        printAllocationTraceIfNeeded();
        nativeOps().dbSetPrimaryBuffer(this, ptr, numElements);
    }

    /**
     * This method allows to set external pointer as special buffer.
     *
     * PLEASE NOTE: if InteropDataBuffer owns current memory buffer, it will be released
     * @param ptr
     * @param numElements
     */
    public void setSpecialBuffer(Pointer ptr, long numElements) {
        //note we call print here because dbSetSpecialBuffer can deallocate on the c++ side
        printAllocationTraceIfNeeded();
        nativeOps().dbSetSpecialBuffer(this, ptr, numElements);
    }

    /**
     * This method synchronizes device memory
     */
    public void syncToSpecial() {
        nativeOps().dbSyncToSpecial(this);
    }
    public void migrate() {
        NativeBufferOwner owner = requireBackendOwner();
        DeviceDescriptor previousDevice = allocationDevice;
        owner.nativeOps().dbMigrate(this);
        DeviceDescriptor nextDevice = resolveAllocationDevice(owner, this);
        allocationDevice = nextDevice;
        if (deallocator != null) {
            deallocator.updateAllocationDevice(nextDevice);
        }
        long bytes = deallocator != null ? deallocator.getAllocationBytes() : 0L;
        if (bytes > 0 && previousDevice != null && nextDevice != null
                && !previousDevice.getDeviceId().equals(nextDevice.getDeviceId())) {
            owner.recordDeallocation(previousDevice, bytes);
            owner.recordAllocation(nextDevice, bytes);
        }
    }

    /**
     * This method synchronizes host memory
     */
    public void syncToPrimary() {
        nativeOps().dbSyncToPrimary(this);
    }

    public void printAllocationTraceIfNeeded() {
        if(allocationTrace != null && Nd4j.getEnvironment().isFuncTracePrintAllocate()) {
            log.debug("Java side allocation trace: \n {}", allocationTrace);
        }
    }

    // Diagnostics: track closeBuffer outcomes
    private static final java.util.concurrent.atomic.AtomicLong dbCloseCallCount = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong dbCloseSkipShutdown = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong dbCloseSkipNull = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong dbCloseSkipExplicit = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong dbCloseSkipMark = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong dbCloseSuccess = new java.util.concurrent.atomic.AtomicLong();

    public static String getCloseBufferStats() {
        return String.format("closeBuffer stats: calls=%d, dbClose=%d, skipShutdown=%d, skipNull=%d, skipExplicit=%d, skipMark=%d",
                dbCloseCallCount.get(), dbCloseSuccess.get(), dbCloseSkipShutdown.get(),
                dbCloseSkipNull.get(), dbCloseSkipExplicit.get(), dbCloseSkipMark.get());
    }

    public static void resetCloseBufferStats() {
        dbCloseCallCount.set(0);
        dbCloseSkipShutdown.set(0);
        dbCloseSkipNull.set(0);
        dbCloseSkipExplicit.set(0);
        dbCloseSkipMark.set(0);
        dbCloseSuccess.set(0);
    }

    public void closeBuffer() {
        dbCloseCallCount.incrementAndGet();

        // During JVM shutdown, use GPU-only free (no host free) to avoid SIGABRT
        // from corrupted heap metadata caused by C++ op buffer overruns.
        // freeGpuOnly releases GPU memory via cudaFreeAsync and uses madvise(MADV_DONTNEED)
        // to release host physical pages without calling free().
        if (DeallocatorService.getShutdownInProgress().get()) {
            dbCloseSkipShutdown.incrementAndGet();
            if (!this.isNull() && tryMarkForDeallocation()) {
                try {
                    nativeOps().dbFreeBuffersOnly(this);
                    this.setNull();
                    if (deallocator != null) {
                        deallocator.markDeallocated();
                    }
                } catch (Throwable t) {
                    // Ignore - JVM is shutting down, OS will reclaim all memory
                }
            }
            return;
        }

        if (this.isNull() || explicitlyClosed) {
            if (this.isNull()) dbCloseSkipNull.incrementAndGet();
            else dbCloseSkipExplicit.incrementAndGet();
            return;
        }

        synchronized (this) {
            if (explicitlyClosed) {
                dbCloseSkipExplicit.incrementAndGet();
                return;
            }
            explicitlyClosed = true;
        }

        // Explicit close, backend deallocators and the PhantomReference cleanup action all claim
        // the release through tryMarkForDeallocation(), so the data is freed exactly once. The
        // native wrapper stays allocated: this facade may still be referenced, and the cleanup
        // action frees the wrapper once it is unreachable.
        if (!this.isNull() && tryMarkForDeallocation()) {
            try {
                printAllocationTraceIfNeeded();
                if (Nd4j.getEnvironment().isFuncTracePrintDeallocate()) {
                    log.debug("Java side deallocation current trace: \n {}", currentTrace());
                }
                long allocationBytes = deallocator != null ? deallocator.getAllocationBytes() : 0L;
                DeviceDescriptor deallocationDevice = allocationBytes > 0 ? allocationDevice : null;
                // Second shutdown check: if shutdown started after the initial check,
                // use GPU-only free to avoid host free() discovering corrupted metadata.
                if (DeallocatorService.getShutdownInProgress().get()) {
                    nativeOps().dbFreeBuffersOnly(this);
                } else {
                    nativeOps().dbClose(this);
                    if (deallocator != null) {
                        deallocator.releaseOwnedHostMemory();
                    }
                }
                dbCloseSuccess.incrementAndGet();
                this.setNull();

                if (allocationBytes > 0 && deallocationDevice != null) {
                    requireBackendOwner().recordDeallocation(deallocationDevice, allocationBytes);
                }
            } catch (Exception e) {
                log.error("Error in closeBuffer dbClose", e);
            }
        } else {
            dbCloseSkipMark.incrementAndGet();
        }
    }

    /**
     * Atomically attempts to mark this buffer for deallocation.
     * This method ensures that only one deallocator (either CudaDeallocator or
     * OpaqueDataBufferDeallocator) can successfully claim the right to deallocate
     * this buffer, preventing double-free errors.
     *
     * @return true if this call successfully marked the buffer for deallocation,
     *         false if the buffer was already marked (another deallocator claimed it)
     */
    public boolean tryMarkForDeallocation() {
        // A registered buffer claims through its deallocator, which the cleanup action shares.
        // JavaCPP creates facades for pointers returned from native code without running field
        // initializers, which leaves markedForDeallocation null
        OpaqueDataBufferDeallocator registered = deallocator;
        if (registered != null) {
            return registered.claimRelease();
        }
        if (markedForDeallocation == null) {
            return true; // treat as first claim so caller proceeds with cleanup
        }
        return markedForDeallocation.compareAndSet(false, true);
    }

    /**
     * Checks if this buffer has been marked for deallocation.
     *
     * For JavaCPP-created instances (via native pointer wrapping), the markedForDeallocation
     * field may be null because Java field initializers don't run for JavaCPP-allocated
     * objects. In that case, fall back to checking explicitlyClosed which IS set correctly
     * during closeBuffer().
     *
     * @return true if the buffer has been marked for deallocation
     */
    public boolean isMarkedForDeallocation() {
        // Check explicitlyClosed first — this is correctly set during closeBuffer()
        // even for JavaCPP-created instances where markedForDeallocation may be null.
        if (explicitlyClosed) {
            return true;
        }
        OpaqueDataBufferDeallocator registered = deallocator;
        if (registered != null && registered.isReleaseClaimed()) {
            return true;
        }
        if (markedForDeallocation == null) {
            return false;
        }
        return markedForDeallocation.get();
    }

    /**
     * Gets the deallocator associated with this OpaqueDataBuffer.
     *
     * @return The deallocator or null if not registered
     */
    public OpaqueDataBufferDeallocator getDeallocator() {
        return deallocator;
    }

    /**
     * Marks this buffer as constant (immutable).
     * Constant buffers are never freed by the DeallocatorService because they
     * wrap cached/shared data that has a different lifecycle.
     *
     * This should be called for buffers that wrap cached shape info pointers
     * or other constant data that should not be deallocated when the Java
     * wrapper is garbage collected.
     *
     * @param isConstant true to mark as constant, false otherwise
     */
    public void setConstant(boolean isConstant) {
        if (this.isNull()) {
            return;
        }

        boolean nativeSuccess = nativeOps().dbSetConstant(this, isConstant);

        if (!nativeSuccess) {
            // The native buffer was already closed - this is a race condition!
            // The buffer was deallocated by GC before we could mark it constant.
            // This typically means the buffer was not protected by registerPendingConstant().
            //
            // We throw an exception here instead of silently continuing because:
            // 1. Silently continuing would cause use-after-free later
            // 2. The caller needs to know their buffer was freed
            // 3. This helps diagnose race conditions in buffer lifecycle management
            throw new IllegalStateException(
                "RACE CONDITION DETECTED: Failed to set constant flag on buffer at " + this.address() +
                " because it was already freed by GC. This indicates a bug in buffer lifecycle management. " +
                "The buffer should have been created with isConstant=true to prevent this race condition.");
        }

        if (isConstant) {
            this.retainReference();
        }

        // Also set the constant flag on the Java-side deallocator.
        // This prevents ND4J's DeallocatorService from trying to deallocate this buffer.
        if (deallocator != null) {
            deallocator.setConstant(isConstant);
        }
    }

    private static long allocationBytes(long numElements, DataType dataType) {
        if (numElements == 0) {
            return dataType.width();
        }
        return numElements * dataType.width();
    }

    private static DeviceDescriptor resolveAllocationDevice(OpaqueDataBuffer buffer) {
        return resolveAllocationDevice(buffer.requireBackendOwner(), buffer);
    }

    private static DeviceDescriptor resolveAllocationDevice(NativeBufferOwner owner,
                                                            OpaqueDataBuffer buffer) {
        int deviceId = owner.nativeOps().dbDeviceId(buffer);
        return deviceId >= 0 ? owner.deviceDescriptor(deviceId) : null;
    }

    /**
     * Process-primary backend owner. Public so callers that wrap natively
     * returned handles on inherently primary-backend-scoped paths (e.g.
     * DspHandle staging reads through NativeOpsHolder) can attach the same
     * owner the buffer factories use.
     */
    public static NativeBufferOwner primaryOwner() {
        return primaryBackendOwner();
    }

    private static final Object PRIMARY_OWNER_LOCK = new Object();
    private static volatile PrimaryBackendOwner cachedPrimaryOwner;

    /**
     * Returns the one owner of the process-primary backend. Owners are compared by
     * identity (an {@link OpaqueNDArrayArr} requires every array to share its owner),
     * so a new owner per buffer would make any two buffers look like different backends.
     * A new owner is created only when the backend itself is re-initialized.
     */
    private static NativeBufferOwner primaryBackendOwner() {
        final NativeOps nativeOps = Nd4j.getNativeOps();
        final AffinityManager affinityManager = Nd4j.getAffinityManager();
        PrimaryBackendOwner owner = cachedPrimaryOwner;
        if (owner != null && owner.isFor(nativeOps, affinityManager)) {
            return owner;
        }
        synchronized (PRIMARY_OWNER_LOCK) {
            owner = cachedPrimaryOwner;
            if (owner == null || !owner.isFor(nativeOps, affinityManager)) {
                owner = new PrimaryBackendOwner(nativeOps, affinityManager,
                        Nd4j.getDeallocatorService(), DeviceMemoryManager.getInstance());
                cachedPrimaryOwner = owner;
            }
            return owner;
        }
    }

    /**
     * Owner of the process-primary backend, identified by its NativeOps and
     * AffinityManager. The executioner is looked up on each commit because backend
     * initialization and {@link DeviceAwareOpExecutioner#install()} replace it at runtime.
     */
    private static final class PrimaryBackendOwner implements NativeBufferOwner {
        private final NativeOps nativeOps;
        private final AffinityManager affinityManager;
        private final DeallocatorService deallocatorService;
        private final DeviceMemoryManager deviceMemoryManager;

        private PrimaryBackendOwner(NativeOps nativeOps, AffinityManager affinityManager,
                                    DeallocatorService deallocatorService,
                                    DeviceMemoryManager deviceMemoryManager) {
            this.nativeOps = nativeOps;
            this.affinityManager = affinityManager;
            this.deallocatorService = deallocatorService;
            this.deviceMemoryManager = deviceMemoryManager;
        }

        private boolean isFor(NativeOps nativeOps, AffinityManager affinityManager) {
            return this.nativeOps == nativeOps && this.affinityManager == affinityManager;
        }

        @Override
        public NativeOps nativeOps() {
            return nativeOps;
        }

        @Override
        public DeallocatorService deallocatorService() {
            return deallocatorService;
        }

        @Override
        public int currentDevice() {
            return affinityManager.getDeviceForCurrentThread();
        }

        @Override
        public int deviceCount() {
            return affinityManager.getNumberOfDevices();
        }

        @Override
        public void setDevice(int deviceId) {
            affinityManager.setDeviceForCurrentThread(deviceId);
        }

        @Override
        public void commit() {
            // Looked up fresh rather than cached on this owner: backend reinitialization /
            // DeviceAwareOpExecutioner#install() can replace the executioner at runtime, and a
            // buffer may hold this owner reference long past that point.
            Nd4j.getExecutioner().commit();
        }

        @Override
        public void prepareRelease() {
            // The primary backend's executioner knows whether its native release is stream-ordered.
            Nd4j.getExecutioner().prepareRelease();
        }

        @Override
        public DeviceDescriptor deviceDescriptor(int deviceId) {
            return affinityManager.getDeviceDescriptor(deviceId);
        }

        @Override
        public void recordAllocation(DeviceDescriptor device, long bytes) {
            deviceMemoryManager.recordAllocation(device, bytes);
        }

        @Override
        public void recordDeallocation(DeviceDescriptor device, long bytes) {
            deviceMemoryManager.recordDeallocation(device, bytes);
        }
    }

    private static DeviceDescriptor selectDeviceForAllocation(long bytes, DeviceMemoryManager memoryManager) {
        // Always allocate on the current device. The C++ CudaMemoryPool handles OOM
        // correctly: trim pool (releases reserved-but-unused memory back to driver) →
        // retry on same device → failover to other devices only as last resort.
        //
        // Java-level routing based on cudaMemGetInfo is WRONG because it doesn't
        // account for pool-reserved memory that is reclaimable by trim. cudaMemGetInfo
        // reports pool-reserved as "used" even though it's instantly reclaimable,
        // causing false OOM detection and unnecessary cross-device routing that then
        // fails with "invalid argument" on non-peer transfers.
        int currentDeviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        DeviceDescriptor currentDevice = memoryManager.getRegisteredDevice(currentDeviceId);
        return currentDevice != null ? currentDevice :
            memoryManager.selectDevice(bytes, DeviceMemoryManager.DeviceRoutingPolicy.MOST_FREE);
    }

    /**
     * Returns whether this buffer is marked as constant.
     *
     * @return true if constant, false otherwise
     */
    public boolean isConstant() {
        return deallocator != null && deallocator.isConstant();
    }
}
