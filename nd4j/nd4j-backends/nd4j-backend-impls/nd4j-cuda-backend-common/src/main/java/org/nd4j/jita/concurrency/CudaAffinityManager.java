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

package org.nd4j.jita.concurrency;

import lombok.NonNull;
import lombok.val;
import org.nd4j.jita.allocator.impl.AllocationPoint;
import org.nd4j.jita.allocator.impl.AtomicAllocator;
import org.nd4j.jita.conf.CudaEnvironment;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.concurrency.BasicAffinityManager;
import org.nd4j.linalg.api.device.CudaDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceContext;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.MultiGpuTracer;
import org.nd4j.linalg.api.device.StubDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.jcublas.buffer.BaseCudaDataBuffer;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * AffinityManager implementation for CUDA.
 *
 * This implementation recognizes both GPU devices (device IDs &gt;= 0) and the CPU
 * as a valid device (CPU_DEVICE_ID = -1). This allows seamless data transfer between
 * CPU and GPU memory, enabling hybrid CPU-GPU computation patterns.
 *
 * @author raver119@gmail.com
 */
public class CudaAffinityManager extends BasicAffinityManager {
    private static Logger logger = LoggerFactory.getLogger(CudaAffinityManager.class);

    private final Map<Long, Integer> affinityMap = new ConcurrentHashMap<>();
    private ThreadLocal<AtomicBoolean> affiliated = new ThreadLocal<>();

    private AtomicInteger numberOfDevices = new AtomicInteger(-1);

    private final Map<Integer, DeviceDescriptor> physicalDeviceDescriptors = new ConcurrentHashMap<>();

    private final CudaDeviceContextProvider contextProvider;

    /** The type of every GPU this manager owns, resolved once from the active backend. */
    private volatile DeviceType gpuDeviceType;

    public CudaAffinityManager() {
        super();
        contextProvider = new CudaDeviceContextProvider(affinityMap);
        DeviceMemoryManager.getInstance().setContextProvider(contextProvider);
        logger.debug("CudaAffinityManager initialized - CPU device ID: {}", CPU_DEVICE_ID);
    }

    /**
     * Checks if the given device ID represents the CPU.
     *
     * @param deviceId the device ID to check
     * @return true if the device is CPU (deviceId == -1), false otherwise
     */
    @Override
    public boolean isCpuDevice(int deviceId) {
        return deviceId == CPU_DEVICE_ID;
    }

    /**
     * Returns the device type for the given device ID.
     *
     * @param deviceId the device ID to query
     * @return CPU for deviceId == -1; for deviceId &gt;= 0 the active backend's declared GPU type
     *         (CUDA_GPU on nd4j-cuda, ROCM_GPU on nd4j-zluda), the same identity its device
     *         descriptors carry
     */
    @Override
    public DeviceType getDeviceType(int deviceId) {
        if (deviceId == CPU_DEVICE_ID) {
            return DeviceType.CPU;
        }
        return gpuDeviceType();
    }

    /**
     * One identity per backend: this manager serves both CUDA and ZLUDA (the CUDA ABI over AMD),
     * so the GPU type is the active backend's {@code device.type}, not a constant. Device
     * descriptors, the device registry and the DeviceAwareOpExecutioner primary key all key on it;
     * a hardwired CUDA_GPU made every ZLUDA executioner lookup miss its primary.
     */
    private DeviceType gpuDeviceType() {
        DeviceType resolved = gpuDeviceType;
        if (resolved == null) {
            resolved = Nd4j.getBackendDeviceType();
            if (resolved == null || !resolved.isGpu()) {
                throw new IllegalStateException("CudaAffinityManager needs a GPU device.type from the active backend, "
                        + "but it declares " + resolved);
            }
            gpuDeviceType = resolved;
        }
        return resolved;
    }

    /**
     * Resolve physical device properties from the active backend's NativeOps rather than the
     * generic CUDA descriptor factory, whose values are estimates for logical descriptors.
     * Stub descriptors are returned unchanged so explicit multi-device test topologies remain
     * authoritative. CPU and non-GPU descriptors retain the base affinity behavior.
     */
    @Override
    public DeviceDescriptor getDeviceDescriptor(int deviceId) {
        if (deviceId == CPU_DEVICE_ID) {
            return super.getDeviceDescriptor(deviceId);
        }

        for (DeviceDescriptor registered : DeviceMemoryManager.getInstance().getRegisteredDevices()) {
            if (registered instanceof StubDeviceDescriptor
                    && registered.getDeviceIndex() == deviceId
                    && registered.getDeviceType().isGpu()) {
                return registered;
            }
        }

        return physicalDeviceDescriptors.computeIfAbsent(deviceId, this::loadPhysicalDeviceDescriptor);
    }

    private DeviceDescriptor loadPhysicalDeviceDescriptor(int deviceId) {
        if (deviceId < 0) {
            throw new IllegalArgumentException("GPU device id must be non-negative: " + deviceId);
        }

        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        if (nativeOps == null) {
            throw new IllegalStateException("Cannot resolve physical GPU properties: active NativeOps is unavailable");
        }
        int deviceCount = nativeOps.getAvailableDevices();
        if (deviceId >= deviceCount) {
            throw new IllegalArgumentException("GPU device id " + deviceId
                    + " is outside the active backend's available device range [0, " + deviceCount + ")");
        }

        String backendId = Nd4j.getBackend() == null ? null : Nd4j.getBackend().getBackendId();
        if (backendId == null) {
            throw new IllegalStateException("Cannot resolve physical GPU properties before backend selection");
        }
        String deviceName = nativeOps.getDeviceName(deviceId);
        long totalMemory = nativeOps.getDeviceTotalMemory(deviceId);
        if (deviceName == null || deviceName.trim().isEmpty() || totalMemory <= 0) {
            throw new IllegalStateException("Active backend returned incomplete physical properties for GPU "
                    + deviceId + ": name=" + deviceName + ", totalMemory=" + totalMemory);
        }
        boolean defaultDevice = defaultDeviceIndex(nativeOps, deviceCount) == deviceId;

        if ("zluda".equalsIgnoreCase(backendId)) {
            // ZLUDA exposes a CUDA ABI over AMD hardware. Its ABI major/minor fields are not
            // NVIDIA SM capability, so report ROCm identity and leave compute metadata unknown.
            // The same descriptor JZludaBackend.discoverDevices() registers, so both agree on zluda:rocm:<index>.
            return new ZludaDeviceDescriptor(deviceId, deviceName, defaultDevice, totalMemory, nativeOps);
        }
        if (!"cuda".equalsIgnoreCase(backendId)) {
            throw new IllegalStateException("CudaAffinityManager cannot resolve physical GPU properties for backend "
                    + backendId);
        }

        int major = nativeOps.getDeviceMajor(deviceId);
        int minor = nativeOps.getDeviceMinor(deviceId);
        if (major <= 0 || minor < 0) {
            throw new IllegalStateException("Active CUDA backend returned invalid compute capability for GPU "
                    + deviceId + ": " + major + "." + minor);
        }

        int computeUnits = 0;
        long memoryBandwidth = 0;
        for (DeviceDescriptor registered : DeviceMemoryManager.getInstance().getRegisteredDevices()) {
            if (registered instanceof CudaDeviceDescriptor
                    && registered.getDeviceType() == DeviceType.CUDA_GPU
                    && registered.getDeviceIndex() == deviceId) {
                CudaDeviceDescriptor discovered = (CudaDeviceDescriptor) registered;
                if (discovered.getMajorVersion() == major
                        && discovered.getMinorVersion() == minor
                        && deviceName.equals(discovered.getDeviceName())
                        && totalMemory == discovered.getTotalMemory()) {
                    // Preserve the existing backend discovery estimates only when the immutable
                    // physical identity fields match the active NativeOps authority exactly.
                    computeUnits = discovered.getComputeUnits();
                    memoryBandwidth = discovered.getMemoryBandwidth();
                    break;
                }
            }
        }

        return new CudaDeviceDescriptor("cuda", deviceId, deviceName, defaultDevice,
                major, minor, computeUnits, totalMemory, memoryBandwidth) {
            @Override
            public long getAvailableMemory() {
                return Math.max(0L, nativeOps.getDeviceFreeMemory(deviceId));
            }
        };
    }

    /** The device with the most total memory (the first on a tie): the default device of a CUDA-ABI backend. */
    static int defaultDeviceIndex(NativeOps nativeOps, int deviceCount) {
        int defaultDevice = 0;
        long largestMemory = Long.MIN_VALUE;
        for (int device = 0; device < deviceCount; device++) {
            long totalMemory = nativeOps.getDeviceTotalMemory(device);
            if (totalMemory > largestMemory) {
                largestMemory = totalMemory;
                defaultDevice = device;
            }
        }
        return defaultDevice;
    }

    /**
     * Returns deviceId for current thread.
     *
     * First call selects the GPU with the most free memory via DeviceMemoryManager.
     * Subsequent calls return the cached device. Device can be changed explicitly via
     * {@link DeviceMemoryManager#switchDevice(int, String, String)} or {@link #refreshDeviceForCurrentThread()}.
     *
     * @return device ID for current thread
     */
    @Override
    public Integer getDeviceForCurrentThread() {
        long threadId = Thread.currentThread().getId();
        Integer deviceId = affinityMap.get(threadId);
        if (deviceId != null) {
            return deviceId;
        }

        RuntimeException lastException = null;
        int attempts = Math.max(1, CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().size());
        for (int i = 0; i < attempts; i++) {
            deviceId = getNextDevice(threadId);
            try {
                // CudaDeviceContextProvider owns both the native switch and the affinity-map
                // transaction. Do not pre-publish or erase the mapping here: on a partial native
                // failure the provider reconciles it to CUDA's actual current device.
                contextProvider.switchDevice(deviceId, "CudaAffinityManager.getDeviceForCurrentThread", "first-time-init");
                return deviceId;
            } catch (RuntimeException e) {
                lastException = e;
                logger.warn("Failed to set CUDA device [{}] for thread [{}]: {}", deviceId, threadId, e.getMessage());
                if (deviceId != null && deviceId >= 0) {
                    CudaEnvironment.getInstance().getConfiguration().banDevice(deviceId);
                }
            }
        }

        throw new RuntimeException("No usable CUDA devices available for thread " + threadId, lastException);
    }

    /**
     * Force re-evaluation of device assignment for the current thread.
     * Selects the GPU with the most free memory. Call this at strategic points
     * (e.g., between inference batches) to rebalance across GPUs.
     *
     * @return newly selected device ID
     */
    @Override
    public Integer refreshDeviceForCurrentThread() {
        long threadId = Thread.currentThread().getId();
        affinityMap.remove(threadId);
        return getDeviceForCurrentThread();
    }

    /**
     * This method returns deviceId for a given thread
     * @return
     */
    @Override
    public Integer getDeviceForThread(long threadId) {
        Integer id = affinityMap.get(threadId);
        if (id == null) {
            // if this is current thread - we're still able to fetch id from native side, and update map
            if (threadId == Thread.currentThread().getId()) {
                id = getDeviceForCurrentThread();
            } else
                // TODO: we should get rid of this method, and forbid such kind of queries
                throw new RuntimeException("Affinity for thread [" + threadId + "] wasn't defined yet");
        }

        return id;
    }

    /**
     * Explicitly binds the current thread through CUDA's single device-context authority.
     * Updating only {@link #affinityMap} is not sufficient: native allocations and launch
     * contexts would remain on the previous device while Java reported the new one.
     *
     * @param deviceId the device ID to set
     */
    @Override
    public void setDeviceForCurrentThread(int deviceId) {
        contextProvider.switchDevice(
                deviceId, CudaAffinityManager.class.getName(), "setDeviceForCurrentThread");
        logger.debug("CudaAffinityManager: thread {} bound to device {}",
                Thread.currentThread().getId(), deviceId);
    }


    /**
     * Selects the best available GPU device for a new thread by delegating to
     * {@link DeviceMemoryManager}. The device with the most actual free memory
     * is chosen.
     *
     * @param threadId used for logging only.
     * @return device id
     */
    protected Integer getNextDevice(long threadId) {
        if (CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().isEmpty()) {
            logger.warn("No available CUDA devices configured; defaulting to device [0]");
            return 0;
        }

        if (CudaEnvironment.getInstance().getConfiguration().isForcedSingleGPU() || getNumberOfDevices() <= 1) {
            int device = CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().get(0);
            logger.debug("Single device is forced, mapping to device [{}]", device);
            return device;
        }

        // Delegate to DeviceMemoryManager - single mechanism for all device selection.
        // Pass the available (non-banned) device set so a device banned after a failed context
        // creation is never re-selected here — the failover contract createBlas() depends on.
        int device = DeviceMemoryManager.getInstance().selectBestGpu(
                CudaEnvironment.getInstance().getConfiguration().getAvailableDevices());

        val t = Thread.currentThread();
        val n = t.getId() == threadId ? t.getName() : "N/A";
        logger.debug("Mapping thread [{} - {}] to device [{}], out of [{}] devices...",
                threadId, n, device, getNumberOfDevices());

        return device;
    }

    /**
     * This method returns number of available devices in system.
     *
     * Please note: returned value might be different from actual number of used devices.
     *
     * @return total number of devices
     */
    @Override
    public int getNumberOfDevices() {
        if (numberOfDevices.get() < 0) {
            synchronized (this) {
                if (numberOfDevices.get() < 1) {
                    // Ensure configuration has initialized the device list
                    CudaEnvironment.getInstance().notifyConfigurationApplied();
                    numberOfDevices.set(CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().size());
                }
            }
        }

        return numberOfDevices.get();
    }

    @Override
    public List<Integer> getAvailableDeviceIds() {
        CudaEnvironment.getInstance().notifyConfigurationApplied();
        return Collections.unmodifiableList(
                CudaEnvironment.getInstance().getConfiguration().getAvailableDevices());
    }

    /**
     * Bans the device in the CUDA environment's configuration so device
     * selection (first-use and {@link #refreshDeviceForCurrentThread()}) never picks it.
     */
    @Override
    public void banDevice(int deviceId) {
        CudaEnvironment.getInstance().getConfiguration().banDevice(deviceId);
    }

    /**
     * Restores a device previously banned via {@link #banDevice(int)}.
     */
    @Override
    public void unbanDevice(int deviceId) {
        CudaEnvironment.getInstance().getConfiguration().unbanDevice(deviceId);
    }

    @Override
    public List<Integer> getBannedDeviceIds() {
        return Collections.unmodifiableList(
                CudaEnvironment.getInstance().getConfiguration().getBannedDevices());
    }

    /**
     * Utility method, to associate INDArray with specific device (backend-specific)
     *
     * @param array
     */
    @Override
    public void touch(INDArray array) {
        if (array == null)
            return;

        touch(array.data());
        touch(array.shapeInfoDataBuffer());
    }

    /**
     * Utility method, to associate INDArray with specific device (backend-specific)
     *
     * @param buffer
     */
    @Override
    public void touch(DataBuffer buffer) {
        if (buffer == null)
            return;

        AllocationPoint point = AtomicAllocator.getInstance().getAllocationPoint(buffer);

        if (point.isConstant()) {
            Nd4j.getConstantHandler().relocateConstantSpace(buffer);
        } else {
            AtomicAllocator.getInstance().getMemoryHandler().relocateObject(buffer);
        }
    }

    /**
     * This method replicates given INDArray, and places it to target device.
     *
     * Supports both GPU devices (deviceId &gt;= 0) and CPU (deviceId == CPU_DEVICE_ID).
     * When targeting CPU, data is synchronized to host memory and a host-resident copy is created.
     *
     * @param deviceId target deviceId (use CPU_DEVICE_ID for CPU, &gt;= 0 for GPU)
     * @param array    INDArray to replicate
     * @return the replicated array on the target device
     */
    @Override
    public synchronized INDArray replicateToDevice(Integer deviceId, INDArray array) {
        if (array == null)
            return null;

        if (MultiGpuTracer.ENABLED) {
            int srcDev = -1;
            try {
                srcDev = AtomicAllocator.getInstance().getAllocationPoint(array).getDeviceId();
            } catch (Exception ignored) {}
            MultiGpuTracer.traceDataTransfer(srcDev, deviceId, array.shape(), array.dataType(),
                    array.length() * (array.data() != null ? array.data().getElementSize() : 0),
                    array.isView(),
                    array.data() != null && array.data().isConstant());
        }

        // string arrays are stored in host memory only atm
        if (array.isS()) {
            Nd4j.getExecutioner().setSkipDeviceCoherency(true);
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                return array.dup(array.ordering());
            } finally {
                Nd4j.getExecutioner().setSkipDeviceCoherency(false);
            }
        }

        if (array.isView()) {
            // Views can't be replicated directly (they reference parent buffer).
            // Create a contiguous copy first, then replicate to target device.
            // The contiguous copy must be explicitly closed after replication —
            // GC cleanup is broken (PhantomRef strong reference cycle), so without
            // this, every cross-device migration of a view leaks a contiguous copy
            // on the source device (~30MB/step for VLM KV cache with 60 views).
            //
            // CRITICAL: dup() must run on the SOURCE device (where the array data
            // actually resides). If the current thread is on a different device
            // (e.g., DeviceWorker[1] on device 1, but array data is on device 0),
            // dup() would try a direct GPU-to-GPU copy which fails without P2P
            // (error 700: illegal memory access). Switch to source device first.
            //
            // Skip device coherency during dup() to prevent infinite recursion:
            // replicateToDevice -> dup -> assign -> exec -> ensureDeviceCoherency -> replicateToDevice
            int sourceDeviceId = AtomicAllocator.getInstance().getAllocationPoint(array).getDeviceId();
            int currentDeviceId = getDeviceForCurrentThread();
            boolean switchedToSource = false;
            INDArray contiguous;
            try {
                if (sourceDeviceId >= 0 && sourceDeviceId != currentDeviceId) {
                    DeviceMemoryManager.getInstance().switchDevice(sourceDeviceId, "CudaAffinityManager.replicateToDevice", "view-dup-source");
                    switchedToSource = true;
                }
                Nd4j.getExecutioner().setSkipDeviceCoherency(true);
                try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                    contiguous = array.dup(array.ordering());
                } finally {
                    Nd4j.getExecutioner().setSkipDeviceCoherency(false);
                }
            } finally {
                // Restore original device even if dup() throws
                if (switchedToSource && getDeviceForCurrentThread() != currentDeviceId) {
                    DeviceMemoryManager.getInstance().switchDevice(currentDeviceId, "CudaAffinityManager.replicateToDevice", "restore-after-dup");
                }
            }
            try {
                return replicateToDevice(deviceId, contiguous);
            } finally {
                contiguous.close();
            }
        }

        val shape = array.shape();
        val stride = array.stride();
        val elementWiseStride = -1;
        val ordering = array.ordering();
        val length = array.length();
        val dtype = array.dataType();
        val empty = array.isEmpty();

        int currentDeviceId = getDeviceForCurrentThread();

        // Handle CPU device target - sync to host and create host-resident copy
        if (isCpuDevice(deviceId)) {
            logger.debug("Replicating array to CPU device from GPU device {}", currentDeviceId);

            // The tick lifecycle's host read: waits for this array's own writers only
            AtomicAllocator.getInstance().synchronizeHostData(array);

            // Create a copy that's marked as host-resident
            INDArray result;
            Nd4j.getExecutioner().setSkipDeviceCoherency(true);
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                result = array.dup(array.ordering());
                // Tag as host-resident
                tagLocation(result, Location.HOST);
            } finally {
                Nd4j.getExecutioner().setSkipDeviceCoherency(false);
            }

            logger.debug("Array replicated to CPU, shape: {}", java.util.Arrays.toString(shape));
            return result;
        }

        // GPU-to-GPU transfer: the buffer copy (replicateToDevice below -> DataBuffer::copyBufferFrom) routes between
        // the devices on the GPU, peer or not, ordered after the source's writers. No readback, no stream drain.

        // Switch to target device for buffer creation, always restoring caller device and freeing
        // any newly allocated buffer if a downstream step throws.
        boolean switchedToTarget = false;
        DataBuffer newDataBuffer = null;
        try {
            if (currentDeviceId != deviceId.intValue()) {
                DeviceMemoryManager.getInstance().switchDevice(deviceId, "CudaAffinityManager.replicateToDevice", "target-device-create");
                switchedToTarget = true;
            }

            // Create new data buffer on target device and copy data
            newDataBuffer = replicateToDevice(deviceId, array.data());

            INDArray result;
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                // Create shape buffer on TARGET device (we're already on it)
                DataBuffer newShapeBuffer = Nd4j.getShapeInfoProvider().createShapeInformation(shape, stride, elementWiseStride, ordering, dtype, empty).getFirst();
                result = Nd4j.createArrayFromShapeBuffer(newDataBuffer, newShapeBuffer);
            }
            newDataBuffer = null; // Ownership transferred to result
            return result;
        } catch (RuntimeException | Error failure) {
            if (newDataBuffer != null && !newDataBuffer.wasClosed()) {
                try {
                    newDataBuffer.close();
                } catch (Exception ignored) {
                    // Preserve original exception
                }
            }
            throw failure;
        } finally {
            if (switchedToTarget && getDeviceForCurrentThread() != currentDeviceId) {
                DeviceMemoryManager.getInstance().switchDevice(currentDeviceId, "CudaAffinityManager.replicateToDevice", "restore-after-array-replicate");
            }
        }
    }

    /**
     * This method replicates given DataBuffer, and places it to target device.
     *
     * Supports both GPU devices (deviceId &gt;= 0) and CPU (deviceId == CPU_DEVICE_ID).
     * When targeting CPU, data is synchronized to host memory and a host-resident copy is created.
     *
     * @param deviceId target deviceId (use CPU_DEVICE_ID for CPU, &gt;= 0 for GPU)
     * @param buffer   the DataBuffer to replicate
     * @return the replicated buffer on the target device
     */
    @Override
    public DataBuffer replicateToDevice(Integer deviceId, DataBuffer buffer) {
        if (buffer == null)
            return null;

        int currentDeviceId = Nd4j.getAffinityManager().getDeviceForCurrentThread();

        // The copies below go through DataBuffer::copyBufferFrom (AtomicAllocator#memcpy): it reads whichever side of
        // the source is current and routes between devices on the GPU, ordered after the source's writers. Neither a
        // readback nor a stream drain is needed first.

        // Handle CPU device target
        if (isCpuDevice(deviceId)) {
            logger.debug("Replicating DataBuffer to CPU device from GPU device {}", currentDeviceId);

            // Create a new buffer and copy host data
            DataBuffer dstBuffer;
            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                dstBuffer = Nd4j.createBuffer(buffer.dataType(), buffer.length(), false);
            }

            try {
                // memcpy from source (already synced to host) to destination
                AtomicAllocator.getInstance().memcpy(dstBuffer, buffer);

                // Tag the destination as host-resident
                tagLocation(dstBuffer, Location.HOST);

                return dstBuffer;
            } catch (RuntimeException | Error failure) {
                if (!dstBuffer.wasClosed()) {
                    try {
                        dstBuffer.close();
                    } catch (Exception ignored) {
                        // Preserve original exception
                    }
                }
                throw failure;
            }
        }

        // GPU-to-GPU transfer — restore caller device and free dstBuffer on failure
        boolean switchedToTarget = false;
        DataBuffer dstBuffer = null;
        try {
            if (currentDeviceId != deviceId.intValue()) {
                DeviceMemoryManager.getInstance().switchDevice(deviceId, "CudaAffinityManager.replicateToDevice", "target-device-buffer");
                switchedToTarget = true;
            }

            try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                dstBuffer = Nd4j.createBuffer(buffer.dataType(), buffer.length(), false);
            }

            // memcpy handles cross-device copying
            AtomicAllocator.getInstance().memcpy(dstBuffer, buffer);
            DataBuffer completed = dstBuffer;
            dstBuffer = null; // Ownership transferred to caller
            return completed;
        } catch (RuntimeException | Error failure) {
            if (dstBuffer != null && !dstBuffer.wasClosed()) {
                try {
                    dstBuffer.close();
                } catch (Exception ignored) {
                    // Preserve original exception
                }
            }
            throw failure;
        } finally {
            if (switchedToTarget && Nd4j.getAffinityManager().getDeviceForCurrentThread() != currentDeviceId) {
                DeviceMemoryManager.getInstance().switchDevice(currentDeviceId, "CudaAffinityManager.replicateToDevice", "restore-after-buffer-replicate");
            }
        }
    }

    /**
     * This method marks given INDArray as actual in specific location (either host, device, or both)
     *
     * @param array
     * @param location
     */
    @Override
    public void tagLocation(INDArray array, Location location) {
        // we can't tag empty arrays.
        if (array.isEmpty())
            return;

        if (location == Location.HOST)
            AtomicAllocator.getInstance().getAllocationPoint(array).tickHostWrite();
        else if (location == Location.DEVICE)
            AtomicAllocator.getInstance().getAllocationPoint(array).tickDeviceWrite();
        else if (location == Location.EVERYWHERE) {
            AtomicAllocator.getInstance().getAllocationPoint(array).tickDeviceWrite();
            AtomicAllocator.getInstance().getAllocationPoint(array).tickHostRead();
        }
    }

    /**
     * This method marks given DataBuffer as actual in specific location (either host, device, or both)
     *
     * @param buffer
     * @param location
     */
    @Override
    public void tagLocation(DataBuffer buffer, Location location) {
        if (location == Location.HOST)
            AtomicAllocator.getInstance().getAllocationPoint(buffer).tickHostWrite();
        else if (location == Location.DEVICE)
            AtomicAllocator.getInstance().getAllocationPoint(buffer).tickDeviceWrite();
        else if (location == Location.EVERYWHERE) {
            AtomicAllocator.getInstance().getAllocationPoint(buffer).tickDeviceWrite();
            AtomicAllocator.getInstance().getAllocationPoint(buffer).tickHostRead();
        }
    }

    @Override
    public Integer getDeviceForArray(@NonNull INDArray array) {
        return AtomicAllocator.getInstance().getDeviceId(array);
    }

    @Override
    public void ensureLocation(INDArray array, Location location) {
        // to location to ensure for empty array
        if (array == null || array.isEmpty() || array.isS())
            return;

        // let's make sure host pointer actually exists
        ((BaseCudaDataBuffer) array.data()).lazyAllocateHostPointer();

        val point = AtomicAllocator.getInstance().getAllocationPoint(array);
        switch (location) {
            case HOST: {
                    AtomicAllocator.getInstance().synchronizeHostData(array);
                }
                break;
            case DEVICE:{
                    AtomicAllocator.getInstance().getFlowController().synchronizeToDevice(point);
                }
                break;
            case EVERYWHERE:
            default: {
                AtomicAllocator.getInstance().synchronizeHostData(array);
                AtomicAllocator.getInstance().getFlowController().synchronizeToDevice(point);
            }
        }
    }

    @Override
    public Location getActiveLocation(INDArray array) {
        if (array.isEmpty())
            return Location.EVERYWHERE;

        val point = AtomicAllocator.getInstance().getAllocationPoint(array);

        if (point.isActualOnDeviceSide() && point.isActualOnHostSide()) {
            return Location.EVERYWHERE;
        } else if (point.isActualOnDeviceSide()) {
            return Location.DEVICE;
        } else {
            return Location.HOST;
        }
    }

    @Override
    public boolean isCrossDeviceAccessSupported() {
        return NativeOpsHolder.getInstance().getDeviceNativeOps().isP2PAvailable() && CudaEnvironment.getInstance().getConfiguration().isCrossDeviceAccessAllowed();
    }

    @Override
    public void allowCrossDeviceAccess(boolean reallyAllow) {
        CudaEnvironment.getInstance().getConfiguration().allowCrossDeviceAccess(reallyAllow);
    }
}
