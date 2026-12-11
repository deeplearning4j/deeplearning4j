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

package org.nd4j.linalg.api.ops.executioner;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceRoutingConfiguration;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Handles automatic delegation and data transfer for op execution across devices.
 *
 * This class provides transparent cross-device execution by:
 * - Automatically transferring input data to the target device
 * - Selecting optimal execution device based on input locations
 * - Caching transferred data for reuse
 * - Managing synchronization between devices
 * - Tracking detailed transfer metrics (timing, bandwidth, overhead)
 *
 * <p>The delegator integrates with {@link OpExecutioner} to intercept op execution
 * and ensure all inputs are on the appropriate device before execution.</p>
 *
 * <p>Transfer metrics are automatically tracked and logged. Use {@link TransferMetrics}
 * to access detailed statistics including per-transfer timing, bandwidth, and overhead
 * analysis.</p>
 *
 * <p>Example integration:</p>
 * <pre>{@code
 * // Before executing an op
 * OpExecutionDelegator delegator = OpExecutionDelegator.getInstance();
 * DeviceDescriptor targetDevice = delegator.prepareForExecution(op);
 *
 * // Execute on target device
 * executioner.exec(op, targetDevice);
 *
 * // After execution
 * delegator.postExecution(op, targetDevice);
 *
 * // View transfer metrics
 * TransferMetrics.getInstance().logSummary();
 * }</pre>
 *
 * Adam Gibson
 */
@Slf4j
public class OpExecutionDelegator {

    private static volatile OpExecutionDelegator INSTANCE;
    private static final Object LOCK = new Object();

    // Transfer cache: device -> (array hash -> cached copy)
    private final Map<String, Map<Integer, CachedArray>> transferCache = new ConcurrentHashMap<>();

    // Statistics
    @Getter
    private final AtomicLong totalTransfers = new AtomicLong(0);
    @Getter
    private final AtomicLong totalBytesTransferred = new AtomicLong(0);
    @Getter
    private final AtomicLong cacheHits = new AtomicLong(0);
    @Getter
    private final AtomicLong cacheMisses = new AtomicLong(0);

    // Async transfer executor
    private final ExecutorService transferExecutor;

    // Pending async transfers
    private final Map<Integer, CompletableFuture<Void>> pendingTransfers = new ConcurrentHashMap<>();

    private OpExecutionDelegator() {
        this.transferExecutor = Executors.newFixedThreadPool(2, r -> {
            Thread t = new Thread(r, "OpExecutionDelegator-Transfer");
            t.setDaemon(true);
            return t;
        });
    }

    /**
     * Get the singleton instance.
     */
    public static OpExecutionDelegator getInstance() {
        if (INSTANCE == null) {
            synchronized (LOCK) {
                if (INSTANCE == null) {
                    INSTANCE = new OpExecutionDelegator();
                }
            }
        }
        return INSTANCE;
    }

    // =========================================================================
    // Op Preparation
    // =========================================================================

    /**
     * Prepare an op for execution by ensuring all inputs are on the target device.
     *
     * @param op the op to prepare
     * @return the target device for execution
     */
    public DeviceDescriptor prepareForExecution(Op op) {
        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();

        // Determine target device
        DeviceDescriptor targetDevice = selectTargetDevice(op, config);

        if (config.isLogRoutingDecisions()) {
            log.info("Op {} routed to device {}", op.opName(), targetDevice.getDeviceId());
        }

        // Transfer inputs to target device
        if (config.isAutoTransferEnabled()) {
            transferInputsToDevice(op, targetDevice, config);
        }

        return targetDevice;
    }

    /**
     * Prepare a custom op for execution.
     */
    public DeviceDescriptor prepareForExecution(CustomOp op) {
        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();

        DeviceDescriptor targetDevice = selectTargetDevice(op, config);

        if (config.isLogRoutingDecisions()) {
            log.info("CustomOp {} routed to device {}", op.opName(), targetDevice.getDeviceId());
        }

        if (config.isAutoTransferEnabled()) {
            transferInputsToDevice(op, targetDevice, config);
        }

        return targetDevice;
    }

    /**
     * Select the target device for op execution.
     */
    private DeviceDescriptor selectTargetDevice(Op op, DeviceRoutingConfiguration config) {
        String opName = op.opName();

        // Get inputs
        INDArray x = op.x();
        INDArray y = op.y();
        INDArray z = op.z();
        List<INDArray> inputs = new ArrayList<>();
        if (x != null) inputs.add(x);
        if (y != null) inputs.add(y);
        if (z != null) inputs.add(z);

        DeviceDescriptor overrideDevice = resolveDeviceOverride(opName, config);
        DeviceDescriptor pinnedDevice = resolvePinnedDevice(inputs, opName);
        if (pinnedDevice != null) {
            if (config.getCpuOnlyOps().contains(opName) && pinnedDevice.getDeviceType() != DeviceType.CPU) {
                throw new IllegalStateException("Op " + opName + " is CPU-only but inputs are pinned to "
                        + pinnedDevice.getDeviceId());
            }
            if (overrideDevice != null && !overrideDevice.getDeviceId().equals(pinnedDevice.getDeviceId())) {
                throw new IllegalStateException("Op " + opName + " is pinned to " + pinnedDevice.getDeviceId()
                        + " but override targets " + overrideDevice.getDeviceId());
            }
            return pinnedDevice;
        }

        // Check for CPU-only ops
        if (config.getCpuOnlyOps().contains(opName)) {
            return DeviceDescriptor.cpu();
        }

        // Check for explicit device override
        if (overrideDevice != null) {
            return overrideDevice;
        }

        // A pre-allocated non-in-place output z is authoritative over input-location routing
        // (e.g. if z was spilled to CPU or placed on a specific GPU by OpaqueDataBuffer),
        // unless migrating off-device inputs onto z's device would exceed its memory cap.
        if (z != null && z != x) {
            DeviceDescriptor outputDevice = getArrayDevice(z);
            if (outputDevice != null) {
                if (bytesToMigrateTo(outputDevice, inputs) > 0) {
                    return applyCapacitySpillover(outputDevice, inputs, 0L, config);
                }
                return outputDevice;
            }
        }

        // Active explicit CPU spillover scope routes unpinned ops directly to secondary CPU.
        if (OpaqueDataBuffer.isCpuSpilloverAllocationActive()
                && DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
            return DeviceDescriptor.cpu();
        }

        // Check if we should route by input location
        if (config.isRouteOpsByInputLocation()) {
            DeviceDescriptor inputDevice = determineInputDevice(x, y, z);
            if (inputDevice != null) {
                long extraOutBytes = z == null ? getOutputSize(op) : 0L;
                if (bytesToMigrateTo(inputDevice, inputs) + extraOutBytes > 0) {
                    return applyCapacitySpillover(inputDevice, inputs, extraOutBytes, config);
                }
                return inputDevice;
            }
        }

        // Check for GPU-preferred ops
        if (config.getGpuPreferredOps().contains(opName)) {
            DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
            long size = getInputSize(x, y, z);
            return applyCapacitySpillover(
                    mgr.selectDevice(size, DeviceMemoryManager.DeviceRoutingPolicy.PREFER_GPU),
                    size, config);
        }

        // Use default routing (only reached when no inputs exist)
        DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
        long size = getOutputSize(op);
        return applyCapacitySpillover(mgr.selectDevice(size, config.getDefaultPolicy()), size, config);
    }

    /**
     * Select target device for custom op.
     */
    private DeviceDescriptor selectTargetDevice(CustomOp op, DeviceRoutingConfiguration config) {
        String opName = op.opName();

        // Get inputs and any pre-existing outputs
        List<INDArray> inputs = op.inputArguments();
        List<INDArray> existingOutputs = op.outputArguments();
        List<INDArray> allOperands = new ArrayList<>();
        if (inputs != null) allOperands.addAll(inputs);
        if (existingOutputs != null) allOperands.addAll(existingOutputs);
        DeviceDescriptor overrideDevice = resolveDeviceOverride(opName, config);
        DeviceDescriptor pinnedDevice = resolvePinnedDevice(allOperands, opName);
        if (pinnedDevice != null) {
            if (config.getCpuOnlyOps().contains(opName) && pinnedDevice.getDeviceType() != DeviceType.CPU) {
                throw new IllegalStateException("CustomOp " + opName + " is CPU-only but inputs are pinned to "
                        + pinnedDevice.getDeviceId());
            }
            if (overrideDevice != null && !overrideDevice.getDeviceId().equals(pinnedDevice.getDeviceId())) {
                throw new IllegalStateException("CustomOp " + opName + " is pinned to " + pinnedDevice.getDeviceId()
                        + " but override targets " + overrideDevice.getDeviceId());
            }
            return pinnedDevice;
        }

        // Check for CPU-only ops
        if (config.getCpuOnlyOps().contains(opName)) {
            return DeviceDescriptor.cpu();
        }

        // Check for explicit device override
        if (overrideDevice != null) {
            return overrideDevice;
        }

        // A pre-existing, non-empty output (e.g. an explicit z supplied by the caller,
        // as with in-place ops or comparison ops like INDArray.equalsWithEps) is
        // authoritative over input-location routing unless migrating off-device inputs
        // onto the output's device would exceed its memory cap (in which case we spill
        // all operands, including the pre-existing output, to a device with headroom).
        if (existingOutputs != null && !existingOutputs.isEmpty()) {
            DeviceDescriptor outputDevice = determineInputDevice(existingOutputs);
            if (outputDevice != null) {
                if (bytesToMigrateTo(outputDevice, allOperands) > 0) {
                    return applyCapacitySpillover(outputDevice, allOperands, 0L, config);
                }
                return outputDevice;
            }
        }

        // Active explicit CPU spillover scope routes unpinned ops (including 0-input creation
        // ops like Linspace/Range/Fill) directly to secondary CPU so outputs stay CPU-owned.
        if (OpaqueDataBuffer.isCpuSpilloverAllocationActive()
                && DeviceAwareOpExecutioner.isCpuExecutionAvailable()) {
            return DeviceDescriptor.cpu();
        }

        // Route by input location, with capacity-driven spillover when the preferred GPU is over cap
        if (config.isRouteOpsByInputLocation() && !inputs.isEmpty()) {
            DeviceDescriptor inputDevice = determineInputDevice(inputs);
            if (inputDevice != null) {
                long estimatedOutBytes = estimateMaxInputBytes(inputs);
                return applyCapacitySpillover(inputDevice, inputs, estimatedOutBytes, config);
            }
        }

        // Use default routing (for 0-input creation ops, estimate output size when a GPU cap is active)
        DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
        long size = estimateMaxInputBytes(inputs);
        if (size <= 0L && hasAnyCappedGpu(mgr)) {
            size = estimateCreationOpOutputBytes(op);
        }
        return applyCapacitySpillover(mgr.selectDevice(size, config.getDefaultPolicy()), size, config);
    }

    private boolean hasAnyCappedGpu(DeviceMemoryManager mgr) {
        if (mgr == null) {
            return false;
        }
        for (DeviceDescriptor dev : mgr.getRegisteredDevices()) {
            if (dev != null && dev.getDeviceType().isGpu() && cappedAvailableMemory(dev, mgr) >= 0L) {
                return true;
            }
        }
        return false;
    }

    private long estimateCreationOpOutputBytes(CustomOp op) {
        try {
            List<DataBuffer> outShapes = op.calculateOutputShape();
            if (outShapes == null || outShapes.isEmpty()) {
                return 0L;
            }
            long totalBytes = 0L;
            for (DataBuffer shapeBuf : outShapes) {
                if (shapeBuf == null || shapeBuf.length() <= 0) {
                    continue;
                }
                long[] shapeInfo = shapeBuf.asLong();
                if (shapeInfo == null || shapeInfo.length == 0) {
                    continue;
                }
                long length = Shape.length(shapeInfo);
                DataType dt = ArrayOptionsHelper.dataType(Shape.extras(shapeInfo));
                int width = dt != null ? dt.width() : 0;
                if (length > 0L && width > 0) {
                    totalBytes += length * width;
                }
            }
            return totalBytes;
        } catch (Throwable t) {
            log.debug("Could not estimate creation op '{}' output bytes for capacity spillover: {}",
                    op.opName(), t.getMessage());
            return 0L;
        }
    }

    private long estimateMaxInputBytes(List<INDArray> inputs) {
        if (inputs == null || inputs.isEmpty()) {
            return 0L;
        }
        long maxBytes = 0L;
        for (INDArray arr : inputs) {
            if (arr != null && arr.data() != null && !arr.isEmpty()) {
                long bytes = arr.length() * arr.data().getElementSize();
                if (bytes > maxBytes) {
                    maxBytes = bytes;
                }
            }
        }
        return maxBytes;
    }

    /**
     * When {@code preferred} is a GPU with an active cap (explicit device limit, memory manager cap,
     * or simulated memory budget) that lacks room for {@code requiredBytes}, spill execution to
     * another GPU with room, or to {@link DeviceDescriptor#cpu()} as a 3rd/secondary device when all
     * GPUs are full and secondary CPU execution is registered.
     */
    private DeviceDescriptor applyCapacitySpillover(DeviceDescriptor preferred, long requiredBytes,
                                                    DeviceRoutingConfiguration config) {
        return applyCapacitySpillover(preferred, Collections.emptyList(), requiredBytes, config);
    }

    private DeviceDescriptor applyCapacitySpillover(DeviceDescriptor preferred, Collection<INDArray> operands,
                                                    long extraOutputBytes, DeviceRoutingConfiguration config) {
        if (preferred == null || !preferred.getDeviceType().isGpu()
                || !config.isAutoFallbackEnabled()) {
            return preferred;
        }
        long preferredRequired = bytesToMigrateTo(preferred, operands) + extraOutputBytes;
        if (preferredRequired <= 0L) {
            return preferred;
        }
        DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
        long preferredAvail = cappedAvailableMemory(preferred, mgr);
        if (preferredAvail < 0L || preferredAvail >= preferredRequired) {
            return preferred;
        }

        // First try another GPU that has sufficient headroom for all operands migrating onto it
        DeviceDescriptor bestGpu = null;
        long bestGpuAvail = -1L;
        for (DeviceDescriptor dev : mgr.getRegisteredDevices()) {
            if (dev == null || !dev.getDeviceType().isGpu()
                    || dev.getDeviceId().equals(preferred.getDeviceId())) {
                continue;
            }
            long candidateRequired = bytesToMigrateTo(dev, operands) + extraOutputBytes;
            long avail = cappedAvailableMemory(dev, mgr);
            long effectiveAvail = avail < 0L ? mgr.getAvailableMemory(dev) : avail;
            if (effectiveAvail >= candidateRequired && effectiveAvail > bestGpuAvail) {
                bestGpu = dev;
                bestGpuAvail = effectiveAvail;
            }
        }
        if (bestGpu != null) {
            if (config.isLogRoutingDecisions()) {
                log.info("Capacity spillover: {} has {} bytes available (< {} required) -> routing op to {}",
                        preferred.getDeviceId(), preferredAvail, preferredRequired, bestGpu.getDeviceId());
            }
            return bestGpu;
        }

        // All GPUs lack capacity: spill to CPU when secondary CPU executioner is registered
        DeviceDescriptor cpu = DeviceDescriptor.cpu();
        long cpuRequired = bytesToMigrateTo(cpu, operands) + extraOutputBytes;
        if (DeviceAwareOpExecutioner.isCpuExecutionAvailable() && mgr.canAllocate(cpu, cpuRequired)) {
            if (config.isLogRoutingDecisions()) {
                log.info("Capacity spillover: all GPUs full for {} bytes -> spilling op to CPU", cpuRequired);
            }
            return cpu;
        }
        return preferred;
    }

    /**
     * Returns remaining headroom for a GPU ONLY when an explicit cap or memory simulation is active,
     * or {@code -1L} for uncapped GPUs (where native memory pools reclaim reserved blocks directly).
     */
    private long cappedAvailableMemory(DeviceDescriptor gpu, DeviceMemoryManager mgr) {
        int idx = gpu.getDeviceIndex();
        boolean simulationActive = mgr.isMemorySimulationEnabled();
        long envLimit = idx >= 0 ? Nd4j.getEnvironment().getDeviceLimit(idx) : 0L;
        long mgrCap = mgr.getMemoryCap(gpu);
        if (!simulationActive && envLimit <= 0L && mgrCap <= 0L) {
            return -1L;
        }
        long avail = Long.MAX_VALUE;
        if (simulationActive || mgrCap > 0L) {
            avail = Math.min(avail, mgr.getAvailableMemory(gpu));
        }
        if (envLimit > 0L) {
            long envUsed = Nd4j.getEnvironment().getDeviceCounter(idx);
            avail = Math.min(avail, Math.max(0L, envLimit - envUsed));
        }
        return avail == Long.MAX_VALUE ? -1L : avail;
    }

    /**
     * Select the target device for a list of arrays.
     * This is useful when preparing arrays outside of a full Op context.
     *
     * @param arrays the arrays to analyze
     * @return the device where most data resides, or the default device
     */
    public DeviceDescriptor selectTargetDeviceForArrays(List<INDArray> arrays) {
        if (arrays == null || arrays.isEmpty()) {
            return DeviceMemoryManager.getInstance().getDefaultDevice();
        }

        DeviceDescriptor pinnedDevice = resolvePinnedDevice(arrays, "array inputs");
        if (pinnedDevice != null) {
            return pinnedDevice;
        }

        DeviceDescriptor device = determineInputDevice(arrays);
        if (device != null) {
            return device;
        }

        return DeviceMemoryManager.getInstance().getDefaultDevice();
    }

    /**
     * Determine which device most inputs reside on.
     */
    private DeviceDescriptor determineInputDevice(INDArray... arrays) {
        Map<String, Long> deviceSizes = new HashMap<>();
        Map<String, DeviceDescriptor> devicesById = new HashMap<>();

        for (INDArray arr : arrays) {
            if (arr == null || arr.data() == null) continue;

            DeviceDescriptor device = getArrayDevice(arr);
            if (device != null) {
                String deviceId = device.getDeviceId();
                devicesById.putIfAbsent(deviceId, device);
                deviceSizes.merge(deviceId,
                        arr.length() * arr.data().getElementSize(),
                        Long::sum);
            }
        }

        if (deviceSizes.isEmpty()) {
            return null;
        }

        // Return device with most data, preserving the live descriptor instance (e.g. stub topology metadata)
        return deviceSizes.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(e -> devicesById.getOrDefault(e.getKey(), DeviceDescriptor.fromId(e.getKey())))
                .orElse(null);
    }

    private DeviceDescriptor determineInputDevice(List<INDArray> arrays) {
        return determineInputDevice(arrays.toArray(new INDArray[0]));
    }

    /**
     * Get the device an array currently resides on.
     */
    private DeviceDescriptor getArrayDevice(INDArray array) {
        if (array == null) return null;

        DataBuffer buffer = array.data();
        if (buffer != null && buffer.isHybrid()) {
            return buffer.asHybrid().getEffectiveDevice();
        }

        // Non-hybrid buffer - assume CPU
        return DeviceDescriptor.cpu();
    }

    /**
     * Sum bytes of operands that do not yet reside on {@code targetDevice} and therefore would
     * require allocation on {@code targetDevice} during cross-device migration.
     */
    private long bytesToMigrateTo(DeviceDescriptor targetDevice, Collection<INDArray> arrays) {
        if (targetDevice == null || arrays == null || arrays.isEmpty()) {
            return 0L;
        }
        long bytes = 0L;
        Map<DataBuffer, Boolean> seen = new IdentityHashMap<>();
        for (INDArray arr : arrays) {
            if (arr == null || arr.data() == null || arr.isEmpty()) {
                continue;
            }
            DataBuffer buf = arr.data();
            if (seen.put(buf, Boolean.TRUE) != null) {
                continue;
            }
            DeviceDescriptor current = getArrayDevice(arr);
            if (current != null && !current.getDeviceId().equals(targetDevice.getDeviceId())) {
                long viewBytes = arr.length() * arr.dataType().width();
                long backingLength = Math.max(buf.underlyingLength(), buf.length());
                long backingBytes = backingLength * buf.getElementSize();
                bytes += Math.max(viewBytes, backingBytes);
            }
        }
        return bytes;
    }

    // =========================================================================
    // Data Transfer
    // =========================================================================

    /**
     * Transfer op inputs (and any pre-allocated output that differs in residency) to the target device.
     */
    private void transferInputsToDevice(Op op, DeviceDescriptor targetDevice,
                                        DeviceRoutingConfiguration config) {
        transferArrayToDevice(op.x(), targetDevice, config);
        transferArrayToDevice(op.y(), targetDevice, config);
        if (op.z() != null && op.z() != op.x() && op.z() != op.y()) {
            transferArrayToDevice(op.z(), targetDevice, config);
        }
    }

    /**
     * Transfer custom op inputs (and any pre-allocated outputs that differ in residency) to target device.
     */
    private void transferInputsToDevice(CustomOp op, DeviceDescriptor targetDevice,
                                        DeviceRoutingConfiguration config) {
        for (INDArray input : op.inputArguments()) {
            transferArrayToDevice(input, targetDevice, config);
        }
        List<INDArray> outputs = op.outputArguments();
        if (outputs != null) {
            for (INDArray output : outputs) {
                transferArrayToDevice(output, targetDevice, config);
            }
        }
    }

    /**
     * Transfer a single array to the target device.
     * Records detailed transfer metrics including timing and bandwidth.
     */
    public void transferArrayToDevice(INDArray array, DeviceDescriptor targetDevice,
                                      DeviceRoutingConfiguration config) {
        if (array == null || targetDevice == null || array.data() == null) {
            return;
        }

        DeviceDescriptor pinnedDevice = getPinnedDevice(array);
        if (pinnedDevice != null && !pinnedDevice.getDeviceId().equals(targetDevice.getDeviceId())) {
            throw new IllegalStateException("Array is pinned to " + pinnedDevice.getDeviceId()
                    + " and cannot be transferred to " + targetDevice.getDeviceId());
        }

        // Check if already on target device
        DeviceDescriptor currentDevice = getArrayDevice(array);
        if (currentDevice != null && currentDevice.getDeviceId().equals(targetDevice.getDeviceId())) {
            return; // Already on target
        }

        // Check cache
        if (config.isCacheTransferredData()) {
            INDArray cached = getCachedCopy(array, targetDevice);
            if (cached != null) {
                cacheHits.incrementAndGet();
                // Array is already available on device - just ensure buffer is synced
                return;
            }
            cacheMisses.incrementAndGet();
        }

        long bytes = array.length() * array.data().getElementSize();

        // Perform timed transfer
        boolean useAsync = config.isAsyncTransferEnabled() &&
                           bytes >= config.getAsyncTransferThresholdBytes();

        long startNanos = System.nanoTime();
        if (useAsync) {
            transferAsync(array, targetDevice, config);
        } else {
            transferSync(array, targetDevice);
        }
        long endNanos = System.nanoTime();
        long transferTimeNanos = endNanos - startNanos;

        // Record metrics
        TransferMetrics metrics = TransferMetrics.getInstance();
        metrics.recordTransfer(currentDevice, targetDevice, bytes, transferTimeNanos);

        // Update local statistics (kept for backward compatibility)
        totalTransfers.incrementAndGet();
        totalBytesTransferred.addAndGet(bytes);
    }

    /**
     * Synchronous transfer to device.
     */
    private void transferSync(INDArray array, DeviceDescriptor targetDevice) {
        DataBuffer buffer = array.data();
        if (buffer != null && buffer.isHybrid()) {
            buffer.asHybrid().ensureAvailableOn(targetDevice);
        }
    }

    /**
     * Asynchronous transfer to device.
     */
    private void transferAsync(INDArray array, DeviceDescriptor targetDevice,
                               DeviceRoutingConfiguration config) {
        int arrayId = System.identityHashCode(array);

        // Check if transfer already pending
        CompletableFuture<Void> existing = pendingTransfers.get(arrayId);
        if (existing != null && !existing.isDone()) {
            // Wait for existing transfer
            try {
                existing.get(5, TimeUnit.SECONDS);
            } catch (Exception e) {
                log.warn("Async transfer wait failed, falling back to sync", e);
                transferSync(array, targetDevice);
            }
            return;
        }

        // Start async transfer
        CompletableFuture<Void> future = CompletableFuture.runAsync(() -> {
            DataBuffer buffer = array.data();
            if (buffer != null && buffer.isHybrid()) {
                buffer.asHybrid().prefetch(targetDevice);
                // Native migrate() is stream-ordered against the worker thread's stream on
                // targetDevice, not the caller thread's stream. Commit on targetDevice before
                // handing the migrated buffer back across threads so immediate launches on the
                // caller thread's stream cannot read partially copied bytes.
                if (targetDevice != null && targetDevice.getDeviceType().isGpu()) {
                    int prevDevice = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                    int targetIdx = targetDevice.getDeviceIndex();
                    if (prevDevice != targetIdx) {
                        DeviceMemoryManager.getInstance().switchDevice(
                                targetIdx, "OpExecutionDelegator.transferAsync", "commit-target-stream");
                    }
                    try {
                        Nd4j.getExecutioner().commit();
                    } finally {
                        if (prevDevice != targetIdx) {
                            DeviceMemoryManager.getInstance().switchDevice(
                                    prevDevice, "OpExecutionDelegator.transferAsync", "restore-worker-device");
                        }
                    }
                }
            }
        }, transferExecutor);

        pendingTransfers.put(arrayId, future);

        // Wait for completion (with timeout)
        try {
            future.get(10, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            log.warn("Async transfer timed out for array, operation may be slow");
        } catch (Exception e) {
            log.warn("Async transfer failed", e);
            transferSync(array, targetDevice);
        } finally {
            pendingTransfers.remove(arrayId);
        }

        // Cache the transferred copy
        if (config.isCacheTransferredData()) {
            cacheArray(array, targetDevice, config);
        }
    }

    // =========================================================================
    // Transfer Cache
    // =========================================================================

    /**
     * Get a cached copy of an array on a device.
     */
    private INDArray getCachedCopy(INDArray array, DeviceDescriptor device) {
        Map<Integer, CachedArray> deviceCache = transferCache.get(device.getDeviceId());
        if (deviceCache == null) {
            return null;
        }

        int arrayId = System.identityHashCode(array);
        CachedArray cached = deviceCache.get(arrayId);

        if (cached == null) {
            return null;
        }

        // Check if source array has been modified
        if (cached.sourceVersion != getArrayVersion(array)) {
            deviceCache.remove(arrayId);
            return null;
        }

        cached.lastAccess = System.currentTimeMillis();
        return cached.copy;
    }

    /**
     * Cache an array copy on a device.
     */
    private void cacheArray(INDArray array, DeviceDescriptor device,
                            DeviceRoutingConfiguration config) {
        String deviceId = device.getDeviceId();
        Map<Integer, CachedArray> deviceCache =
                transferCache.computeIfAbsent(deviceId, k -> new ConcurrentHashMap<>());

        // Check cache size
        long currentSize = deviceCache.values().stream()
                .mapToLong(c -> c.bytes)
                .sum();

        if (currentSize >= config.getMaxCachePerDevice()) {
            evictOldestEntries(deviceCache, config.getMaxCachePerDevice() / 2);
        }

        if (array.data() == null) {
            return;
        }
        int arrayId = System.identityHashCode(array);
        long bytes = array.length() * array.data().getElementSize();

        deviceCache.put(arrayId, new CachedArray(
                array,
                getArrayVersion(array),
                bytes,
                System.currentTimeMillis()
        ));
    }

    /**
     * Evict oldest cache entries.
     */
    private void evictOldestEntries(Map<Integer, CachedArray> cache, long targetSize) {
        List<Map.Entry<Integer, CachedArray>> entries = new ArrayList<>(cache.entrySet());
        entries.sort(Comparator.comparingLong(e -> e.getValue().lastAccess));

        long currentSize = entries.stream().mapToLong(e -> e.getValue().bytes).sum();

        for (Map.Entry<Integer, CachedArray> entry : entries) {
            if (currentSize <= targetSize) {
                break;
            }
            cache.remove(entry.getKey());
            currentSize -= entry.getValue().bytes;
        }
    }

    /**
     * Get a version identifier for an array (for cache invalidation).
     */
    private long getArrayVersion(INDArray array) {
        // Simple version based on data buffer state
        DataBuffer buffer = array.data();
        if (buffer != null) {
            return buffer.hashCode();
        }
        return 0;
    }

    /**
     * Clear the transfer cache for a device.
     */
    public void clearCache(DeviceDescriptor device) {
        transferCache.remove(device.getDeviceId());
    }

    /**
     * Clear all transfer caches.
     */
    public void clearAllCaches() {
        transferCache.clear();
    }

    // =========================================================================
    // Post-Execution
    // =========================================================================

    /**
     * Handle post-execution tasks like synchronization.
     */
    public void postExecution(Op op, DeviceDescriptor device) {
        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();

        if (config.isSyncAfterOp()) {
            synchronizeDevice(device);
        }
    }

    /**
     * Handle post-execution for custom ops.
     */
    public void postExecution(CustomOp op, DeviceDescriptor device) {
        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();

        if (config.isSyncAfterOp()) {
            synchronizeDevice(device);
        }
    }

    /**
     * Synchronize a device (wait for all pending operations).
     */
    public void synchronizeDevice(DeviceDescriptor device) {
        // Wait for any pending async transfers to this device
        for (CompletableFuture<Void> future : pendingTransfers.values()) {
            try {
                future.get(1, TimeUnit.SECONDS);
            } catch (Exception e) {
                // Ignore
            }
        }

        // Device-specific sync would go here (cudaDeviceSynchronize, etc.)
    }

    // =========================================================================
    // Utility Methods
    // =========================================================================

    private long getInputSize(INDArray... arrays) {
        long size = 0;
        for (INDArray arr : arrays) {
            if (arr != null && arr.data() != null) {
                size += arr.length() * arr.data().getElementSize();
            }
        }
        return size;
    }

    private long getInputSize(List<INDArray> arrays) {
        return getInputSize(arrays.toArray(new INDArray[0]));
    }

    private long getOutputSize(Op op) {
        INDArray z = op.z();
        if (z != null && z.data() != null) {
            return z.length() * z.data().getElementSize();
        }
        // Estimate from input
        INDArray x = op.x();
        if (x != null && x.data() != null) {
            return x.length() * x.data().getElementSize();
        }
        return 0;
    }

    private DeviceDescriptor resolveDeviceOverride(String opName, DeviceRoutingConfiguration config) {
        for (Map.Entry<String, DeviceDescriptor> entry : config.getOpDeviceOverrides().entrySet()) {
            if (opName.matches(entry.getKey()) || opName.equals(entry.getKey())) {
                return entry.getValue();
            }
        }
        return null;
    }

    private DeviceDescriptor resolvePinnedDevice(List<INDArray> arrays, String context) {
        if (arrays == null || arrays.isEmpty()) {
            return null;
        }

        DeviceDescriptor pinned = null;
        for (INDArray array : arrays) {
            if (array == null) {
                continue;
            }
            DeviceDescriptor arrayPinned = getPinnedDevice(array);
            if (arrayPinned == null) {
                continue;
            }
            if (pinned == null) {
                pinned = arrayPinned;
            } else if (!pinned.getDeviceId().equals(arrayPinned.getDeviceId())) {
                throw new IllegalStateException("Pinned device mismatch for " + context + ": "
                        + pinned.getDeviceId() + " vs " + arrayPinned.getDeviceId());
            }
        }
        return pinned;
    }

    private DeviceDescriptor getPinnedDevice(INDArray array) {
        if (array == null) {
            return null;
        }
        DataBuffer buffer = array.data();
        if (buffer != null && buffer.isHybrid()) {
            return buffer.asHybrid().getPinnedDevice();
        }
        return null;
    }

    // =========================================================================
    // Statistics
    // =========================================================================

    /**
     * Get transfer statistics.
     */
    public Map<String, Object> getStatistics() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("totalTransfers", totalTransfers.get());
        stats.put("totalBytesTransferred", totalBytesTransferred.get());
        stats.put("cacheHits", cacheHits.get());
        stats.put("cacheMisses", cacheMisses.get());
        stats.put("cacheHitRate", getCacheHitRate());
        stats.put("pendingTransfers", pendingTransfers.size());

        long totalCacheSize = transferCache.values().stream()
                .flatMap(m -> m.values().stream())
                .mapToLong(c -> c.bytes)
                .sum();
        stats.put("totalCacheSize", totalCacheSize);

        return stats;
    }

    /**
     * Get cache hit rate.
     */
    public double getCacheHitRate() {
        long hits = cacheHits.get();
        long misses = cacheMisses.get();
        long total = hits + misses;
        return total > 0 ? (double) hits / total : 0;
    }

    /**
     * Reset statistics.
     */
    public void resetStatistics() {
        totalTransfers.set(0);
        totalBytesTransferred.set(0);
        cacheHits.set(0);
        cacheMisses.set(0);
    }

    /**
     * Log current statistics including detailed transfer metrics.
     */
    public void logStatistics() {
        log.info("=== Op Execution Delegator Statistics ===");
        log.info("Total transfers: {}", totalTransfers.get());
        log.info("Total bytes transferred: {} MB", totalBytesTransferred.get() / (1024 * 1024));
        log.info("Cache hit rate: {}%", String.format("%.1f", getCacheHitRate() * 100));
        log.info("Pending transfers: {}", pendingTransfers.size());

        // Also log detailed transfer metrics
        TransferMetrics.getInstance().logSummary();
    }

    /**
     * Get the transfer metrics tracker.
     * Use this for detailed timing and bandwidth analysis.
     *
     * @return the TransferMetrics singleton
     */
    public TransferMetrics getTransferMetrics() {
        return TransferMetrics.getInstance();
    }

    // =========================================================================
    // Shutdown
    // =========================================================================

    /**
     * Shutdown the delegator and release resources.
     */
    public void shutdown() {
        transferExecutor.shutdown();
        try {
            if (!transferExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
                transferExecutor.shutdownNow();
            }
        } catch (InterruptedException e) {
            transferExecutor.shutdownNow();
            Thread.currentThread().interrupt();
        }

        clearAllCaches();
        pendingTransfers.clear();
    }

    // =========================================================================
    // Inner Classes
    // =========================================================================

    /**
     * Cached array entry.
     */
    private static class CachedArray {
        final INDArray copy;
        final long sourceVersion;
        final long bytes;
        long lastAccess;

        CachedArray(INDArray copy, long sourceVersion, long bytes, long lastAccess) {
            this.copy = copy;
            this.sourceVersion = sourceVersion;
            this.bytes = bytes;
            this.lastAccess = lastAccess;
        }
    }
}
