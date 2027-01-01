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

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceRoutingConfiguration;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ndarray.INDArrayStatistics;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.api.shape.TadPack;
import org.nd4j.linalg.cache.TADManager;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.profiler.ProfilerConfig;
import org.nd4j.linalg.profiler.data.array.eventlog.Nd4jEventLog;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueContext;
import org.nd4j.nativeblas.OpaqueDataBuffer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;
import java.util.function.Supplier;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Device-aware OpExecutioner wrapper that automatically handles cross-device
 * data transfers before op execution.
 *
 * <p>This wrapper intercepts all op execution calls and:
 * <ul>
 *   <li>Determines the optimal execution device based on input locations</li>
 *   <li>Automatically transfers inputs to the target device if needed</li>
 *   <li>Delegates actual execution to the underlying OpExecutioner</li>
 *   <li>Records transfer statistics for monitoring</li>
 * </ul>
 *
 * <h2>Usage:</h2>
 * <pre>{@code
 * // Install the device-aware executor wrapper
 * DeviceAwareOpExecutioner.install();
 *
 * // Now all Nd4j operations automatically handle cross-device transfers
 * INDArray cpuArray = Nd4j.create(new float[]{1, 2, 3, 4});
 * INDArray gpuArray = DeviceAwareNd4j.createOnGpu(new long[]{4});
 *
 * // This automatically transfers cpuArray to GPU before execution
 * INDArray result = cpuArray.add(gpuArray);
 * }</pre>
 *
 * Adam Gibson
 * @see OpExecutionDelegator
 * @see DeviceRoutingConfiguration
 */
@Slf4j
public class DeviceAwareOpExecutioner implements OpExecutioner {

    private final OpExecutioner delegate;
    private final OpExecutionDelegator delegator;
    private volatile boolean enabled = true;

    private static volatile DeviceAwareOpExecutioner INSTANCE;

    /**
     * Thread-local routing suppression for native DSP plan execution.
     *
     * <p>While a native DynamicShapePlan executes, ALL of the plan's slots live in
     * plan-managed pools on the plan's device(s), and the plan itself performs any
     * cross-segment data movement. Re-routing a plan-owned op by input location
     * (DeviceRoutingConfiguration.routeOpsByInputLocation) triggers a cross-device
     * migrate of a plan-internal buffer — the migrate is charged against the target
     * device's cap, is invisible to the plan's own allocator, and for fused-chain
     * inputs fails outright ("invalid argument") because the source slot was freed
     * or re-pooled mid-plan. Inside a plan, placement authority belongs to the plan.</p>
     *
     * <p>Suppression engages via two independent signals, either of which suffices:
     * (1) the explicit caller marker {@link #setDspRoutingSuppressed}, and
     * (2) the native DSP ownership probe {@code NativeOpsHolder.getInstance().getNativeOps()
     *     .dspIsOwned()} — true while the executing thread is inside a DSP capture or
     *     replay/slot execution window. Signal (2) requires no cooperation from the
     *     op call sites.</p>
     */
    private static final ThreadLocal<Boolean> DSP_ROUTING_SUPPRESSED = ThreadLocal.withInitial(() -> Boolean.FALSE);

    /** Suppress input-location re-routing for ops executed on the current thread. */
    public static void setDspRoutingSuppressed(boolean suppressed) {
        DSP_ROUTING_SUPPRESSED.set(suppressed);
    }

    /**
     * The explicit caller marker alone, without the native ownership probe. A caller that
     * suppresses around a nested region saves this and restores it, so the nested region
     * never clears an enclosing caller's suppression.
     */
    public static boolean isDspRoutingSuppressionMarked() {
        return DSP_ROUTING_SUPPRESSED.get();
    }

    /**
     * True when ops executed on the current thread must NOT be re-routed:
     * either an explicit suppression marker is set, or the native DSP layer
     * reports that this thread is inside a plan execution (capture or replay).
     */
    public static boolean isDspRoutingSuppressed() {
        if (DSP_ROUTING_SUPPRESSED.get()) {
            return true;
        }
        try {
            return Nd4j.getNativeOps().dspIsOwned();
        } catch (Throwable ignore) {
            // Backends without the DSP lifecycle export simply never suppress.
            return false;
        }
    }
    private static volatile OpExecutioner originalExecutioner;
    private static final Object LOCK = new Object();

    // Multi-backend support: map of device type to executioner
    private final Map<DeviceType, OpExecutioner> backendExecutioners = new ConcurrentHashMap<>();
    private volatile boolean multiBackendEnabled = false;
    /** The device type the primary delegate is registered under. */
    private final DeviceType primaryDeviceType;
    /** Device-type lookups no registered executioner answered (served by the primary delegate). */
    private final LongAdder executionerLookupMisses = new LongAdder();

    /**
     * Create a device-aware wrapper around the given executioner.
     *
     * @param delegate the underlying executioner to wrap
     */
    public DeviceAwareOpExecutioner(OpExecutioner delegate) {
        this.delegate = delegate;
        this.delegator = OpExecutionDelegator.getInstance();

        // Register the primary delegate based on its type
        this.primaryDeviceType = detectExecutionerDeviceType(delegate);
        backendExecutioners.put(primaryDeviceType, delegate);
    }

    /**
     * Detect the device type for an executioner.
     *
     * <p>Asks the canonical device model (AffinityManager.getDeviceType(), the same
     * single source of truth BackendManager.autoInstallDeviceAwareExecutioner() uses)
     * instead of guessing from the executioner's class name. A class-name substring
     * check for "cuda"/"gpu" silently misclassified every other accelerator backend
     * (e.g. VulkanExecutioner, whose package/class name contains neither substring)
     * as DeviceType.CPU, which in turn made installWithMultiBackend() below believe
     * Vulkan's primary backend was CPU-based and skip multi-backend registration.</p>
     */
    private DeviceType detectExecutionerDeviceType(OpExecutioner executioner) {
        if (executioner == null) {
            return DeviceType.CPU;
        }
        try {
            AffinityManager affinityManager = Nd4j.getAffinityManager();
            int numDevices = affinityManager.getNumberOfDevices();
            if (numDevices > 0) {
                List<Integer> deviceIds = affinityManager.getAvailableDeviceIds();
                int deviceId = !deviceIds.isEmpty()
                        ? deviceIds.get(0)
                        : affinityManager.getDeviceForCurrentThread();
                return affinityManager.getDeviceType(deviceId);
            }
        } catch (Exception e) {
            // AffinityManager may not be ready yet (e.g. this is invoked while the
            // backend is still being installed); fall back to the class-name heuristic.
        }
        String className = executioner.getClass().getName().toLowerCase();
        if (className.contains("cuda") || className.contains("gpu")) {
            return DeviceType.CUDA_GPU;
        }
        return DeviceType.CPU;
    }

    /**
     * Register an additional backend executioner for a device type.
     * This enables true multi-backend routing where ops can be executed
     * on different backends based on data location.
     *
     * @param deviceType the device type this executioner handles
     * @param executioner the executioner for that device type
     */
    public void registerBackendExecutioner(DeviceType deviceType, OpExecutioner executioner) {
        backendExecutioners.put(deviceType, executioner);
        multiBackendEnabled = backendExecutioners.size() > 1;
        log.info("Registered {} backend executioner: {}", deviceType, executioner.getClass().getSimpleName());
    }

    /**
     * Get the executioner for a specific device type.
     *
     * @param deviceType the device type
     * @return the executioner, or delegate if not found
     */
    public OpExecutioner getExecutionerForDeviceType(DeviceType deviceType) {
        OpExecutioner exec = backendExecutioners.get(deviceType);
        if (exec != null) {
            return exec;
        }
        executionerLookupMisses.increment();
        return delegate;
    }

    /**
     * The device type the primary delegate is registered under: the affinity manager's type for
     * the backend's devices, which must equal the type of those devices' descriptors.
     */
    public DeviceType getPrimaryDeviceType() {
        return primaryDeviceType;
    }

    /**
     * Lookups by a device type with no registered executioner, answered by the primary delegate.
     * A lookup for the primary backend's own devices must never land here.
     */
    public long getExecutionerLookupMissCount() {
        return executionerLookupMisses.sum();
    }

    private final LongAdder cpuSpilloverExecutions = new LongAdder();

    /**
     * Number of eager ops executed through the secondary CPU executioner.
     */
    public long getCpuSpilloverExecutionCount() {
        return cpuSpilloverExecutions.sum();
    }

    /**
     * Returns true if an executioner is registered for the given device type.
     */
    public boolean hasBackendFor(DeviceType deviceType) {
        return deviceType != null && backendExecutioners.containsKey(deviceType);
    }

    /**
     * Returns true when a secondary CPU executioner is installed and available for spillover.
     */
    public static boolean isCpuExecutionAvailable() {
        DeviceAwareOpExecutioner inst = INSTANCE;
        return inst != null && inst.hasBackendFor(DeviceType.CPU);
    }

    /**
     * Get the executioner for a specific device.
     *
     * @param device the device descriptor
     * @return the appropriate executioner
     */
    public OpExecutioner getExecutionerForDevice(DeviceDescriptor device) {
        if (device == null) {
            return delegate;
        }
        return getExecutionerForDeviceType(device.getDeviceType());
    }

    /**
     * Check if multi-backend mode is enabled (multiple backends registered).
     */
    public boolean isMultiBackendEnabled() {
        return multiBackendEnabled;
    }

    /**
     * Get information about registered backends.
     */
    public String getBackendInfo() {
        StringBuilder sb = new StringBuilder();
        sb.append("DeviceAwareOpExecutioner backends:\n");
        sb.append("  Multi-backend enabled: ").append(multiBackendEnabled).append("\n");
        for (Map.Entry<DeviceType, OpExecutioner> entry : backendExecutioners.entrySet()) {
            sb.append("  ").append(entry.getKey()).append(": ")
              .append(entry.getValue().getClass().getSimpleName()).append("\n");
        }
        return sb.toString();
    }

    /**
     * Install this wrapper as the global OpExecutioner.
     * This enables automatic device transfers for all operations.
     */
    public static void install() {
        synchronized (LOCK) {
            if (INSTANCE != null) {
                log.debug("DeviceAwareOpExecutioner already installed");
                return;
            }

            try {
                // Get the current executioner via reflection since Nd4j.getExecutioner()
                // returns the field directly
                java.lang.reflect.Field field = Nd4j.class
                        .getDeclaredField("OP_EXECUTIONER_INSTANCE");
                field.setAccessible(true);

                originalExecutioner = (OpExecutioner) field.get(null);

                // Nd4j.initializeMultiBackendIfAvailable() can already have assigned a
                // DeviceAwareOpExecutioner directly onto OP_EXECUTIONER_INSTANCE, bypassing
                // this class's own INSTANCE bookkeeping entirely. If we wrapped it again
                // here, every op would route through two nested DeviceAwareOpExecutioners,
                // each independently calling prepareOpForExecution()/selectExecutionerForDevice()
                // and potentially disagreeing on the target device between the two layers
                // before the real backend executioner ever runs (exec(CustomOp) would show
                // DeviceAwareOpExecutioner.exec appearing twice in the stack, which is exactly
                // the double-reentrant routing that produced spurious cross-device rejections).
                // Adopt the existing wrapper instead of nesting a second one around it.
                if (originalExecutioner instanceof DeviceAwareOpExecutioner) {
                    DeviceAwareOpExecutioner existing = (DeviceAwareOpExecutioner) originalExecutioner;
                    INSTANCE = existing;
                    // Keep originalExecutioner pointing at the REAL backend executioner
                    // underneath the adopted wrapper (same field access as the private
                    // constructor uses within this class), not the wrapper itself -
                    // otherwise uninstall()'s "originalExecutioner == null" guard would
                    // never trigger here, silently turning uninstall() into a no-op that
                    // leaves this wrapper installed and INSTANCE never cleared.
                    originalExecutioner = existing.delegate;
                    log.debug("DeviceAwareOpExecutioner already installed via an earlier "
                            + "initialization path; adopting the existing wrapper instead of nesting a new one");
                    return;
                }

                INSTANCE = new DeviceAwareOpExecutioner(originalExecutioner);
                field.set(null, INSTANCE);

                log.info("DeviceAwareOpExecutioner installed - automatic device transfers enabled");
            } catch (Exception e) {
                log.warn("Failed to install DeviceAwareOpExecutioner: {}", e.getMessage());
                throw new RuntimeException("Failed to install device-aware executioner", e);
            }
        }
    }

    /**
     * Install this wrapper with automatic multi-backend discovery.
     * This will:
     * <ul>
     *   <li>Install the DeviceAwareOpExecutioner wrapper</li>
     *   <li>Attempt to load the CPU backend if available</li>
     *   <li>Register CPU as a fallback executioner for spillover</li>
     * </ul>
     *
     * <p>If the primary backend is CUDA and the CPU backend (nd4j-native) is on the classpath,
     * this enables true CPU fallback execution for operations when GPU memory is constrained
     * or data has spilled to CPU.</p>
     *
     * @return true if multi-backend mode was enabled (CPU backend found), false if single-backend only
     */
    public static boolean installWithMultiBackend() {
        synchronized (LOCK) {
            // First do standard install
            install();

            if (INSTANCE == null) {
                return false;
            }

            // Check if primary is GPU-based. Route through DeviceType.isGpu() (the single
            // place that enumerates GPU-class types) rather than listing CUDA_GPU/ROCM_GPU
            // explicitly, so any accelerator backend (CUDA, ROCm, Vulkan, ...) is recognized
            // consistently with BackendManager.autoInstallDeviceAwareExecutioner()'s own check.
            DeviceType primaryType = INSTANCE.detectExecutionerDeviceType(INSTANCE.delegate);
            if (!primaryType.isGpu()) {
                log.debug("Primary backend is not GPU-based, multi-backend mode not needed");
                return false;
            }

            // If CPU was already registered (e.g. via Nd4j.initializeMultiBackendIfAvailable()),
            // avoid reloading a duplicate CPU executioner.
            if (INSTANCE.hasBackendFor(DeviceType.CPU)) {
                log.debug("CPU fallback executioner already registered on DeviceAwareOpExecutioner");
                return true;
            }

            // Try to load CPU backend as fallback
            if (!CpuBackendLoader.isCpuBackendAvailable()) {
                log.info("CPU backend (nd4j-native) not available - single-backend mode only");
                return false;
            }

            OpExecutioner cpuExecutioner = CpuBackendLoader.loadCpuExecutioner();
            if (cpuExecutioner == null) {
                log.warn("Failed to load CPU executioner - single-backend mode only");
                return false;
            }

            // Register CPU backend
            INSTANCE.registerBackendExecutioner(DeviceType.CPU, cpuExecutioner);

            log.info("Multi-backend mode enabled: {} (primary) + CPU (fallback)",
                    primaryType);
            log.info(INSTANCE.getBackendInfo());

            return true;
        }
    }

    /**
     * Check if multi-backend installation should be attempted automatically.
     * Controlled by system property: nd4j.multibackend.enabled
     *
     * @return true if auto multi-backend is enabled
     */
    public static boolean isAutoMultiBackendEnabled() {
        return Boolean.parseBoolean(
                System.getProperty(ND4JSystemProperties.MULTI_BACKEND_EXECUTION_ENABLED, "false"));
    }

    /**
     * Conditionally install with multi-backend if the system property is set.
     * This can be called during Nd4j initialization.
     */
    public static void installIfConfigured() {
        if (isAutoMultiBackendEnabled()) {
            log.info("Auto multi-backend mode enabled via system property");
            installWithMultiBackend();
        }
    }

    /**
     * Uninstall this wrapper and restore the original executioner.
     */
    public static void uninstall() {
        synchronized (LOCK) {
            if (INSTANCE == null || originalExecutioner == null) {
                return;
            }

            try {
                java.lang.reflect.Field field = Nd4j.class
                        .getDeclaredField("OP_EXECUTIONER_INSTANCE");
                field.setAccessible(true);
                field.set(null, originalExecutioner);

                INSTANCE = null;
                originalExecutioner = null;

                log.info("DeviceAwareOpExecutioner uninstalled");
            } catch (Exception e) {
                log.warn("Failed to uninstall DeviceAwareOpExecutioner: {}", e.getMessage());
            }
        }
    }

    /**
     * Check if the device-aware executioner is installed.
     */
    public static boolean isInstalled() {
        return INSTANCE != null;
    }

    /**
     * Get the installed instance (may be null).
     */
    public static DeviceAwareOpExecutioner getInstance() {
        return INSTANCE;
    }

    /**
     * Enable or disable automatic device transfers.
     *
     * @param enabled true to enable, false to disable
     */
    public void setEnabled(boolean enabled) {
        this.enabled = enabled;
    }

    /**
     * Check if automatic device transfers are enabled.
     */
    public boolean isEnabled() {
        return enabled;
    }

    // =========================================================================
    // Op Execution with Device Awareness and Multi-Backend Routing
    // =========================================================================

    private boolean isSecondaryCpuExecution(DeviceDescriptor targetDevice, OpExecutioner targetExecutioner) {
        return targetDevice != null
                && targetDevice.getDeviceType() == DeviceType.CPU
                && targetExecutioner != null
                && targetExecutioner != delegate;
    }

    private <R> R runOnTargetExecutioner(DeviceDescriptor targetDevice,
                                         OpExecutioner targetExecutioner,
                                         Supplier<R> action) {
        if (isSecondaryCpuExecution(targetDevice, targetExecutioner)) {
            cpuSpilloverExecutions.increment();
            try (OpaqueDataBuffer.CpuSpilloverScope ignored = OpaqueDataBuffer.enterCpuSpilloverAllocationScope()) {
                return action.get();
            }
        }
        return action.get();
    }

    private boolean isForeignContextForSecondary(OpContext context, OpExecutioner targetExecutioner) {
        if (context == null || targetExecutioner == delegate) {
            return false;
        }
        OpaqueContext nativeCtx = context.contextPointer();
        return nativeCtx != null && !nativeCtx.isNull()
                && nativeCtx.backendOwner().nativeOps() == Nd4j.getNativeOps();
    }

    private OpContext copyToTargetContext(OpContext source, OpExecutioner targetExecutioner, boolean inplace) {
        OpContext target = targetExecutioner.buildContext();
        target.setExecutionMode(source.getExecutionMode());
        List<INDArray> inputs = source.getInputArrays();
        if (inputs != null && !inputs.isEmpty()) {
            target.setInputArrays(inputs);
        }
        List<INDArray> outputs = source.getOutputArrays();
        if (outputs != null && !outputs.isEmpty()) {
            target.setOutputArrays(outputs);
        }
        List<Long> iArgs = source.getIArguments();
        if (iArgs != null && !iArgs.isEmpty()) {
            long[] arr = new long[iArgs.size()];
            for (int i = 0; i < arr.length; i++) {
                arr[i] = iArgs.get(i);
            }
            target.setIArguments(arr);
        }
        List<Double> tArgs = source.getTArguments();
        if (tArgs != null && !tArgs.isEmpty()) {
            double[] arr = new double[tArgs.size()];
            for (int i = 0; i < arr.length; i++) {
                arr[i] = tArgs.get(i);
            }
            target.setTArguments(arr);
        }
        List<Boolean> bArgs = source.getBArguments();
        if (bArgs != null && !bArgs.isEmpty()) {
            boolean[] arr = new boolean[bArgs.size()];
            for (int i = 0; i < arr.length; i++) {
                arr[i] = bArgs.get(i);
            }
            target.setBArguments(arr);
        }
        List<DataType> dArgs = source.getDArguments();
        if (dArgs != null && !dArgs.isEmpty()) {
            target.setDArguments(dArgs.toArray(new DataType[0]));
        }
        List<String> sArgs = source.getSArguments();
        if (sArgs != null && !sArgs.isEmpty()) {
            target.setSArguments(sArgs.toArray(new String[0]));
        }
        if (inplace) {
            target.markInplace(true);
        }
        return target;
    }

    @Override
    public INDArray[] exec(CustomOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray[] exec(CustomOp op, OpContext context) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op, context);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> {
                if (isForeignContextForSecondary(context, targetExecutioner)) {
                    try (OpContext bridgedCtx = copyToTargetContext(context, targetExecutioner, op.isInplaceCall())) {
                        return targetExecutioner.exec(op, bridgedCtx);
                    } catch (RuntimeException e) {
                        throw e;
                    } catch (Exception e) {
                        throw new RuntimeException("Failed closing bridged secondary OpContext", e);
                    }
                }
                return targetExecutioner.exec(op, context);
            });
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(ReduceOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(BroadcastOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(IndexAccumulation op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(ScalarOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(Op op, OpContext opContext) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op, opContext);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> {
                if (isForeignContextForSecondary(opContext, targetExecutioner)) {
                    boolean inplace = op.x() != null && op.x() == op.z();
                    try (OpContext bridgedCtx = copyToTargetContext(opContext, targetExecutioner, inplace)) {
                        return targetExecutioner.exec(op, bridgedCtx);
                    } catch (RuntimeException e) {
                        throw e;
                    } catch (Exception e) {
                        throw new RuntimeException("Failed closing bridged secondary OpContext", e);
                    }
                }
                return targetExecutioner.exec(op, opContext);
            });
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray exec(RandomOp op) {
        // Random ops use the current device context
        return delegate.exec(op);
    }

    @Override
    public INDArray exec(RandomOp op, Random rng) {
        return delegate.exec(op, rng);
    }

    @Override
    public INDArray exec(Variance accumulation) {
        DeviceDescriptor targetDevice = prepareOpForExecution(accumulation);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(accumulation));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    /**
     * Select the appropriate executioner for a target device and set the CUDA device context.
     * If multi-backend is not enabled or no specific backend is found,
     * returns the default delegate.
     */
    private OpExecutioner selectExecutionerForDevice(DeviceDescriptor device) {
        if (!multiBackendEnabled || device == null) {
            return delegate;
        }
        return getExecutionerForDevice(device);
    }

    /**
     * Set the CUDA device context for the current thread before op execution.
     * This is critical for multi-GPU setups where data may reside on different devices.
     *
     * <p>The method checks if the target device differs from the current thread's device
     * and switches if necessary. This ensures that CUDA operations execute on the
     * device where the data actually resides.</p>
     *
     * @param targetDevice the device where execution should occur (may be null)
     */
    /**
     * Switch to the target device for op execution.
     *
     * @return the original device ID (for restore), or -1 if no switch was needed
     */
    private int setDeviceContextForExecution(DeviceDescriptor targetDevice) {
        if (targetDevice == null) {
            return -1;
        }

        // Only relevant for GPU devices. Route through DeviceType.isGpu() (the single
        // place that enumerates GPU-class types) rather than listing CUDA_GPU/ROCM_GPU
        // here directly, so any accelerator backend that registers a DeviceContextProvider
        // (CUDA, ROCm, Vulkan, ...) gets the same device-context switch on its own terms.
        if (!targetDevice.getDeviceType().isGpu()) {
            return -1;
        }

        try {
            AffinityManager affinityManager = Nd4j.getAffinityManager();
            int currentDevice = affinityManager.getDeviceForCurrentThread();
            int targetDeviceIndex = targetDevice.getDeviceIndex();

            if (currentDevice != targetDeviceIndex) {
                if (log.isDebugEnabled()) {
                    log.debug("Switching {} device from {} to {} for op execution",
                              targetDevice.getDeviceType(), currentDevice, targetDeviceIndex);
                }
                DeviceMemoryManager.getInstance().switchDevice(targetDeviceIndex, "DeviceAwareOpExecutioner.exec", "target-device");
                return currentDevice;
            }
        } catch (Exception e) {
            // Log but don't fail - device may already be correct or single-GPU system
            if (log.isTraceEnabled()) {
                log.trace("Could not set device context: {}", e.getMessage());
            }
        }
        return -1;
    }

    /**
     * Restore the device context after op execution.
     *
     * @param originalDevice the device to restore, or -1 if no restore is needed
     */
    private void restoreDeviceContext(int originalDevice) {
        if (originalDevice >= 0) {
            try {
                DeviceMemoryManager.getInstance().switchDevice(originalDevice, "DeviceAwareOpExecutioner.exec", "restore-device");
            } catch (Exception e) {
                if (log.isTraceEnabled()) {
                    log.trace("Could not restore device context: {}", e.getMessage());
                }
            }
        }
    }

    /**
     * Helper class to save and restore device context around operations.
     * Use this for external code that needs to temporarily switch devices.
     * The exec/execAndReturn methods handle save/restore internally.
     */
    public static class DeviceContextScope implements AutoCloseable {
        private final int originalDevice;
        private final boolean switched;

        public DeviceContextScope(int targetDevice) {
            AffinityManager affinityManager = Nd4j.getAffinityManager();
            this.originalDevice = affinityManager.getDeviceForCurrentThread();
            this.switched = (originalDevice != targetDevice);

            if (switched) {
                DeviceMemoryManager.getInstance().switchDevice(targetDevice, "DeviceAwareOpExecutioner.exec", "target-device");
            }
        }

        @Override
        public void close() {
            if (switched) {
                DeviceMemoryManager.getInstance().switchDevice(originalDevice, "DeviceAwareOpExecutioner.exec", "restore-device");
            }
        }
    }

    // =========================================================================
    // Device Transfer Logic
    // =========================================================================

    /**
     * Prepare a CustomOp for execution by transferring inputs if needed.
     *
     * @return the target device for execution
     */
    private DeviceDescriptor prepareOpForExecution(CustomOp op) {
        if (!enabled) {
            return null;
        }

        // Inside a native DSP plan execution the plan owns placement and any
        // cross-segment movement; re-routing here would migrate plan-internal
        // buffers against the plan's allocator and cap accounting.
        if (isDspRoutingSuppressed()) {
            return null;
        }

        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();
        if (!config.isAutoTransferEnabled()) {
            return getDefaultTargetDevice(op);
        }

        DeviceDescriptor targetDevice = delegator.prepareForExecution(op);

        if (config.isLogRoutingDecisions() && targetDevice != null) {
            log.debug("Op {} executing on device: {}", op.opName(), targetDevice.getDeviceId());
        }

        return targetDevice;
    }

    /**
     * Prepare a CustomOp with OpContext for execution.
     *
     * @return the target device for execution
     */
    private DeviceDescriptor prepareOpForExecution(CustomOp op, OpContext context) {
        if (!enabled || context == null) {
            return prepareOpForExecution(op);
        }
        if (isDspRoutingSuppressed()) {
            return null;
        }

        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();
        if (!config.isAutoTransferEnabled()) {
            return getDefaultTargetDevice(op);
        }

        // Transfer inputs from context
        List<INDArray> inputs = context.getInputArrays();
        DeviceDescriptor targetDevice = null;

        if (inputs != null && !inputs.isEmpty()) {
            targetDevice = delegator.selectTargetDeviceForArrays(inputs);

            for (INDArray input : inputs) {
                if (input != null) {
                    delegator.transferArrayToDevice(input, targetDevice, config);
                }
            }
        }

        return targetDevice;
    }

    /**
     * Prepare a standard Op for execution.
     *
     * @return the target device for execution
     */
    private DeviceDescriptor prepareOpForExecution(Op op) {
        if (!enabled || op == null) {
            return null;
        }
        if (isDspRoutingSuppressed()) {
            return null;
        }

        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();
        if (!config.isAutoTransferEnabled()) {
            return getDefaultTargetDevice(op);
        }

        return delegator.prepareForExecution(op);
    }

    /**
     * Prepare a standard Op for execution using OpContext inputs when available.
     *
     * @return the target device for execution
     */
    private DeviceDescriptor prepareOpForExecution(Op op, OpContext context) {
        if (!enabled || op == null) {
            return null;
        }
        if (isDspRoutingSuppressed()) {
            return null;
        }

        DeviceRoutingConfiguration config = DeviceRoutingConfiguration.current();
        if (!config.isAutoTransferEnabled()) {
            return getDefaultTargetDevice(op);
        }

        if (context != null) {
            List<INDArray> inputs = context.getInputArrays();
            if (inputs != null && !inputs.isEmpty()) {
                DeviceDescriptor targetDevice = delegator.selectTargetDeviceForArrays(inputs);
                for (INDArray input : inputs) {
                    if (input != null) {
                        delegator.transferArrayToDevice(input, targetDevice, config);
                    }
                }
                return targetDevice;
            }
        }

        return prepareOpForExecution(op);
    }

    /**
     * Get the default target device based on op inputs.
     */
    private DeviceDescriptor getDefaultTargetDevice(CustomOp op) {
        if (op == null) return null;
        List<INDArray> inputs = op.inputArguments();
        if (inputs != null && !inputs.isEmpty()) {
            return delegator.selectTargetDeviceForArrays(inputs);
        }
        return null;
    }

    /**
     * Get the default target device based on op inputs.
     */
    private DeviceDescriptor getDefaultTargetDevice(Op op) {
        if (op == null) return null;
        List<INDArray> inputs = new ArrayList<>();
        if (op.x() != null) {
            inputs.add(op.x());
        }
        if (op.y() != null) {
            inputs.add(op.y());
        }
        if (op.z() != null) {
            inputs.add(op.z());
        }
        if (!inputs.isEmpty()) {
            return delegator.selectTargetDeviceForArrays(inputs);
        }
        return null;
    }

    /**
     * Get the device an array resides on.
     */
    private DeviceDescriptor getArrayDevice(INDArray array) {
        if (array == null) {
            return null;
        }

        DataBuffer buffer = array.data();
        if (buffer != null && buffer.isHybrid()) {
            DeviceDescriptor effective = buffer.asHybrid().getEffectiveDevice();
            return effective != null ? effective : DeviceDescriptor.cpu();
        }
        return DeviceDescriptor.cpu();
    }

    // =========================================================================
    // Delegate Methods (pass-through to underlying executioner)
    // =========================================================================

    @Override
    public Nd4jEventLog getNd4jEventLog() {
        return delegate.getNd4jEventLog();
    }

    @Override
    public boolean isVerbose() {
        return delegate.isVerbose();
    }

    @Override
    public boolean isDebug() {
        return delegate.isDebug();
    }

    @Override
    public ExecutionerType type() {
        return delegate.type();
    }

    @Override
    public OpContext injectNewContext() {
        return delegate.injectNewContext();
    }

    @Override
    public void clearOpContext() {
        delegate.clearOpContext();
    }

    @Override
    public void setNextOpContext(OpContext context) {
        delegate.setNextOpContext(context);
    }

    @Override
    public String getLastOp() {
        return delegate.getLastOp();
    }

    @Override
    public void push() {
        delegate.push();
    }

    @Override
    public void commit() {
        delegate.commit();
    }

    @Override
    public void prepareRelease() {
        delegate.prepareRelease();
    }

    @Override
    public Map<String, CustomOpDescriptor> getCustomOperations() {
        return delegate.getCustomOperations();
    }

    @Override
    public void refreshCustomOperations() {
        delegate.refreshCustomOperations();
        for (OpExecutioner exec : backendExecutioners.values()) {
            if (exec != null && exec != delegate) {
                exec.refreshCustomOperations();
            }
        }
    }

    @Override
    public CustomOp execAndReturn(CustomOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public INDArray[] allocateOutputArrays(CustomOp op) {
        return delegate.allocateOutputArrays(op);
    }

    @Override
    public void enableDebugMode(boolean reallyEnable) {
        delegate.enableDebugMode(reallyEnable);
    }

    @Override
    public void enableVerboseMode(boolean reallyEnable) {
        delegate.enableVerboseMode(reallyEnable);
    }

    @Override
    public void registerGraph(long id, Pointer flatBufferGraph) {
        delegate.registerGraph(id, flatBufferGraph);
    }

    @Override
    public Map<String, INDArray> executeGraph(long id, Map<String, INDArray> map, Map<String, Integer> reverseMap) {
        return delegate.executeGraph(id, map, reverseMap);
    }

    @Override
    public void forgetGraph(long id) {
        delegate.forgetGraph(id);
    }

    @Override
    public TADManager getTADManager() {
        return delegate.getTADManager();
    }

    @Override
    public void setProfilingMode(ProfilingMode mode) {
        delegate.setProfilingMode(mode);
    }

    @Override
    public void setProfilingConfig(ProfilerConfig config) {
        delegate.setProfilingConfig(config);
    }

    @Override
    public ProfilerConfig getProfilingConfig() {
        return delegate.getProfilingConfig();
    }

    @Override
    public ProfilingMode getProfilingMode() {
        return delegate.getProfilingMode();
    }

    @Override
    public TadPack tadShapeInfoAndOffsets(INDArray array, long[] dimension) {
        return delegate.tadShapeInfoAndOffsets(array, dimension);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, boolean empty) {
        return delegate.createShapeInfo(shape, stride, elementWiseStride, order, dtype, empty);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride, char order, DataType dtype, long extras) {
        return delegate.createShapeInfo(shape, stride, elementWiseStride, order, dtype, extras);
    }

    @Override
    public OpContext buildContext() {
        return delegate.buildContext();
    }

    @Override
    public INDArrayStatistics inspectArray(INDArray array) {
        return delegate.inspectArray(array);
    }

    @Override
    public DataBuffer createConstantBuffer(long[] values, DataType desiredType) {
        return delegate.createConstantBuffer(values, desiredType);
    }

    @Override
    public DataBuffer createConstantBuffer(double[] values, DataType desiredType) {
        return delegate.createConstantBuffer(values, desiredType);
    }

    @Override
    public DataBuffer createConstantBuffer(int[] values, DataType desiredType) {
        return delegate.createConstantBuffer(values, desiredType);
    }

    @Override
    public DataBuffer createConstantBuffer(float[] values, DataType desiredType) {
        return delegate.createConstantBuffer(values, desiredType);
    }

    @Override
    public Properties getEnvironmentInformation() {
        return delegate.getEnvironmentInformation();
    }

    @Override
    public INDArray exec(Op op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.exec(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public TransformOp execAndReturn(TransformOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public ReduceOp execAndReturn(ReduceOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public Variance execAndReturn(Variance op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public IndexAccumulation execAndReturn(IndexAccumulation op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public ScalarOp execAndReturn(ScalarOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public BroadcastOp execAndReturn(BroadcastOp op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public Op execAndReturn(Op op) {
        DeviceDescriptor targetDevice = prepareOpForExecution(op);
        int originalDevice = setDeviceContextForExecution(targetDevice);
        try {
            OpExecutioner targetExecutioner = selectExecutionerForDevice(targetDevice);
            return runOnTargetExecutioner(targetDevice, targetExecutioner, () -> targetExecutioner.execAndReturn(op));
        } finally {
            restoreDeviceContext(originalDevice);
        }
    }

    @Override
    public void exec(MetaOp op) {
        delegate.exec(op);
    }

    @Override
    public void exec(GridOp op) {
        delegate.exec(op);
    }

    @Override
    public void printEnvironmentInformation() {
        delegate.printEnvironmentInformation();
    }

    @Override
    public void setSkipDeviceCoherency(boolean skip) {
        delegate.setSkipDeviceCoherency(skip);
    }

    @Override
    public boolean isExperimentalMode() {
        return delegate.isExperimentalMode();
    }

    @Override
    public void setElementsThreshold(int threshold) {
        delegate.setElementsThreshold(threshold);
    }

    @Override
    public void setTadThreshold(int threshold) {
        delegate.setTadThreshold(threshold);
    }

    @Override
    public String getString(DataBuffer buffer, long index) {
        return delegate.getString(buffer, index);
    }

    @Override
    public DataBuffer createShapeInfo(long[] shape, long[] stride, long elementWiseStride,
                                       char order, DataType dtype, boolean empty, boolean isView) {
        return delegate.createShapeInfo(shape, stride, elementWiseStride, order, dtype, empty, isView);
    }

    @Override
    public int useCount(DataBuffer buffer) {
        return delegate.useCount(buffer);
    }

    @Override
    public List<DataBuffer> calculateOutputShape(CustomOp op) {
        return delegate.calculateOutputShape(op);
    }

    @Override
    public List<DataBuffer> calculateOutputShape(CustomOp op, OpContext opContext) {
        if (opContext != null && hasBackendFor(DeviceType.CPU)) {
            OpaqueContext nativeCtx = opContext.contextPointer();
            if (nativeCtx != null && !nativeCtx.isNull()
                    && nativeCtx.backendOwner().nativeOps() != Nd4j.getNativeOps()) {
                return getExecutionerForDeviceType(DeviceType.CPU).calculateOutputShape(op, opContext);
            }
        }
        return delegate.calculateOutputShape(op, opContext);
    }
}
