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

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.io.ReflectionUtils;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Multi-backend NativeOps holder that can load and manage multiple backend implementations
 * simultaneously (e.g., CPU, CUDA, Vulkan, ZLUDA, TPU, ROCm, Metal).
 *
 * <p>This enables true multi-device operation where:
 * <ul>
 *   <li>CPU arrays can be processed by the CPU backend</li>
 *   <li>GPU arrays can be processed by the appropriate GPU backend</li>
 *   <li>TPU arrays can be processed by the TPU backend</li>
 *   <li>Cross-device operations automatically transfer data as needed</li>
 * </ul>
 *
 * <h2>Supported Backends:</h2>
 * <ul>
 *   <li><b>CPU (nd4j-native)</b> - Standard CPU execution with OneDNN/MKL helpers</li>
 *   <li><b>CUDA (nd4j-cuda)</b> - NVIDIA GPU execution with cuDNN helpers</li>
 *   <li><b>Vulkan (nd4j-vulkan)</b> - Cross-vendor Vulkan compute execution</li>
 *   <li><b>Level Zero (nd4j-levelzero)</b> - Intel GPU execution via the Level Zero driver</li>
 *   <li><b>ZLUDA (nd4j-zluda)</b> - AMD/Intel GPU via CUDA API translation</li>
 *   <li><b>TPU (nd4j-tpu)</b> - Google Cloud TPU via PJRT runtime</li>
 *   <li><b>ROCm</b> - Native AMD GPU (future)</li>
 *   <li><b>Metal</b> - Apple GPU (future)</li>
 * </ul>
 *
 * <h2>Usage:</h2>
 * <pre>{@code
 * // Enable multi-backend mode (discovers and loads all available backends)
 * MultiBackendNativeOpsHolder.enableMultiBackend();
 *
 * // Check what's available
 * Set<DeviceType> available = MultiBackendNativeOpsHolder.getInstance().getAvailableBackendTypes();
 *
 * // Get ops for a specific device
 * NativeOps cpuOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDevice(DeviceDescriptor.cpu());
 * NativeOps gpuOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDevice(DeviceDescriptor.cuda(0));
 *
 * // Get backend info
 * System.out.println(MultiBackendNativeOpsHolder.getInstance().getBackendInfo());
 * }</pre>
 *
 * Adam Gibson
 */
@Slf4j
public class MultiBackendNativeOpsHolder {

    private static final MultiBackendNativeOpsHolder INSTANCE = new MultiBackendNativeOpsHolder();

    /**
     * The NativeOps bindings the backends on the classpath own, by binding key. Each Nd4jBackend names the key its
     * binding registers under ({@link Nd4jBackend#nativeBindingKey()}) and the binding class (its native.ops); a
     * backend that packages no binding names neither. Built once from the backends themselves, so no entry names a
     * binding no backend packages, and a binding two backends can run (nd4j-cuda and nd4j-zluda both run Nd4jCuda)
     * registers under the key of the backend actually on the classpath. Priorities are the backends' own
     * ({@link Nd4jBackend#getPriority()}), the ones Nd4j selects its primary backend by.
     */
    private static volatile Map<DeviceType, BackendInfo> bindingRegistry;

    private static Map<DeviceType, BackendInfo> bindingRegistry() {
        Map<DeviceType, BackendInfo> registry = bindingRegistry;
        if (registry == null) {
            synchronized (MultiBackendNativeOpsHolder.class) {
                registry = bindingRegistry;
                if (registry == null) {
                    registry = bindingsOf(ND4JClassLoading.loadService(Nd4jBackend.class));
                    bindingRegistry = registry;
                }
            }
        }
        return registry;
    }

    /**
     * The registry the given backends own. A key two backends claim, or a binding class two backends package, is
     * ambiguous (one process loads one such binding) and fails; so does a backend that declares a key and no binding,
     * or a binding and no key.
     */
    static Map<DeviceType, BackendInfo> bindingsOf(Iterable<Nd4jBackend> backends) {
        Map<DeviceType, BackendInfo> registry = new LinkedHashMap<>();
        Map<String, String> bindingOwners = new HashMap<>();
        for (Nd4jBackend backend : backends) {
            String owner = backend.getClass().getName();
            DeviceType key = backend.nativeBindingKey();
            String className = backend.nativeBindingClassName();
            if (key == null) {
                if (className != null) {
                    throw new IllegalStateException("Backend " + owner + " packages the NativeOps binding " + className
                            + " but declares no nativeBindingKey()");
                }
                continue;
            }
            if (className == null) {
                throw new IllegalStateException("Backend " + owner + " declares the binding key " + key
                        + " but packages no " + Nd4jBackend.NATIVE_OPS_PROPERTY + " binding");
            }
            BackendInfo claimed = registry.get(key);
            if (claimed != null) {
                throw new IllegalStateException("Backends " + claimed.backendClass + " and " + owner
                        + " both claim the NativeOps binding key " + key);
            }
            String sharing = bindingOwners.put(className, owner);
            if (sharing != null) {
                throw new IllegalStateException("Backends " + sharing + " and " + owner + " both package the NativeOps "
                        + "binding " + className + "; a process loads one, so which key it stands for is ambiguous");
            }
            registry.put(key, new BackendInfo(className, backend.getClass().getSimpleName() + " (" + backend.getBackendId()
                    + ")", backend.getPriority(), backend.getBackendId(), owner, backend.nativeReleaseIsOrdered()));
        }
        return Collections.unmodifiableMap(registry);
    }

    /**
     * The bindings the backends on the classpath own: binding key to NativeOps binding class, in discovery order.
     *
     * @return an unmodifiable key to binding-class map
     */
    public static Map<DeviceType, String> registeredBindingClasses() {
        Map<DeviceType, String> classes = new LinkedHashMap<>();
        for (Map.Entry<DeviceType, BackendInfo> entry : bindingRegistry().entrySet()) {
            classes.put(entry.getKey(), entry.getValue().className);
        }
        return Collections.unmodifiableMap(classes);
    }

    /**
     * The binding keys in the order this holder prefers a loaded binding as primary: highest backend priority
     * first, discovery order among equals (initializeMultiBackend keeps the first strictly higher priority). It is
     * the order Nd4jBackend.load() tries backends in (a stable sort of the same ServiceLoader list by getPriority(),
     * high first).
     *
     * @return an unmodifiable list of binding keys
     */
    public static List<DeviceType> bindingKeysByPriority() {
        List<Map.Entry<DeviceType, BackendInfo>> entries = new ArrayList<>(bindingRegistry().entrySet());
        entries.sort((a, b) -> Integer.compare(b.getValue().priority, a.getValue().priority));
        List<DeviceType> keys = new ArrayList<>(entries.size());
        for (Map.Entry<DeviceType, BackendInfo> entry : entries) {
            keys.add(entry.getKey());
        }
        return Collections.unmodifiableList(keys);
    }

    private static String displayNameOf(DeviceType key) {
        BackendInfo info = key == null ? null : bindingRegistry().get(key);
        return info != null ? info.displayName : String.valueOf(key);
    }

    // Loaded backend implementations and their exact ownership authorities.
    private final Map<DeviceType, NativeOps> loadedBackends = new ConcurrentHashMap<>();
    private final Map<DeviceType, NativeBufferOwner> backendOwners = new ConcurrentHashMap<>();

    // Device to backend mapping (for specific device instances)
    private final Map<String, NativeOps> deviceOpsMap = new ConcurrentHashMap<>();

    // Primary backend (highest priority available)
    @Getter
    private volatile NativeOps primaryOps;

    @Getter
    private volatile DeviceType primaryBackendType;

    // State tracking
    private final AtomicBoolean initialized = new AtomicBoolean(false);
    private final AtomicBoolean multiBackendEnabled = new AtomicBoolean(false);

    // Statistics per backend type
    private final Map<DeviceType, AtomicLong> opCounts = new ConcurrentHashMap<>();

    // Legacy accessors for backward compatibility
    @Getter
    private volatile NativeOps cpuOps;
    @Getter
    private volatile NativeOps cudaOps;

    private MultiBackendNativeOpsHolder() {
        // Initialize op counters for all device types
        for (DeviceType type : DeviceType.values()) {
            opCounts.put(type, new AtomicLong(0));
        }
    }

    public static MultiBackendNativeOpsHolder getInstance() {
        return INSTANCE;
    }

    /**
     * Enable multi-backend mode, attempting to load all available backends.
     *
     * @return true if at least one backend was loaded
     */
    public static boolean enableMultiBackend() {
        return getInstance().initializeMultiBackend();
    }

    /**
     * Register a pre-loaded NativeOps instance.
     * This is used by NativeOpsHolder to register the primary backend so that
     * MultiBackendNativeOpsHolder doesn't try to load it again.
     *
     * @param deviceType the device type this NativeOps handles
     * @param ops the NativeOps instance
     */
    public void registerPreloadedBackend(DeviceType deviceType, NativeOps ops) {
        if (deviceType != null && ops != null) {
            loadedBackends.putIfAbsent(deviceType, ops);
            log.debug("Registered pre-loaded backend for {}", deviceType);

            // Set legacy accessors if applicable
            if (deviceType == DeviceType.CPU && cpuOps == null) {
                cpuOps = ops;
            } else if (deviceType == DeviceType.CUDA_GPU && cudaOps == null) {
                cudaOps = ops;
            }
        }
    }

    /**
     * Return an already initialized backend without triggering discovery.
     *
     * <p>This package-private identity lookup lets {@link NativeOpsHolder} reuse
     * a binding initialized earlier by multi-backend discovery. It deliberately
     * does not instantiate, select, or initialize a backend.</p>
     */
    NativeOps getLoadedBackendIfPresent(DeviceType deviceType) {
        return deviceType == null ? null : loadedBackends.get(deviceType);
    }

    /**
     * Check if multi-backend mode is enabled (more than one backend loaded).
     */
    public static boolean isMultiBackendEnabled() {
        return getInstance().multiBackendEnabled.get();
    }

    /**
     * Initialize multi-backend support by discovering and loading all available backends.
     */
    private synchronized boolean initializeMultiBackend() {
        if (initialized.get()) {
            return multiBackendEnabled.get();
        }

        log.info("Initializing multi-backend NativeOps support...");
        log.info("Discovering available backends from registry ({} known backends)", bindingRegistry().size());

        int loadedCount = 0;
        int highestPriority = Integer.MIN_VALUE;

        // Try to load each registered backend
        for (Map.Entry<DeviceType, BackendInfo> entry : bindingRegistry().entrySet()) {
            DeviceType deviceType = entry.getKey();
            BackendInfo info = entry.getValue();

            // Reuse a backend preloaded by NativeOpsHolder, otherwise load it now.
            NativeOps preloadedOps = loadedBackends.get(deviceType);
            if (preloadedOps != null) {
                if (!hasUsableDevices(deviceType, preloadedOps, info.displayName)) {
                    loadedBackends.remove(deviceType, preloadedOps);
                    if (deviceType == DeviceType.CUDA_GPU && cudaOps == preloadedOps) {
                        cudaOps = null;
                    }
                    continue;
                }

                loadedCount++;
                log.debug("Using pre-loaded {} backend", info.displayName);
                registerDevicesForBackend(deviceType, info, preloadedOps);

                if (info.priority > highestPriority) {
                    highestPriority = info.priority;
                    primaryOps = preloadedOps;
                    primaryBackendType = deviceType;
                }
                continue;
            }

            try {
                NativeOps ops = loadBackend(info.className);
                if (ops != null) {
                    // Initialize the backend
                    try {
                        ops.initializeDevicesAndFunctions();
                    } catch (LinkageError | RuntimeException e) {
                        log.warn("Backend {} is installed but native initialization failed",
                                info.displayName, e);
                        continue;
                    }

                    if (!hasUsableDevices(deviceType, ops, info.displayName)) {
                        continue;
                    }

                    loadedBackends.put(deviceType, ops);
                    loadedCount++;
                    log.info("Successfully loaded {} backend: {}", info.displayName, info.className);

                    // Register devices for this backend
                    registerDevicesForBackend(deviceType, info, ops);

                    // Track primary backend (highest priority)
                    if (info.priority > highestPriority) {
                        highestPriority = info.priority;
                        primaryOps = ops;
                        primaryBackendType = deviceType;
                    }

                    // Set legacy accessors
                    if (deviceType == DeviceType.CPU) {
                        cpuOps = ops;
                    } else if (deviceType == DeviceType.CUDA_GPU) {
                        cudaOps = ops;
                    }
                }
            } catch (LinkageError | RuntimeException e) {
                log.warn("Backend {} is installed but could not be loaded", info.displayName, e);
            }
        }

        if (loadedCount == 0) {
            // Discovery is allowed to be retried after dependencies or native libraries
            // become available. Never cache an empty backend set as initialized.
            multiBackendEnabled.set(false);
            primaryOps = null;
            primaryBackendType = null;
            cpuOps = null;
            cudaOps = null;
            log.error("No backends loaded; multi-backend initialization remains incomplete.");
            return false;
        }

        multiBackendEnabled.set(loadedCount > 1);
        initialized.set(true);

        // Log summary
        if (multiBackendEnabled.get()) {
            log.info("Multi-backend mode enabled: {} backends available", loadedCount);
            log.info("Primary backend: {} (priority {})", displayNameOf(primaryBackendType), highestPriority);
        } else {
            log.info("Single backend mode: {} only", displayNameOf(primaryBackendType));
        }

        return loadedCount > 0;
    }

    /**
     * Register all devices for a given backend type.
     */
    private void registerDevicesForBackend(DeviceType deviceType, BackendInfo info, NativeOps ops) {
        try {
            int deviceCount = ops.getAvailableDevices();
            if (deviceCount <= 0) {
                // Only the CPU backend has a synthetic logical device. Accelerators are
                // registered exclusively from devices reported by their native runtime.
                if (deviceType != DeviceType.CPU) {
                    log.debug("No devices to register for {} backend (0 available)", deviceType);
                    return;
                }
                deviceCount = 1; // CPU always has at least one logical device
            }

            for (int i = 0; i < deviceCount; i++) {
                DeviceDescriptor device = createDeviceDescriptor(deviceType, info, i);
                if (device != null) {
                    deviceOpsMap.put(device.getDeviceId(), ops);
                    log.debug("Registered device: {}", device.getDeviceId());
                }
            }
            log.info("Registered {} devices for {} backend", deviceCount, deviceType);
        } catch (LinkageError | RuntimeException e) {
            throw new IllegalStateException(
                    "Native device enumeration failed for backend " + deviceType, e);
        }
    }

    /**
     * The descriptor of device `index` of the backend owning binding key `deviceType`, in that backend's identity
     * (backend id, key, index): a ZLUDA device is ("zluda", ROCM_GPU, i), the id its discovered descriptor carries,
     * so getOpsForDevice matches it exactly.
     */
    private DeviceDescriptor createDeviceDescriptor(DeviceType deviceType, BackendInfo info, int index) {
        if (deviceType == DeviceType.CPU) {
            return DeviceDescriptor.cpu(index);
        }
        if (deviceType == DeviceType.CUDA_GPU) {
            return DeviceDescriptor.cuda(index);
        }
        return DeviceDescriptor.accelerator(info.backendId, deviceType, index);
    }

    /**
     * A non-CPU backend is admissible only when its native discovery authority
     * reports at least one usable device.
     */
    private boolean hasUsableDevices(DeviceType deviceType, NativeOps ops, String displayName) {
        if (deviceType == DeviceType.CPU) {
            return true;
        }

        try {
            int deviceCount = ops.getAvailableDevices();
            if (deviceCount > 0) {
                return true;
            }
            log.info("Skipping {} backend: native discovery reported no usable devices", displayName);
        } catch (LinkageError | RuntimeException e) {
            log.warn("Backend {} is installed but native device discovery failed", displayName, e);
        }
        return false;
    }

    /**
     * Load a backend by class name.
     */
    private NativeOps loadBackend(String className) {
        Class<?> clazz = ND4JClassLoading.loadClassByName(className);
        if (clazz == null) {
            return null;
        }
        if (!NativeOps.class.isAssignableFrom(clazz)) {
            throw new IllegalStateException(
                    "Registered backend class does not implement NativeOps: " + className);
        }
        return (NativeOps) ReflectionUtils.newInstance(clazz.asSubclass(NativeOps.class));
    }

    /**
     * Get the NativeOps implementation for a specific device.
     *
     * @param device the device descriptor
     * @return the exact backend NativeOps, or the primary backend when device is null
     */
    public NativeOps getOpsForDevice(DeviceDescriptor device) {
        if (!initialized.get()) {
            initializeMultiBackend();
        }

        if (device == null) {
            return primaryOps;
        }

        // First try exact device match
        NativeOps ops = deviceOpsMap.get(device.getDeviceId());
        if (ops != null) {
            return ops;
        }

        // NativeOps instances are backend-scoped, so route an unregistered device index
        // through its exact backend type.
        return getOpsForDeviceType(device.getDeviceType());
    }

    /**
     * Get the appropriate NativeOps for executing on a target device type.
     *
     * @param deviceType the device type
     * @return the NativeOps for that device type, or the primary backend when deviceType is null
     * @throws IllegalStateException if the explicitly requested backend is unavailable
     */
    public NativeOps getOpsForDeviceType(DeviceType deviceType) {
        if (!initialized.get()) {
            initializeMultiBackend();
        }

        if (deviceType == null) {
            return primaryOps;
        }

        NativeOps ops = loadedBackends.get(deviceType);
        if (ops == null) {
            BackendInfo owner = bindingRegistry().get(deviceType);
            throw new IllegalStateException(
                    "Requested backend " + deviceType + " is not available: "
                            + (owner == null
                                    ? "no backend on the classpath owns the NativeOps binding key " + deviceType
                                    : owner.backendClass + " owns the binding key " + deviceType + " (" + owner.className
                                            + ") but it did not load or reported no usable device")
                            + ". Loaded backends: " + loadedBackends.keySet());
        }
        return ops;
    }

    /** The exact owner of a loaded binding: its key, the owning backend's id and its release ordering. */
    private static NativeOpsBufferOwner newOwner(NativeOps nativeOps, DeviceType type) {
        BackendInfo info = bindingRegistry().get(type);
        if (info == null) {
            throw new IllegalStateException("No backend on the classpath owns the NativeOps binding key " + type);
        }
        return new NativeOpsBufferOwner(nativeOps, type, info.backendId, info.releaseOrdered);
    }

    /**
     * Get the exact owner for an already registered NativeOps instance.
     *
     * <p>Lookup is by object identity and does not initialize, select, or infer a
     * primary backend. This is the authority to use when a caller already holds
     * the NativeOps instance that created a native object.</p>
     */
    public NativeBufferOwner getOwnerForNativeOps(NativeOps nativeOps) {
        if (nativeOps == null) {
            throw new IllegalArgumentException("NativeOps cannot be null");
        }

        for (Map.Entry<DeviceType, NativeOps> entry : loadedBackends.entrySet()) {
            if (entry.getValue() == nativeOps) {
                DeviceType type = entry.getKey();
                return backendOwners.compute(type, (ignored, existing) -> {
                    if (existing != null && existing.nativeOps() == nativeOps) {
                        return existing;
                    }
                    return newOwner(nativeOps, type);
                });
            }
        }

        throw new IllegalStateException(
                "NativeOps instance is not registered with the multi-backend holder: "
                        + nativeOps.getClass().getName());
    }

    /**
     * Get the exact owner for a selected device. The returned owner retains the
     * same NativeOps instance and never routes through the primary backend.
     */
    public NativeBufferOwner getOwnerForDevice(DeviceDescriptor device) {
        DeviceType type = device != null ? device.getDeviceType() : primaryBackendType;
        return getOwnerForDeviceType(type);
    }

    /**
     * Get the exact owner for a selected backend type.
     */
    public NativeBufferOwner getOwnerForDeviceType(DeviceType deviceType) {
        DeviceType type = deviceType != null ? deviceType : primaryBackendType;
        NativeOps ops = getOpsForDeviceType(type);
        return backendOwners.compute(type, (ignored, existing) -> {
            if (existing != null && existing.nativeOps() == ops) {
                return existing;
            }
            return newOwner(ops, type);
        });
    }

    /**
     * Registers a richer backend-specific owner for an already loaded NativeOps
     * instance. The native binding identity must match exactly.
     */
    public void registerBackendOwner(DeviceType deviceType, NativeBufferOwner owner) {
        if (deviceType == null || owner == null) {
            throw new IllegalArgumentException("Backend type and owner cannot be null");
        }
        NativeOps registered = getOpsForDeviceType(deviceType);
        if (registered != owner.nativeOps()) {
            throw new IllegalArgumentException(
                    "Owner NativeOps does not match the registered " + deviceType + " binding");
        }
        backendOwners.put(deviceType, owner);
    }

    /**
     * Check if a specific backend is available.
     */
    public boolean isBackendAvailable(DeviceType deviceType) {
        if (!initialized.get()) {
            initializeMultiBackend();
        }

        if (deviceType == null) {
            return false;
        }

        return loadedBackends.containsKey(deviceType);
    }

    /**
     * Get all available backend types.
     *
     * @return set of available device types
     */
    public Set<DeviceType> getAvailableBackendTypes() {
        if (!initialized.get()) {
            initializeMultiBackend();
        }
        return Collections.unmodifiableSet(loadedBackends.keySet());
    }

    /**
     * Get the number of loaded backends.
     */
    public int getLoadedBackendCount() {
        if (!initialized.get()) {
            initializeMultiBackend();
        }
        return loadedBackends.size();
    }

    /**
     * Get all registered device IDs.
     *
     * @return set of device IDs
     */
    public Set<String> getRegisteredDeviceIds() {
        if (!initialized.get()) {
            initializeMultiBackend();
        }
        return Collections.unmodifiableSet(deviceOpsMap.keySet());
    }

    /**
     * Get the number of available devices for a backend type.
     */
    public int getDeviceCount(DeviceType deviceType) {
        if (!initialized.get()) {
            initializeMultiBackend();
        }

        NativeOps ops = loadedBackends.get(deviceType);
        if (ops == null) {
            return 0;
        }

        try {
            return ops.getAvailableDevices();
        } catch (LinkageError | RuntimeException e) {
            throw new IllegalStateException(
                    "Could not query device count for loaded backend " + deviceType, e);
        }
    }

    /**
     * Get detailed information about loaded backends.
     */
    public String getBackendInfo() {
        if (!initialized.get()) {
            initializeMultiBackend();
        }

        StringBuilder sb = new StringBuilder();
        sb.append("Multi-Backend NativeOps Status:\n");
        sb.append("  Initialized: ").append(initialized.get()).append("\n");
        sb.append("  Multi-backend enabled: ").append(multiBackendEnabled.get()).append("\n");
        sb.append("  Loaded backends: ").append(loadedBackends.size()).append("\n");

        for (Map.Entry<DeviceType, BackendInfo> entry : bindingRegistry().entrySet()) {
            DeviceType type = entry.getKey();
            BackendInfo info = entry.getValue();
            boolean loaded = loadedBackends.containsKey(type);
            sb.append("  - ").append(info.displayName).append(": ");
            if (loaded) {
                int deviceCount = getDeviceCount(type);
                sb.append("loaded (").append(deviceCount).append(" device(s))");
                if (type == primaryBackendType) {
                    sb.append(" [PRIMARY]");
                }
            } else {
                sb.append("not available");
            }
            sb.append("\n");
        }

        sb.append("  Registered devices: ").append(deviceOpsMap.size()).append("\n");
        for (String deviceId : deviceOpsMap.keySet()) {
            sb.append("    - ").append(deviceId).append("\n");
        }

        return sb.toString();
    }

    /**
     * Record op execution for statistics.
     */
    public void recordOpExecution(DeviceType deviceType) {
        if (deviceType != null) {
            opCounts.computeIfAbsent(deviceType, k -> new AtomicLong(0)).incrementAndGet();
        }
    }

    /**
     * Get op execution count for a device type.
     */
    public long getOpCount(DeviceType deviceType) {
        AtomicLong count = opCounts.get(deviceType);
        return count != null ? count.get() : 0;
    }

    /**
     * Get total op execution count across all backends.
     */
    public long getTotalOpCount() {
        return opCounts.values().stream().mapToLong(AtomicLong::get).sum();
    }

    /**
     * Reset execution statistics.
     */
    public void resetStatistics() {
        opCounts.values().forEach(c -> c.set(0));
    }

    /**
     * Log execution statistics.
     */
    public void logStatistics() {
        long total = getTotalOpCount();
        log.info("Multi-backend execution statistics:");
        log.info("  Total ops: {}", total);

        for (DeviceType type : DeviceType.values()) {
            long count = getOpCount(type);
            if (count > 0) {
                double percent = total > 0 ? 100.0 * count / total : 0;
                log.info("  {} ops: {} ({}%)", type, count, String.format("%.1f", percent));
            }
        }
    }

    // Legacy accessor methods for backward compatibility
    public long getCpuOpCount() {
        return getOpCount(DeviceType.CPU);
    }

    public long getCudaOpCount() {
        return getOpCount(DeviceType.CUDA_GPU);
    }

    /**
     * Backend information holder.
     */
    private static final class BackendInfo {
        final String className;
        final String displayName;
        final int priority;
        // The owning backend: its id (descriptor identity), its class (diagnostics) and whether its native release
        // needs no host drain (Nd4jBackend.nativeReleaseIsOrdered).
        final String backendId;
        final String backendClass;
        final boolean releaseOrdered;

        BackendInfo(String className, String displayName, int priority, String backendId, String backendClass,
                    boolean releaseOrdered) {
            this.className = className;
            this.displayName = displayName;
            this.priority = priority;
            this.backendId = backendId;
            this.backendClass = backendClass;
            this.releaseOrdered = releaseOrdered;
        }
    }
}
