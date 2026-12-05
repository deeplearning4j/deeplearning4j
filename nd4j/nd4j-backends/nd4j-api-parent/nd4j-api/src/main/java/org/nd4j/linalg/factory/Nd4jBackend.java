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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.context.Nd4jContext;
import org.nd4j.common.io.Resource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.buffer.factory.DataBufferFactory;
import org.nd4j.nativeblas.NativeOps;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.InvocationTargetException;
import java.net.URLClassLoader;
import java.security.PrivilegedActionException;
import java.util.*;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.ConcurrentHashMap;

@Slf4j
public abstract class Nd4jBackend {

    public static final int BACKEND_PRIORITY_CPU;
    public static final int BACKEND_PRIORITY_GPU;

    /**
     * @deprecated Use {@link ND4JEnvironmentVars#BACKEND_DYNAMIC_LOAD_CLASSPATH}
     */
    @Deprecated
    public final static String DYNAMIC_LOAD_CLASSPATH = ND4JEnvironmentVars.BACKEND_DYNAMIC_LOAD_CLASSPATH;
    /**
     * @deprecated Use {@link ND4JSystemProperties#DYNAMIC_LOAD_CLASSPATH_PROPERTY}
     */
    @Deprecated
    public final static String DYNAMIC_LOAD_CLASSPATH_PROPERTY = ND4JSystemProperties.DYNAMIC_LOAD_CLASSPATH_PROPERTY;

    // Thread-safe tracking of dynamic loading attempts
    private static final AtomicBoolean triedDynamicLoad = new AtomicBoolean(false);

    // Thread-safe tracking of backend loading state
    private static final AtomicBoolean isLoaded = new AtomicBoolean(false);
    private static volatile Nd4jBackend loadedBackend = null;

    // Thread-safe set to track loaded libraries
    private static final Set<String> loadedLibraries = ConcurrentHashMap.newKeySet();

    // Read-write lock for backend loading operations
    private static final ReentrantReadWriteLock loadLock = new ReentrantReadWriteLock();

    // Lock for library loading operations
    private static final Object libraryLoadLock = new Object();

    public static boolean IS_LOADED = false;

    // Safe initialization of CPU priority
    static {
        BACKEND_PRIORITY_CPU = initializePriority(
                ND4JSystemProperties.BACKEND_PRIORITY_CPU,
                ND4JEnvironmentVars.BACKEND_PRIORITY_CPU,
                "CPU", 0
        );
    }

    // Safe initialization of GPU priority
    static {
        BACKEND_PRIORITY_GPU = initializePriority(
                ND4JSystemProperties.BACKEND_PRIORITY_GPU,
                ND4JEnvironmentVars.BACKEND_PRIORITY_GPU,
                "GPU", 100
        );
    }

    /**
     * Safely initialize priority values with proper error handling
     */
    private static int initializePriority(String systemProperty, String envVar,
                                          String type, int defaultPriority) {
        int priority = defaultPriority;

        try {
            String value = System.getProperty(systemProperty);
            if (value != null && !value.trim().isEmpty()) {
                priority = Integer.parseInt(value.trim());
            } else {
                value = System.getenv(envVar);
                if (value != null && !value.trim().isEmpty()) {
                    priority = Integer.parseInt(value.trim());
                }
            }
        } catch (NumberFormatException e) {
            log.warn("Invalid {} backend priority value, using default {}",
                    type, defaultPriority, e);
            priority = defaultPriority;
        } catch (SecurityException e) {
            log.warn("Security exception accessing {} backend priority, using default {}",
                    type, defaultPriority, e);
            priority = defaultPriority;
        }

        return priority;
    }

    /**
     * Returns true if the backend allows order to be specified on blas operations (cblas)
     * @return true if the backend allows order to be specified on blas operations
     */
    public abstract boolean allowsOrder();

    /**
     * Gets a priority number for the backend.
     * Backends are loaded in priority order (highest first).
     * @return a priority number.
     */
    public abstract int getPriority();

    /**
     * Determines whether a given backend is available in the current environment.
     * @return true if the backend is available; false otherwise.
     */
    public abstract boolean isAvailable();

    /**
     * Returns true if the backend can run on the os or not
     * @return
     */
    public abstract boolean canRun();

    /**
     * Get the configuration resource
     * @return
     */
    public abstract Resource getConfigurationResource();

    /**
     * Get the actual (concrete/implementation) class for standard INDArrays for this backend
     */
    public abstract Class getNDArrayClass();

    public abstract Environment getEnvironment();

    /**
     * Get the build information of the backend
     */
    public abstract String buildInfo();

    /**
     * The key this backend's NativeOps binding registers under in {@code MultiBackendNativeOpsHolder}: the type of
     * the devices the backend runs (CUDA_GPU for nd4j-cuda, ROCM_GPU for nd4j-zluda, CPU for nd4j-native, ...), or
     * {@code null} for a backend that packages no binding ({@link #nativeBindingClassName()} is then null too).
     *
     * <p>The backend owns the key, never the binding's class name: nd4j-cuda and nd4j-zluda both run
     * {@code org.nd4j.linalg.jcublas.bindings.Nd4jCuda}, so only the backend says which key that binding stands for.
     * One backend, one key; no two backends on a classpath share a key.</p>
     *
     * @return the binding key, or null when the backend packages no NativeOps binding
     */
    public abstract DeviceType nativeBindingKey();

    /**
     * The NativeOps binding class this backend packages (its {@value #NATIVE_OPS_PROPERTY} configuration key), or
     * {@code null} when it packages none.
     *
     * @return the fully qualified binding class name, or null
     */
    public String nativeBindingClassName() {
        String name = loadConfiguration().getProperty(NATIVE_OPS_PROPERTY);
        if (name == null || name.trim().isEmpty()) {
            return null;
        }
        return name.trim();
    }

    /**
     * Whether this backend's native release of storage is already ordered behind the buffer's last write and its
     * recorded device uses (DataBuffer::deleteSpecial: prepareSpecialFree / retireAllocation), or its work has
     * finished when an op returns, so releasing a buffer needs no host-side drain of the binding's streams. A backend
     * whose native release does not state that ordering keeps the drain (the default).
     *
     * @return true when a release needs no host drain
     */
    public boolean nativeReleaseIsOrdered() {
        return false;
    }

    /**
     * Loads the best available backend with thread safety and deadlock prevention.
     * @return the loaded backend
     * @throws NoAvailableBackendException if no backend is available
     */
    public static Nd4jBackend load() throws NoAvailableBackendException {
        // First, try to return already loaded backend (fast path)
        if (isLoaded.get() && loadedBackend != null) {
            return loadedBackend;
        }

        // Use write lock for loading operations
        loadLock.writeLock().lock();
        try {
            // Double-check after acquiring lock
            if (isLoaded.get() && loadedBackend != null) {
                return loadedBackend;
            }

            return loadBackendInternal();
        } finally {
            loadLock.writeLock().unlock();
        }
    }

    /**
     * Internal method to load the backend - must be called within write lock
     */
    private static Nd4jBackend loadBackendInternal() throws NoAvailableBackendException {
        String logInitProperty = System.getProperty(ND4JSystemProperties.LOG_INITIALIZATION, "true");
        boolean logInit = Boolean.parseBoolean(logInitProperty);

        List<Nd4jBackend> backends = new ArrayList<>();
        ServiceLoader<Nd4jBackend> loader = ND4JClassLoading.loadService(Nd4jBackend.class);

        try {
            for (Nd4jBackend nd4jBackend : loader) {
                backends.add(nd4jBackend);
            }
        } catch (ServiceConfigurationError serviceError) {
            log.warn("Failed to process available backends", serviceError);
            // Don't return null, try dynamic loading instead
        }

        // Sort backends by priority (high-priority first)
        backends.sort((o1, o2) -> Integer.compare(o2.getPriority(), o1.getPriority()));

        // Try to load available backends
        for (Nd4jBackend backend : backends) {
            if (tryLoadBackend(backend, logInit)) {
                loadedBackend = backend;
                isLoaded.set(true);
                IS_LOADED = true;
                return backend;
            }
        }

        // If no backend found, try dynamic loading
        if (tryDynamicLoading()) {
            // Recursively try loading again after dynamic loading
            return loadBackendInternal();
        }

        throw new NoAvailableBackendException(
                "Please ensure that you have an nd4j backend on your classpath. Please see: https://deeplearning4j.konduit.ai/nd4j/backend");
    }

    /**
     * Try to load a specific backend safely
     */
    private static boolean tryLoadBackend(Nd4jBackend backend, boolean logInit) {
        boolean available = false;
        String error = null;

        try {
            available = backend.isAvailable();
        } catch (Exception e) {
            error = e.getMessage();
        }

        if (!available) {
            if (logInit) {
                log.warn("Skipped [{}] backend (unavailable): {}",
                        backend.getClass().getSimpleName(), error);
            }
            return false;
        }

        try {
            Nd4jContext.getInstance().updateProperties(backend.getConfigurationResource().getInputStream());
        } catch (IOException e) {
            log.error("Failed to load configuration for backend: {}", backend.getClass().getSimpleName(), e);
            return false;
        }

        if (logInit) {
            log.info("Loaded [{}] backend with logging {}",
                    backend.getClass().getSimpleName(), log.getClass().getName());
        }

        return true;
    }

    /**
     * Try dynamic loading of backends
     */
    private static boolean tryDynamicLoading() throws NoAvailableBackendException {
        // Use atomic boolean to prevent multiple attempts
        if (!triedDynamicLoad.compareAndSet(false, true)) {
            return false; // Already tried
        }

        String[] jarUris = getDynamicLoadPaths();
        if (jarUris == null || jarUris.length == 0) {
            return false;
        }

        // Load all the discoverable URIs
        for (String uri : jarUris) {
            if (uri != null && !uri.trim().isEmpty()) {
                loadLibrary(new File(uri.trim()));
            }
        }

        return true;
    }

    /**
     * Get dynamic load paths from system properties or environment variables
     */
    private static String[] getDynamicLoadPaths() {
        try {
            String paths = System.getProperty(ND4JSystemProperties.DYNAMIC_LOAD_CLASSPATH_PROPERTY);
            if (paths != null && !paths.trim().isEmpty()) {
                return paths.split(";");
            }

            paths = System.getenv(ND4JEnvironmentVars.BACKEND_DYNAMIC_LOAD_CLASSPATH);
            if (paths != null && !paths.trim().isEmpty()) {
                return paths.split(";");
            }
        } catch (SecurityException e) {
            log.warn("Security exception accessing dynamic load paths", e);
        }

        return null;
    }

    /**
     * Adds the supplied Java Archive library to java.class.path. This is benign
     * if the library is already loaded.
     * @param jar the jar file to add
     * @throws NoAvailableBackendException
     */
    public static void loadLibrary(File jar) throws NoAvailableBackendException {
        if (jar == null || !jar.exists()) {
            log.warn("Jar file does not exist: {}", jar);
            return;
        }

        String jarPath = jar.getAbsolutePath();

        // Check if already loaded (fast path)
        if (loadedLibraries.contains(jarPath)) {
            return;
        }

        // Synchronize library loading
        synchronized (libraryLoadLock) {
            // Double-check after acquiring lock
            if (loadedLibraries.contains(jarPath)) {
                return;
            }

            try {
                URLClassLoader loader = (URLClassLoader) ND4JClassLoading.getNd4jClassloader();
                java.net.URL url = jar.toURI().toURL();

                // Check if URL is already in classpath
                for (java.net.URL existingUrl : loader.getURLs()) {
                    if (existingUrl.equals(url)) {
                        loadedLibraries.add(jarPath);
                        return;
                    }
                }

                // Add URL to classpath
                java.lang.reflect.Method method = URLClassLoader.class.getDeclaredMethod("addURL", java.net.URL.class);
                method.setAccessible(true);
                method.invoke(loader, url);

                loadedLibraries.add(jarPath);
                log.debug("Successfully loaded library: {}", jarPath);

            } catch (final NoSuchMethodException | IllegalAccessException |
                           java.net.MalformedURLException | java.lang.reflect.InvocationTargetException e) {
                throw new NoAvailableBackendException("Failed to load library: " + jarPath, e);
            }
        }
    }

    /**
     * Get backend properties thread-safely
     * @return Properties object
     * @throws IOException
     */
    public Properties getProperties() throws IOException {
        return getContext().getConf();
    }

    /**
     * Get backend context thread-safely
     * @return Nd4jContext instance
     * @throws IOException
     */
    public Nd4jContext getContext() throws IOException {
        return Nd4jContext.getInstance();
    }

    @Override
    public String toString() {
        return getClass().getName();
    }

    public abstract void logBackendInit();

    // ============ Multi-Backend Support Methods ============

    /**
     * Initialize the backend for multi-backend support.
     * Called once when the backend is registered with BackendRegistry.
     */
    public void initialize() {
        // Default: no additional initialization needed
    }

    /**
     * Discover devices available through this backend.
     * @return list of device descriptors
     */
    public java.util.List<org.nd4j.linalg.api.device.DeviceDescriptor> discoverDevices() {
        return java.util.Collections.emptyList();
    }

    /**
     * Create an OpExecutioner for this backend.
     * @return a new executioner instance
     */
    public org.nd4j.linalg.api.ops.executioner.OpExecutioner createExecutioner() {
        return null;
    }

    /**
     * Create a MemoryManager for this backend.
     * @return a new memory manager instance
     */
    public org.nd4j.linalg.api.memory.MemoryManager createMemoryManager() {
        return null;
    }

    /**
     * Get a unique identifier for this backend.
     * @return backend identifier
     */
    public String getBackendId() {
        String className = getClass().getSimpleName();
        if (className.endsWith("Backend")) {
            className = className.substring(0, className.length() - 7);
        }
        return className.toLowerCase();
    }

    /**
     * Whether this backend runs the CUDA ABI build of libnd4j through the shared Nd4jCuda binding
     * (nd4j-cuda, and nd4j-zluda over AMD). This is the ABI, not the device type: ZLUDA's devices
     * are ROCM_GPU while its kernels, allocator and native workspace are the CUDA ones.
     *
     * @return true for a CUDA-ABI backend
     */
    public boolean usesCudaAbi() {
        return false;
    }

    /**
     * Check if this backend supports multi-backend coordination.
     * @return true if multi-backend is supported
     */
    public boolean supportsMultiBackend() {
        return true;
    }

    /**
     * Get the maximum number of devices this backend can support.
     * @return max devices, or -1 for unlimited
     */
    public int getMaxDevices() {
        return -1;
    }

    // ============ Packaged component access ============

    /** Configuration key naming this backend's {@link NativeOps} binding class. */
    public static final String NATIVE_OPS_PROPERTY = "native.ops";
    /** Configuration key naming this backend's {@link DataBufferFactory} class (same key Nd4j init reads). */
    public static final String DATA_BUFFER_FACTORY_PROPERTY = "databufferfactory";
    /** Configuration key naming this backend's {@link NDArrayFactory} class (same key Nd4j init reads). */
    public static final String NDARRAY_FACTORY_PROPERTY = "ndarrayfactory.class";

    /**
     * Load this backend's own packaged configuration (the properties behind
     * {@link #getConfigurationResource()}), independent of which backend Nd4j selected as primary.
     *
     * @return a fresh Properties instance holding this backend's configuration
     * @throws IllegalStateException if the configuration resource cannot be read
     */
    public Properties loadConfiguration() {
        Properties props = new Properties();
        try (InputStream is = getConfigurationResource().getInputStream()) {
            props.load(is);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read configuration resource of backend "
                    + getClass().getName(), e);
        }
        return props;
    }

    /**
     * Create a fresh instance of the {@link NativeOps} binding this backend packages (its
     * {@value #NATIVE_OPS_PROPERTY} configuration key). The instance is NOT initialised
     * ({@code initializeDevicesAndFunctions()} is not called) and is NOT the runtime-owned instance
     * held by {@code MultiBackendNativeOpsHolder}; use it to probe the packaged binding.
     *
     * @throws UnsupportedOperationException if the backend declares no binding
     * @throws IllegalStateException if the declared binding is missing, is not a NativeOps, or fails to construct
     */
    public NativeOps createNativeOps() {
        return instantiateConfigured(NATIVE_OPS_PROPERTY, NativeOps.class, new Class<?>[0]);
    }

    /**
     * Create a fresh instance of this backend's {@link DataBufferFactory} (its
     * {@value #DATA_BUFFER_FACTORY_PROPERTY} configuration key), built through the same no-arg
     * constructor Nd4j init uses.
     *
     * @throws UnsupportedOperationException if the backend declares no data buffer factory
     * @throws IllegalStateException if the declared factory is missing or fails to construct
     */
    public DataBufferFactory createDataBufferFactory() {
        return instantiateConfigured(DATA_BUFFER_FACTORY_PROPERTY, DataBufferFactory.class, new Class<?>[0]);
    }

    /**
     * Create a fresh instance of this backend's {@link NDArrayFactory} (its
     * {@value #NDARRAY_FACTORY_PROPERTY} configuration key), built through the same
     * {@code (DataType, char)} constructor Nd4j init uses.
     *
     * @throws UnsupportedOperationException if the backend declares no NDArray factory
     * @throws IllegalStateException if the declared factory is missing or fails to construct
     */
    public NDArrayFactory createNDArrayFactory(DataType dtype, char order) {
        return instantiateConfigured(NDARRAY_FACTORY_PROPERTY, NDArrayFactory.class,
                new Class<?>[]{DataType.class, char.class}, dtype, order);
    }

    /**
     * Backend-specific, hardware-independent capability facts (e.g. vector width, on-chip memory
     * size, whether a runtime library is present). Keys are backend-namespaced constants declared
     * by the implementing backend. The default is an empty map.
     *
     * @return an unmodifiable capability map; never null
     */
    public Map<String, Object> getCapabilities() {
        return Collections.emptyMap();
    }

    private <T> T instantiateConfigured(String key, Class<T> type, Class<?>[] parameterTypes, Object... args) {
        String className = loadConfiguration().getProperty(key);
        if (className == null || className.trim().isEmpty()) {
            throw new UnsupportedOperationException("Backend " + getClass().getName()
                    + " declares no '" + key + "' in its configuration resource");
        }
        className = className.trim();
        Class<?> clazz = ND4JClassLoading.loadClassByName(className, true, getClass().getClassLoader());
        if (clazz == null) {
            throw new IllegalStateException("Class " + className + " declared by '" + key
                    + "' of backend " + getClass().getName() + " is not on the classpath");
        }
        if (!type.isAssignableFrom(clazz)) {
            throw new IllegalStateException("Class " + className + " declared by '" + key
                    + "' of backend " + getClass().getName() + " is not a " + type.getName());
        }
        try {
            return type.cast(clazz.getConstructor(parameterTypes).newInstance(args));
        } catch (InvocationTargetException e) {
            Throwable cause = e.getCause() != null ? e.getCause() : e;
            throw new IllegalStateException("Constructing " + className + " for backend "
                    + getClass().getName() + " failed: " + cause, cause);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Cannot construct " + className + " for backend "
                    + getClass().getName() + ": " + e, e);
        }
    }

    /**
     * Check if a backend is currently loaded
     * @return true if a backend is loaded
     */
    public static boolean isBackendLoaded() {
        loadLock.readLock().lock();
        try {
            return isLoaded.get() && loadedBackend != null;
        } finally {
            loadLock.readLock().unlock();
        }
    }

    /**
     * Get the currently loaded backend (if any)
     * @return the loaded backend or null if none is loaded
     */
    public static Nd4jBackend getLoadedBackend() {
        loadLock.readLock().lock();
        try {
            return isLoaded.get() ? loadedBackend : null;
        } finally {
            loadLock.readLock().unlock();
        }
    }

    @SuppressWarnings("serial")
    public static class NoAvailableBackendException extends Exception {
        public NoAvailableBackendException(String s) {
            super(s);
        }

        /**
         * Constructs a new exception with the specified cause and a detail
         * message of {@code (cause==null ? null : cause.toString())} (which
         * typically contains the class and detail message of {@code cause}).
         * This constructor is useful for exceptions that are little more than
         * wrappers for other throwables (for example, {@link
         * PrivilegedActionException}).
         *
         * @param cause the cause (which is saved for later retrieval by the
         *              {@link #getCause()} method).  (A {@code null} value is
         *              permitted, and indicates that the cause is nonexistent or
         *              unknown.)
         * @since 1.4
         */
        public NoAvailableBackendException(Throwable cause) {
            super(cause);
        }

        public NoAvailableBackendException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}