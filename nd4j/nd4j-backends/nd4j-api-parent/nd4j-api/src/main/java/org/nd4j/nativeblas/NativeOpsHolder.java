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

import java.io.IOException;
import java.util.Properties;
import java.io.File;
import lombok.Getter;
import lombok.Setter;
import org.bytedeco.javacpp.Loader;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.io.ClassPathResource;
import org.nd4j.common.io.ReflectionUtils;
import org.nd4j.context.Nd4jContext;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class NativeOpsHolder {
    private static Logger log = LoggerFactory.getLogger(NativeOpsHolder.class);
    private static final NativeOpsHolder INSTANCE = new NativeOpsHolder();

    @Getter
    @Setter
    private  NativeOps deviceNativeOps;

    // The key the active binding registers under in MultiBackendNativeOpsHolder (the active backend's
    // Nd4jBackend.nativeBindingKey); null when initialization was skipped or the binding was provided externally.
    private DeviceType bindingKey;

    public static int getCores(int totals) {
        // that's special case for Xeon Phi
        if (totals >= 256)
            return 64;

        int ht_off = totals / 2; // we count off HyperThreading without any excuses
        if (ht_off <= 4)
            return 4; // special case for Intel i5. and nobody likes i3 anyway

        if (ht_off > 24) {
            int rounds = 0;
            while (ht_off > 24) { // we loop until final value gets below 24 cores, since that's reasonable
                                  // threshold as of 2016
                if (ht_off > 24) {
                    ht_off /= 2; // we dont' have any cpus that has higher number then 24 physical cores
                    rounds++;
                }
            }
            // 20 threads is special case in this branch
            if (ht_off == 20 && rounds < 2)
                ht_off /= 2;
        } else { // low-core models are known, but there's a gap, between consumer cpus and xeons
            if (ht_off <= 6) {
                // that's more likely consumer-grade cpu, so leave this value alone
                return ht_off;
            } else {
                if (isOdd(ht_off)) // if that's odd number, it's final result
                    return ht_off;

                // 20 threads & 16 threads are special case in this branch, where we go min
                // value
                if (ht_off == 20 || ht_off == 16)
                    ht_off /= 2;
            }
        }
        return ht_off;
    }

    private static boolean isOdd(int value) {
        return (value % 2 != 0);
    }

    /** Mirrors libnd4j memory/DspFaultCounters.h DspFaultKind (C++ is the source of truth for the numbering). */
    private static final int DSP_FAULT_TEARDOWN = 0;
    private static final int DSP_FAULT_SEAL_WINDOW = 1;
    private static final int DSP_FAULT_CAPTURE_CLAIM = 2;

    /**
     * R1: a DSP fault must never be silent. The native counters are always on; this logs them at ERROR when any is non-zero. DSP_DIAG(MEMORY) holds the detail.
     * Best effort by nature (a JVM shutdown hook): the counter itself is the durable record, readable through {@link NativeOps#getDspFaultCount(int)} at any time.
     */
    private static void reportDspFaults(NativeOps ops) {
        try {
            long total = ops.getDspFaultCount(-1);
            if (total == 0) {
                return;
            }
            log.error("The DSP recorded {} fault(s) in this process: teardown={} (last: '{}'), sealWindow={} (last: '{}'), captureClaim={} (last: '{}'). "
                            + "Each fault is an invariant violation the DSP failed closed on; enable DSP diagnostics (MEMORY) for the detail.",
                    total,
                    ops.getDspFaultCount(DSP_FAULT_TEARDOWN), ops.getDspLastFaultReason(DSP_FAULT_TEARDOWN),
                    ops.getDspFaultCount(DSP_FAULT_SEAL_WINDOW), ops.getDspLastFaultReason(DSP_FAULT_SEAL_WINDOW),
                    ops.getDspFaultCount(DSP_FAULT_CAPTURE_CLAIM), ops.getDspLastFaultReason(DSP_FAULT_CAPTURE_CLAIM));
        } catch (Throwable t) {
            // reporting must never throw out of a shutdown hook
        }
    }

    private NativeOpsHolder() {
        try {

           if(getDeviceNativeOps() == null && Boolean.parseBoolean(System.getProperty(ND4JSystemProperties.INIT_NATIVEOPS_HOLDER,"true")) ){
               Properties props = Nd4jContext.getInstance().getConf();
               Object nativeOpsDefault = props.get(Nd4j.NATIVE_OPS);
               if(!System.getProperties().containsKey(Nd4j.NATIVE_OPS) && nativeOpsDefault == null) {
                   // NativeOpsHolder can be the very first nd4j class touched on a thread
                   // (e.g. a caller that invokes NativeOpsHolder.getInstance() directly,
                   // bypassing Nd4j entirely). Nd4jContext's conf is normally populated as a
                   // side effect of Nd4j.<clinit> -> initContext() -> initWithBackend(), so on
                   // that first-touch path it is still empty here and native.ops can't be
                   // resolved yet.
                   //
                   // Resolve forward by loading the backend directly through
                   // Nd4jBackend.load() - NEVER through Nd4j.* and never by calling back into
                   // NativeOpsHolder.getInstance(). Nd4j.<clinit> -> initContext() ->
                   // initWithBackend() -> CudaConstantHandler -> ConstantProtector ->
                   // Nd4j.getAffinityManager() -> CudaAffinityManager ->
                   // Configuration.detectAvailableDevices() calls back into
                   // NativeOpsHolder.getInstance() on the SAME thread; per JLS 12.4.2 that
                   // recursive re-entry would observe INSTANCE == null (the `new
                   // NativeOpsHolder()` assignment below hasn't completed yet) instead of
                   // re-running this initializer, poisoning the class for the rest of the JVM.
                   // Nd4jBackend.load() cannot trigger that cycle: it only does ServiceLoader
                   // discovery, calls each candidate backend's own isAvailable()/canRun()
                   // (self-contained for every backend - e.g. JCublasBackend.canRun() calls
                   // cudaGetDeviceCount() directly and never touches NativeOpsHolder or Nd4j;
                   // CpuBackend.canRun() just returns true), and then
                   // Nd4jContext.updateProperties(). It is also exactly what
                   // Nd4j.initContext() itself calls, and it keeps its own static
                   // isLoaded/loadedBackend fast-path cache independent of Nd4j.backend, so
                   // whichever of the two (this holder or Nd4j's own init) runs first "wins"
                   // and the other sees a cheap cache hit with the identical backend.
                   Nd4jBackend.load();
                   props = Nd4jContext.getInstance().getConf();
                   nativeOpsDefault = props.get(Nd4j.NATIVE_OPS);
               }
               if(!System.getProperties().containsKey(Nd4j.NATIVE_OPS) && nativeOpsDefault == null) {
                   throw new IllegalStateException("No native operations class found. Please either define native.ops as a system property or fix your relevant backend properties file.");
               }
               String name = System.getProperty(Nd4j.NATIVE_OPS, nativeOpsDefault.toString());
               Class<? extends NativeOps> nativeOpsClass = ND4JClassLoading
                       .loadClassByName(name)
                       .asSubclass(NativeOps.class);
               DeviceType deviceType = activeBindingKey(name);
               bindingKey = deviceType;
               MultiBackendNativeOpsHolder multiBackendHolder =
                       MultiBackendNativeOpsHolder.getInstance();

               // Multi-backend discovery can legitimately run before the legacy holder
               // is first requested (for example while a backend-scoped runtime is
               // being assembled). Reuse that exact initialized binding instead of
               // constructing a second JavaCPP authority for the same native backend.
               synchronized (multiBackendHolder) {
                   NativeOps registeredOps =
                           multiBackendHolder.getLoadedBackendIfPresent(deviceType);
                   if (registeredOps != null) {
                       if (!nativeOpsClass.isInstance(registeredOps)) {
                           throw new IllegalStateException(
                                   "The registered " + deviceType + " NativeOps binding is "
                                           + registeredOps.getClass().getName()
                                           + ", but the active backend requested " + name);
                       }
                       deviceNativeOps = registeredOps;
                       initOps(false);
                       log.debug("Reusing multi-backend NativeOps binding for {}", deviceType);
                   } else {
                       deviceNativeOps = ReflectionUtils.newInstance(nativeOpsClass);
                       initOps(true);

                       // Register this NativeOps so later multi-backend discovery reuses
                       // the exact active binding.
                       registerWithMultiBackendHolder(deviceType);
                   }
               }

               // Load any native plugin libraries from the plugin directory.
               // This must happen AFTER the main native library is initialized,
               // since plugins may depend on symbols from the primary backend.
               NativePluginLoader.loadPlugins();

               // Register shutdown hook to set the shutdown flag EARLY.
               // This prevents SIGSEGV crashes if any code accidentally calls
               // clearTADCache() during JVM shutdown (e.g., finalizers, GC, or other hooks).
               //
               // NOTE: We ONLY set the shutdown flag here - we do NOT clear the caches!
               // During JVM shutdown, memory allocators may have been destroyed,
               // causing corrupted pointers in the cache tries. The OS will reclaim
               // all memory when the process exits anyway.
               //
               // For explicit cleanup during runtime (e.g., testing), call:
               //   Nd4j.clearTADCache() and Nd4j.clearShapeCache() directly.
               Runtime.getRuntime().addShutdownHook(new Thread(() -> {
                   try {
                       // Set the plan cache shutdown flag FIRST — this prevents unpinPlan()
                       // and LRU eviction from calling cudaStreamDestroy/cudaFree/cudaGraphExecDestroy
                       // while the CUDA context is being torn down (SIGSEGV fix).
                       deviceNativeOps.setPlanCacheShutdownInProgress(true);
                       // Set the shutdown flags - this makes clearTADCache() and clearShapeCache()
                       // safe to call (they will return early without traversing potentially corrupted memory)
                       deviceNativeOps.setTADCacheShutdownInProgress(true);
                       deviceNativeOps.setShapeCacheShutdownInProgress(true);
                       // Stop the DeallocatorService from calling native free() during shutdown.
                       // Heap metadata may be corrupted from prior buffer overruns, and calling
                       // free() triggers SIGABRT. The OS reclaims all memory on process exit.
                       org.nd4j.linalg.api.memory.deallocation.DeallocatorService.getShutdownInProgress().set(true);
                   } catch (Throwable t) {
                       // Ignore errors during shutdown - we're just trying to be safe
                   }
                   // Read AFTER the flags above (DeallocatorService stops native frees once shutdownInProgress is set), in its own guard so a reporting failure can never mask them.
                   reportDspFaults(deviceNativeOps);
               }, "ND4J-Shutdown-Flag"));

           }


        } catch (Exception | Error e) {
            throw new RuntimeException(
                    "ND4J is probably missing dependencies. For more information, please refer to: https://deeplearning4j.konduit.ai/nd4j/backend",
                    e);
        }

        // Fail fast when an accelerator backend is active without a usable device. Backend
        // selection must reflect actual runtime capability before the first native operation.
        verifyUsableDeviceOrFail();
    }

    public void initOps() {
        initOps(true);
    }

    private void initOps(boolean initializeDevicesAndFunctions) {
        if (initializeDevicesAndFunctions) {
            deviceNativeOps.initializeDevicesAndFunctions();
        }

        // Removed explicit cache initialization - caches use lazy singleton initialization
        // Previous attempts to pre-initialize caused issues with initialization tracking atomics
        // The shape and TAD caches will initialize naturally on first use via getInstance()

        int numThreads;
        String numThreadsString = System.getenv(ND4JEnvironmentVars.OMP_NUM_THREADS);
        if (numThreadsString != null && !numThreadsString.isEmpty()) {
            numThreads = Integer.parseInt(numThreadsString);
            deviceNativeOps.setOmpNumThreads(numThreads);
        } else {
            int cores = Loader.totalCores();
            int chips = Loader.totalChips();
            if (chips > 0 && cores > 0) {
                deviceNativeOps.setOmpNumThreads(Math.max(1, cores / chips));
            } else
                deviceNativeOps.setOmpNumThreads(
                        getCores(Runtime.getRuntime().availableProcessors()));
        }

        // OpenBLAS threads are NOT configured here. OpenBLAS follows the single max-threads
        // setting applied by the native config authority (CoreConfig::initFromEnvironment,
        // driven by _maxThreads / OMP_NUM_THREADS / SD_MAX_THREADS). There is no
        // backend-specific OpenBLAS knob to set from Java.

        // Configure BLAS call serialization.
        // Only push a value down when the user EXPLICITLY set ND4J_BLAS_SERIALIZE —
        // unconditionally forcing true here stomped the native-side default at every
        // JVM init, making BlasHelper's BLAS-aware default (and its SD_BLAS_SERIALIZE
        // env fallback) dead code. Native default: MKL (documented thread-safe) runs
        // unserialized; OpenBLAS keeps the safety mutex. ND4J_BLAS_SERIALIZE still
        // wins in both directions when set.
        String serializeBlasString = System.getenv(ND4JEnvironmentVars.ND4J_BLAS_SERIALIZE);
        if (serializeBlasString != null && !serializeBlasString.isEmpty()) {
            String val = serializeBlasString.toLowerCase().trim();
            boolean serializeBlasCalls = !(val.equals("false") || val.equals("0") || val.equals("no"));
            deviceNativeOps.setSerializeBlasCalls(serializeBlasCalls);
        }

        // Propagate DSP execution mode from -Dnd4j.dsp.executionMode into libnd4j.
        // Controls slot-by-slot lifecycle gating: whether actuality ticks, host/device
        // resyncs, and orphan closes run on buffers owned by an in-flight DSP plan.
        // Values: LEGACY_UNAWARE | COEXIST_SAFE (default) | STRICT_ISOLATED, or 0/1/2.
        String dspModeProp = System.getProperty(ND4JSystemProperties.DSP_EXECUTION_MODE);
        if (dspModeProp != null && !dspModeProp.isEmpty()) {
            int dspModeValue;
            String trimmed = dspModeProp.trim();
            try {
                dspModeValue = Integer.parseInt(trimmed);
            } catch (NumberFormatException ex) {
                String upper = trimmed.toUpperCase();
                if (upper.equals("LEGACY_UNAWARE") || upper.equals("LEGACY")) {
                    dspModeValue = 0;
                } else if (upper.equals("STRICT_ISOLATED") || upper.equals("STRICT")) {
                    dspModeValue = 2;
                } else {
                    dspModeValue = 1;
                }
            }
            deviceNativeOps.dspSetExecutionMode(dspModeValue);
            if (log.isDebugEnabled()) {
                log.debug("DSP execution mode set to {} ({})", dspModeValue, dspModeProp);
            }
        }

        String logInitProperty = System.getProperty(ND4JSystemProperties.LOG_INITIALIZATION, "true");
        boolean logInit = Boolean.parseBoolean(logInitProperty);

        try {

            //extract vednn in either graalvm or java
            String vednnUrl = "org/nd4j/linalg/cpu/nativecpu/bindings/linux-x86_64-vednn-avx2/libnd4jcpu_device.vso";
            String vednnUrlGraal = "linux-x86_64-vednn-avx2/libnd4jcpu_device.vso";

            String vednnUrlStatic = "org/nd4j/linalg/cpu/nativecpu/bindings/linux-x86_64-vednn-avx2/libnd4jcpu_device.vsa";
            String vednnUrlGraalStatic = "linux-x86_64-vednn-avx2/libnd4jcpu_device.vsa";

            for(String url : new String[]{vednnUrl,vednnUrlGraal,vednnUrlStatic,vednnUrlGraalStatic}) {
                extractVeIfNeeded(logInit, url);

            }


        } catch (java.io.IOException ignored) {
            // VE library extraction is optional — not all platforms have it
        }

        if (logInit) {
            log.info("Number of threads used for linear algebra (incl. OpenBLAS): {}", deviceNativeOps.ompGetMaxThreads());
            String serializeBlasEnv = System.getenv(ND4JEnvironmentVars.ND4J_BLAS_SERIALIZE);
            log.info("BLAS call serialization: {} (native BLAS-aware default unless ND4J_BLAS_SERIALIZE is set)",
                    (serializeBlasEnv == null || serializeBlasEnv.isEmpty()) ? "native default" : serializeBlasEnv);
        }

        // DISABLED: Custom signal handlers interfere with JVM's crash handling chain
        // The custom handlers were causing double-crashes: when the primary crash occurs,
        // the signal handler tries to chain to JVM's handler, but the handler address
        // becomes invalid, causing a second crash in PosixSignals::chained_handler().
        //
        // Root cause: Installing custom signal handlers on top of JVM's signal handlers
        // corrupts the signal handler chain. When a crash occurs, the chained handler
        // address is invalid (0x00007ff1cf625955 in crash dump), causing SIGSEGV in
        // libjvm.so itself.
        //
        // Solution: Let JVM handle all crashes natively. JVM's crash handling already
        // generates hs_err files and properly handles signals. Custom handlers are not needed.
        //
        // See: contrib/benchmarking_nd4j/hs_err_pid950199.log lines 9, 33-41 for crash details.
        //
        // deviceNativeOps.initializeLifecycleCrashHandlers();  // DISABLED
    }

    private void extractVeIfNeeded(boolean logInit, String vednnUrl) throws IOException {
        ClassPathResource vednnResource = new ClassPathResource(vednnUrl);
        if(vednnResource.exists()) {
            File file = Loader.cacheResource(vednnUrl);
            if (file != null) {
                String path = file.getAbsoluteFile().getParent();
                if (logInit) {
                    log.info("Veda device library cache path: {}", path);
                }

            }
        }
    }

    public static NativeOpsHolder getInstance() {
        return INSTANCE;
    }

    /** Whether the active backend is the Vulkan backend, the only one with {@link VulkanNativeOps}. */
    public boolean isVulkanBackend() {
        return deviceNativeOps instanceof VulkanNativeOps;
    }

    /**
     * The Vulkan-only native exports of the active backend.
     *
     * @throws IllegalStateException when the active backend is not the Vulkan backend
     */
    public VulkanNativeOps getVulkanNativeOps() {
        NativeOps ops = deviceNativeOps;
        if (!(ops instanceof VulkanNativeOps)) {
            throw new IllegalStateException("Vulkan native exports requested, but the active ND4J backend is "
                    + (ops == null ? "not initialized" : ops.getClass().getName()));
        }
        return VulkanNativeOps.of(ops);
    }

    /**
     * Register the loaded NativeOps with MultiBackendNativeOpsHolder under the active backend's binding key.
     * This allows MultiBackendNativeOpsHolder to reuse this instance instead of
     * loading the same backend again.
     *
     * @param key the active backend's binding key (activeBindingKey)
     */
    private void registerWithMultiBackendHolder(DeviceType key) {
        if (deviceNativeOps != null) {
            MultiBackendNativeOpsHolder.getInstance().registerPreloadedBackend(key, deviceNativeOps);
            log.debug("Registered primary backend {} with MultiBackendNativeOpsHolder", key);
        }
    }

    /**
     * The key the active binding registers under: the active backend's own {@link Nd4jBackend#nativeBindingKey()},
     * never a guess from the binding's class name -- nd4j-cuda and nd4j-zluda both run
     * org.nd4j.linalg.jcublas.bindings.Nd4jCuda, under CUDA_GPU and ROCM_GPU. {@link Nd4jBackend#load()} is the same
     * cached, Nd4j-free backend selection the first-touch path above relies on.
     *
     * @param bindingClass the binding class being instantiated (diagnostics)
     */
    private static DeviceType activeBindingKey(String bindingClass) throws Nd4jBackend.NoAvailableBackendException {
        Nd4jBackend backend = Nd4jBackend.load();
        DeviceType key = backend.nativeBindingKey();
        if (key == null) {
            throw new IllegalStateException("The active backend " + backend.getClass().getName()
                    + " packages no NativeOps binding, but " + bindingClass + " was selected as its native ops");
        }
        return key;
    }

    /**
     * Verify that an accelerator backend committed as the active backend exposes at least one
     * usable device. If it does not, throw an {@link IllegalStateException} before native
     * operations execute against an invalid runtime.
     *
     * <p>This sits at the single point where the selected NativeOps is instantiated, so it covers
     * every selection path (ServiceLoader load, {@code -Dnative.ops} override, forced backend).
     * The CPU backend is always exempt: it has a logical device and may report 0.</p>
     */
    private void verifyUsableDeviceOrFail() {
        NativeOps ops = deviceNativeOps;
        if (ops == null) {
            return; // initialization skipped (INIT_NATIVEOPS_HOLDER=false) or externally provided
        }

        DeviceType deviceType = bindingKey;
        // Generic gate: any non-CPU (accelerator) backend — CUDA, ROCm/ZLUDA, Metal, TPU, or any
        // future backend, by the active backend's own binding key — needs at least one usable device.
        // CPU is exempt (it has a logical device and may report 0); an externally provided binding
        // (no key) is left alone.
        boolean acceleratorBackend = deviceType != null && deviceType != DeviceType.CPU;
        if (!acceleratorBackend) {
            return;
        }

        int devices;
        try {
            devices = ops.getAvailableDevices();
        } catch (Throwable t) {
            // A throw from the device probe means the runtime itself is unusable.
            devices = 0;
        }

        if (devices <= 0) {
            throw new IllegalStateException(
                    "The " + deviceType + " backend (" + ops.getClass().getName() + ") was selected as the "
                    + "active ND4J backend, but its runtime reported no usable device "
                    + "(getAvailableDevices()=" + devices + ").");
        }
    }
}
