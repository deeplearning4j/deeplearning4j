/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.jtpu;

import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.io.ClassPathResource;
import org.nd4j.common.io.Resource;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryManager;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.cpu.nativecpu.NDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.jtpu.ops.TpuExecutioner;
import org.nd4j.nativeblas.NativeOps;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * ND4J backend for Google TPU through the runtime-loaded PJRT C API.
 *
 * <p>Java arrays remain host-native NDArrays. DSP lowers admitted SameDiff
 * segments to StableHLO and the native TPU replay handle owns all transient PJRT
 * buffers and executables. This keeps one authoritative ND4J buffer lifecycle
 * while still providing compiled TPU execution.</p>
 */
public final class JTpuBackend extends Nd4jBackend {

    private static final Logger log = LoggerFactory.getLogger(JTpuBackend.class);
    private static final String LINALG_PROPS = "/nd4j-jtpu.properties";

    /**
     * Applies {@link ND4JSystemProperties#ENV_PJRT_CPU_PLUGIN} to the native PJRT config. The PJRT client is
     * created by {@code initializeDevicesAndFunctions()} and there is exactly one per process, so the selection
     * must be in place before every such call; an unset or blank property leaves the TPU plugin discovery
     * untouched. The value is read back after it is set: a generated {@code Nd4jTpu} binding that predates
     * {@code system/config/PjrtConfig.h} leaves the setter on its inert interface default, and a selection that
     * nothing applied is an error, never a silent fall-through to a TPU plugin (ADR 0072).
     */
    private static void applyPjrtSystemProperties() {
        String plugin = System.getProperty(ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN);
        if (plugin == null || plugin.trim().isEmpty()) {
            return;
        }
        Environment environment = TpuEnvironment.getInstance();
        environment.setPjrtCpuPlugin(plugin.trim());
        String applied = environment.pjrtCpuPlugin();
        if (applied == null || !applied.trim().equals(plugin.trim())) {
            String message = ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN + "=" + plugin.trim()
                    + " cannot be applied: the generated Nd4jTpu binding does not expose Environment.pjrt(); "
                    + "rebuild the nd4j-tpu preset and backend so the binding is regenerated from "
                    + "system/config/PjrtConfig.h (ADR 0072)";
            log.warn(message);
            throw new IllegalStateException(message);
        }
    }

    @Override
    public boolean isAvailable() {
        return canRun();
    }

    /**
     * A PJRT CPU oracle that was asked for and did not become an execution target is a configuration error the
     * user must be able to read, not a quiet "no TPU" answer: the native target status names the loader or PJRT
     * diagnostic. Reads the native config, so it covers the property and {@code ND4J_PJRT_CPU_PLUGIN} alike, and
     * says nothing when no oracle was asked for (the TPU target's absence stays a debug-level fact).
     */
    private static void reportUnavailablePjrtCpuOracle() {
        String configured = TpuEnvironment.getInstance().pjrtCpuPlugin();
        if (configured == null || configured.isEmpty()) {
            return;
        }
        log.warn("The PJRT CPU oracle plugin '{}' ({} / {}) is configured but did not become an execution target: {}",
                configured, ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN, ND4JEnvironmentVars.ND4J_PJRT_CPU_PLUGIN,
                TpuEnvironment.getInstance().pjrtTargetStatus());
    }

    @Override
    public boolean canRun() {
        try {
            NativeOps nativeOps = createNativeOps();
            applyPjrtSystemProperties();
            nativeOps.initializeDevicesAndFunctions();
            boolean runnable = nativeOps.getAvailableDevices() > 0;
            if (!runnable) {
                reportUnavailablePjrtCpuOracle();
            }
            return runnable;
        } catch (Throwable failure) {
            log.debug("TPU/PJRT backend is unavailable", failure);
            return false;
        }
    }

    @Override
    public int getPriority() {
        // Keep TPU strictly above CPU and, when priorities leave room, below GPU.
        // User-configured CPU/GPU priorities remain authoritative.
        if (BACKEND_PRIORITY_GPU > BACKEND_PRIORITY_CPU + 1) {
            return BACKEND_PRIORITY_CPU
                    + Math.max(1, (BACKEND_PRIORITY_GPU - BACKEND_PRIORITY_CPU) / 2);
        }
        return BACKEND_PRIORITY_CPU + 1;
    }

    @Override
    public DeviceType nativeBindingKey() {
        return DeviceType.TPU;
    }

    @Override
    public Resource getConfigurationResource() {
        return new ClassPathResource(LINALG_PROPS, JTpuBackend.class.getClassLoader());
    }

    @Override
    public Class<?> getNDArrayClass() {
        return NDArray.class;
    }

    @Override
    public Environment getEnvironment() {
        return TpuEnvironment.getInstance();
    }

    @Override
    public boolean allowsOrder() {
        return false;
    }

    @Override
    public String buildInfo() {
        try {
            return createNativeOps().buildInfo();
        } catch (Throwable failure) {
            return "ND4J TPU Backend (PJRT unavailable: " + failure.getMessage() + ")";
        }
    }

    @Override
    public void logBackendInit() {
        if (!Boolean.parseBoolean(System.getProperty(
                ND4JSystemProperties.LOG_INITIALIZATION, "true"))) {
            return;
        }
        log.info("ND4J TPU backend initialized with {} addressable device(s)",
                discoverDevices().size());
        log.info("Backend build information:\n{}", buildInfo());
    }

    @Override
    public List<DeviceDescriptor> discoverDevices() {
        try {
            NativeOps nativeOps = createNativeOps();
            applyPjrtSystemProperties();
            nativeOps.initializeDevicesAndFunctions();
            int count = nativeOps.getAvailableDevices();
            if (count <= 0) {
                return Collections.emptyList();
            }
            List<DeviceDescriptor> devices = new ArrayList<>(count);
            for (int i = 0; i < count; ++i) {
                devices.add(DeviceDescriptor.accelerator(getBackendId(), DeviceType.TPU, i));
            }
            return devices;
        } catch (Throwable failure) {
            log.debug("Unable to enumerate TPU devices", failure);
            return Collections.emptyList();
        }
    }

    /**
     * Return the TPU executioner: the primary one when TPU is the loaded backend, otherwise a
     * secondary {@link TpuExecutioner} over a freshly initialised TPU binding, so multi-backend
     * callers ({@code BackendRegistry.getExecutioner("tpu")}) never receive another backend's
     * executioner.
     */
    @Override
    public OpExecutioner createExecutioner() {
        OpExecutioner primary = Nd4j.getExecutioner();
        if (primary instanceof TpuExecutioner) {
            return primary;
        }
        NativeOps nativeOps = createNativeOps();
        applyPjrtSystemProperties();
        nativeOps.initializeDevicesAndFunctions();
        return new TpuExecutioner(nativeOps, true);
    }

    @Override
    public MemoryManager createMemoryManager() {
        return Nd4j.getMemoryManager();
    }

    @Override
    public String getBackendId() {
        return "tpu";
    }
}
