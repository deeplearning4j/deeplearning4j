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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Production wiring checks for the StableHLO/PJRT TPU backend. The backend is reached through
 * ServiceLoader discovery and the abstract {@link Nd4jBackend} API, so this class compiles
 * without nd4j-tpu on the classpath. The PJRT CPU oracle execution target (a CPU plugin selected by
 * {@code -Dnd4j.environment.pjrtCpuPlugin}) is covered by {@link PjrtCpuOracleTest}.
 */
@Slf4j
@Tag(TagNames.TPU)
@Tag(TagNames.BACKEND_DISCOVERY)
@DisplayName("TPU backend wiring (StableHLO/PJRT)")
public class TpuBackendSmokeTest {

    private static final String TPU_BACKEND_CLASS = "org.nd4j.linalg.jtpu.JTpuBackend";
    private static final String TPU_BINDING_CLASS = "org.nd4j.linalg.jtpu.bindings.Nd4jTpu";
    private static final String TPU_ENVIRONMENT_CLASS = "org.nd4j.linalg.jtpu.TpuEnvironment";
    private static final String MISSING_HINT = "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu";

    @Test
    @DisplayName("TPU backend, generated NativeOps binding, and SPI are packaged")
    public void tpuBackendBindingAndSpiArePackaged() {
        // ServiceLoader discovery proves both classpath presence and SPI registration
        Nd4jBackend backend = RegisteredBackends.require(TPU_BACKEND_CLASS, MISSING_HINT);

        assertEquals(TPU_BINDING_CLASS, backend.loadConfiguration().getProperty(Nd4jBackend.NATIVE_OPS_PROPERTY),
                "nd4j-jtpu.properties must name the generated Nd4jTpu binding");
        // createNativeOps() returns a NativeOps; Nd4jTpu itself declares no interfaces, so a
        // NativeOps-typed Nd4jTpu also proves its Nd4jTpuHelper base declares the NativeOps contract.
        NativeOps binding = assertDoesNotThrow(backend::createNativeOps,
                "The generated Nd4jTpu binding is missing from the TPU artifact");
        assertEquals(TPU_BINDING_CLASS, binding.getClass().getName(),
                "Nd4jTpu must implement the shared NativeOps ABI");

        boolean canRun = backend.canRun();
        binding.initializeDevicesAndFunctions();
        int deviceCount = binding.getAvailableDevices();
        assertEquals(deviceCount > 0, canRun,
                "Backend availability and the native TPU device authority disagree");

        if (canRun) {
            Environment environment = backend.getEnvironment();
            assertNotNull(environment);
            boolean debug = environment.isDebug();
            environment.setDebug(debug);
            assertEquals(debug, environment.isDebug());
            assertNotNull(environment.memory());
            String cacheDir = environment.tritonCacheDir();
            environment.setTritonCacheDir(cacheDir);
            assertEquals(cacheDir, environment.tritonCacheDir());
            List<DeviceDescriptor> discovered = backend.discoverDevices();
            assertNotNull(discovered, "discoverDevices() must not return null");
            assertFalse(discovered.isEmpty(), "A runnable TPU backend must publish its devices");
        }
        log.info("TPU native probe: canRun={}, devices={}", canRun, deviceCount);
    }

    @Test
    @DisplayName("Non-TPU PJRT plugins cannot select the TPU backend")
    public void nonTpuPjrtPluginCannotSelectBackend() {
        // The explicit PJRT CPU oracle option is the one sanctioned way for a CPU client to carry the
        // StableHLO lane (ADR 0072); with it set, canRun() is legitimately true, so this check of the
        // unconfigured TPU-discovery path has nothing to say. PjrtCpuOracleTest covers the oracle itself.
        assumeTrue(PjrtCpuOracle.configuredPlugin().isEmpty(),
                "an explicit PJRT CPU oracle option legitimately selects the CPU client for the StableHLO lane");
        String configured = System.getenv("PJRT_PLUGIN_LIBRARY_PATH");
        if (configured == null || configured.contains("${")) return;
        String lower = configured.toLowerCase();
        if (!lower.contains("cpu") && !lower.contains("rocm")
                && !lower.contains("gpu_plugin")) return;
        Nd4jBackend backend = RegisteredBackends.require(TPU_BACKEND_CLASS, MISSING_HINT);
        assertFalse(backend.canRun(),
                "A configured non-TPU PJRT plugin must not be mislabeled as TPU");
    }

    @Test
    @DisplayName("TPU Environment delegates native and Java-only contracts")
    public void tpuEnvironmentContractIsUsableWithoutHardware() {
        Nd4jBackend backend = RegisteredBackends.require(TPU_BACKEND_CLASS, MISSING_HINT);
        Environment environment = backend.getEnvironment();
        assertNotNull(environment);
        assertEquals(TPU_ENVIRONMENT_CLASS, environment.getClass().getName(),
                "JTpuBackend must publish the TpuEnvironment");
        assertNotNull(environment.memory());

        boolean verbose = environment.isVerbose();
        environment.setVerbose(verbose);
        assertEquals(verbose, environment.isVerbose());

        boolean trace = environment.isFuncTracePrintJavaOnly();
        environment.setFuncTracePrintJavaOnly(!trace);
        assertEquals(!trace, environment.isFuncTracePrintJavaOnly());
        environment.setFuncTracePrintJavaOnly(trace);

        String cacheDir = environment.tritonCacheDir();
        environment.setTritonCacheDir(cacheDir);
        assertEquals(cacheDir, environment.tritonCacheDir());
    }
}
