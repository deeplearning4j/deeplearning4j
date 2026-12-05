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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;
import org.opentest4j.AssertionFailedError;
import org.opentest4j.TestAbortedException;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The PJRT CPU oracle execution target of the StableHLO lane (ADR 0072): option resolution and discovery,
 * honest availability, and the lane running on the oracle. The oracle is a PJRT <em>CPU</em> plugin the
 * nd4j-tpu backend loads instead of the TPU runtime; the TPU capability profile stays the admission rule,
 * so it is an execution target of the same lane and never a lane of its own.
 *
 * <h2>Running</h2>
 * From {@code platform-tests/}, with the plugin named by the option (a plugin file, a directory holding
 * {@code pjrt_c_api_cpu_plugin.so}, or a bare shared-object name the dynamic loader resolves):
 * <pre>
 * cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-tpu \
 *   -Dnd4j.environment.pjrtCpuPlugin=/opt/pjrt/pjrt_c_api_cpu_plugin.so \
 *   -Dtest=PjrtCpuOracleTest 2&gt;&amp;1 | tee /tmp/pjrt-cpu-oracle.log
 * </pre>
 * The same option makes every other TPU test ({@code TpuGraphBackendTest}, the lane-enumerating
 * {@code KernelPrimitiveValueTest} / {@code KernelSpecLaneRowParityTest}) run on the oracle: nothing below
 * the lane harness knows which PJRT plugin carries the lane. The environment variable
 * {@code ND4J_PJRT_CPU_PLUGIN} is the other spelling of the option; the property wins.
 *
 * <h2>Acquiring the plugin</h2>
 * The plugin is not a Maven artifact and no test fetches one; {@link PjrtCpuOracle} documents the two routes
 * ({@code libnd4j/scripts/fetch-pjrt-plugin.sh cpu} for a plugin shipped in a jaxlib wheel, or an OpenXLA CPU
 * PJRT plugin built with Bazel) and ADR 0072 ("Acquiring a PJRT CPU plugin") records what is and is not
 * verified about each.
 *
 * <h2>What skips and what fails</h2>
 * With no plugin configured, every test that needs the oracle skips through a JUnit assumption carrying
 * {@link PjrtCpuOracle#absenceReason()}. A plugin that WAS configured is never skipped: a configured path that
 * names nothing loadable (a missing file, a directory holding no known plugin) fails with that reason, and a
 * plugin that is present but cannot be brought up (dlopen failure, no {@code GetPjrtApi}, an API major this
 * build does not speak, no CPU client) fails with the native verdict ({@code Environment.pjrtTargetStatus()}),
 * in the lane-enumerating harnesses as well as here ({@link PjrtCpuOracle#tpuLaneAvailable()},
 * {@link PjrtCpuOracle#assumeNd4jCanInitialize()}).
 * The discovery tests and the honest-unavailability test need no plugin and run wherever nd4j-tpu is on
 * the classpath.
 */
@Tag(TagNames.TPU)
@Tag(TagNames.BACKEND_DISCOVERY)
@Isolated("Sets the process-wide nd4j.environment.pjrtCpuPlugin property and the native PJRT config")
@DisplayName("PJRT CPU oracle execution target of the StableHLO lane (ADR 0072)")
public class PjrtCpuOracleTest {

    private static final String MISSING_HINT =
            "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu";

    // ── Option resolution and discovery (no native code) ──────────────────────

    @Test
    @DisplayName("The property wins over the environment variable; blank values and placeholders are unset")
    public void thePropertyWinsAndPlaceholdersAreUnset() {
        assertEquals("/p/property.so", PjrtCpuOracle.resolve("/p/property.so", "/e/env.so"));
        assertEquals("/p/property.so", PjrtCpuOracle.resolve("  /p/property.so  ", null), "the value is trimmed");
        assertEquals("/e/env.so", PjrtCpuOracle.resolve(null, "/e/env.so"));
        assertEquals("/e/env.so", PjrtCpuOracle.resolve("   ", "/e/env.so"), "a blank property is unset");
        assertEquals("/e/env.so", PjrtCpuOracle.resolve("${nd4j.environment.pjrtCpuPlugin}", "/e/env.so"),
                "an unresolved Maven placeholder is unset");
        assertEquals("", PjrtCpuOracle.resolve(null, null));
        assertEquals("", PjrtCpuOracle.resolve("${a}", "${b}"));
    }

    @Test
    @DisplayName("No configuration is an absence that names both spellings of the option and the ADR")
    public void noConfigurationNamesTheOptionsAndTheAcquisitionRoutes() {
        String reason = PjrtCpuOracle.absenceReason("").orElseThrow(
                () -> new AssertionError("an empty configuration must be an absence, not a plugin"));
        assertTrue(reason.contains(ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN), reason);
        assertTrue(reason.contains(ND4JEnvironmentVars.ND4J_PJRT_CPU_PLUGIN), reason);
        assertTrue(reason.contains("ADR 0072"), reason);
    }

    @Test
    @DisplayName("Absence is judged on the file system the way the native resolver judges it")
    public void absenceIsJudgedOnTheFileSystem(@TempDir Path directory) throws IOException {
        Path missing = directory.resolve("no-such-plugin.so");
        String missingReason = PjrtCpuOracle.absenceReason(missing.toString()).orElseThrow(
                () -> new AssertionError("a path that names nothing is an absence"));
        assertTrue(missingReason.contains("neither a file nor a directory") && missingReason.contains(missing.toString()),
                missingReason);

        Path empty = Files.createDirectory(directory.resolve("empty"));
        String emptyReason = PjrtCpuOracle.absenceReason(empty.toString()).orElseThrow(
                () -> new AssertionError("a directory with no known plugin name is an absence"));
        assertTrue(emptyReason.contains("holds none of"), emptyReason);
        for (String name : PjrtCpuOracle.KNOWN_PLUGIN_NAMES) {
            assertTrue(emptyReason.contains(name), "the reason must list " + name + ": " + emptyReason);
        }

        for (String name : PjrtCpuOracle.KNOWN_PLUGIN_NAMES) {
            Path holder = Files.createDirectory(directory.resolve("holds-" + name));
            Files.createFile(holder.resolve(name));
            assertFalse(PjrtCpuOracle.absenceReason(holder.toString()).isPresent(),
                    name + " inside a configured directory is a plugin");
        }
        Path file = Files.createFile(directory.resolve("plugin.so"));
        assertFalse(PjrtCpuOracle.absenceReason(file.toString()).isPresent(), "a regular file is a plugin candidate");
        assertFalse(PjrtCpuOracle.absenceReason("libpjrt_c_api_cpu_plugin.so").isPresent(),
                "a bare shared-object name is the dynamic loader's to resolve, so only the native check can judge it");
    }

    @Test
    @DisplayName("An unconfigured plugin skips the oracle tests with the reason; it never fails and never falls back")
    public void anUnconfiguredPluginSkipsWithTheReason() {
        Optional<String> absent = PjrtCpuOracle.absenceReason();
        assumeTrue(absent.isPresent() && PjrtCpuOracle.configuredPlugin().isEmpty(),
                "a PJRT CPU plugin is configured here, so the unconfigured-skip path is not reachable");
        TestAbortedException skipped = assertThrows(TestAbortedException.class, PjrtCpuOracle::assumePluginPresent,
                "an unconfigured plugin is a skipped assumption");
        assertTrue(String.valueOf(skipped.getMessage()).contains(absent.get()),
                "the skip must carry the absence reason: " + skipped.getMessage());
        assertThrows(TestAbortedException.class, PjrtCpuOracle::requireOracleBackend,
                "requireOracleBackend() must skip, before any native code runs, when no plugin is configured");
    }

    @Test
    @DisplayName("A configured plugin path that names nothing loadable fails the oracle tests with the reason; it never skips")
    public void aConfiguredButMissingPluginFailsWithTheReason(@TempDir Path directory) throws IOException {
        Path missing = directory.resolve("no-such-plugin.so");
        Path emptyDirectory = Files.createDirectory(directory.resolve("empty"));
        for (Path configured : new Path[] {missing, emptyDirectory}) {
            String property = ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN;
            String previousProperty = System.getProperty(property);
            try {
                System.setProperty(property, configured.toString());
                String reason = PjrtCpuOracle.absenceReason().orElseThrow(
                        () -> new AssertionError("a configured path that names nothing loadable is an absence: "
                                + configured));
                AssertionFailedError failed = assertThrows(AssertionFailedError.class, PjrtCpuOracle::assumePluginPresent,
                        "a configured plugin that cannot be used is a failure, never a skipped assumption: " + configured);
                assertTrue(String.valueOf(failed.getMessage()).contains(reason),
                        "the failure must carry the absence reason: " + failed.getMessage());
                assertThrows(AssertionFailedError.class, PjrtCpuOracle::requireOracleBackend,
                        "requireOracleBackend() must fail, before any native code runs, for " + configured);
            } finally {
                if (previousProperty == null) {
                    System.clearProperty(property);
                } else {
                    System.setProperty(property, previousProperty);
                }
            }
        }
    }

    // ── Honest availability without a plugin ─────────────────────────────────

    @Test
    @DisplayName("A PJRT CPU plugin that cannot be loaded is a reported unavailability, never a fallback to a TPU plugin")
    public void anUnloadablePluginIsReportedAndNeverFallsBack(@TempDir Path directory) throws IOException {
        Nd4jBackend backend = RegisteredBackends.require(PjrtCpuOracle.TPU_BACKEND_CLASS, MISSING_HINT);
        // One PJRT client exists per process: a target that is already up cannot be taken down to exercise a
        // failed attempt, so this check applies to a JVM whose PJRT target is not (yet) up.
        assumeFalse(backend.canRun(),
                () -> "a PJRT target is already up in this JVM, so a failed attempt cannot be exercised: "
                        + PjrtCpuOracle.targetStatus());

        Path missing = directory.resolve("no-such-plugin.so");
        Path emptyDirectory = Files.createDirectory(directory.resolve("empty"));
        Path notAPlugin = directory.resolve("not-a-plugin.so");
        Files.write(notAPlugin, "this is not a shared object".getBytes(StandardCharsets.UTF_8));

        assertRefused(backend, missing, "the configured plugin '" + missing + "' is neither a file nor a directory");
        assertRefused(backend, emptyDirectory,
                "the configured plugin directory '" + emptyDirectory + "' holds none of");
        assertRefused(backend, notAPlugin, "failed to load the configured plugin '" + notAPlugin + "'");
    }

    /**
     * Points the oracle option at {@code plugin} through the property JTpuBackend applies before it creates the
     * PJRT client, and requires the backend to be unavailable with the native reason, the plugin named, and no
     * device. Restores the property and the native option afterwards, so later tests see the configuration the
     * JVM started with.
     */
    private static void assertRefused(Nd4jBackend backend, Path plugin, String reason) {
        String property = ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN;
        String previousProperty = System.getProperty(property);
        Environment environment = backend.getEnvironment();
        String previousNative = environment.pjrtCpuPlugin();
        try {
            System.setProperty(property, plugin.toString());
            assertFalse(backend.canRun(), "a PJRT CPU plugin that cannot be loaded must leave the backend unavailable: "
                    + plugin);
            String status = PjrtCpuOracle.targetStatus();
            assertTrue(status.contains("PJRT CPU oracle unavailable (plugin '" + plugin + "')"),
                    "the unavailability must name the plugin it concerns: " + status);
            assertTrue(status.contains(reason), "expected the native reason '" + reason + "' in: " + status);
            assertFalse(status.contains("libtpu"),
                    "a refused PJRT CPU plugin never falls back to TPU plugin discovery: " + status);
            NativeOps binding = backend.createNativeOps();
            binding.initializeDevicesAndFunctions();
            assertEquals(0, binding.getAvailableDevices(),
                    "an unloadable PJRT CPU plugin leaves the backend with no device: " + status);
        } finally {
            if (previousProperty == null) {
                System.clearProperty(property);
            } else {
                System.setProperty(property, previousProperty);
            }
            environment.setPjrtCpuPlugin(previousNative == null ? "" : previousNative);
        }
    }

    // ── The oracle is up (requires a plugin) ─────────────────────────────────

    @Test
    @DisplayName("The configured option reaches the native config")
    public void theConfiguredOptionReachesTheNativeConfig() {
        Nd4jBackend backend = PjrtCpuOracle.requireOracleBackend();
        String applied = backend.getEnvironment().pjrtCpuPlugin();
        assertEquals(PjrtCpuOracle.configuredPlugin(), applied == null ? "" : applied.trim(),
                "Environment.pjrtCpuPlugin() must report the plugin the PJRT client was created from");
    }

    @Test
    @DisplayName("The target reports itself as the PJRT CPU oracle under the TPU capability profile")
    public void theTargetReportsTheOracleWithTheTpuCapabilityProfile() {
        Nd4jBackend backend = PjrtCpuOracle.requireOracleBackend();
        String status = backend.getEnvironment().pjrtTargetStatus();
        assertTrue(status.startsWith("PJRT CPU oracle (plugin '"), status);
        assertTrue(status.toLowerCase(Locale.ROOT).contains("platform 'cpu'"), status);
        assertTrue(status.contains("TPU capability profile"),
                "the capability profile is the admission parameter, and the status says so: " + status);
    }

    @Test
    @DisplayName("The device authority and the backend's availability agree on the oracle")
    public void deviceAuthorityAndBackendAvailabilityAgree() {
        Nd4jBackend backend = PjrtCpuOracle.requireOracleBackend();
        NativeOps binding = backend.createNativeOps();
        binding.initializeDevicesAndFunctions();
        int devices = binding.getAvailableDevices();
        assertTrue(devices > 0, "an oracle that is up exposes its CPU client's devices: " + PjrtCpuOracle.targetStatus());
        assertEquals(devices, backend.discoverDevices().size(),
                "Nd4jBackend.discoverDevices() and the native device authority must count the same devices");
        for (int device = 0; device < devices; device++) {
            String name = binding.getDeviceName(device);
            assertNotNull(name);
            assertFalse(name.isEmpty(), "device " + device + " has no name");
            assertNotEquals("TPU unavailable", name, "device " + device + " is reported unavailable");
        }
    }

    @Test
    @DisplayName("The StableHLO lane compiles, executes and replays on the oracle through the TPU executioner")
    public void theStableHloLaneExecutesAndReplaysOnTheOracle() throws Exception {
        PjrtCpuOracle.requireOracleBackend();
        assumeTrue(PjrtCpuOracle.tpuLaneAvailable(),
                () -> "the TPU executioner is not the primary executioner of this JVM: "
                        + PjrtCpuOracle.availabilityHint());

        SameDiff sameDiff = SameDiff.create();
        SDVariable x = sameDiff.placeHolder("x", DataType.FLOAT, 2, 3);
        SDVariable y = sameDiff.placeHolder("y", DataType.FLOAT, 3);
        SDVariable sum = x.add("sum", y);
        sum.mul("output", y);
        sameDiff.setOutputs("output");
        sameDiff.setGraphExecutionMode(GraphExecutionMode.TPU);

        INDArray xValue = Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(2, 3);
        INDArray yValue = Nd4j.createFromArray(2.0f, 3.0f, 4.0f);
        // (x + y) * y, row-wise: the closed form, independent of any lane.
        INDArray expected = Nd4j.createFromArray(new float[][] {{6f, 15f, 28f}, {12f, 24f, 40f}});
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", xValue);
        inputs.put("y", yValue);

        for (int i = 0; i < 8; ++i) {
            INDArray actual = sameDiff.output(inputs, "output").get("output");
            assertNotNull(actual);
            // (x + y) * y over small integers in FLOAT is exact in binary32, so the oracle must reproduce it bit for
            // bit (ADR-0184 section 5: no per-test tolerance).
            KernelCatalogComparison.assertBitExact("StableHLO on the PJRT CPU oracle, run " + i, expected, actual);
        }
        assertEquals(OpExecutioner.ExecutionerType.TPU, Nd4j.getExecutioner().type(),
                "the oracle carries the TPU lane: the executioner is the TPU's, not a separate one");
        assertTrue(DspPlanAssertions.getSegmentCompiledBackend(sameDiff, 0).contains("TPU"),
                "the DSP segment must be compiled by the TPU backend, which the oracle executes through");
        DspPlanAssertions.assertSegmentReplayCountAtLeast(sameDiff, 0, 3, "StableHLO repeated execution on the oracle");
    }
}
