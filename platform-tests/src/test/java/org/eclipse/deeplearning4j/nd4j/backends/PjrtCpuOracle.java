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

import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The <b>PJRT CPU oracle</b> execution target of the StableHLO lane, as the test tree sees it (ADR 0072).
 *
 * <p>The StableHLO lane ({@code TpuGraphBackend}, {@code StableHloKernelExprEmitter}) executes through one
 * runtime-loaded PJRT plugin per process. By default that plugin is a TPU's. When
 * {@code -Dnd4j.environment.pjrtCpuPlugin=<plugin>} (or {@code ND4J_PJRT_CPU_PLUGIN}) names a PJRT <em>CPU</em>
 * plugin, the nd4j-tpu backend loads that plugin instead, requires its client to report the {@code cpu}
 * platform, and keeps the TPU capability profile as the admission rule, so the lowered StableHLO is compiled
 * and executed by a real PJRT implementation on a machine with no TPU. It is an execution target of the same
 * lane, never a lane of its own; every test below the lane harness runs against it unchanged.</p>
 *
 * <h2>Acquiring a plugin</h2>
 * The plugin is not a Maven artifact and is never fetched by a test. Either of:
 * <ul>
 *   <li>{@code libnd4j/scripts/fetch-pjrt-plugin.sh cpu}: looks for a CPU plugin shipped in a jaxlib wheel
 *       (the file names accepted below). Whether a given jaxlib release ships a standalone CPU PJRT plugin
 *       is not guaranteed; when the script finds none it says so and the second route applies;</li>
 *   <li>build the OpenXLA CPU PJRT C-API plugin from an XLA checkout with Bazel (the
 *       {@code pjrt_c_api_cpu_plugin.so} target of {@code xla/pjrt/c}) and point the option at the resulting
 *       shared object.</li>
 * </ul>
 * ADR 0072 ("Acquiring a PJRT CPU plugin") records both and what is, and is not, verified about them.
 *
 * <h2>Availability is honest</h2>
 * <ul>
 *   <li>No plugin configured, or the configured path does not exist: {@link #absenceReason()} says which and
 *       {@link #assumePluginPresent()} skips with that reason (JUnit assumption).</li>
 *   <li>A plugin that exists but cannot be brought up (dlopen failure, no {@code GetPjrtApi}, client creation
 *       failure, a non-CPU platform) is a configuration error, not an absence: {@link #requireOracleBackend()}
 *       <b>fails</b> with the native verdict ({@code Environment.pjrtTargetStatus()}), never skips.</li>
 *   <li>Nothing here falls back to a TPU plugin, and nothing treats a non-TPU PJRT client as a TPU.</li>
 * </ul>
 */
public final class PjrtCpuOracle {

    /** The nd4j-tpu backend carries the PJRT client for both the TPU and the PJRT CPU oracle targets. */
    public static final String TPU_BACKEND_CLASS = "org.nd4j.linalg.jtpu.JTpuBackend";

    /**
     * The file names the native resolver accepts inside a configured plugin directory. Keep in step with
     * {@code kKnownCpuPluginNames} in {@code graph/tpu/PjrtClientManager.cpp}: a name accepted there and
     * missing here makes this class skip a run the native side would have accepted.
     */
    static final List<String> KNOWN_PLUGIN_NAMES = Collections.unmodifiableList(Arrays.asList(
            "pjrt_c_api_cpu_plugin.so", "libpjrt_c_api_cpu_dynamic.so", "libpjrt_c_api_cpu_plugin.so"));

    private static final String MISSING_BACKEND_HINT =
            "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu";

    private PjrtCpuOracle() {
    }

    /**
     * The configured PJRT CPU plugin: the {@code nd4j.environment.pjrtCpuPlugin} system property, else the
     * {@code ND4J_PJRT_CPU_PLUGIN} environment variable (the native resolution contract: the property wins).
     * Empty when neither names one. A value still containing an unresolved Maven {@code ${...}} placeholder
     * is no plugin, as in {@code TpuBackendSmokeTest}.
     */
    public static String configuredPlugin() {
        return resolve(System.getProperty(ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN),
                System.getenv(ND4JEnvironmentVars.ND4J_PJRT_CPU_PLUGIN));
    }

    /**
     * The resolution rule on explicit values, so it is testable without touching process-wide state: the
     * property when it is set, else the environment variable, else none (the empty string).
     */
    static String resolve(String property, String environment) {
        String value = isUnset(property) ? environment : property;
        return isUnset(value) ? "" : value.trim();
    }

    private static boolean isUnset(String value) {
        return value == null || value.trim().isEmpty() || value.contains("${");
    }

    /**
     * Why the oracle target is absent, judged from the configuration and the file system only (no native
     * code is touched): no plugin configured, or the configured path names nothing loadable. Empty when a
     * plugin is configured and present; whether it then comes up is the native availability check's verdict
     * ({@link #requireOracleBackend()}).
     */
    public static Optional<String> absenceReason() {
        return absenceReason(configuredPlugin());
    }

    /** {@link #absenceReason()} for an explicit, already resolved plugin value ({@link #resolve}). */
    static Optional<String> absenceReason(String plugin) {
        if (plugin.isEmpty()) {
            return Optional.of("no PJRT CPU plugin is configured: pass -D" + ND4JSystemProperties.ENV_PJRT_CPU_PLUGIN
                    + "=<plugin .so | directory holding one of " + KNOWN_PLUGIN_NAMES + "> (or set "
                    + ND4JEnvironmentVars.ND4J_PJRT_CPU_PLUGIN + "); acquire a plugin per ADR 0072, \"Acquiring a PJRT CPU "
                    + "plugin\" (libnd4j/scripts/fetch-pjrt-plugin.sh cpu, or an OpenXLA CPU PJRT plugin build)");
        }
        Path path = Paths.get(plugin);
        if (Files.isRegularFile(path)) {
            return Optional.empty();
        }
        if (Files.isDirectory(path)) {
            for (String name : KNOWN_PLUGIN_NAMES) {
                if (Files.isRegularFile(path.resolve(name))) {
                    return Optional.empty();
                }
            }
            return Optional.of("the configured PJRT CPU plugin directory '" + plugin + "' holds none of "
                    + KNOWN_PLUGIN_NAMES);
        }
        if (plugin.indexOf('/') < 0) {
            // A bare shared-object name is resolved by the dynamic loader (LD_LIBRARY_PATH / rpath); only the
            // native availability check can judge it.
            return Optional.empty();
        }
        return Optional.of("the configured PJRT CPU plugin '" + plugin + "' is neither a file nor a directory");
    }

    /**
     * Skips the calling test with {@link #absenceReason()} when no plugin is configured, and <b>fails</b> it when a
     * plugin is configured but names nothing loadable (a missing file, a directory holding no known plugin): a
     * configuration that was asked for and cannot be honoured is an error, never a silent skip.
     */
    public static void assumePluginPresent() {
        Optional<String> absent = absenceReason();
        if (absent.isPresent() && !configuredPlugin().isEmpty()) {
            fail("The configured PJRT CPU plugin cannot be used: " + absent.get());
        }
        assumeTrue(!absent.isPresent(), () -> "PJRT CPU oracle unavailable: " + absent.get());
    }

    /**
     * The nd4j-tpu backend with the PJRT CPU oracle up as its execution target. Skips when the plugin is
     * absent ({@link #absenceReason()}); <b>fails</b> when nd4j-tpu is not on the classpath (the test belongs
     * to {@code -Ptest-tpu}, as for every other TPU test) or when a plugin that is present cannot be brought
     * up, naming the native verdict.
     */
    public static Nd4jBackend requireOracleBackend() {
        assumePluginPresent();
        Nd4jBackend backend = RegisteredBackends.require(TPU_BACKEND_CLASS, MISSING_BACKEND_HINT);
        assertTrue(backend.canRun(), () -> "The configured PJRT CPU plugin '" + configuredPlugin()
                + "' is present but did not come up as the execution target: " + targetStatus());
        return backend;
    }

    /**
     * Whether the StableHLO lane exists in this JVM: nd4j-tpu is registered, its PJRT execution target (a TPU
     * or the oracle) is up, and the TPU executioner is the primary one. Never touches {@link Nd4j} unless the
     * backend can run, because a TPU-only JVM with no execution target cannot initialize Nd4j at all.
     */
    public static boolean tpuLaneAvailable() {
        Nd4jBackend tpu = RegisteredBackends.byClassName(TPU_BACKEND_CLASS);
        failWhenConfiguredPluginIsDown(tpu);
        if (tpu == null || !tpu.canRun()) {
            return false;
        }
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.TPU;
    }

    /**
     * Whether this JVM's executioner is a descriptor artifact's: the TPU artifact (KernelSpec, StableHLO, PJRT) or
     * the Vulkan artifact (KernelSpec, SPIR-V). Neither runs libnd4j's CPU/CUDA kernels: every eager op and every
     * DSP slot runs the descriptor path (DeclarableOp.cpp executeOnDescriptorArtifact), so "native" there is the
     * artifact's own lane, not an independent reference, and a lane-versus-native comparison needs a reference
     * produced by an nd4j-native JVM.
     */
    public static boolean activeArtifactHasNoNativeKernels() {
        final OpExecutioner.ExecutionerType type = Nd4j.getExecutioner().type();
        return type == OpExecutioner.ExecutionerType.TPU || type == OpExecutioner.ExecutionerType.VULKAN;
    }

    /**
     * Skips the whole calling class when nd4j-tpu is the only backend on the classpath and has no PJRT
     * execution target: Nd4j cannot initialize in such a JVM, so no test of a lane-enumerating harness could
     * run, and the honest outcome is a skip that says how to provide a target. A JVM with any other backend
     * is untouched (the TPU lane is then simply one lane the harness may find unavailable).
     */
    public static void assumeNd4jCanInitialize() {
        List<String> providers = new ArrayList<>();
        ND4JClassLoading.loadService(Nd4jBackend.class).stream()
                .forEach(provider -> providers.add(provider.type().getName()));
        if (providers.size() != 1 || !TPU_BACKEND_CLASS.equals(providers.get(0))) {
            return;
        }
        Nd4jBackend tpu = RegisteredBackends.byClassName(TPU_BACKEND_CLASS);
        failWhenConfiguredPluginIsDown(tpu);
        assumeTrue(tpu != null && tpu.canRun(),
                () -> "nd4j-tpu is the only backend on the classpath and it has no PJRT execution target, so Nd4j "
                        + "cannot initialize: " + availabilityHint());
    }

    /**
     * A plugin that is configured and present but did not come up as the execution target (no {@code GetPjrtApi},
     * an API major this build does not speak, a non-CPU platform) is a configuration error, never an absence: it
     * fails the run with the native verdict instead of skipping every row of the StableHLO lane. A backend that is
     * not on the classpath ({@code tpu == null}) has no target to be down, and an unconfigured or missing plugin
     * is {@link #absenceReason()}'s, so neither is judged here.
     */
    private static void failWhenConfiguredPluginIsDown(Nd4jBackend tpu) {
        if (tpu == null || configuredPlugin().isEmpty() || absenceReason().isPresent() || tpu.canRun()) {
            return;
        }
        fail("The configured PJRT CPU plugin '" + configuredPlugin()
                + "' is present but did not come up as the execution target: " + targetStatus());
    }

    /**
     * One sentence for a skip message that names what is missing for the StableHLO lane to run here: the
     * oracle's absence reason, or the native verdict for a plugin that is present but not up.
     */
    public static String availabilityHint() {
        Optional<String> absent = absenceReason();
        if (absent.isPresent()) {
            return "the StableHLO lane runs on a TPU or on the PJRT CPU oracle, and the oracle is unavailable: "
                    + absent.get();
        }
        return "the StableHLO lane runs on a TPU or on the PJRT CPU oracle; the configured plugin '"
                + configuredPlugin() + "' is present, and the native PJRT target reports: " + targetStatus();
    }

    /**
     * The native PJRT client manager's verdict from its last initialization attempt ({@code
     * Environment.pjrtTargetStatus()}), or why none can be read.
     */
    public static String targetStatus() {
        Nd4jBackend tpu = RegisteredBackends.byClassName(TPU_BACKEND_CLASS);
        if (tpu == null) {
            return MISSING_BACKEND_HINT;
        }
        try {
            Environment environment = tpu.getEnvironment();
            String status = environment.pjrtTargetStatus();
            if (status != null && !status.isEmpty()) {
                return status;
            }
            String applied = environment.pjrtCpuPlugin();
            return "(no PJRT initialization attempt has been recorded; the native config holds "
                    + (applied == null || applied.trim().isEmpty()
                    ? "no PJRT CPU plugin, so a configured option never reached it: a generated Nd4jTpu binding "
                    + "that predates system/config/PjrtConfig.h is the usual cause, rebuild nd4j-tpu-preset and nd4j-tpu"
                    : "the plugin '" + applied + "'")
                    + ")";
        } catch (Throwable failure) {
            return "(the native PJRT status could not be read: " + failure + ")";
        }
    }
}
