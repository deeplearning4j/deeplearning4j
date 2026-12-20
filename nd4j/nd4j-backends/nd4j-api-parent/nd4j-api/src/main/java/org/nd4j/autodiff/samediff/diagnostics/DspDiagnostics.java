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

package org.nd4j.autodiff.samediff.diagnostics;

import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Central DSP diagnostics reporting system. Thin Java wrapper over the C++ DspDiagnostics
 * singleton, providing:
 * <ul>
 *   <li>12-category event recording with per-category enable flags</li>
 *   <li>Structured text and JSON report generation</li>
 *   <li>System property and environment variable configuration</li>
 *   <li>Legacy flag auto-mapping</li>
 * </ul>
 *
 * <p>Configuration via system properties:</p>
 * <pre>
 * -Dnd4j.dsp.diagnostics=COMPILE,EXECUTE,TIMING   # Enable specific categories
 * -Dnd4j.dsp.diagnostics=all                       # Enable all categories
 * -Dnd4j.dsp.diagnostics.level=detailed            # summary|detailed|full
 * -Dnd4j.dsp.diagnostics.file=/tmp/dsp-report.json # JSON output file
 * </pre>
 *
 * <p>Or via environment variables:</p>
 * <pre>
 * ND4J_DSP_DIAGNOSTICS=all
 * ND4J_DSP_DIAGNOSTICS_LEVEL=full
 * ND4J_DSP_DIAGNOSTICS_FILE=/tmp/dsp-report.json
 * </pre>
 */
public class DspDiagnostics {
    private static final Logger log = LoggerFactory.getLogger(DspDiagnostics.class);

    // Category constants matching C++ DspDiagCategory bitfield positions
    public static final int COMPILE  = (1 << 0);
    public static final int JIT      = (1 << 1);
    public static final int EXECUTE  = (1 << 2);
    public static final int TIMING   = (1 << 3);
    public static final int MEMORY   = (1 << 4);
    public static final int BACKEND  = (1 << 5);
    public static final int SHAPE    = (1 << 6);
    public static final int SEGMENT  = (1 << 7);
    public static final int FUSION   = (1 << 8);
    public static final int VERIFY   = (1 << 9);
    public static final int KV_CACHE = (1 << 10);
    public static final int FALLBACK = (1 << 11);
    public static final int TRANSFER = (1 << 12);
    public static final int EMULATED_REPLAY = (1 << 13);
    public static final int STREAM_SYNC    = (1 << 14);
    public static final int MULTI_DEVICE   = (1 << 15);
    public static final int GRAPH_REPLAY     = (1 << 16);
    public static final int SEGMENT_BUCKETS  = (1 << 17);
    public static final int LIFECYCLE        = (1 << 18);
    public static final int COLORING         = (1 << 19);
    /** Explicit raw artifact request, NOT included in ALL or debug/verbose.
     * Use -Dnd4j.dsp.diagnostics=TENSOR_SNAPSHOT and
     * -Dnd4j.dsp.diagnostics.file=/existing/private/directory/unique-prefix.
     * The first native MTP session captures its first three predictor inputs,
     * at most 32 MiB total payload, into prefix.tensor-{1,2,3}.dspt.
     * No weights, numeric casts, ring payloads, or additional stream syncs.
     * Existing files are never overwritten; clear() does not rearm the budget.
     * Programmatic use: setJsonPath(prefix), then enableCategories(TENSOR_SNAPSHOT).
     */
    public static final int TENSOR_SNAPSHOT = (1 << 20);
    public static final int NONE     = 0;
    public static final int ALL      = 0xFFFFF;

    // Detail levels matching C++ DspDiagLevel
    public static final int LEVEL_SUMMARY  = 0;
    public static final int LEVEL_DETAILED = 1;
    public static final int LEVEL_FULL     = 2;

    // Must match the C++ sCategoryNames table in DspDiagnostics.cpp — this
    // class overrides the native mask, so a name missing here silently
    // disables a category the native side supports.
    private static final String[] CATEGORY_NAMES = {
        "COMPILE", "JIT", "EXECUTE", "TIMING",
        "MEMORY", "BACKEND", "SHAPE", "SEGMENT",
        "FUSION", "VERIFY", "KV_CACHE", "FALLBACK",
        "TRANSFER", "EMULATED_REPLAY",
        "STREAM_SYNC", "MULTI_DEVICE", "GRAPH_REPLAY",
        "SEGMENT_BUCKETS", "LIFECYCLE", "COLORING"
    };

    private static volatile boolean initialized = false;
    private static int cachedMask = NONE;
    private static volatile String configuredJsonPath;

    private DspDiagnostics() {}

    /**
     * Initialize the diagnostics system from system properties. Called automatically
     * on first use, but can be called explicitly for early initialization.
     */
    public static synchronized void initialize() {
        if (initialized) return;
        initialized = true;

        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            int requestedMask = NONE;
            int requestedLevel = LEVEL_SUMMARY;

            // Read system properties
            String categories = System.getProperty(ND4JSystemProperties.DSP_DIAGNOSTICS);
            // Fallback to env var (surefire passes properties as env vars)
            if (categories == null || categories.isEmpty()) {
                categories = System.getenv(ND4JEnvironmentVars.DSP_DIAGNOSTICS);
            }
            if (categories != null && !categories.isEmpty()) {
                requestedMask = parseCategories(categories);
                nativeOps.dspDiagSetCategories(requestedMask);
            }

            // An empty level is unset, never SUMMARY: surefire forwards an undefined -D level as "".
            String level = System.getProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL);
            if (level == null || level.isEmpty()) level = System.getenv(ND4JEnvironmentVars.DSP_DIAGNOSTICS_LEVEL);
            if (level != null && !level.isEmpty()) {
                requestedLevel = parseLevelString(level);
            } else {
                // A caller may configure diagnostics programmatically before the lazy bridge
                // initialization runs (for example BenchmarkConfigApplier). Preserve that
                // explicit runtime choice instead of falsely treating it as a rejected
                // SUMMARY write that Java never made.
                requestedLevel = nativeOps.dspDiagGetLevel();
            }
            // Always exercise the setter/getter round trip so ABI validation remains strict.
            nativeOps.dspDiagSetLevel(requestedLevel);

            String file = System.getProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_FILE);
            if (file == null) file = System.getenv(ND4JEnvironmentVars.DSP_DIAGNOSTICS_FILE);
            if (file != null && !file.isEmpty()) {
                setJsonPath(file);
            }

            // Also apply legacy flag mapping (done in C++ constructor too, but
            // Java-side properties need explicit forwarding)
            applyLegacyProperties();

            cachedMask = nativeOps.dspDiagGetEnabledMask();
            if ((cachedMask & requestedMask) != requestedMask) {
                throw new IllegalStateException("Native DSP diagnostics bridge rejected mask 0x"
                        + Integer.toHexString(requestedMask) + "; accepted 0x"
                        + Integer.toHexString(cachedMask) + " for " + nativeOps.getClass().getName());
            }
            // The native operator floor may RAISE the requested level (INC-c5fa1c56be30); only a lower level
            // means the bridge dropped the request.
            int nativeLevel = nativeOps.dspDiagGetLevel();
            if (nativeLevel < requestedLevel) {
                throw new IllegalStateException("Native DSP diagnostics bridge rejected level "
                        + requestedLevel + "; accepted " + nativeLevel + " for "
                        + nativeOps.getClass().getName());
            }

            // Validate the complete Java-to-native event path. Previously the interface's
            // default no-op methods allowed this class to report diagnostics as enabled while
            // the native ring buffer remained empty.
            // TENSOR_SNAPSHOT is an artifact request, not a ring-event category.
            // Its native admission is checked by the mask round trip above.
            int eventMask = cachedMask & ALL;
            if (eventMask != NONE) {
                int probeCategory = (eventMask & MEMORY) != 0 ? MEMORY : Integer.lowestOneBit(eventMask);
                long beforeProbe = nativeOps.dspDiagGetTotalEventCount();
                nativeOps.dspDiagRecordJavaEvent(probeCategory, -1, -1, null, 0,
                        "JAVA_DIAGNOSTICS_BRIDGE_READY");
                long afterProbe = nativeOps.dspDiagGetTotalEventCount();
                if (afterProbe <= beforeProbe) {
                    throw new IllegalStateException("Native DSP diagnostics bridge did not record its initialization probe for "
                            + nativeOps.getClass().getName());
                }
            }

            if (categories != null && !categories.isEmpty()) {
                log.info("DSP diagnostics enabled: {} (requestedMask=0x{}, nativeMask=0x{}, level={}, backend={})",
                        categories, Integer.toHexString(requestedMask), Integer.toHexString(cachedMask),
                        nativeLevel, nativeOps.getClass().getName());
            }
        } catch (RuntimeException e) {
            initialized = false;
            cachedMask = NONE;
            throw e;
        }
    }

    /**
     * Check if a diagnostic category is enabled. Fast path: checks cached mask first,
     * falls back to JNI only if potentially stale.
     */
    public static boolean isEnabled(int category) {
        if (!initialized) initialize();
        return (cachedMask & category) != 0;
    }

    /**
     * Record a diagnostic event into the C++ ring buffer.
     */
    public static void record(int category, String message) {
        if (!isEnabled(category)) return;
        Nd4j.getNativeOps().dspDiagRecordJavaEvent(category, -1, -1, null, 0, message);
    }

    /**
     * Record a slot-specific diagnostic event.
     */
    public static void recordSlot(int category, int slotId, String opName, String message) {
        if (!isEnabled(category)) return;
        Nd4j.getNativeOps().dspDiagRecordJavaEvent(category, slotId, -1, opName, 0, message);
    }

    /**
     * Record a timed diagnostic event.
     */
    public static void recordTimed(int category, int slotId, int segmentId,
                                    String opName, long timingUs, String message) {
        if (!isEnabled(category)) return;
        Nd4j.getNativeOps().dspDiagRecordJavaEvent(
                category, slotId, segmentId, opName, timingUs, message);
    }

    /**
     * Set enabled categories (replaces current mask).
     *
     * <p>The native mask never drops the operator's launch-time categories (ND4J_DSP_DIAGNOSTICS /
     * nd4j.dsp.diagnostics): the native setter clamps to that floor (INC-c5fa1c56be30). So
     * {@code setCategories(NONE)} in test cleanup can no longer silence operator-configured diagnostics, and the
     * effective mask is read back rather than assumed. That floor replaces the old one-shot environment reload
     * NONE used to request.</p>
     */
    public static synchronized void setCategories(int mask) {
        NativeOps nativeOps = Nd4j.getNativeOps();
        nativeOps.dspDiagSetCategories(mask);
        cachedMask = nativeOps.dspDiagGetEnabledMask();
        initialized = true;
    }

    /**
     * Enable additional categories. The configured categories are applied first: a later lazy
     * {@link #initialize()} would replace the mask (dropping these) and record its bridge probe
     * into the lowest enabled category.
     */
    public static void enableCategories(int mask) {
        initialize();
        Nd4j.getNativeOps().dspDiagEnableCategories(mask);
        cachedMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
    }

    /**
     * Set the diagnostic output level.
     * @param level LEVEL_SUMMARY (0), LEVEL_DETAILED (1), or LEVEL_FULL (2)
     */
    public static void setLevel(int level) {
        Nd4j.getNativeOps().dspDiagSetLevel(level);
    }

    /**
     * Records {@code categories} in the ring, in addition to the current mask, until the
     * returned scope closes; closing restores the mask and level active on entry. The ring
     * records at every level, so callers that read {@link #getJsonReport()} need neither
     * {@link #ALL} nor {@link #LEVEL_FULL}. Replacing the mask with ALL at FULL echoes every
     * category for the rest of the JVM and lets unrelated events evict the ones asserted on.
     */
    public static Scope scope(int categories) {
        return new Scope(categories);
    }

    /** Restores the mask and level captured by {@link #scope(int)}. */
    public static final class Scope implements AutoCloseable {
        private final int previousMask;
        private final int previousLevel;

        private Scope(int categories) {
            // The configured state is the one this scope extends and restores.
            initialize();
            NativeOps nativeOps = Nd4j.getNativeOps();
            previousMask = nativeOps.dspDiagGetEnabledMask();
            previousLevel = nativeOps.dspDiagGetLevel();
            enableCategories(categories);
        }

        @Override
        public void close() {
            NativeOps nativeOps = Nd4j.getNativeOps();
            nativeOps.dspDiagSetLevel(previousLevel);
            nativeOps.dspDiagSetCategories(previousMask);
            synchronized (DspDiagnostics.class) {
                cachedMask = previousMask;
            }
        }
    }

    /**
     * Disable specific categories.
     */
    public static void disableCategories(int mask) {
        initialize();
        Nd4j.getNativeOps().dspDiagDisableCategories(mask);
        cachedMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
    }

    /**
     * Get the structured text plan report from the C++ diagnostics singleton.
     */
    public static String getPlanReport() {
        return Nd4j.getNativeOps().dspDiagGetPlanReport();
    }

    /**
     * Get the JSON plan report from the C++ diagnostics singleton.
     */
    public static String getJsonReport() {
        return Nd4j.getNativeOps().dspDiagGetJsonReport();
    }

    public static void setJsonPath(String path) {
        String effective = path == null ? "" : path;
        Nd4j.getNativeOps().dspDiagSetJsonPath(effective);
        configuredJsonPath = effective;
    }

    public static String getJsonPath() {
        return configuredJsonPath;
    }

    /** Persist the current native ring without requiring plan destruction. */
    public static void flushJsonReport() {
        Nd4j.getNativeOps().dspDiagFlushJson();
    }

    /**
     * Clear all diagnostic events and stats. Initializes first, so the bridge probe event
     * {@link #initialize()} records is cleared with the rest instead of landing mid-case.
     */
    public static void clear() {
        initialize();
        Nd4j.getNativeOps().dspDiagClear();
    }

    /**
     * Parse a comma-separated category string into a bitmask.
     * Supports "all", "none", or individual names like "COMPILE,EXECUTE,TIMING".
     */
    public static int parseCategories(String str) {
        if (str == null || str.isEmpty()) return NONE;
        str = str.trim().toUpperCase();
        if ("ALL".equals(str) || "*".equals(str)) return ALL;
        if ("NONE".equals(str) || "OFF".equals(str) || "0".equals(str)) return NONE;

        int mask = NONE;
        for (String token : str.split(",")) {
            token = token.trim();
            if ("TENSOR_SNAPSHOT".equals(token)) mask |= TENSOR_SNAPSHOT;
            if ("ALL".equals(token) || "*".equals(token)) mask |= ALL;
            for (int i = 0; i < CATEGORY_NAMES.length; i++) {
                if (CATEGORY_NAMES[i].equals(token)) {
                    mask |= (1 << i);
                    break;
                }
            }
        }
        return mask;
    }

    private static int parseLevelString(String level) {
        if (level == null) return LEVEL_SUMMARY;
        switch (level.trim().toLowerCase()) {
            case "full":
            case "2":
                return LEVEL_FULL;
            case "detailed":
            case "1":
                return LEVEL_DETAILED;
            default:
                return LEVEL_SUMMARY;
        }
    }

    /**
     * The operator's launch-time diagnostics configuration (INC-c5fa1c56be30): the process environment that the native
     * operator floor is captured from (native DspConfig reads ND4J_DSP_DIAGNOSTICS / ND4J_DSP_DIAGNOSTICS_LEVEL /
     * ND4J_DSP_NATIVE_DUMP_OUTPUTS at library load). It is read on demand; the environment is immutable for the
     * process, so nothing is held in Java. A value is unset when absent, empty or an unresolved {@code ${...}}
     * placeholder. The effective mask and level stay with the native getters ({@code dspDiagGetEnabledMask} /
     * {@code dspDiagGetLevel}).
     */
    public static LaunchConfig launchConfig() {
        return new LaunchConfig(configuredEnv(ND4JEnvironmentVars.DSP_DIAGNOSTICS),
                configuredEnv(ND4JEnvironmentVars.DSP_DIAGNOSTICS_LEVEL),
                "true".equalsIgnoreCase(configuredEnv(ND4JEnvironmentVars.DSP_NATIVE_DUMP_OUTPUTS)));
    }

    private static String configuredEnv(String name) {
        String value = System.getenv(name);
        if (value == null) return null;
        value = value.trim();
        return value.isEmpty() || value.contains("${") ? null : value;
    }

    /** See {@link #launchConfig()}. Immutable. */
    public static final class LaunchConfig {
        private final String categories;
        private final String level;
        private final boolean nativeDumpOutputs;

        private LaunchConfig(String categories, String level, boolean nativeDumpOutputs) {
            this.categories = categories;
            this.level = level;
            this.nativeDumpOutputs = nativeDumpOutputs;
        }

        /** The operator's category names, or null when unset. */
        public String categories() { return categories; }

        /** The operator's level name, or null when unset. */
        public String level() { return level; }

        /** Whether the operator requested native output dumps. */
        public boolean nativeDumpOutputs() { return nativeDumpOutputs; }

        /** The operator's category mask, {@link #NONE} when unset. */
        public int mask() { return parseCategories(categories); }

        /** The operator's level (LEVEL_*), or -1 when unset. */
        public int levelValue() { return level == null ? -1 : parseLevelString(level); }
    }

    /** Orders a level name as the native setter does: summary &lt; detailed &lt; full. */
    public static int levelOf(String level) {
        return parseLevelString(level);
    }

    /**
     * Map legacy system properties to diagnostic categories.
     */
    private static void applyLegacyProperties() {
        int extra = NONE;

        // nd4j.dsp.trace -> EXECUTE
        if (System.getProperty(ND4JSystemProperties.DSP_TRACE) != null) {
            extra |= EXECUTE;
        }

        // nd4j.dsp.executionTiming / ND4J_DSP_EXECUTION_TIMING -> TIMING
        String execTimingProp = System.getProperty(ND4JSystemProperties.DSP_EXECUTION_TIMING);
        String execTimingEnv = System.getenv("ND4J_DSP_EXECUTION_TIMING");
        if ("true".equalsIgnoreCase(execTimingProp) || "1".equals(execTimingProp) ||
                "1".equals(execTimingEnv) || "true".equalsIgnoreCase(execTimingEnv) || "yes".equalsIgnoreCase(execTimingEnv)) {
            extra |= TIMING;
        }

        // nd4j.dsp.native.dumpOutputs -> VERIFY
        if ("true".equalsIgnoreCase(
                System.getProperty(ND4JSystemProperties.DSP_NATIVE_DUMP_OUTPUTS))) {
            extra |= VERIFY;
        }

        // nd4j.dsp.java.dumpOutputs -> VERIFY
        if ("true".equalsIgnoreCase(
                System.getProperty(ND4JSystemProperties.DSP_JAVA_DUMP_OUTPUTS))) {
            extra |= VERIFY;
        }

        if (extra != NONE) {
            Nd4j.getNativeOps().dspDiagEnableCategories(extra);
        }
    }
}
