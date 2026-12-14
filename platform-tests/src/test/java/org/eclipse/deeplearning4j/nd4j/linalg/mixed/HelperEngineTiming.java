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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Engine-aware platform-helper admission for the parity tests.
 *
 * <p>Native op timing (OpTimingTracker) records, per op, whether a platform helper replaced the native body
 * ({@code HelperPct}) and, in its LAST CSV column ({@code HelperEngines}), every {@code samediff::Engine} a helper
 * ran that op on, {@code '|'}-joined, by {@code samediff::getEngineName}. {@code HelperPct > 0} alone is
 * engine-blind: the CPU helper order (KernelSelectionEnvironment.cpp: CPU, oneDNN, ARM, Accelerate, MLIR, MPS)
 * lets an MLIR or oneDNN helper satisfy a test that meant to prove an ACL or Accelerate row ran. Every parity test
 * that asserts "the X helper ran" must ask for X's engine through this class.
 *
 * <p>Declarable ops are keyed by their op name; legacy transforms record a row named by the helper itself
 * (OpRegistrator.cpp recordLegacyHelperUse), so {@link #legacyHelperRanOn} matches any row.
 */
public final class HelperEngineTiming {

    /** {@code samediff::getEngineName} spellings (libnd4j/include/execution/Engine.h). */
    public static final String CPU = "CPU";
    public static final String CUDA = "CUDA";
    public static final String ZLUDA_AMD = "ZLUDA_AMD";
    public static final String MPS = "MPS";
    public static final String ACCELERATE = "Accelerate";
    public static final String ONEDNN = "oneDNN";
    public static final String ARM = "ARM";
    public static final String MLIR = "MLIR";
    public static final String VULKAN = "Vulkan";

    private static final int CALLS_COLUMN = 2;
    private static final int HELPER_PCT_COLUMN = 8;
    private static final String ENGINES_HEADER = "HelperEngines";

    private HelperEngineTiming() {
    }

    /** One op-timing CSV row. */
    public static final class Row {
        public final String name;
        public final long calls;
        public final double helperPct;
        public final Set<String> engines;

        Row(String name, long calls, double helperPct, Set<String> engines) {
            this.name = name;
            this.calls = calls;
            this.helperPct = helperPct;
            this.engines = Collections.unmodifiableSet(engines);
        }

        public boolean helperRan() {
            return calls > 0 && helperPct > 0.0;
        }

        public boolean ranOn(String engine) {
            return helperRan() && engines.contains(engine);
        }

        @Override
        public String toString() {
            return name + "{calls=" + calls + ", helperPct=" + helperPct + ", engines=" + engines + "}";
        }
    }

    /** Every op-timing row recorded while {@code body} ran (timing is reset before and after, a throwing body included). */
    public static List<Row> capture(String what, Runnable body) {
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        nativeOps.setOpTimingEnabled(0, 0);
        nativeOps.resetOpTiming();
        nativeOps.setOpTimingEnabled(1, 0);
        try {
            try {
                body.run();
            } finally {
                nativeOps.flushOpTiming();
            }
            try {
                Path csv = Files.createTempFile("helper-engine-timing-" + what.replaceAll("[^A-Za-z0-9_]", "_"), ".csv");
                try {
                    if (nativeOps.exportOpTimingCSV(csv.toString()) == 0)
                        throw new IllegalStateException("exportOpTimingCSV failed for " + what);
                    return parse(Files.readAllLines(csv), what);
                } finally {
                    Files.deleteIfExists(csv);
                }
            } catch (IOException e) {
                throw new UncheckedIOException("failed to read back op timing for " + what, e);
            }
        } finally {
            // Runs on EVERY path — a body that throws used to leave op timing enabled for the rest of the
            // JVM, because the reset lived in the export block's finally and the throwing body's exception
            // propagated out of the first try/finally before that block was ever entered.
            nativeOps.setOpTimingEnabled(0, 0);
            nativeOps.resetOpTiming();
        }
    }

    private static List<Row> parse(List<String> lines, String what) {
        if (lines.isEmpty()) throw new IllegalStateException("empty op-timing CSV for " + what);
        String[] header = lines.get(0).split(",", -1);
        int enginesColumn = header.length - 1;
        if (!ENGINES_HEADER.equals(header[enginesColumn]))
            throw new IllegalStateException("op-timing CSV has no trailing " + ENGINES_HEADER
                    + " column (stale native build?): " + lines.get(0));
        List<Row> rows = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            String line = lines.get(i);
            if (line.isBlank()) continue;
            String[] cols = line.split(",", -1);
            Set<String> engines = new LinkedHashSet<>();
            if (cols.length > enginesColumn && !cols[enginesColumn].isEmpty())
                Collections.addAll(engines, cols[enginesColumn].split("\\|"));
            rows.add(new Row(cols[0], Long.parseLong(cols[CALLS_COLUMN]),
                    Double.parseDouble(cols[HELPER_PCT_COLUMN]), engines));
        }
        return rows;
    }

    /** The row recorded for declarable {@code op}; throws when the op was never timed (admission unprovable). */
    public static Row opRow(List<Row> rows, String op) {
        for (Row row : rows)
            if (row.name.equals(op)) return row;
        throw new IllegalStateException("op timing never recorded " + op + "; cannot prove admission either way: "
                + rows);
    }

    /** Runs {@code body} and returns {@code op}'s own timing row. */
    public static Row observe(String op, Runnable body) {
        return opRow(capture(op, body), op);
    }

    /** Whether a helper registered on {@code engine} replaced declarable {@code op}'s native body. */
    public static boolean helperRanOn(String op, String engine, Runnable body) {
        return observe(op, body).ranOn(engine);
    }

    /** Whether any helper at all replaced declarable {@code op}'s native body (any engine). */
    public static boolean anyHelperRan(String op, Runnable body) {
        return observe(op, body).helperRan();
    }

    /** Whether a legacy-transform helper registered on {@code engine} ran (rows are named by the helper). */
    public static boolean legacyHelperRanOn(String engine, Runnable body) {
        for (Row row : capture("legacy-" + engine, body))
            if (row.ranOn(engine)) return true;
        return false;
    }

    /** Whether any legacy-transform helper ran, on any engine. */
    public static boolean anyLegacyHelperRan(String what, Runnable body) {
        for (Row row : capture(what, body))
            if (row.helperRan()) return true;
        return false;
    }
}
