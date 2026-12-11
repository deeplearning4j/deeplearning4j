/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The Triton fused-module/section prologue must widen pid/offsets/mask/n_elements
 * to i64 whenever a module's domain exceeds INT32_MAX elements (the same admission rule the
 * KernelExpr lane already applies to lane.index/lane.mask), and must keep the default i32 prologue
 * byte-for-byte unchanged for every domain that still fits.
 *
 * <p>Both cases run the identical 2-op fused chain {@code (x + 1) * 3} over a UINT8 array through
 * SameDiff + DSP with {@link GraphExecutionMode#TRITON}, so the only variable between them is the
 * element count relative to {@code INT32_MAX}:
 * <ul>
 *   <li>{@link #wideIndexAboveBoundaryMatchesNativeEager()} uses {@code 2^31 + 64} elements -- strictly
 *       above the boundary, forcing the i64 prologue -- and checks a strided sample plus the full
 *       tail bracketing the exact {@code 2^31} word boundary against plain (non-DSP) native eager
 *       execution of the same two ops.</li>
 *   <li>{@link #wideIndexAtBoundaryStaysOnI32Path()} uses exactly {@code INT32_MAX} elements -- the
 *       largest domain that must NOT widen, proving {@code tritonNeedsWideIndex()}'s strict
 *       {@code elements > INT32_MAX} comparison (TritonIRBuilder_internal.h, applied per stage by
 *       {@code TritonExprLane::beginKernel}) keeps the identical i32
 *       IR for every shape that fits, i.e. no perf regression on normal shapes.</li>
 * </ul>
 *
 * <p>Neither test ever reads the whole multi-gigabyte array back into the JVM. Both the baseline
 * fill and the full-size computation stay off-heap/native; only the handful of probed flat indices
 * (a small strided sample plus a short window around the domain's critical point) are read back,
 * and the "native eager" comparison runs on a tiny array built from just those probed values. Per
 * the task's ~4.3GB budget, at most one input array and one output array of the same dtype/size are
 * ever alive at once, and both are closed as soon as the probes have been checked.
 */
class TritonWideIndexFusedElementwiseTest {

    private static final int PROBE_SAMPLE_COUNT = 256;
    private static final long TAIL_WINDOW_RADIUS = 64;

    /** Deterministic, varied (not merely constant) 0..255 fill value for a given flat index. */
    private static int probeValue(long index) {
        return (int) ((index * 2654435761L) & 0xFFL);
    }

    /** A strided sample across [0, n) plus the full window bracketing criticalPoint. */
    private static long[] buildProbeIndices(long n, long criticalPoint) {
        Set<Long> indices = new LinkedHashSet<>();
        long stride = Math.max(1L, n / PROBE_SAMPLE_COUNT);
        for (long i = 0; i < n; i += stride) indices.add(i);
        long tailStart = Math.max(0L, criticalPoint - TAIL_WINDOW_RADIUS);
        long tailEnd = Math.min(n, criticalPoint + TAIL_WINDOW_RADIUS);
        for (long i = tailStart; i < tailEnd; i++) indices.add(i);
        long[] out = new long[indices.size()];
        int k = 0;
        for (long i : indices) out[k++] = i;
        return out;
    }

    /**
     * Runs {@code graph} until its compiled lane has provably executed and returns that output.
     * The compiling call only commits a warmup output (the artifact runs from a later call), so a
     * single {@code output()} cannot show the Triton artifact's values or its compiled backend.
     * Each superseded multi-gigabyte output is closed before the next call.
     */
    private static INDArray settledOutput(SameDiff graph, Map<String, INDArray> feeds, String context) {
        graph.output(feeds, "out").get("out").close();
        DspHandle handle = graph.dsp();
        INDArray[] last = new INDArray[1];
        return DspPlanCompilation.executeUntilLaneExecuted(handle, () -> {
            if (last[0] != null) last[0].close();
            last[0] = graph.output(feeds, "out").get("out");
            return last[0];
        }, context);
    }

    /**
     * Runs the fused (x + 1) * 3 chain over a UINT8 array of {@code length} elements through
     * SameDiff + DSP in Triton mode, with every element at {@code probeIndices} seeded to a
     * distinct {@link #probeValue(long)} (everything else is a flat sentinel fill). Asserts the
     * output at every probed index is bit-exact against plain native-eager (x + 1) * 3 computed
     * independently on a tiny array holding just the probed values, and returns the DSP diagnostics
     * JSON report captured for the single plan compile+execute so the caller can assert which
     * index width the prologue actually used.
     */
    private static String runFusedChainAndVerifyProbes(long length, long[] probeIndices) {
        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.EXECUTE);
             INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{length}, 'c').assign(10);
             SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("ELEMENTWISE");

            int[] probeValues = new int[probeIndices.length];
            for (int i = 0; i < probeIndices.length; i++) {
                probeValues[i] = probeValue(probeIndices[i]);
                input.putScalar(probeIndices[i], probeValues[i]);
            }

            SDVariable x = graph.placeHolder("x", DataType.UINT8, length);
            SDVariable out = x.add(1.0).mul("out", 3.0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray tinyIn = Nd4j.createUninitialized(DataType.UINT8, new long[]{probeValues.length}, 'c')) {
                for (int i = 0; i < probeValues.length; i++) tinyIn.putScalar((long) i, probeValues[i]);
                // In-place scalar ops keep UINT8 and wrap exactly like the graph's add_scalar /
                // mul_scalar (UINT8 output); tinyIn.add(1.0) promotes to a floating dtype instead.
                try (INDArray tinyExpected = tinyIn.dup()) {
                    tinyExpected.addi(1.0).muli(3.0);
                    assertEquals(DataType.UINT8, tinyExpected.dataType(), "native eager oracle dtype");
                    try (INDArray output = settledOutput(graph, Map.of("x", input), "fused chain length=" + length)) {
                        assertEquals(DataType.UINT8, output.dataType());
                        for (int i = 0; i < probeIndices.length; i++) {
                            long flatIndex = probeIndices[i];
                            assertEquals(tinyExpected.getLong(i), output.getLong(flatIndex),
                                    "mismatch at flat index " + flatIndex + " (length=" + length + ")");
                        }
                    }
                }
            }

            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    "native execution must not conceal a failed Triton compilation for length=" + length);
            return DspDiagnostics.getJsonReport();
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }

    @Test
    void wideIndexAboveBoundaryMatchesNativeEager() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        long length = (1L << 31) + 64; // strictly > INT32_MAX elements -> must take the i64 prologue
        long criticalPoint = 1L << 31; // first flat index that does not fit in a signed int32
        long[] probes = buildProbeIndices(length, criticalPoint);
        String diagnostics = runFusedChainAndVerifyProbes(length, probes);
        assertTrue(diagnostics != null && diagnostics.contains("wideIndex=1"),
                "domain of " + length + " elements (> INT32_MAX) must compile with the widened i64 prologue: "
                        + diagnostics);
    }

    @Test
    void wideIndexAtBoundaryStaysOnI32Path() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        long length = Integer.MAX_VALUE; // exactly INT32_MAX elements -> tritonNeedsWideIndex() is false
        long[] probes = buildProbeIndices(length, length);
        String diagnostics = runFusedChainAndVerifyProbes(length, probes);
        assertTrue(diagnostics != null && diagnostics.contains("wideIndex=0"),
                "domain of exactly INT32_MAX elements must keep the default i32 prologue (no perf "
                        + "regression on shapes that already fit): " + diagnostics);
        assertFalse(diagnostics.contains("wideIndex=1"),
                "exactly INT32_MAX elements is NOT > INT32_MAX and must not trigger the i64 path: "
                        + diagnostics);
    }

    // ───────────────────────────────────────────────────────────────────────
    // Operand addressing. The two tests above cover the kernel PROLOGUE
    // (pid/offsets/mask/n_elements). The tests below cover operands read through
    // their own strides rather than the shared prologue: a REDUCE's kept-axis base
    // offset and a GATHER's data-pointer offset. Both are emitted by the central
    // templates through the same lane, whose positions are 64-bit whenever any
    // operand of the stage spans more than INT32_MAX elements
    // (tritonNeedsWideIndex, applied by TritonExprLane::beginKernel); gather ids are narrowed only when their
    // storage fits i32 (kernelspec::idsFitInt32, KernelExprEmitter.cpp:887/935). Both allocate at most
    // one huge array, sized from a live device free-memory query rather than
    // a hardcoded device index, and skip rather than risk an allocation
    // failure on a smaller GPU.
    // ───────────────────────────────────────────────────────────────────────

    /** Skips (rather than fails) when the current thread's device cannot confidently fit requiredBytes. */
    private static void assumeDeviceMemoryAvailable(long requiredBytes, String what) {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        long free = Nd4j.getNativeOps().getDeviceFreeMemory(device);
        assumeTrue(free <= 0 || free > requiredBytes,
                "device " + device + " reports only " + free + " free bytes (need > " + requiredBytes
                        + ") for " + what + "; skipping rather than risking an allocation failure");
    }

    /**
     * reduce_sum over a [100, 25_000_000] INT8 input (2.5e9 elements, well past INT32_MAX) down to a
     * 100-element output. Row 99's kept-axis base offset is {@code 99 * 25_000_000 = 2_475_000_000},
     * itself past INT32_MAX: before the reduce addressing was widened to i64 (now the stage's
     * 64-bit positions, TritonExprLane::beginKernel), it was computed with i32
     * arithmetic that silently wrapped, corrupting exactly the rows whose {@code index * stride}
     * overflowed while small-domain reductions stayed correct -- a classic "only wrong on the big
     * one" bug that a small-shape unit test cannot catch. Every element is zero except a handful of
     * marked columns per probed row, so each probed row's expected sum is a small, hand-computable
     * constant regardless of accumulator promotion rules.
     */
    @Test
    void wideIndexReduceSumOverHugeInputMatchesNativeEager() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long kept = 100L;
        final long reduced = 25_000_000L; // kept * reduced ~= 2.5e9 > INT32_MAX; (kept-1)*reduced does too
        final long dataBytes = kept * reduced;
        assumeDeviceMemoryAvailable(dataBytes + dataBytes / 4 + (64L << 20), "wide-index reduce_sum input");

        final int[] probeRows = {0, 1, 2, 49, 50, 97, 98, 99};
        final long[] markCols = {0L, 1L, reduced / 2, reduced - 2, reduced - 1};

        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(DspDiagnostics.EXECUTE);
             INDArray input = Nd4j.createUninitialized(DataType.INT8, new long[]{kept, reduced}, 'c').assign(0);
             SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("REDUCTION");

            long[] expected = new long[probeRows.length];
            for (int r = 0; r < probeRows.length; r++) {
                int value = (probeRows[r] % 7) + 1;
                for (long col : markCols) input.putScalar(new long[]{probeRows[r], col}, value);
                expected[r] = (long) value * markCols.length;
            }

            SDVariable x = graph.placeHolder("x", DataType.INT8, kept, reduced);
            graph.sum("out", x, false, 1);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("x", input), "wide-index reduce_sum")) {
                for (int r = 0; r < probeRows.length; r++) {
                    assertEquals(expected[r], output.getLong(probeRows[r]),
                            "row " + probeRows[r] + " of " + kept + " (reduced length=" + reduced + ")");
                }
            }

            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    "native execution must not conceal a failed Triton compilation for the wide-index reduction");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }

    /**
     * reduce_sum over axis 0 of a [100, 25_000_000] HALF input. Each output column walks the reduced
     * axis with input stride 25_000_000, so row 99's in-slice offset is {@code 99 * 25_000_000 =
     * 2_475_000_000}: past INT32_MAX although the reduced count is only 100. {@code
     * ReductionAddressing::reducedWide} carries that offset in i64; computed in i32 it wraps and the
     * last rows read the wrong elements. HALF input keeps this on the float-storage reduction path.
     */
    @Test
    void wideIndexLeadingAxisReduceSumMatchesNativeEager() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long reduced = 100L;
        final long kept = 25_000_000L;
        final long dataBytes = reduced * kept * 2L;
        assumeDeviceMemoryAvailable(dataBytes + dataBytes / 4 + (64L << 20), "wide-index leading-axis reduce_sum input");

        final long[] markRows = {0L, 1L, 50L, 98L, 99L};
        final long[] probeCols = {0L, 1L, kept / 2, kept - 2, kept - 1};

        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(DspDiagnostics.EXECUTE);
             INDArray input = Nd4j.createUninitialized(DataType.HALF, new long[]{reduced, kept}, 'c').assign(0);
             SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("REDUCTION");

            // Sums stay <= 35, exact in HALF.
            double[] expected = new double[probeCols.length];
            for (int c = 0; c < probeCols.length; c++) {
                for (long row : markRows) {
                    int value = (int) ((row + c) % 7) + 1;
                    input.putScalar(new long[]{row, probeCols[c]}, value);
                    expected[c] += value;
                }
            }

            SDVariable x = graph.placeHolder("x", DataType.HALF, reduced, kept);
            graph.sum("out", x, false, 0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("x", input), "wide-index leading-axis reduce_sum")) {
                for (int c = 0; c < probeCols.length; c++) {
                    assertEquals(expected[c], output.getDouble(probeCols[c]),
                            "column " + probeCols[c] + " of " + kept + " (reduced length=" + reduced + ")");
                }
            }

            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    "native execution must not conceal a failed Triton compilation for the leading-axis reduction");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }

    /**
     * Asserts that 7 indices -- several straddling the 2^31 boundary -- read the correct bytes
     * out of a {@code (2^31 + 1024)}-element UINT8 data tensor, and that the segment actually
     * compiled as Triton rather than falling back to native. Gathers at index 2^31-1, 2^31,
     * 2^31+1 and length-1 distinguish i32-truncated addressing from the required 64-bit
     * positions (TritonExprLane::beginKernel) and central index read (KernelExprEmitter.cpp:935):
     * a narrowed i32 path flips or zeroes those results, and either failure mode fails loudly.
     */
    @Test
    void wideIndexGatherFromHugeDataMatchesNativeEager() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long length = (1L << 31) + 1024L; // > INT32_MAX elements
        assumeDeviceMemoryAvailable(length + length / 4 + (64L << 20), "wide-index gather data tensor");

        final long[] idx = {0L, 1L, length / 2, (1L << 31) - 1, 1L << 31, (1L << 31) + 1, length - 1};

        boolean previousAll = Nd4j.getEnvironment().tritonCompileAll();
        String previousTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(DspDiagnostics.EXECUTE);
             INDArray data = Nd4j.createUninitialized(DataType.UINT8, new long[]{length}, 'c');
             SameDiff graph = SameDiff.create()) {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("GATHER");

            int[] expected = new int[idx.length];
            for (int i = 0; i < idx.length; i++) {
                expected[i] = probeValue(idx[i]);
                data.putScalar(idx[i], expected[i]);
            }

            SDVariable x = graph.placeHolder("x", DataType.UINT8, length);
            SDVariable indices = graph.constant("idx", Nd4j.createFromArray(idx));
            graph.gather("out", x, indices, 0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("x", data), "wide-index gather")) {
                assertEquals(DataType.UINT8, output.dataType());
                for (int i = 0; i < idx.length; i++) {
                    assertEquals(expected[i], output.getInt(i), "gathered index " + idx[i] + " of " + length);
                }
            }

            assertTrue(DspPlanAssertions.getSegmentCompiledBackend(graph, 0).contains("Triton"),
                    "native execution must not conceal a failed Triton compilation for the wide-index gather");
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(previousAll);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousTypes);
        }
    }
}
