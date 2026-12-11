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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Wide-index (more than INT32_MAX elements) coverage of ten rows in the Triton lane -- concat,
 * split, split_v, stack, strided_slice, tile, scatter_nd_add, scatter_nd_update, reshape and
 * conv2d. A stage whose widest operand, launch span or scratch exceeds INT32_MAX elements is built
 * with 64-bit positions ({@code TritonExprLane::beginKernel} via {@code tritonNeedsWideIndex} in
 * TritonIRBuilder_internal.h), so element offsets, program-id/block math, stride multiplies
 * and (for the scatter family) sign-extended index-into-stride multiplies must all be i64, exactly
 * like the elementwise prologue and the reduce/gather addressing covered by
 * {@link TritonWideIndexFusedElementwiseTest}.
 *
 * <p>Every test below runs one op in {@code GraphExecutionMode.TRITON}, builds at least one
 * operand whose element count crosses the {@code 2^31} boundary, and checks only a handful of
 * probed flat positions straddling that boundary -- the multi-gigabyte arrays themselves are never
 * read back into the JVM in full. Each test then holds the op to its central coverage verdict
 * ({@link #assertCentralVerdict}): an EMIT row must be compiled by Triton and carry its
 * KernelSpec-generated proof line; a row with any other verdict must not be compiled by Triton.
 * Where the op's own semantics give a closed-form expected value
 * (tile's {@code output[i] = input[i % innerLen]}, a 1x1/stride-1/no-pad conv's per-pixel affine
 * map, scatter's zero-based add/replace), that closed form stands in for a separate "native eager"
 * run. Arrays are closed (try-with-resources) before the next test runs so that no more than one
 * test's operands are ever alive on the device at once, within a 24GB memory budget.
 */
class TritonWideIndexSectionTest {

    /** First flat index that does not fit in a signed int32 -- the shared overflow boundary. */
    private static final long BOUNDARY = 1L << 31;

    /** A family length used by strided_slice, tile, scatter_nd_add/update and reshape below: just over
     * the boundary, and an exact multiple of {@link #INNER} so it reshapes/tiles evenly. */
    private static final long WIDE_LEN = BOUNDARY + 1024L;

    /** Row width shared by tile, scatter_nd_add/update and reshape so {@code WIDE_LEN / INNER} is exact
     * and the last row's flat offset ({@code (ROWS - 1) * INNER}) lands exactly on {@link #BOUNDARY}. */
    private static final long INNER = 1024L;

    /** {@code WIDE_LEN / INNER}; {@code (ROWS - 1) * INNER == BOUNDARY} exactly. */
    private static final long ROWS = WIDE_LEN / INNER;

    /** Deterministic, varied (not merely constant) 0..255 fill value for a given flat index. */
    private static int probeValue(long index) {
        return (int) ((index * 2654435761L) & 0xFFL);
    }

    /** Skips (rather than fails) when the current thread's device cannot confidently fit requiredBytes. */
    private static void assumeDeviceMemoryAvailable(long requiredBytes, String what) {
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        long free = Nd4j.getNativeOps().getDeviceFreeMemory(device);
        assumeTrue(free <= 0 || free > requiredBytes,
                "device " + device + " reports only " + free + " free bytes (need > " + requiredBytes
                        + ") for " + what + "; skipping rather than risking an allocation failure");
    }

    private int previousDiagMask;
    private int previousDiagLevel;
    private Runnable restoreTritonEnv;

    /** Records the compile-time categories to the ring so {@link #assertCentralVerdict} can read the
     *  KernelSpec-generated proof line and the lane's compile decisions, and applies the Triton
     *  environment so every category the central catalog EMITs reaches the Triton emitter. */
    @BeforeEach
    void recordCompileDiagnostics() {
        restoreTritonEnv = LaneUnderTest.TRITON.applyEnvironment();
        previousDiagMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
        previousDiagLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.FALLBACK);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
    }

    @AfterEach
    void restoreDiagnostics() {
        try {
            DspDiagnostics.setLevel(previousDiagLevel);
            DspDiagnostics.setCategories(previousDiagMask);
        } finally {
            if (restoreTritonEnv != null) {
                restoreTritonEnv.run();
                restoreTritonEnv = null;
            }
        }
    }

    /**
     * Executes {@code graph} until its Triton segment has compiled and executed past the warmup
     * pass, closing any intermediate warmup result so huge 2 GiB+ outputs do not stack in device
     * memory.
     */
    private static INDArray settledOutput(SameDiff graph, Map<String, INDArray> feeds, String outputName,
                                          String context) {
        INDArray[] last = new INDArray[1];
        return DspPlanCompilation.executeUntilLaneExecuted(graph.dsp(), () -> {
            if (last[0] != null) last[0].close();
            last[0] = graph.output(feeds, outputName).get(outputName);
            return last[0];
        }, context);
    }

    private static Map<String, INDArray> settledOutputs(SameDiff graph, Map<String, INDArray> feeds, String context,
                                                        String... outputNames) {
        @SuppressWarnings("unchecked")
        Map<String, INDArray>[] last = new Map[1];
        return DspPlanCompilation.executeUntilLaneExecuted(graph.dsp(), () -> {
            if (last[0] != null) {
                for (INDArray arr : last[0].values()) {
                    if (arr != null) arr.close();
                }
            }
            last[0] = graph.output(feeds, outputNames);
            return last[0];
        }, context);
    }

    /**
     * Holds {@code row} to the Triton lane's central coverage verdict at {@code dtype} (the
     * {@code kernelSpecCatalogReport()} COVERAGE cell): an EMIT row must be compiled into a Triton
     * segment ({@code "wasCompiled":true} in a segment whose backend is Triton) and carry its
     * KernelSpec-generated proof line (RowDispatchTemplates.h:1116); a row with any other verdict
     * must not be compiled by Triton. The probes above already checked the values, so a native run
     * of a declined row is still a correct run.
     */
    private static void assertCentralVerdict(SameDiff graph, String row, DataType dtype, String what) {
        LaneUnderTest lane = LaneUnderTest.TRITON;
        String verdict = lane.coverageVerdict(row, dtype);
        String diagnostics = DspDiagnostics.getJsonReport();
        if (diagnostics == null) diagnostics = "";
        DspHandle handle = graph.dsp();
        Pattern compiled = Pattern.compile("\"opName\":\"" + Pattern.quote(row) + "\",\"wasCompiled\":true");
        boolean compiledInTriton = false;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            String backend = handle.segmentCompiledBackend(i);
            audits.add(audit);
            if (audit != null && backend != null && backend.contains("Triton") && compiled.matcher(audit).find()) {
                compiledInTriton = true;
            }
        }
        List<String> decisions = new ArrayList<>();
        Matcher decision = lane.compileDecisionPattern().matcher(diagnostics);
        while (decision.find()) decisions.add(decision.group());
        String context = lane.coverageContext(what, row, dtype, verdict) + ". Audits: " + audits
                + " Compile decisions: " + decisions;
        if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) {
            assertFalse(compiledInTriton, context + ": a " + verdict + " row must not be compiled by Triton");
            return;
        }
        assertTrue(compiledInTriton, context + ": an EMIT row must be compiled by Triton");
        boolean generated = false;
        Matcher proof = lane.laneGeneratedPattern().matcher(diagnostics);
        while (!generated && proof.find()) generated = proof.group(2).equals(row);
        assertTrue(generated, context + ": no '" + row + " is generated from KernelSpec' line");
    }

    /**
     * concat([2^31 elements], [1024 elements]) along axis 0. The second input's write base offset
     * into the output is exactly {@code 2^31} -- before widening, the concat's
     * per-input axis offset was computed in i32 and would wrap right at this input, corrupting the
     * entire second segment of the output while the first segment (offset 0) stayed accidentally
     * correct.
     */
    @Test
    void wideIndexConcatAcrossSecondInputBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long aLen = BOUNDARY;
        final long bLen = 1024L;
        assumeDeviceMemoryAvailable(aLen + bLen + aLen + bLen + (64L << 20), "wide-index concat");

        try (INDArray a = Nd4j.createUninitialized(DataType.UINT8, new long[]{aLen}, 'c');
             INDArray b = Nd4j.createUninitialized(DataType.UINT8, new long[]{bLen}, 'c');
             SameDiff graph = SameDiff.create()) {

            long[] aProbes = {0L, 1L, aLen - 1L};
            long[] bProbes = {0L, 1L, bLen - 1L};
            for (long idx : aProbes) a.putScalar(idx, probeValue(idx));
            for (long idx : bProbes) b.putScalar(idx, probeValue(10_000_000_000L + idx));

            SDVariable x0 = graph.placeHolder("a", DataType.UINT8, aLen);
            SDVariable x1 = graph.placeHolder("b", DataType.UINT8, bLen);
            graph.concat("out", 0, x0, x1);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("a", a, "b", b), "out", "wide-index concat")) {
                assertEquals(DataType.UINT8, output.dataType());
                for (long idx : aProbes) {
                    assertEquals(a.getLong(idx), output.getLong(idx), "first-input region at " + idx);
                }
                for (long idx : bProbes) {
                    assertEquals(b.getLong(idx), output.getLong(aLen + idx),
                            "second-input region at output offset " + (aLen + idx) + " (crosses 2^31)");
                }
            }

            assertCentralVerdict(graph, "concat", DataType.UINT8, "wide-index concat");
        }
    }

    /**
     * split a {@code 2 * 2^31}-element input into two equal halves along axis 0. The second split's
     * read base offset into the shared input is exactly {@code 2^31}.
     */
    @Test
    void wideIndexSplitAcrossSecondHalfBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long half = BOUNDARY;
        final long total = 2L * half;
        assumeDeviceMemoryAvailable(total + total + (64L << 20), "wide-index split");

        try (INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{total}, 'c');
             SameDiff graph = SameDiff.create()) {

            long[] probes = {0L, 1L, half - 1L, half, half + 1L, total - 1L};
            for (long idx : probes) input.putScalar(idx, probeValue(idx));

            SDVariable x = graph.placeHolder("x", DataType.UINT8, total);
            SDVariable[] outs = graph.split(new String[]{"out0", "out1"}, x, 2, 0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> result = settledOutputs(graph, Map.of("x", input), "wide-index split", "out0", "out1");
            try (INDArray out0 = result.get("out0"); INDArray out1 = result.get("out1")) {
                for (long idx : probes) {
                    if (idx < half) {
                        assertEquals(input.getLong(idx), out0.getLong(idx), "split0 at " + idx);
                    } else {
                        assertEquals(input.getLong(idx), out1.getLong(idx - half),
                                "split1 at local offset " + (idx - half) + " (source offset " + idx
                                        + " crosses 2^31)");
                    }
                }
            }

            assertCentralVerdict(graph, "split", DataType.UINT8, "wide-index split");
        }
    }

    /**
     * splitV([2^31 elements, 1024 elements]) along axis 0 -- the unequal-size sibling of the plain
     * split above. The second (small) piece's read base offset into the shared input is exactly
     * {@code 2^31}.
     */
    @Test
    void wideIndexSplitVAcrossSecondPieceBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long aLen = BOUNDARY;
        final long bLen = 1024L;
        final long total = aLen + bLen;
        assumeDeviceMemoryAvailable(total + aLen + bLen + (64L << 20), "wide-index splitV");

        try (INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{total}, 'c');
             SameDiff graph = SameDiff.create()) {

            long[] probes = {0L, 1L, aLen - 1L, aLen, aLen + 1L, total - 1L};
            for (long idx : probes) input.putScalar(idx, probeValue(idx));

            SDVariable x = graph.placeHolder("x", DataType.UINT8, total);
            SDVariable sizes = graph.constant("sizes", Nd4j.createFromArray(aLen, bLen));
            SDVariable[] outs = graph.splitV(new String[]{"out0", "out1"}, x, sizes, 2, 0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            Map<String, INDArray> result = settledOutputs(graph, Map.of("x", input), "wide-index split", "out0", "out1");
            try (INDArray out0 = result.get("out0"); INDArray out1 = result.get("out1")) {
                for (long idx : probes) {
                    if (idx < aLen) {
                        assertEquals(input.getLong(idx), out0.getLong(idx), "splitV piece0 at " + idx);
                    } else {
                        assertEquals(input.getLong(idx), out1.getLong(idx - aLen),
                                "splitV piece1 at local offset " + (idx - aLen) + " (source offset " + idx
                                        + " crosses 2^31)");
                    }
                }
            }

            assertCentralVerdict(graph, "split_v", DataType.UINT8, "wide-index split_v");
        }
    }

    /**
     * stack([2^31-element x, same x again]) along a new leading axis. The second copy's write base
     * offset into the output is exactly {@code 2^31}. Both stacked slots read the same input so only
     * one {@code 2^31}-element array needs to be live.
     */
    @Test
    void wideIndexStackAcrossSecondSlotBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long aLen = BOUNDARY;
        final long outLen = 2L * aLen;
        assumeDeviceMemoryAvailable(aLen + outLen + (64L << 20), "wide-index stack");

        try (INDArray a = Nd4j.createUninitialized(DataType.UINT8, new long[]{aLen}, 'c');
             SameDiff graph = SameDiff.create()) {

            long[] probes = {0L, 1L, aLen - 1L};
            for (long idx : probes) a.putScalar(idx, probeValue(idx));

            SDVariable x = graph.placeHolder("a", DataType.UINT8, aLen);
            graph.stack("out", 0, x, x);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("a", a), "out", "wide-index stack")) {
                for (long idx : probes) {
                    assertEquals(a.getLong(idx), output.getLong(0L, idx), "slot0 at " + idx);
                    assertEquals(a.getLong(idx), output.getLong(1L, idx),
                            "slot1 at output offset " + (aLen + idx) + " (crosses 2^31)");
                }
            }

            assertCentralVerdict(graph, "stack", DataType.UINT8, "wide-index stack");
        }
    }

    /**
     * stridedSlice([begin=2^31-4, end=2^31+4, stride=1]) out of a {@code 2^31+1024}-element input --
     * the extracted window straddles the boundary directly, so every one of its 8 elements reads an
     * input offset on one side or the other of {@code 2^31}.
     */
    @Test
    void wideIndexStridedSliceAcrossBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long length = WIDE_LEN;
        assumeDeviceMemoryAvailable(length + 1024L + (64L << 20), "wide-index strided_slice");

        final long begin = BOUNDARY - 4L;
        final long end = BOUNDARY + 4L;

        try (INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{length}, 'c');
             SameDiff graph = SameDiff.create()) {

            for (long idx = begin; idx < end; idx++) input.putScalar(idx, probeValue(idx));

            SDVariable x = graph.placeHolder("x", DataType.UINT8, length);
            graph.stridedSlice("out", x, new long[]{begin}, new long[]{end}, new long[]{1L},
                    0, 0, 0, 0, 0);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("x", input), "out", "wide-index section")) {
                assertEquals(end - begin, output.length());
                for (long idx = begin; idx < end; idx++) {
                    assertEquals(input.getLong(idx), output.getLong(idx - begin),
                            "window element at source offset " + idx + " (window crosses 2^31)");
                }
            }

            assertCentralVerdict(graph, "strided_slice", DataType.UINT8, "wide-index strided_slice");
        }
    }

    /**
     * tile a 1024-element input by {@code WIDE_LEN / INNER} along its only axis, producing a
     * {@code WIDE_LEN}-element output. {@code output[i] = input[i % 1024]}: every probed output
     * index resolves (by construction of {@link #WIDE_LEN}/{@link #INNER}) to one of a handful of
     * marked input positions, including indices straddling {@code 2^31} whose own
     * {@code i % 1024} modulus still has to be computed from the un-wrapped {@code i}.
     */
    @Test
    void wideIndexTileAcrossBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long innerLen = INNER;
        final long repeat = WIDE_LEN / innerLen;
        assumeDeviceMemoryAvailable(innerLen + WIDE_LEN + (64L << 20), "wide-index tile");

        try (INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{innerLen}, 'c');
             SameDiff graph = SameDiff.create()) {

            for (long j = 0; j < innerLen; j++) input.putScalar(j, probeValue(j));

            SDVariable x = graph.placeHolder("x", DataType.UINT8, innerLen);
            graph.tile("out", x, (int) repeat);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            long[] probes = {0L, 1L, BOUNDARY - 1L, BOUNDARY, BOUNDARY + 1L, WIDE_LEN - 1L};
            try (INDArray output = settledOutput(graph, Map.of("x", input), "out", "wide-index section")) {
                assertEquals(WIDE_LEN, output.length());
                for (long idx : probes) {
                    long expected = input.getLong(idx % innerLen);
                    assertEquals(expected, output.getLong(idx),
                            "tiled output at " + idx + " (maps to input[" + (idx % innerLen) + "])");
                }
            }

            assertCentralVerdict(graph, "tile", DataType.UINT8, "wide-index tile");
        }
    }

    /**
     * scatter_nd_add into a zero-filled {@code [ROWS, INNER]} ref at rows {0, 1, ROWS-1}: the
     * accumulating scatter form. There is no separate non-accumulating "plain scatter_nd" Java
     * entry point, so scatter_nd_add against a zero ref (an add from zero is exactly a write, for
     * non-colliding indices) is the accumulating row under test. Row {@code ROWS - 1}'s flat row-offset is {@code (ROWS - 1) * INNER
     * == BOUNDARY} exactly: the row index itself ({@code ROWS - 1}, stored as a plain in-range
     * int32) is nowhere near overflow, but the row*stride product used to find its flat offset is --
     * the exact "widen operands before multiplying, including sign-extending an int32 scatter index"
     * case this test targets. Row {@code ROWS - 2} (adjacent, untouched) is also checked to
     * catch a wrap landing the write in the wrong row instead of merely computing the wrong value.
     */
    @Test
    void wideIndexScatterNdAddAcrossRowStrideBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long rows = ROWS;
        final long inner = INNER;
        final long totalElements = rows * inner;
        assumeDeviceMemoryAvailable(totalElements + totalElements + (64L << 20), "wide-index scatter_nd_add");

        final int rowA = 0, rowB = 1, rowBoundary = (int) (rows - 1), rowUntouched = (int) (rows - 2);
        final int valA = 3, valB = 5, valBoundary = 7;

        try (INDArray ref = Nd4j.createUninitialized(DataType.UINT8, new long[]{rows, inner}, 'c').assign(0);
             SameDiff graph = SameDiff.create()) {

            SDVariable r = graph.placeHolder("ref", DataType.UINT8, rows, inner);
            SDVariable idx = graph.constant("indices",
                    Nd4j.createFromArray(new int[][]{{rowA}, {rowB}, {rowBoundary}}));
            INDArray updatesArr = Nd4j.createUninitialized(DataType.UINT8, new long[]{3, inner}, 'c');
            updatesArr.getRow(0).assign(valA);
            updatesArr.getRow(1).assign(valB);
            updatesArr.getRow(2).assign(valBoundary);
            SDVariable upd = graph.constant("updates", updatesArr);
            graph.scatterNdAdd("out", r, idx, upd);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            long boundaryRowOffset = (long) rowBoundary * inner;
            try (INDArray output = settledOutput(graph, Map.of("ref", ref), "out", "wide-index scatter")) {
                assertEquals(valA, output.getLong((long) rowA * inner), "row " + rowA);
                assertEquals(valB, output.getLong((long) rowB * inner), "row " + rowB);
                assertEquals(valBoundary, output.getLong(boundaryRowOffset),
                        "row " + rowBoundary + " (flat offset " + boundaryRowOffset + " == 2^31)");
                assertEquals(valBoundary, output.getLong(boundaryRowOffset + inner - 1),
                        "row " + rowBoundary + " last column");
                assertEquals(0, output.getLong((long) rowUntouched * inner),
                        "row " + rowUntouched + " must stay untouched (no cross-row corruption from the "
                                + "boundary row's offset computation)");
            }

            assertCentralVerdict(graph, "scatter_nd_add", DataType.UINT8, "wide-index scatter_nd_add");
        }
    }

    /**
     * scatter_nd_update (the replacing sibling of the add test above, the form with a data
     * operand) into a
     * sentinel-filled {@code [ROWS, INNER]} ref at the same three rows, including the same
     * boundary row whose flat row-offset ({@code (ROWS - 1) * INNER}) lands exactly on
     * {@link #BOUNDARY}.
     */
    @Test
    void wideIndexScatterNdUpdateAcrossRowStrideBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long rows = ROWS;
        final long inner = INNER;
        final long totalElements = rows * inner;
        assumeDeviceMemoryAvailable(totalElements + totalElements + (64L << 20), "wide-index scatter_nd_update");

        final int sentinel = 9;
        final int rowA = 0, rowB = 1, rowBoundary = (int) (rows - 1), rowUntouched = (int) (rows - 2);
        final int valA = 11, valB = 13, valBoundary = 17;

        try (INDArray ref = Nd4j.createUninitialized(DataType.UINT8, new long[]{rows, inner}, 'c')
                     .assign(sentinel);
             SameDiff graph = SameDiff.create()) {

            SDVariable r = graph.placeHolder("ref", DataType.UINT8, rows, inner);
            SDVariable idx = graph.constant("indices",
                    Nd4j.createFromArray(new int[][]{{rowA}, {rowB}, {rowBoundary}}));
            INDArray updatesArr = Nd4j.createUninitialized(DataType.UINT8, new long[]{3, inner}, 'c');
            updatesArr.getRow(0).assign(valA);
            updatesArr.getRow(1).assign(valB);
            updatesArr.getRow(2).assign(valBoundary);
            SDVariable upd = graph.constant("updates", updatesArr);
            graph.scatterNdUpdate("out", r, idx, upd);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            long boundaryRowOffset = (long) rowBoundary * inner;
            try (INDArray output = settledOutput(graph, Map.of("ref", ref), "out", "wide-index scatter")) {
                assertEquals(valA, output.getLong((long) rowA * inner), "row " + rowA);
                assertEquals(valB, output.getLong((long) rowB * inner), "row " + rowB);
                assertEquals(valBoundary, output.getLong(boundaryRowOffset),
                        "row " + rowBoundary + " (flat offset " + boundaryRowOffset + " == 2^31)");
                assertEquals(valBoundary, output.getLong(boundaryRowOffset + inner - 1),
                        "row " + rowBoundary + " last column");
                assertEquals(sentinel, output.getLong((long) rowUntouched * inner),
                        "row " + rowUntouched + " must stay untouched (no cross-row corruption from the "
                                + "boundary row's offset computation)");
            }

            assertCentralVerdict(graph, "scatter_nd_update", DataType.UINT8, "wide-index scatter_nd_update");
        }
    }

    /**
     * reshape a {@code WIDE_LEN}-element 1D input into {@code [ROWS, INNER]}. A pure reshape leaves
     * every element's C-order flat position unchanged, so a destination-coordinate decomposition
     * (row, col) followed by a source-offset recomposition ({@code row * INNER + col}) that wraps
     * in i32 would still corrupt exactly the rows at/after the boundary even though the
     * mathematically correct answer is simply "unchanged".
     */
    @Test
    void wideIndexReshapeAcrossBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long length = WIDE_LEN;
        assumeDeviceMemoryAvailable(length + length + (64L << 20), "wide-index reshape");

        Environment env = Nd4j.getEnvironment();
        boolean previousCompileAll = env.tritonCompileAll();
        String previousIncludeTypes = env.tritonIncludeTypes();
        env.setTritonCompileAll(true);
        env.setTritonIncludeTypes("SHAPE_MANIPULATION");
        try (INDArray input = Nd4j.createUninitialized(DataType.UINT8, new long[]{length}, 'c');
             SameDiff graph = SameDiff.create()) {

            long[] probes = {0L, 1L, BOUNDARY - 1L, BOUNDARY, BOUNDARY + 1L, length - 1L};
            for (long idx : probes) input.putScalar(idx, probeValue(idx));

            SDVariable x = graph.placeHolder("x", DataType.UINT8, length);
            graph.reshape("out", x, ROWS, INNER);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("x", input), "out", "wide-index section")) {
                assertEquals(length, output.length());
                for (long idx : probes) {
                    assertEquals(input.getLong(idx), output.getLong(idx),
                            "reshaped flat position " + idx + " must be unchanged");
                }
            }

            assertCentralVerdict(graph, "reshape", DataType.UINT8, "wide-index reshape");
        } finally {
            env.setTritonCompileAll(previousCompileAll);
            env.setTritonIncludeTypes(previousIncludeTypes);
        }
    }

    /**
     * A 1x1/stride-1/no-pad NCHW conv2d with 1 input and 1 output channel over a
     * {@code 46341 x 46341} image ({@code H * W} is just over {@code 2^31}, the minimal square that
     * crosses the boundary). With a single 1x1 kernel there is no cross-position accumulation, so
     * {@code output[n,0,h,w] = input[n,0,h,w] * weight + bias} exactly -- a closed form that stands
     * in for a separate native-eager run and lets the test check only a few flat positions
     * straddling {@code 2^31} without materializing or reading back the whole image.
     */
    @Test
    void wideIndexConv1x1AcrossBoundaryMatchesDirect() {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable());
        final long h = 46341L;
        final long w = 46341L;
        final long totalElements = h * w; // BOUNDARY + 4633, the minimal square exceeding 2^31
        final long dataBytes = totalElements * 2L; // HALF
        assumeDeviceMemoryAvailable(dataBytes * 3L + (64L << 20), "wide-index conv2d 1x1 input+output");

        final double weightScalar = 3.0;
        final double biasScalar = 2.0;

        try (INDArray input = Nd4j.createUninitialized(DataType.HALF, new long[]{1, 1, h, w}, 'c').assign(0);
             SameDiff graph = SameDiff.create()) {

            long[] probes = {0L, 1L, BOUNDARY - 1L, BOUNDARY, BOUNDARY + 1L, totalElements - 1L};
            for (long idx : probes) input.putScalar(idx, (double) probeValue(idx));

            SDVariable in = graph.placeHolder("input", DataType.HALF, 1, 1, h, w);
            SDVariable weights = graph.var("conv_w", Nd4j.zeros(DataType.HALF, 1, 1, 1, 1).assign(weightScalar));
            SDVariable bias = graph.var("conv_b", Nd4j.zeros(DataType.HALF, 1).assign(biasScalar));
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(1).kW(1).sH(1).sW(1).pH(0).pW(0)
                    .dataFormat("NCHW")
                    .build();
            graph.cnn().conv2d("out", in, weights, bias, config);
            graph.setGraphExecutionMode(GraphExecutionMode.TRITON);

            try (INDArray output = settledOutput(graph, Map.of("input", input), "out", "wide-index conv2d")) {
                assertEquals(totalElements, output.length());
                for (long idx : probes) {
                    double expected = input.getDouble(idx) * weightScalar + biasScalar;
                    assertEquals(expected, output.getDouble(idx),
                            "conv output at flat position " + idx + " (image crosses 2^31)");
                }
            }

            assertCentralVerdict(graph, "conv2d", DataType.HALF, "wide-index conv2d");
        }
    }
}
