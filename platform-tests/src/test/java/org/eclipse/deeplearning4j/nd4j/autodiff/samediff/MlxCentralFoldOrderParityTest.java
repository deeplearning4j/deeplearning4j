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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex;
import org.nd4j.linalg.api.ops.impl.loss.MeanSquaredErrorLoss;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Conditions;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * mlx-central-fold invariant: for every REDUCE, NORM and LOSS_REDUCTION row MLX admits on its CPU
 * (host-memory) profile, the MLX result is BIT-EXACT to native CPU for every shape, including
 * whole-array counts large enough that native splits the fold across threads
 * ({@code samediff::ThreadsHelper::numberOfThreads}, execution/impl/Threads.cpp:53-59: {@code
 * optimalThreads = max(1, count/1024)}, then {@code min(optimalThreads, maxThreads)} -- count
 * 2048 resolves 2 threads on any host with 2+ available, count 2047 resolves 1 (trivial, no
 * chunking) regardless of host thread count). MLX must reproduce the association the centrally
 * resolved {@code ReduceOrder} declares (RowDispatchStages.cpp's {@code dispatchFoldOrder},
 * {@code LaneFoldOrder::HOST_CHUNKS}) through KernelTemplates.h's own {@code runPasses}: its
 * {@code LaneFoldsOrderedWhole} route folds exactly the association {@code presentedChunkedPass} /
 * {@code expandedPass} declare, in a number of MLX nodes independent of the extent (INC-831c), and
 * the lane tree's partials merge through the central {@code foldTrees}.
 *
 * <p>Companion to {@link MlxElementwiseReduceNormLaneTest}, reusing its established helper
 * conventions ({@link #runMlxPinnedSingle}, bit-exact-via-DOUBLE-widening comparison, the
 * {@code segmentCompiledBackend}/{@code executeUntilLaneExecuted} pair that proves the MLX lane
 * actually ran the row rather than silently declining).
 */
@Tag("dsp")
class MlxCentralFoldOrderParityTest {

    private static final String MLX = "MLX Apple Silicon";
    private static final long[] PROBE_SHAPE = {4, 4};

    /** Whole-array count at which samediff::ThreadsHelper::numberOfThreads resolves 2 threads
     * (execution/impl/Threads.cpp:53-59: max(1, 2048/1024) = 2, min(2, maxThreads) = 2 whenever
     * this host has 2 or more threads available, which every CI/dev host running this suite does). */
    private static final long CHUNKED_COUNT = 2048L;
    /** One count below CHUNKED_COUNT: max(1, 2047/1024) = max(1, 1) = 1 thread -- the trivial,
     * never-chunked order every row gets by default. */
    private static final long UNCHUNKED_COUNT = 2047L;
    /** A count native splits into max(1, 8197/1024) = 8 threadRange chunks on a host with 8 or more
     * threads: 1024 positions each and 1029 in the last, so the last chunk's remainder is folded too. */
    private static final long REMAINDER_CHUNKED_COUNT = 8L * 1024 + 5;
    /** 2^20 elements: the per-element fold frontier needed tens of GB of MLX graph here (INC-831c). */
    private static final long MILLION_COUNT = 1L << 20;

    private static final DataType[] FLOATING_DTYPES =
            {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /** Mirrors MlxElementwiseReduceNormLaneTest#laneAvailableOnThisHost exactly: a genuine
     * build/host capability probe, not a stand-in for a real admission decision. */
    private static boolean laneAvailableOnThisHost() {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, PROBE_SHAPE);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, PROBE_SHAPE);
            x.add(y).rename("out");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> probeInputs = new LinkedHashMap<>();
            probeInputs.put("x", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            probeInputs.put("y", Nd4j.rand(DataType.FLOAT, PROBE_SHAPE));
            sd.output(probeInputs, "out");
            DspHandle handle = sd.dsp();
            if (!handle.isCompiled()) return false;
            handle.setBackendPriority(MLX);
            return handle.availableBackends().contains(MLX);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static INDArray runEagerSingle(SameDiff sd, Map<String, INDArray> inputs, String outputName) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputName).get(outputName).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static INDArray runMlxPinnedSingle(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                                String outputName) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, outputName);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
        handle.invalidateSegmentCache(0);

        INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs, outputName).get(outputName),
                testName + " settle after override");
        // mlxExact: a decline must not pass silently -- the row has to have actually been
        // compiled and executed by MLX, not merely admitted somewhere else in the JVM.
        String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(MLX),
                testName + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
        return actual;
    }

    /** Every element compared by its RAW bits, the sign of a zero included. A NaN matches any NaN, of any
     * payload and sign ({@link KernelCatalogComparison#storageWordsAgree}): a MAX / MIN value is VALUE_COMPUTE
     * (ADR-0154 Rule 1, 2026-11-28). A NaN never matches a number, so a fold that loses the NaN still fails.
     * FLOAT and DOUBLE are read in their own width; HALF / BFLOAT16 are widened to DOUBLE (exact, and the
     * same widening on both sides, so two distinct narrow encodings stay distinct). */
    private static void assertBitExact(String testName, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
        long[] e = rawBits(expected);
        long[] a = rawBits(actual);
        DataType wordType = expected.dataType() == DataType.FLOAT ? DataType.FLOAT : DataType.DOUBLE;
        for (int i = 0; i < e.length; i++) {
            if (!KernelCatalogComparison.storageWordsAgree(wordType, e[i], a[i])) {
                fail(String.format("%s element %d: expected bits=0x%x actual bits=0x%x (dtype=%s)", testName, i,
                        e[i], a[i], expected.dataType()));
            }
        }
    }

    /** The raw bits of every element, in C order. */
    private static long[] rawBits(INDArray array) {
        DataType dtype = array.dataType();
        INDArray flat = (dtype == DataType.FLOAT || dtype == DataType.DOUBLE ? array : array.castTo(DataType.DOUBLE))
                .reshape(-1);
        long[] bits = new long[(int) flat.length()];
        for (int i = 0; i < bits.length; i++) {
            bits[i] = dtype == DataType.FLOAT
                    ? Float.floatToRawIntBits(flat.getFloat(i)) & 0xffffffffL
                    : Double.doubleToRawLongBits(flat.getDouble(i));
        }
        return bits;
    }

    // ── 1. Whole-array reduce_sum / reduce_prod, chunked vs trivial ─────────────────────────────

    private static SDVariable reduceAllOutputVariable(SameDiff sd, SDVariable x, String monoid) {
        switch (monoid) {
            case "sum": return new Sum(sd, x, false, new long[]{0}).outputVariable();
            case "prod": return new Prod(sd, x, false, new long[]{0}).outputVariable();
            case "max": return new Max(sd, x, false, new long[]{0}).outputVariable();
            case "min": return new Min(sd, x, false, new long[]{0}).outputVariable();
            case "argmax": return sd.argmax(x, false, 0);
            case "argmin": return sd.argmin(x, false, 0);
            default: throw new IllegalArgumentException("unhandled monoid " + monoid);
        }
    }

    private static void checkWholeArrayFold(DataType dtype, String monoid, long count) {
        String testName = MLX + " whole-array " + monoid + " " + dtype + " count=" + count;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");

        Nd4j.getRandom().setSeed(count * 7 + (monoid.equals("sum") ? 1 : 2));
        // prod of 2048 random [0,1) values underflows to 0 in every float width; keep terms near
        // 1 so the running product stays representable and actually exercises every partial.
        INDArray xValue = monoid.equals("prod")
                ? Nd4j.rand(DataType.DOUBLE, count).muli(0.002).addi(0.999).castTo(dtype)
                : Nd4j.rand(DataType.DOUBLE, count).subi(0.5).castTo(dtype);

        SameDiff eagerSd = SameDiff.create();
        reduceAllOutputVariable(eagerSd, eagerSd.placeHolder("x", dtype, count), monoid).rename("out");
        eagerSd.setOutputs("out");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", xValue);
        INDArray expected = runEagerSingle(eagerSd, inputs, "out");
        eagerSd.close();

        SameDiff sd = SameDiff.create();
        reduceAllOutputVariable(sd, sd.placeHolder("x", dtype, count), monoid).rename("out");
        sd.setOutputs("out");
        INDArray actual = runMlxPinnedSingle(testName, sd, inputs, "out");
        assertBitExact(testName, expected, actual);
        sd.close();
    }

    @Test
    void mlxWholeArrayReduceSumAndProdMatchNativeChunkedAndTrivialOrder() {
        for (DataType dtype : FLOATING_DTYPES) {
            for (String monoid : new String[]{"sum", "prod"}) {
                checkWholeArrayFold(dtype, monoid, CHUNKED_COUNT);
                checkWholeArrayFold(dtype, monoid, UNCHUNKED_COUNT);
            }
        }
    }

    // ── 1b. Whole-array reduce_max / reduce_min / large folds in host chunks (INC-831c) ─────────

    /** One whole-array reduction of {@code xValue}, native eager vs pinned to MLX, bit-exact. */
    private static void checkWholeArrayValues(String testName, DataType dtype, String monoid, long count,
                                              INDArray xValue) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", xValue);
        INDArray expected;
        try (SameDiff eagerSd = SameDiff.create()) {
            reduceAllOutputVariable(eagerSd, eagerSd.placeHolder("x", dtype, count), monoid).rename("out");
            eagerSd.setOutputs("out");
            expected = runEagerSingle(eagerSd, inputs, "out");
        }
        try (SameDiff sd = SameDiff.create()) {
            reduceAllOutputVariable(sd, sd.placeHolder("x", dtype, count), monoid).rename("out");
            sd.setOutputs("out");
            INDArray actual = runMlxPinnedSingle(testName, sd, inputs, "out");
            assertBitExact(testName, expected, actual);
        }
    }

    /** Values whose MAX / MIN is a signed-zero tie split across native's threadRange chunks: every
     * other value lies strictly on the losing side of zero, a -0.0 sits in the first chunk and a +0.0
     * in the last, so only the fold's tie rule (the earlier position keeps a tie, in every chunk and
     * in the merge of the chunk partials) decides the sign the result carries. {@code nanAt >= 0}
     * also plants a NaN there. */
    private static INDArray signedZeroTieValues(DataType dtype, String monoid, long count, long nanAt) {
        Nd4j.getRandom().setSeed(count * 13 + (monoid.equals("max") ? 5 : 6) + (nanAt >= 0 ? 7 : 0));
        INDArray magnitudes = Nd4j.rand(DataType.DOUBLE, count).addi(0.25);
        INDArray values = monoid.equals("max") ? magnitudes.negi() : magnitudes;
        values.putScalar(count / 7, -0.0);
        values.putScalar(count - 3, 0.0);
        if (nanAt >= 0) values.putScalar(nanAt, Double.NaN);
        return values.castTo(dtype);
    }

    @Test
    void mlxWholeArrayReduceMaxAndMinKeepTheFirstSignedZeroAcrossChunks() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : FLOATING_DTYPES) {
            for (String monoid : new String[]{"max", "min"}) {
                for (long count : new long[]{UNCHUNKED_COUNT, CHUNKED_COUNT, REMAINDER_CHUNKED_COUNT}) {
                    String testName = MLX + " whole-array " + monoid + " signed-zero tie " + dtype + " count=" + count;
                    checkWholeArrayValues(testName, dtype, monoid, count,
                            signedZeroTieValues(dtype, monoid, count, -1));
                }
            }
        }
    }

    @Test
    void mlxWholeArrayReduceMaxAndMinWithALateNaNMatchNative() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : FLOATING_DTYPES) {
            for (String monoid : new String[]{"max", "min"}) {
                for (long count : new long[]{CHUNKED_COUNT, REMAINDER_CHUNKED_COUNT}) {
                    String testName = MLX + " whole-array " + monoid + " late NaN " + dtype + " count=" + count;
                    checkWholeArrayValues(testName, dtype, monoid, count,
                            signedZeroTieValues(dtype, monoid, count, count - count / 5));
                }
            }
        }
    }

    /** Random values with two distinct quiet-NaN payloads planted: {@code firstNan} at {@code firstAt}
     * and {@code laterNan} at {@code count - 2}. */
    private static INDArray nanPayloadValues(DataType dtype, long count, long firstAt, long seed) {
        Nd4j.getRandom().setSeed(seed);
        double[] values = Nd4j.rand(DataType.DOUBLE, count).subi(0.5).toDoubleVector();
        if (dtype == DataType.FLOAT) {
            float[] narrow = new float[values.length];
            for (int i = 0; i < values.length; i++) narrow[i] = (float) values[i];
            narrow[(int) firstAt] = Float.intBitsToFloat(FIRST_NAN_FLOAT_BITS);
            narrow[(int) count - 2] = Float.intBitsToFloat(LATER_NAN_FLOAT_BITS);
            return Nd4j.createFromArray(narrow);
        }
        values[(int) firstAt] = Double.longBitsToDouble(FIRST_NAN_DOUBLE_BITS);
        values[(int) count - 2] = Double.longBitsToDouble(LATER_NAN_DOUBLE_BITS);
        return Nd4j.createFromArray(values);
    }

    /** A negative quiet NaN with payload 0x123, and a positive one with payload 0x456. */
    private static final int FIRST_NAN_FLOAT_BITS = 0xffc00123;
    private static final int LATER_NAN_FLOAT_BITS = 0x7fc00456;
    private static final long FIRST_NAN_DOUBLE_BITS = 0xfff8000000000123L;
    private static final long LATER_NAN_DOUBLE_BITS = 0x7ff8000000000456L;

    /** reduce_max / reduce_min return a NaN (FLOAT, DOUBLE) whatever threadRange chunk the first NaN sits in
     * and whatever NaN follows. Which NaN is free: a MAX / MIN value is VALUE_COMPUTE (ADR-0154 Rule 1,
     * 2026-11-28, superseding INC-513f's value-family exact-bits clause). Native eager is checked against
     * the rule itself (a native that loses the NaN is a violation in native, never mirrored), then MLX
     * against native under {@link #assertBitExact}. */
    @Test
    void mlxWholeArrayReduceMaxAndMinKeepTheFirstNaNPayloadAcrossChunks() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            long firstBits = dtype == DataType.FLOAT ? FIRST_NAN_FLOAT_BITS & 0xffffffffL : FIRST_NAN_DOUBLE_BITS;
            for (String monoid : new String[]{"max", "min"}) {
                for (long count : new long[]{UNCHUNKED_COUNT, CHUNKED_COUNT, REMAINDER_CHUNKED_COUNT}) {
                    // The first NaN in the first chunk, then in a later chunk than the first.
                    for (long firstAt : new long[]{count / 7, count / 2 + 1}) {
                        String testName = MLX + " whole-array " + monoid + " first NaN payload " + dtype + " count="
                                + count + " firstAt=" + firstAt;
                        INDArray xValue = nanPayloadValues(dtype, count, firstAt, count * 31 + firstAt);
                        Map<String, INDArray> inputs = new LinkedHashMap<>();
                        inputs.put("x", xValue);
                        INDArray expected;
                        try (SameDiff eagerSd = SameDiff.create()) {
                            reduceAllOutputVariable(eagerSd, eagerSd.placeHolder("x", dtype, count), monoid)
                                    .rename("out");
                            eagerSd.setOutputs("out");
                            expected = runEagerSingle(eagerSd, inputs, "out");
                        }
                        assertTrue(KernelCatalogComparison.storageWordsAgree(dtype, firstBits, rawBits(expected)[0]),
                                testName + ": native eager must return a NaN, got 0x"
                                        + Long.toHexString(rawBits(expected)[0]));
                        checkWholeArrayValues(testName, dtype, monoid, count, xValue);
                    }
                }
            }
        }
    }

    // ── 1c. Whole-array ARGMAX / ARGMIN in host chunks: an order-free pick (ADR-0182) ─────────────

    /** Values whose ARGMAX / ARGMIN only the pick's tie and NaN rules decide across native's threadRange chunks. Every
     * value lies strictly on the losing side of the extreme, which sits at {@code count / 7} (the first chunk) and again
     * at {@code count - 3} (the last): 0.5 twice, or -0.0 then +0.0 ({@code signedZero}; the two compare equal). With
     * {@code nanAt >= 0} a NaN sits there and another at {@code count - 2}. */
    private static INDArray indexPickValues(DataType dtype, String monoid, long count, boolean signedZero, long nanAt) {
        Nd4j.getRandom().setSeed(count * 17 + (monoid.equals("argmax") ? 3 : 4) + (signedZero ? 5 : 0)
                + (nanAt >= 0 ? 9 : 0));
        double extreme = signedZero ? 0.0 : 0.5;
        INDArray magnitudes = Nd4j.rand(DataType.DOUBLE, count).addi(0.25);
        INDArray values = monoid.equals("argmax") ? magnitudes.negi().addi(extreme) : magnitudes.addi(extreme);
        values.putScalar(count / 7, signedZero ? -0.0 : extreme);
        values.putScalar(count - 3, extreme);
        if (nanAt >= 0) {
            values.putScalar(nanAt, Double.NaN);
            values.putScalar(count - 2, Double.NaN);
        }
        return values.castTo(dtype);
    }

    /** One whole-array ARGMAX / ARGMIN of {@code xValue}: native eager must pick {@code position} (ADR-0182: the first
     * NaN, then the strictly greater -- smaller -- value, then the lowest index, in every fold order), and the row pinned
     * to MLX must return that same position. */
    private static void checkIndexPick(String testName, DataType dtype, String monoid, long count, INDArray xValue,
                                       long position) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", xValue);
        INDArray expected;
        try (SameDiff eagerSd = SameDiff.create()) {
            reduceAllOutputVariable(eagerSd, eagerSd.placeHolder("x", dtype, count), monoid).rename("out");
            eagerSd.setOutputs("out");
            expected = runEagerSingle(eagerSd, inputs, "out");
        }
        assertEquals(position, expected.getLong(0), testName + ": native eager's pick");
        try (SameDiff sd = SameDiff.create()) {
            reduceAllOutputVariable(sd, sd.placeHolder("x", dtype, count), monoid).rename("out");
            sd.setOutputs("out");
            INDArray actual = runMlxPinnedSingle(testName, sd, inputs, "out");
            assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
            assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
            assertEquals(position, actual.getLong(0), testName + ": MLX's pick");
        }
    }

    @Test
    void mlxWholeArrayArgMaxAndArgMinKeepTheLowestTieAndTheFirstNaNAcrossChunks() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : FLOATING_DTYPES) {
            for (String monoid : new String[]{"argmax", "argmin"}) {
                for (long count : new long[]{UNCHUNKED_COUNT, CHUNKED_COUNT, REMAINDER_CHUNKED_COUNT, MILLION_COUNT}) {
                    String base = MLX + " whole-array " + monoid + " " + dtype + " count=" + count;
                    checkIndexPick(base + " tie", dtype, monoid, count,
                            indexPickValues(dtype, monoid, count, false, -1), count / 7);
                    checkIndexPick(base + " signed-zero tie", dtype, monoid, count,
                            indexPickValues(dtype, monoid, count, true, -1), count / 7);
                    // The first NaN sits after the first extreme (count / 7), in a different chunk from it for every
                    // chunk count of two or more: NaN-first, so its position wins over the earlier extreme.
                    long firstNaN = count - count / 5;
                    checkIndexPick(base + " first NaN", dtype, monoid, count,
                            indexPickValues(dtype, monoid, count, false, firstNaN), firstNaN);
                }
            }
        }
    }

    @Test
    void mlxWholeArrayFoldOfAMillionElementsMatchesNative() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (String monoid : new String[]{"sum", "max", "min"}) {
                String testName = MLX + " whole-array " + monoid + " " + dtype + " count=" + MILLION_COUNT;
                Nd4j.getRandom().setSeed(MILLION_COUNT + monoid.hashCode());
                INDArray xValue = Nd4j.rand(DataType.DOUBLE, MILLION_COUNT).subi(0.5).castTo(dtype);
                checkWholeArrayValues(testName, dtype, monoid, MILLION_COUNT, xValue);
            }
        }
    }

    // ── 2. Partial-axis reduce_sum (trivial order) ──────────────────────────────────────────────

    @Test
    void mlxPartialAxisReduceSumMatchesNativeTrivialOrder() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " not built into this binary/host");
        for (DataType dtype : FLOATING_DTYPES) {
            String testName = MLX + " partial-axis reduce_sum " + dtype;
            long[] shape = {7, 33};
            Nd4j.getRandom().setSeed(4242);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", Nd4j.rand(DataType.DOUBLE, shape).subi(0.5).castTo(dtype));

            SameDiff eagerSd = SameDiff.create();
            eagerSd.placeHolder("x", dtype, shape).sum(1).rename("out");
            eagerSd.setOutputs("out");
            INDArray expected = runEagerSingle(eagerSd, inputs, "out");
            eagerSd.close();

            SameDiff sd = SameDiff.create();
            sd.placeHolder("x", dtype, shape).sum(1).rename("out");
            sd.setOutputs("out");
            INDArray actual = runMlxPinnedSingle(testName, sd, inputs, "out");
            assertBitExact(testName, expected, actual);
            sd.close();
        }
    }

    // ── 3. rms_norm / l2_normalize / skip_rms_norm row-block order, several row lengths ────────

    private enum NormCase { RMS_NORM, L2_NORMALIZE, SKIP_RMS_NORM }

    private static SameDiff normGraph(NormCase c, long rowLength) {
        SameDiff sd = SameDiff.create();
        long[] shape = {1, rowLength};
        switch (c) {
            case RMS_NORM: {
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, shape);
                sd.nn().rmsNorm(x, 1e-5).rename("out");
                break;
            }
            case L2_NORMALIZE: {
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, shape);
                sd.nn().l2Normalize(x, 1e-12).rename("out");
                break;
            }
            case SKIP_RMS_NORM: {
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, shape);
                SDVariable skip = sd.placeHolder("skip", DataType.DOUBLE, shape);
                SDVariable gamma = sd.placeHolder("gamma", DataType.DOUBLE, rowLength);
                sd.nn().skipRmsNorm(x, skip, gamma, 1e-5).rename("out");
                break;
            }
            default:
                throw new IllegalArgumentException("unhandled case " + c);
        }
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> normInputsFor(NormCase c, long rowLength, long seed) {
        Nd4j.getRandom().setSeed(seed);
        long[] shape = {1, rowLength};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.rand(DataType.DOUBLE, shape).subi(0.5));
        if (c == NormCase.SKIP_RMS_NORM) {
            inputs.put("skip", Nd4j.rand(DataType.DOUBLE, shape).subi(0.5));
            inputs.put("gamma", Nd4j.rand(DataType.DOUBLE, rowLength).addi(0.5));
        }
        return inputs;
    }

    private static Map<String, INDArray> castInputs(Map<String, INDArray> doubleInputs, DataType dtype) {
        Map<String, INDArray> cast = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : doubleInputs.entrySet()) cast.put(e.getKey(), e.getValue().castTo(dtype));
        return cast;
    }

    private static void checkNormRowLength(NormCase c, DataType dtype, long rowLength) {
        String testName = MLX + " " + c + " " + dtype + " rowLength=" + rowLength;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");

        Map<String, INDArray> doubleInputs = normInputsFor(c, rowLength, rowLength * 97 + 3);
        Map<String, INDArray> inputs = castInputs(doubleInputs, dtype);
        checkNormInputs(testName, c, rowLength, inputs);
    }

    /** The eager-native-vs-MLX comparison of one norm graph over the given (already dtype-cast)
     * inputs, bit-exact. */
    private static void checkNormInputs(String testName, NormCase c, long rowLength, Map<String, INDArray> inputs) {
        SameDiff eagerSd = normGraph(c, rowLength);
        INDArray expected = runEagerSingle(eagerSd, castToGraphTypes(eagerSd, inputs), "out");
        eagerSd.close();

        SameDiff sd = normGraph(c, rowLength);
        INDArray actual = runMlxPinnedSingle(testName, sd, castToGraphTypes(sd, inputs), "out");
        assertBitExact(testName, expected, actual);
        sd.close();
    }

    /** normGraph's placeholders are declared DOUBLE regardless of the dtype under test (so the
     * SAME graph shape works for every dtype without rebuilding per-type variants); the actual
     * dtype under test is applied to the INPUT ARRAYS, cast to match each placeholder here. */
    private static Map<String, INDArray> castToGraphTypes(SameDiff sd, Map<String, INDArray> inputs) {
        Map<String, INDArray> cast = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : inputs.entrySet()) {
            DataType target = sd.getVariable(e.getKey()).dataType();
            cast.put(e.getKey(), e.getValue().castTo(target));
        }
        return cast;
    }

    @Test
    void mlxNormRowBlockOrderMatchesNativeAcrossRowLengths() {
        long[] rowLengths = {1, 31, 255, 256, 257, 1000};
        for (NormCase c : NormCase.values()) {
            for (DataType dtype : FLOATING_DTYPES) {
                for (long rowLength : rowLengths) {
                    checkNormRowLength(c, dtype, rowLength);
                }
            }
        }
    }

    /**
     * A row that is not a power of two is presented by MLX at the next power of two (TensorOp::PAD,
     * KernelTemplates.h admitGeometry/runPasses), its padded positions masked to the identity: the
     * identity-padded halving tree is native rowBlockFold's association over a short row (every one
     * of its 256 partials starts at the identity). Rows on both sides of 32 (one lane group), 256
     * (all lanes) and 1024 (a padded width above the lane count).
     */
    @Test
    void mlxRmsNormNonPowerOfTwoRowsMatchNativeBitExact() {
        long[] rowLengths = {6, 31, 33, 1000};
        for (DataType dtype : FLOATING_DTYPES) {
            for (long rowLength : rowLengths) {
                checkNormRowLength(NormCase.RMS_NORM, dtype, rowLength);
            }
        }
    }

    /**
     * An all -0.0 row, padded by MLX to the next power of two. Every square is +0.0, so the sum of
     * squares is +0.0 and the output keeps each input's -0.0 sign; the comparison is by raw bits
     * (assertBitExact), so a result that lost or flipped a zero sign fails. Asserts the input
     * really carries the sign bit first.
     */
    @Test
    void mlxRmsNormSignedZeroRowMatchesNativeBits() {
        long[] rowLengths = {6, 31, 33, 1000};
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (long rowLength : rowLengths) {
                String testName = MLX + " RMS_NORM signed-zero " + dtype + " rowLength=" + rowLength;
                assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");

                INDArray x = Nd4j.create(DataType.DOUBLE, 1, rowLength).assign(-0.0).castTo(dtype);
                for (long i = 0; i < rowLength; i++) {
                    assertTrue(Double.doubleToRawLongBits(x.getDouble(i)) < 0,
                            testName + ": input element " + i + " lost its sign bit");
                }
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", x);
                checkNormInputs(testName, NormCase.RMS_NORM, rowLength, inputs);
            }
        }
    }

    // ── 4. mean_sqerr_loss, MEAN_BY_WEIGHT, whole count above the chunk threshold ───────────────

    private static SameDiff lossGraph(long count) {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.placeHolder("predictions", DataType.DOUBLE, count);
        SDVariable labels = sd.placeHolder("labels", DataType.DOUBLE, count);
        SDVariable weights = sd.placeHolder("weights", DataType.DOUBLE, count);
        new MeanSquaredErrorLoss(sd, LossReduce.MEAN_BY_WEIGHT, predictions, weights, labels).outputVariable()
                .rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static void checkMeanSqErrLoss(DataType dtype, long count) {
        String testName = MLX + " mean_sqerr_loss MEAN_BY_WEIGHT " + dtype + " count=" + count;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");

        Nd4j.getRandom().setSeed(count + 11);
        Map<String, INDArray> doubleInputs = new LinkedHashMap<>();
        doubleInputs.put("predictions", Nd4j.rand(DataType.DOUBLE, count).subi(0.5));
        doubleInputs.put("labels", Nd4j.rand(DataType.DOUBLE, count).subi(0.5));
        doubleInputs.put("weights", Nd4j.rand(DataType.DOUBLE, count).addi(0.5));
        Map<String, INDArray> inputs = castInputs(doubleInputs, dtype);

        SameDiff eagerSd = lossGraph(count);
        INDArray expected = runEagerSingle(eagerSd, castToGraphTypes(eagerSd, inputs), "out");
        eagerSd.close();

        SameDiff sd = lossGraph(count);
        INDArray actual = runMlxPinnedSingle(testName, sd, castToGraphTypes(sd, inputs), "out");
        assertBitExact(testName, expected, actual);
        sd.close();
    }

    @Test
    void mlxMeanSqErrLossMeanByWeightMatchesNativeChunkedOrder() {
        for (DataType dtype : FLOATING_DTYPES) {
            checkMeanSqErrLoss(dtype, CHUNKED_COUNT);
        }
    }

    /**
     * Counts that are not a power of two, on both sides of the chunk threshold: 1500 and 2047
     * resolve one thread (trivial order), 3000 resolves two (loss_stage::orderOf now reads
     * nativeCpuLossOrder for a HOST_CHUNKS lane). MLX presents each at the next power of two
     * (1500 -> 2048, 3000 -> 4096) and masks the padding, so a chunked, non-power-of-two loss row
     * is admitted and bit-exact, not declined.
     */
    @Test
    void mlxMeanSqErrLossMeanByWeightNonPowerOfTwoCountsMatchNative() {
        for (long count : new long[]{1500L, UNCHUNKED_COUNT}) {
            checkMeanSqErrLoss(DataType.DOUBLE, count);
        }
        for (DataType dtype : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            checkMeanSqErrLoss(dtype, 3000L);
        }
    }

    // ── 5. A MAP gradient-sum row (add_bp's broadcast-scalar gradY) reaching hostMapOrder ───────

    private static SameDiff addBpGradYGraph(long count) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, count);
        SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 1);
        SDVariable eps = sd.placeHolder("eps", DataType.DOUBLE, count);
        new AddBpOp(sd, x, y, eps).outputVariables()[1].rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static void checkAddBpGradY(DataType dtype, long count) {
        String testName = MLX + " add_bp gradY (MAP gradient-sum) " + dtype + " count=" + count;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");

        Nd4j.getRandom().setSeed(count + 23);
        Map<String, INDArray> doubleInputs = new LinkedHashMap<>();
        doubleInputs.put("x", Nd4j.rand(DataType.DOUBLE, count).subi(0.5));
        doubleInputs.put("y", Nd4j.rand(DataType.DOUBLE, 1).subi(0.5));
        doubleInputs.put("eps", Nd4j.rand(DataType.DOUBLE, count).subi(0.5));
        Map<String, INDArray> inputs = castInputs(doubleInputs, dtype);

        SameDiff eagerSd = addBpGradYGraph(count);
        INDArray expected = runEagerSingle(eagerSd, castToGraphTypes(eagerSd, inputs), "out");
        eagerSd.close();

        SameDiff sd = addBpGradYGraph(count);
        INDArray actual = runMlxPinnedSingle(testName, sd, castToGraphTypes(sd, inputs), "out");
        assertBitExact(testName, expected, actual);
        sd.close();
    }

    @Test
    void mlxAddBpGradYMapGradientSumMatchesNativeHostMapOrder() {
        for (DataType dtype : FLOATING_DTYPES) {
            checkAddBpGradY(dtype, CHUNKED_COUNT);
        }
    }

    @Test
    void mlxAddBpGradYMapGradientSumMatchesNativeTrivialOrder() {
        for (DataType dtype : FLOATING_DTYPES) {
            checkAddBpGradY(dtype, UNCHUNKED_COUNT);
        }
    }

    // ── 6. Position-carrier folds across the host-chunk floor (ADR-0141 "admission == build") ──────
    //
    // FirstIndex / LastIndex (indexreduce, matchPositionProgram in kernelspec/impl/ReduceContract.cpp) and
    // CountNonZero / CountZero / MatchCondition (reduce_long, reduceProgramOf in the same file) fold an INT64
    // position carrier (ReducePass::needsReducePosition). MLX EMITs REDUCE, but declares
    // kExpandsOrderedReduce (MlxKernelExprLane.cpp), so the dispatcher's ReduceOrder makes it EXPAND the fold
    // whenever that order is non-trivial (KernelTemplates.h reduceExpands). For these rows the order is
    // non-trivial only for a whole-array reduction of a rank-1 input (nativeCpuReduceOrder: every axis reduced;
    // MLX's expanded geometry reduces the last axis only) with
    // samediff::ThreadsHelper::numberOfThreads(min(64, env_maxThreads), count) > 1, i.e. count >= 2048
    // (Threads.cpp numberOfThreads: max(1, count / 1024)) on a host with 2+ threads.
    //
    // An expanded fold of a position carrier reads each chunk's positions through TensorOp::POSITIONS
    // (KernelTemplates.h foldStep -> Emitter::positions), which MLX REJECTs (presentsWholeTensors,
    // MlxKernelExprLane.cpp). admitPasses' needsReducePosition branch now requires POSITIONS when the fold
    // is expanded; before that the row was ADMITTED and emission threw "mlx has no statement for POSITIONS".
    //
    // Contract asserted per (row, dtype):
    //   CONTROL_BELOW_FLOOR (2047, trivial order, EMIT route): MLX admits the pinned segment, compiles and
    //     executes it, and its result equals the independently computed reference (exact integers).
    //   AT_CHUNK_FLOOR (2048, chunked order): the pin is declined AT ADMISSION with a reason naming POSITIONS
    //     (BackendPlanManager.setSegmentBackendOverride throws IllegalStateException carrying the lane's own
    //     rejection, NativeDynamicShapePlan.cpp setSegmentBackendOverride), AUTO resolution and every later
    //     execution of the plan never throw, the segment is not compiled by MLX, and every result equals the
    //     reference. The control is generated first for each (row, dtype), so by the time the chunked case runs
    //     a cached ADMIT for the same extent-blind emission-probe key already exists (EmissionProbe.h ProbeKey
    //     excludes exact extents): the decline must not depend on the probe.
    //
    // No new native accessor: the verdict is read through the same pin the sibling tests above already use.
    // Caveat: the pin's failure text is formatted into a 512-byte DSP_THROW buffer (DspDiagnostics.h), so a
    // very long preamble could truncate the reason; the lane's reason is expected well inside that bound.

    enum PositionRow {
        FIRST_INDEX, LAST_INDEX, COUNT_NON_ZERO, COUNT_ZERO, MATCH_CONDITION
    }

    enum FoldSize {
        /** One element below the first chunked count: trivial order, EMIT route, admitted. */
        CONTROL_BELOW_FLOOR(UNCHUNKED_COUNT),
        /** The first chunked count: numberOfThreads resolves 2 on any host with 2+ threads. */
        AT_CHUNK_FLOOR(CHUNKED_COUNT);

        final long count;

        FoldSize(long count) {
            this.count = count;
        }
    }

    /** Every input dtype the five rows declare for MLX (census-b69: F32 F16 BF16 F64 I32 I64 I8 BOOL I16 U8 U16
     * U32 U64, 13/13 per row): the four floating, the eight integer and BOOL. */
    private static final DataType[] POSITION_ROW_DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64,
            DataType.BOOL};

    static Stream<Arguments> positionRowCases() {
        List<Arguments> cases = new ArrayList<>();
        for (PositionRow row : PositionRow.values()) {
            for (DataType dtype : POSITION_ROW_DTYPES) {
                // FoldSize.values() order: the control first, then the chunked case.
                for (FoldSize size : FoldSize.values()) {
                    cases.add(Arguments.of(row, dtype, size));
                }
            }
        }
        return cases.stream();
    }

    /** Values every dtype in {@link #POSITION_ROW_DTYPES} holds exactly. Signed types get negatives (so ">0"
     * differs from "!=0"), floating types also -0.0 (zero for CountZero, not positive, not nonzero); unsigned
     * and BOOL get non-negative values only. The first positive is planted at count / 3 (everything before it
     * is non-positive) and the last at count - 1 - count / 7 (everything after it is non-positive), so FIRST and
     * LAST resolve to two distinct, known positions with many ties between them. */
    private static double[] positionRowValues(DataType dtype, long count, long seed) {
        final double[] domain;
        switch (dtype) {
            case BOOL:
                domain = new double[] {0.0, 1.0};
                break;
            case UBYTE:
            case UINT16:
            case UINT32:
            case UINT64:
                domain = new double[] {0.0, 1.0, 2.0};
                break;
            case FLOAT:
            case DOUBLE:
            case HALF:
            case BFLOAT16:
                domain = new double[] {-2.0, -1.0, -0.0, 0.0, 1.0, 2.0};
                break;
            case BYTE:
            case SHORT:
            case INT:
            case LONG:
                domain = new double[] {-2.0, -1.0, 0.0, 1.0, 2.0};
                break;
            default:
                throw new IllegalArgumentException("no value domain for " + dtype);
        }
        int n = Math.toIntExact(count);
        double[] values = new double[n];
        Random random = new Random(seed);
        for (int i = 0; i < n; i++) values[i] = domain[random.nextInt(domain.length)];
        int firstPlant = n / 3;
        int lastPlant = n - 1 - n / 7;
        for (int i = 0; i < firstPlant; i++) if (values[i] > 0.0) values[i] = 0.0;
        for (int i = lastPlant + 1; i < n; i++) if (values[i] > 0.0) values[i] = 0.0;
        values[firstPlant] = 1.0;
        values[lastPlant] = 1.0;
        return values;
    }

    /** The row's result computed here, straight from the values, by none of the code under test. */
    private static long positionRowReference(PositionRow row, double[] values) {
        long result = row == PositionRow.FIRST_INDEX || row == PositionRow.LAST_INDEX ? -1L : 0L;
        for (int i = 0; i < values.length; i++) {
            double v = values[i];
            switch (row) {
                case FIRST_INDEX:
                    if (v > 0.0) return i;
                    break;
                case LAST_INDEX:
                    if (v > 0.0) result = i;
                    break;
                case COUNT_NON_ZERO:
                    if (v != 0.0) result++;
                    break;
                case COUNT_ZERO:
                    if (v == 0.0) result++;
                    break;
                case MATCH_CONDITION:
                    if (v > 0.0) result++;
                    break;
                default:
                    throw new IllegalArgumentException("unhandled row " + row);
            }
        }
        return result;
    }

    /** One whole-array reduction of a rank-1 input; "positive" is greaterThan(0.0). */
    private static SameDiff positionRowGraph(PositionRow row, DataType dtype, long count) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, count);
        SDVariable out;
        switch (row) {
            case FIRST_INDEX:
                out = new FirstIndex(sd, x, Conditions.greaterThan(0.0), false, 0).outputVariable();
                break;
            case LAST_INDEX:
                out = new LastIndex(sd, x, Conditions.greaterThan(0.0), false, 0).outputVariable();
                break;
            case COUNT_NON_ZERO:
                out = new CountNonZero(sd, x, new long[] {0}, false).outputVariable();
                break;
            case COUNT_ZERO:
                out = new CountZero(sd, x, new long[] {0}, false).outputVariable();
                break;
            case MATCH_CONDITION:
                out = new MatchCondition(sd, x, Conditions.greaterThan(0.0), false, 0).outputVariable();
                break;
            default:
                throw new IllegalArgumentException("unhandled row " + row);
        }
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /** Both families produce a LONG scalar (BaseIndexAccumulation.validateDataTypes, BaseReduceLongOp
     * .validateDataTypes); compared as exact integers. */
    private static void assertExactCount(String context, long expected, INDArray actual) {
        assertEquals(DataType.LONG, actual.dataType(), context + ": output dtype");
        assertEquals(1L, actual.length(), context + ": output element count");
        assertEquals(expected, actual.getLong(0), context + ": value");
    }

    /** CONTROL_BELOW_FLOOR: the trivial-order EMIT route is admitted, compiled and executed by MLX. */
    private static void checkPositionRowAdmitted(String testName, PositionRow row, DataType dtype, long count,
                                                  Map<String, INDArray> inputs, long reference) {
        try (SameDiff sd = positionRowGraph(row, dtype, count)) {
            INDArray actual;
            try {
                actual = runMlxPinnedSingle(testName, sd, inputs, "out");
            } catch (IllegalStateException declined) {
                fail(testName + ": the control (trivial fold order, EMITted REDUCE) must be admitted by " + MLX
                        + ", but its central admission declined the pin: " + declined.getMessage());
                return;
            }
            assertExactCount(testName + " [" + MLX + " lane]", reference, actual);
        }
    }

    /** AT_CHUNK_FLOOR: declined at admission naming POSITIONS; nothing throws; the row runs natively. */
    private static void checkPositionRowDeclinedAtAdmission(String testName, PositionRow row, DataType dtype,
                                                             long count, Map<String, INDArray> inputs,
                                                             long reference) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = positionRowGraph(row, dtype, count)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // (ii) ordinary AUTO resolution must never admit a segment to MLX and then throw.
            INDArray warm;
            try {
                warm = sd.output(inputs, "out").get("out").dup();
            } catch (RuntimeException autoFailure) {
                fail(testName + ": AUTO execution must never throw for a position-carrier fold "
                        + "(admit-then-throw violates ADR-0141 admission == build): " + autoFailure);
                return;
            }
            assertExactCount(testName + " [AUTO warm-up]", reference, warm);

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
            assertTrue(handle.numSegments() >= 1, testName + ": the compiled plan has no segment to pin");

            // (iii) the lane's admission verdict, read through the pin: a decline throws the lane's own reason.
            String verdict = null;
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, MLX);
            } catch (IllegalStateException declined) {
                verdict = declined.getMessage();
            }
            if (verdict == null) {
                String emission;
                try {
                    handle.invalidateSegmentCache(0);
                    DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(inputs, "out").get("out"), testName + " settle after override");
                    emission = "emission completed without throwing";
                } catch (RuntimeException | AssertionError emissionFailure) {
                    emission = String.valueOf(emissionFailure.getMessage());
                }
                fail(testName + ": " + MLX + " admitted a chunked (count=" + count + ") position-carrier fold "
                        + "although it REJECTs POSITIONS, which every expanded fold of a position carrier "
                        + "applies; it must be declined at admission. Emission then: " + emission);
                return;
            }
            assertTrue(verdict.contains("POSITIONS"),
                    testName + ": the admission decline must name POSITIONS, was: " + verdict);
            assertTrue(verdict.contains(MLX),
                    testName + ": the admission decline must name the pinned backend " + MLX + ", was: " + verdict);

            // The declined pin leaves the plan under AUTO: the row runs natively, through the plan's warm-up,
            // freeze and replay, with no exception and the reference value on every call.
            for (int call = 0; call < 4; call++) {
                INDArray again;
                try {
                    again = sd.output(inputs, "out").get("out").dup();
                } catch (RuntimeException failure) {
                    fail(testName + ": execution " + call + " after the declined pin threw: " + failure);
                    return;
                }
                assertExactCount(testName + " [AUTO after declined pin, call " + call + "]", reference, again);
            }
            String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled == null || !compiled.contains(MLX),
                    testName + ": segment 0 was declined by " + MLX + " but reports compiled by " + compiled);
        }
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("positionRowCases")
    void mlxPositionRowsAcrossHostChunkFloor(PositionRow row, DataType dtype, FoldSize size) {
        String testName = MLX + " " + row + " " + dtype + " " + size + " count=" + size.count;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " not built into this binary/host");
        if (size == FoldSize.AT_CHUNK_FLOOR) {
            // numberOfThreads(min(64, env_maxThreads), count) must resolve 2+ for the order to be chunked.
            assumeTrue(Nd4j.getEnvironment().maxThreads() >= 2,
                    testName + ": this host runs one thread, so " + size.count + " elements fold in trivial order");
        }

        double[] values = positionRowValues(dtype, size.count, size.count * 31L + row.ordinal());
        long reference = positionRowReference(row, values);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(values).castTo(dtype));

        INDArray eager;
        try (SameDiff eagerSd = positionRowGraph(row, dtype, size.count)) {
            eager = runEagerSingle(eagerSd, inputs, "out");
        }
        assertExactCount(testName + " [native eager vs independent reference]", reference, eager);

        if (size == FoldSize.CONTROL_BELOW_FLOOR) {
            checkPositionRowAdmitted(testName, row, dtype, size.count, inputs, reference);
        } else {
            checkPositionRowDeclinedAtAdmission(testName, row, dtype, size.count, inputs, reference);
        }
    }
}
