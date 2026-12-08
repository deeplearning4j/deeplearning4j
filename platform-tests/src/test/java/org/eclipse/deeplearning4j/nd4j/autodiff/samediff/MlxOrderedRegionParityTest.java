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
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.function.BiFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The MLX lane's ordered region ({@code MlxKernelRegion.h}): floating SUM/PROD folds, the prefix scans built
 * on them and the BOUNDED_LOOP programs run with native's association -- round-to-nearest sequential adds in
 * index order -- on every MLX device class, so the lane IMPLEMENTS them instead of supplying them to a native
 * region.
 *
 * <p>A serial region picks its realization from the stream's device and the extent alone, never from an
 * admission decision: an extent up to the unroll bound (16) is one MLX node per step on any device; a longer
 * extent on MLX's CPU backend is the sequential cumulative primitive; a longer extent on a GPU stream (Metal,
 * MLX's CUDA backend) is a custom kernel with one thread per slice whose statements are printed from the
 * central ExprGraph. The extents below straddle that bound, so the same case reaches the unrolled form and the
 * long-extent form of the device the process runs on.
 *
 * <p>Every comparison is against helpers-off native eager, bit for bit (NaN canonical), and the order-sensitive
 * cases are also compared with a sequential reference computed in Java at the dtype's own width, so the claim
 * "native association" is checked against arithmetic that does not come from either library. Transcendental
 * and composed rows (softmax, rms_norm, sin, cos, lgamma, igamma, igammac) go through the one declared-bound
 * comparison ({@link KernelCatalogComparison#assertWithinDeclaredEngineBound}); a row with no declared share
 * is held to zero ULP.
 *
 * <p>A bounded loop is a region of its own on EVERY device class, built by the same {@code boundedLoop} with the
 * same admission predicate: up to the unroll bound one copy of the body per round; beyond it, on MLX's CPU backend,
 * stages of that many rounds whose end the host realizes (so the graph holds one stage whatever the cap) with an
 * early exit as soon as no element is active, and on a GPU stream one device kernel. The class is the one device
 * authority {@code mlxregion::processDeviceIsHost()}; the table, the stream selection and the emission all read it.
 *
 * <p>What runs where:
 * <ul>
 *   <li>Any host whose MLX lane is available, including nd4j-native on Linux with MLX's CPU backend: the table
 *       assertions, every fold, scan, signed-zero, non-finite, chunked and norm case (unrolled and host-scan
 *       realizations), sin/cos/lgamma, the bounded loops ({@link #mlxLoopRowsAreAdmittedByTheLoopRegion},
 *       {@link #mlxIgammaFamilyRunsThroughTheLoopRegion},
 *       {@link #mlxVisionMergeLoopMatchesNativeAcrossTheUnrollBound}) with no native supplier inside, and on the
 *       CPU class the staged host loop's own size report ({@link #mlxHostLoopRunsInStagesAndStopsWhenNoElementIsActive})
 *       and the exact libm leaves ({@link #mlxHostClassLibmLeavesMatchNative}); on every class, the device class the
 *       lane's profiles state ({@link #mlxLaneIsEvaluatedOnlyUnderProfilesThatNameTheirDevice},
 *       {@link #mlxRegisteredDeviceStatesTheClassTheTablesAreBuiltFor}).</li>
 *   <li>MLX-CUDA or Metal hardware only ({@link #deviceClassIsGpu()}): the same cases additionally reach the
 *       custom-kernel realization (a fold, a scan or a loop past the unroll bound is one kernel). Metal skips the
 *       igamma pair: its DOUBLE-scope programs are legalized by the device lowering, outside this region.
 *       {@link #mlxVisionMergeLoopMatchesNativeAcrossTheUnrollBound} reaches the loop kernel's int64 dialect for a
 *       sequence above the unroll bound on a GPU class.</li>
 * </ul>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class MlxOrderedRegionParityTest {

    private static final String MLX = "MLX Apple Silicon";
    private static final String ENGINE = LaneUnderTest.MLX.coverageEngineName;
    private static final String HOST_CLASS_ONLY =
            "needs MLX's CPU backend: this process's MLX default device is a GPU class (Metal, MLX-CUDA)";
    private static final String METAL_DOUBLE_SCOPE =
            "Metal has no float64: DOUBLE-scope programs are legalized by the device lowering, not by this region";
    private static final long[] PROBE_SHAPE = {4, 4};
    private static final int ROWS = 5;
    private static final DataType[] REGION_DTYPES = {DataType.FLOAT, DataType.DOUBLE};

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

    // ── host capability ─────────────────────────────────────────────────────────────────────────

    private static volatile Boolean laneAvailable;
    private static volatile Boolean gpuClass;

    /** A genuine build/host capability probe through the shared DSP plan compiler, never a stand-in for an
     *  admission decision: the lane is compiled into this binary and reports available for a plain add. */
    private static boolean laneAvailableOnThisHost() {
        Boolean cached = laneAvailable;
        if (cached == null) {
            cached = probeLane();
            laneAvailable = cached;
        }
        return cached;
    }

    private static boolean probeLane() {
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

    /** Whether this process's MLX default device is a GPU class (Metal, MLX's CUDA backend). The lane registers
     *  its transcendental evaluator from that one fixed device, so the catalog inventory states it: MLX_DEVICE
     *  for a GPU class, EXACT for the CPU backend. */
    private static boolean deviceClassIsGpu() {
        Boolean cached = gpuClass;
        if (cached == null) {
            cached = "MLX_DEVICE".equals(TranscendentalUlp.evaluatorOf(ENGINE, TranscendentalUlp.inventoryReport()));
            gpuClass = cached;
        }
        return cached;
    }

    private static boolean metalHost() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("mac");
    }

    // ── running a graph ─────────────────────────────────────────────────────────────────────────

    private static Map<String, INDArray> feed(INDArray x) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", x);
        return inputs;
    }

    /** Native's own result: the eager graph with DSP off, the oracle every comparison is held to. */
    private static INDArray runEagerSingle(SameDiff sd, Map<String, INDArray> inputs, String outputName) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputName).get(outputName).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * The graph's segment 0 pinned to the MLX backend and executed until the lane ran it. When
     * {@code requireInLane}, the segment's compile audit must also show the lane compiled it with no native
     * supplier inside: the verdict "implemented" as opposed to "supplied by a native region".
     */
    private static INDArray runMlxPinned(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                         String outputName, boolean requireInLane) {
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
                () -> sd.output(inputs, outputName).get(outputName).dup(),
                testName + " settle after override");
        String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(MLX),
                testName + ": segment 0 was not compiled by " + MLX + ", was " + compiled);
        if (requireInLane) {
            String audit = handle.segmentCompilationAudit(0);
            assertTrue(audit != null && audit.contains("\"wasCompiled\":true"),
                    testName + ": the lane did not compile segment 0: " + audit);
            assertFalse(audit.contains("\"isNativeHandled\":true"),
                    testName + ": a native supplier ran inside the MLX segment: " + audit);
        }
        return actual;
    }

    // ── comparison ──────────────────────────────────────────────────────────────────────────────

    /** Every element widened to DOUBLE (exact for FLOAT and DOUBLE) and compared by canonical bits, so a lost
     *  or flipped zero sign fails and two NaNs agree. */
    private static void assertBitExact(String testName, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
        assertBitsEqual(testName, expected.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                actual.castTo(DataType.DOUBLE).dup('c').data().asDouble());
    }

    private static void assertBitsEqual(String testName, double[] expected, double[] actual) {
        assertEquals(expected.length, actual.length, testName + ": element count");
        for (int i = 0; i < expected.length; i++) {
            if (Double.doubleToLongBits(expected[i]) != Double.doubleToLongBits(actual[i])) {
                fail(String.format("%s element %d: expected=%.20g actual=%.20g", testName, i, expected[i],
                        actual[i]));
            }
        }
    }

    /** The lane's output against native's through the one declaration: the share the catalog declares for
     *  {@code rows} on this lane's engine when there is one, else zero ULP. */
    private static void assertLaneParity(String testName, List<String> rows, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), testName + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), testName + ": dtype mismatch");
        if (KernelCatalogComparison.assertWithinDeclaredEngineBound(ENGINE, rows, testName, expected, actual)) return;
        TranscendentalUlp.assertWithin(testName, expected, actual, 0.0, i -> "");
    }

    // ── data ────────────────────────────────────────────────────────────────────────────────────

    private static int elementCount(long... shape) {
        long count = 1;
        for (long dim : shape) count *= dim;
        return Math.toIntExact(count);
    }

    private static INDArray array(double[] values, DataType dtype, long... shape) {
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }

    /** Both signs over four decades: a sum of these is sensitive to its association at every length. */
    private static INDArray mixedMagnitudes(DataType dtype, long seed, long... shape) {
        Random random = new Random(seed);
        double[] values = new double[elementCount(shape)];
        for (int i = 0; i < values.length; i++) {
            double magnitude = Math.pow(10.0, random.nextDouble() * 4.0 - 2.0);
            values[i] = (random.nextBoolean() ? 1.0 : -1.0) * (0.5 + random.nextDouble()) * magnitude;
        }
        return array(values, dtype, shape);
    }

    /** Factors close to one: a product of these stays representable and rounds at every step. */
    private static INDArray nearOne(DataType dtype, long seed, long... shape) {
        Random random = new Random(seed);
        double[] values = new double[elementCount(shape)];
        for (int i = 0; i < values.length; i++) values[i] = 1.0 + (random.nextDouble() - 0.5) * 0.04;
        return array(values, dtype, shape);
    }

    private static INDArray signedUniform(DataType dtype, long seed, long... shape) {
        Random random = new Random(seed);
        double[] values = new double[elementCount(shape)];
        for (int i = 0; i < values.length; i++) values[i] = random.nextDouble() - 0.5;
        return array(values, dtype, shape);
    }

    // ── sequential references (the dtype's own width, round-to-nearest, index order) ────────────

    private static double referenceFold(double[] values, int from, int to, boolean product, DataType dtype) {
        if (dtype == DataType.FLOAT) {
            float acc = product ? 1f : 0f;
            for (int i = from; i < to; i++) acc = product ? acc * (float) values[i] : acc + (float) values[i];
            return acc;
        }
        double acc = product ? 1.0 : 0.0;
        for (int i = from; i < to; i++) acc = product ? acc * values[i] : acc + values[i];
        return acc;
    }

    /** Prefix scan of one line seeded with the monoid's identity, forward or reverse, inclusive or exclusive. */
    private static double[] referenceScan(double[] line, boolean product, boolean exclusive, boolean reverse,
                                          DataType dtype) {
        int n = line.length;
        double[] out = new double[n];
        if (dtype == DataType.FLOAT) {
            float acc = product ? 1f : 0f;
            for (int step = 0; step < n; step++) {
                int i = reverse ? n - 1 - step : step;
                if (exclusive) out[i] = acc;
                acc = product ? acc * (float) line[i] : acc + (float) line[i];
                if (!exclusive) out[i] = acc;
            }
        } else {
            double acc = product ? 1.0 : 0.0;
            for (int step = 0; step < n; step++) {
                int i = reverse ? n - 1 - step : step;
                if (exclusive) out[i] = acc;
                acc = product ? acc * line[i] : acc + line[i];
                if (!exclusive) out[i] = acc;
            }
        }
        return out;
    }

    /** {@link #referenceScan} over every line of a row-major rank-2 array along {@code axis}. */
    private static double[] referenceScan2d(double[] values, int rows, int cols, int axis, boolean product,
                                            boolean exclusive, boolean reverse, DataType dtype) {
        double[] out = new double[values.length];
        if (axis == 1) {
            for (int r = 0; r < rows; r++) {
                double[] line = Arrays.copyOfRange(values, r * cols, (r + 1) * cols);
                System.arraycopy(referenceScan(line, product, exclusive, reverse, dtype), 0, out, r * cols, cols);
            }
        } else {
            for (int c = 0; c < cols; c++) {
                double[] line = new double[rows];
                for (int r = 0; r < rows; r++) line[r] = values[r * cols + c];
                double[] scanned = referenceScan(line, product, exclusive, reverse, dtype);
                for (int r = 0; r < rows; r++) out[r * cols + c] = scanned[r];
            }
        }
        return out;
    }

    // ── 1. what the lane's table declares ───────────────────────────────────────────────────────

    static Stream<Arguments> orderedRowCells() {
        List<Arguments> cells = new ArrayList<>();
        for (String row : new String[]{"reduce_sum", "reduce_prod", "cumsum", "cumprod"})
            for (DataType dtype : REGION_DTYPES) cells.add(Arguments.of(row, dtype));
        return cells.stream();
    }

    /**
     * Floating SUM and PROD folds and the prefix scans built on them are IMPLEMENTED by the lane on whatever
     * device class the process runs: the coverage verdict is the lane's own typed admission, never a supply
     * to a native region. On a GPU class this is the declaration the ordered region replaced (the
     * association-sensitive-fold supply); on the CPU backend it has always held and stays held.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("orderedRowCells")
    void mlxTableImplementsFloatingOrderedFoldsAndScans(String row, DataType dtype) {
        assumeTrue(laneAvailableOnThisHost(), MLX + " is not built into this binary/host");
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, ENGINE, dtype);
        assertNotNull(cell, "the census carries no " + ENGINE + " cell for " + row + "/" + dtype);
        assertEquals("CENTRAL_TYPED_ADMISSION", cell.getVerdict(),
                ENGINE + " " + row + "/" + dtype + ": verdict=" + cell.getVerdict() + " cause=" + cell.getCause()
                        + " detail=" + cell.getDetail());
    }

    /**
     * igamma and igammac compose the shared bounded series and continued-fraction loops, built by the loop region
     * on EVERY device class: the staged host loop on MLX's CPU backend, the loop kernel on a GPU stream (for a cap
     * above the unroll bound). The table supplies BOUNDED_LOOP to no native region -- the verdict is the lane's own
     * typed admission, at FLOAT and at DOUBLE (whose scope the CPU class holds natively).
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("igammaRowCells")
    void mlxLoopRowsAreAdmittedByTheLoopRegion(String row, DataType dtype) {
        assumeTrue(laneAvailableOnThisHost(), MLX + " is not built into this binary/host");
        assumeFalse(metalHost(), METAL_DOUBLE_SCOPE);
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, ENGINE, dtype);
        assertNotNull(cell, "the census carries no " + ENGINE + " cell for " + row + "/" + dtype);
        assertEquals("CENTRAL_TYPED_ADMISSION", cell.getVerdict(),
                ENGINE + " " + row + "/" + dtype + ": verdict=" + cell.getVerdict() + " cause=" + cell.getCause()
                        + " detail=" + cell.getDetail());
    }

    static Stream<Arguments> igammaRowCells() {
        List<Arguments> cells = new ArrayList<>();
        for (String row : new String[]{"igamma", "igammac"})
            for (DataType dtype : REGION_DTYPES) cells.add(Arguments.of(row, dtype));
        return cells.stream();
    }

    // ── 2. folds across the unroll bound ────────────────────────────────────────────────────────

    private static final long[] FOLD_EXTENTS = {1, 2, 15, 16, 17, 64, 1000};

    private static SameDiff foldGraph(boolean product, DataType dtype, long[] shape, boolean wholeArray) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape);
        SDVariable out;
        if (wholeArray) {
            out = product ? new Prod(sd, x, false, new long[]{0}).outputVariable()
                    : new Sum(sd, x, false, new long[]{0}).outputVariable();
        } else {
            out = product ? x.prod(1) : x.sum(1);
        }
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> foldCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String monoid : new String[]{"sum", "prod"})
            for (DataType dtype : REGION_DTYPES)
                for (long extent : FOLD_EXTENTS)
                    for (boolean wholeArray : new boolean[]{false, true})
                        cases.add(Arguments.of(monoid, dtype, extent, wholeArray));
        return cases.stream();
    }

    /**
     * A trivial-order floating fold, along the last axis of a rank-2 input and over a whole rank-1 input, at
     * extents on both sides of the unroll bound: bit-exact with native, bit-exact with the sequential
     * reference, and compiled by the lane with no native supplier.
     */
    @ParameterizedTest(name = "{0}/{1}/extent={2}/wholeArray={3}")
    @MethodSource("foldCases")
    void mlxFoldMatchesNativeAndSequentialOrder(String monoid, DataType dtype, long extent, boolean wholeArray) {
        String testName = MLX + " " + monoid + " " + dtype + " extent=" + extent + " wholeArray=" + wholeArray;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        boolean product = "prod".equals(monoid);
        long[] shape = wholeArray ? new long[]{extent} : new long[]{ROWS, extent};
        long seed = extent * 31 + (product ? 7 : 3) + dtype.ordinal();
        INDArray x = product ? nearOne(dtype, seed, shape) : mixedMagnitudes(dtype, seed, shape);

        INDArray expected;
        try (SameDiff eager = foldGraph(product, dtype, shape, wholeArray)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = foldGraph(product, dtype, shape, wholeArray)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);

        double[] stored = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        int lines = wholeArray ? 1 : ROWS;
        double[] reference = new double[lines];
        for (int r = 0; r < lines; r++) {
            reference[r] = referenceFold(stored, (int) (r * extent), (int) ((r + 1) * extent), product, dtype);
        }
        assertBitsEqual(testName + " against the sequential reference", reference,
                actual.castTo(DataType.DOUBLE).dup('c').data().asDouble());
    }

    static Stream<Arguments> orderSensitiveCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : REGION_DTYPES)
            for (int extent : new int[]{8, 16, 17, 40, 100}) cases.add(Arguments.of(dtype, extent));
        return cases.stream();
    }

    /**
     * [BIG, 1, ..., 1, -BIG] with BIG at the last integer width where adding 1 rounds back to BIG: summed in
     * index order every 1 is absorbed and the total is +0.0; summed with the ones first it is not. The input is
     * proved to separate the two associations before the lane is asked, so a result of +0.0 can only come from
     * round-to-nearest sequential adds.
     */
    @ParameterizedTest(name = "{0}/extent={1}")
    @MethodSource("orderSensitiveCases")
    void mlxFoldKeepsRoundToNearestSequentialOrder(DataType dtype, int extent) {
        String testName = MLX + " order-sensitive sum " + dtype + " extent=" + extent;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        double big = dtype == DataType.FLOAT ? 16777216.0 : 9007199254740992.0;
        double[] values = new double[extent];
        Arrays.fill(values, 1.0);
        values[0] = big;
        values[extent - 1] = -big;

        double sequential = referenceFold(values, 0, extent, false, dtype);
        double onesFirst = dtype == DataType.FLOAT
                ? (float) ((float) big + (float) (extent - 2)) - (float) big
                : (big + (extent - 2)) - big;
        assertTrue(Double.doubleToLongBits(sequential) != Double.doubleToLongBits(onesFirst),
                testName + ": the input does not separate sequential from ones-first association");

        INDArray x = array(values, dtype, extent);
        INDArray expected;
        try (SameDiff eager = foldGraph(false, dtype, new long[]{extent}, true)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = foldGraph(false, dtype, new long[]{extent}, true)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);
        assertBitsEqual(testName + " against the sequential reference", new double[]{sequential},
                actual.castTo(DataType.DOUBLE).dup('c').data().asDouble());
    }

    // ── 3. signed zeros and non-finite values ───────────────────────────────────────────────────

    private static double[] specialPattern(String pattern, int extent) {
        double[] values = new double[extent];
        for (int i = 0; i < extent; i++) values[i] = 1.5 + (i % 7) * 0.25;
        switch (pattern) {
            case "allNegativeZero":
                Arrays.fill(values, -0.0);
                break;
            case "alternatingZeros":
                for (int i = 0; i < extent; i++) values[i] = i % 2 == 0 ? -0.0 : 0.0;
                break;
            case "infinitiesCancel":
                values[0] = Double.POSITIVE_INFINITY;
                values[extent - 1] = Double.NEGATIVE_INFINITY;
                break;
            case "nanInside":
                values[extent / 2] = Double.NaN;
                break;
            case "infinityTimesZero":
                values[0] = Double.POSITIVE_INFINITY;
                values[extent - 1] = 0.0;
                break;
            default:
                throw new IllegalArgumentException("unhandled pattern " + pattern);
        }
        return values;
    }

    static Stream<Arguments> specialFoldCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String monoid : new String[]{"sum", "prod"})
            for (DataType dtype : REGION_DTYPES)
                for (String pattern : new String[]{"allNegativeZero", "alternatingZeros", "infinitiesCancel",
                        "nanInside", "infinityTimesZero"})
                    for (int extent : new int[]{1, 16, 17, 100}) cases.add(Arguments.of(monoid, dtype, pattern, extent));
        return cases.stream();
    }

    /**
     * The fold is seeded with the monoid's identity exactly as native's is, so an all -0.0 sum is +0.0 and an
     * all -0.0 product keeps its sign, and a NaN or an infinity meets the same operands in the same order:
     * +Inf and -Inf cancel to NaN, Inf times 0 is NaN. Compared with native by canonical bits.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}/extent={3}")
    @MethodSource("specialFoldCases")
    void mlxFoldSpecialValuesMatchNative(String monoid, DataType dtype, String pattern, int extent) {
        String testName = MLX + " " + monoid + " " + dtype + " " + pattern + " extent=" + extent;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        boolean product = "prod".equals(monoid);
        INDArray x = array(specialPattern(pattern, extent), dtype, extent);

        INDArray expected;
        try (SameDiff eager = foldGraph(product, dtype, new long[]{extent}, true)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = foldGraph(product, dtype, new long[]{extent}, true)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);
    }

    // ── 4. prefix scans ─────────────────────────────────────────────────────────────────────────

    private static SameDiff scanGraph(boolean product, DataType dtype, long[] shape, boolean exclusive,
                                      boolean reverse, int axis) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape);
        if (product) {
            sd.cumprod("out", x, exclusive, reverse, axis);
        } else {
            sd.cumsum("out", x, exclusive, reverse, axis);
        }
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> scanCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String monoid : new String[]{"sum", "prod"})
            for (DataType dtype : REGION_DTYPES)
                for (int extent : new int[]{1, 2, 16, 17, 100}) {
                    if (dtype == DataType.DOUBLE && extent < 17) continue;
                    for (int axis = 0; axis < 2; axis++)
                        for (int variant = 0; variant < 4; variant++)
                            cases.add(Arguments.of(monoid, dtype, extent, axis, (variant & 1) != 0,
                                    (variant & 2) != 0));
                }
        return cases.stream();
    }

    /**
     * cumsum and cumprod over either axis of a rank-2 input, every exclusive/reverse combination, at extents
     * on both sides of the unroll bound: bit-exact with native and with the sequential reference, compiled by
     * the lane with no native supplier.
     */
    @ParameterizedTest(name = "{0}/{1}/extent={2}/axis={3}/exclusive={4}/reverse={5}")
    @MethodSource("scanCases")
    void mlxScanMatchesNativeAndSequentialOrder(String monoid, DataType dtype, int extent, int axis,
                                                boolean exclusive, boolean reverse) {
        String testName = MLX + " cum" + monoid + " " + dtype + " extent=" + extent + " axis=" + axis
                + " exclusive=" + exclusive + " reverse=" + reverse;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        boolean product = "prod".equals(monoid);
        int rows = axis == 1 ? 3 : extent;
        int cols = axis == 1 ? extent : 3;
        long[] shape = {rows, cols};
        long seed = extent * 17L + axis * 5L + (product ? 11 : 13) + dtype.ordinal();
        INDArray x = product ? nearOne(dtype, seed, shape) : mixedMagnitudes(dtype, seed, shape);

        INDArray expected;
        try (SameDiff eager = scanGraph(product, dtype, shape, exclusive, reverse, axis)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = scanGraph(product, dtype, shape, exclusive, reverse, axis)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);

        double[] reference = referenceScan2d(x.castTo(DataType.DOUBLE).dup('c').data().asDouble(), rows, cols,
                axis, product, exclusive, reverse, dtype);
        assertBitsEqual(testName + " against the sequential reference", reference,
                actual.castTo(DataType.DOUBLE).dup('c').data().asDouble());
    }

    static Stream<Arguments> scanZeroCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String monoid : new String[]{"sum", "prod"})
            for (DataType dtype : REGION_DTYPES)
                for (String pattern : new String[]{"allNegativeZero", "alternatingZeros", "nanInside"})
                    for (int extent : new int[]{5, 17})
                        for (int variant = 0; variant < 4; variant++)
                            cases.add(Arguments.of(monoid, dtype, pattern, extent, (variant & 1) != 0,
                                    (variant & 2) != 0));
        return cases.stream();
    }

    /** The scan's seed and carry for zeros of either sign and a NaN, against native's, by canonical bits. */
    @ParameterizedTest(name = "{0}/{1}/{2}/extent={3}/exclusive={4}/reverse={5}")
    @MethodSource("scanZeroCases")
    void mlxScanSignedZeroAndNaNMatchNative(String monoid, DataType dtype, String pattern, int extent,
                                            boolean exclusive, boolean reverse) {
        String testName = MLX + " cum" + monoid + " " + dtype + " " + pattern + " extent=" + extent
                + " exclusive=" + exclusive + " reverse=" + reverse;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        boolean product = "prod".equals(monoid);
        long[] shape = {1, extent};
        INDArray x = array(specialPattern(pattern, extent), dtype, shape);

        INDArray expected;
        try (SameDiff eager = scanGraph(product, dtype, shape, exclusive, reverse, 1)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = scanGraph(product, dtype, shape, exclusive, reverse, 1)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);
    }

    // ── 5. the chunked whole-array fold ─────────────────────────────────────────────────────────

    static Stream<Arguments> chunkedCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String monoid : new String[]{"sum", "prod"})
            for (DataType dtype : REGION_DTYPES)
                for (long count : new long[]{2048L, 5000L, 16384L, 17408L, 65536L}) {
                    if ("prod".equals(monoid) && count > 5000L) continue;
                    cases.add(Arguments.of(monoid, dtype, count));
                }
        return cases.stream();
    }

    /**
     * A whole-array fold large enough for native to split across threads folds each chunk in index order from
     * the identity and merges the chunk results in chunk order. The merge folds as many partials as native has
     * chunks: up to 16 partials it is the unrolled form, above it the long-extent form of the device, so the
     * counts here put the merge on both sides of the unroll bound on a host with enough threads.
     */
    @ParameterizedTest(name = "{0}/{1}/count={2}")
    @MethodSource("chunkedCases")
    void mlxChunkedWholeArrayFoldMatchesNative(String monoid, DataType dtype, long count) {
        String testName = MLX + " chunked " + monoid + " " + dtype + " count=" + count;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        boolean product = "prod".equals(monoid);
        INDArray x = product ? nearOne(dtype, count + 5, count) : mixedMagnitudes(dtype, count + 9, count);

        INDArray expected;
        try (SameDiff eager = foldGraph(product, dtype, new long[]{count}, true)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = foldGraph(product, dtype, new long[]{count}, true)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", false);
        }
        assertBitExact(testName, expected, actual);
    }

    // ── 6. softmax, reduce_sum and rms_norm ─────────────────────────────────────────────────────

    private enum NormRow {
        SOFTMAX("softmax"), RMS_NORM("rms_norm"), REDUCE_SUM("reduce_sum");

        final String spec;

        NormRow(String spec) {
            this.spec = spec;
        }
    }

    private static SameDiff normGraph(NormRow row, DataType dtype, long length) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, 4, length);
        switch (row) {
            case SOFTMAX:
                sd.nn().softmax(x, 1).rename("out");
                break;
            case RMS_NORM:
                sd.nn().rmsNorm(x, 1e-5).rename("out");
                break;
            case REDUCE_SUM:
                x.sum(1).rename("out");
                break;
            default:
                throw new IllegalArgumentException("unhandled row " + row);
        }
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> normCases() {
        List<Arguments> cases = new ArrayList<>();
        for (NormRow row : NormRow.values())
            for (DataType dtype : REGION_DTYPES)
                for (long length : new long[]{1, 7, 16, 17, 33, 100}) cases.add(Arguments.of(row, dtype, length));
        return cases.stream();
    }

    /**
     * The trivial-order folds a softmax's sum pass, a reduce_sum and an rms_norm's sum of squares run, over
     * row lengths on both sides of the unroll bound, against native. reduce_sum has no transcendental and is
     * held to zero ULP and to an in-lane compile; softmax and rms_norm carry whatever share the catalog
     * declares for their vendor-evaluated exp and sqrt on this device class, and zero where there is none.
     */
    @ParameterizedTest(name = "{0}/{1}/length={2}")
    @MethodSource("normCases")
    void mlxSoftmaxReduceSumAndRmsNormMatchNative(NormRow row, DataType dtype, long length) {
        String testName = MLX + " " + row + " " + dtype + " length=" + length;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeFalse(row == NormRow.SOFTMAX && dtype == DataType.DOUBLE && deviceClassIsGpu() && metalHost(),
                METAL_DOUBLE_SCOPE);
        INDArray x = signedUniform(dtype, length * 13 + row.ordinal(), 4, length);

        INDArray expected;
        try (SameDiff eager = normGraph(row, dtype, length)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = normGraph(row, dtype, length)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", row == NormRow.REDUCE_SUM);
        }
        assertLaneParity(testName, Collections.singletonList(row.spec), expected, actual);
    }

    // ── 7. sin, cos and lgamma ──────────────────────────────────────────────────────────────────

    /** The rows whose lane composition evaluates a sine or cosine with the shared template
     *  ({@code composeSinCos}) over the lane's primitive map, whose multiply-add is exactly fused: sin and cos
     *  themselves, and lgamma's reflection term for a negative argument. */
    private enum UnaryRow {
        SIN("transform_strict/Sin", (sd, x) -> sd.math().sin(x)),
        COS("transform_strict/Cosine", (sd, x) -> sd.math().cos(x)),
        LGAMMA("lgamma", (sd, x) -> sd.math().lgamma(x));

        final String spec;
        final BiFunction<SameDiff, SDVariable, SDVariable> graph;

        UnaryRow(String spec, BiFunction<SameDiff, SDVariable, SDVariable> graph) {
            this.spec = spec;
            this.graph = graph;
        }
    }

    private static SameDiff unaryGraph(UnaryRow row, DataType dtype, long... shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape);
        row.graph.apply(sd, x).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static final long[] UNARY_SHAPE = {4, 64};

    private static INDArray unaryOperand(UnaryRow row, DataType dtype) {
        double[] edges;
        double low;
        double high;
        if (row == UnaryRow.LGAMMA) {
            edges = new double[]{0.001, 0.25, 0.5, 1.0, 1.5, 2.0, 3.5, 4.9, 5.5, 10.5, 12.0, 12.5, 20.5, 50.0,
                    500.0, 1e5, -0.25, -0.5, -1.5, -2.5, -4.75, -11.3, -25.6};
            low = -30.0;
            high = 40.0;
        } else {
            edges = new double[]{0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5707963267948966, 3.141592653589793,
                    6.283185307179586, -3.141592653589793, 10.0, 100.0, -100.0, 1000.0, 1e5, 1e6, -1e6, 1e-5,
                    -1e-5, 1e-30, 3e38, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};
            low = -50.0;
            high = 50.0;
        }
        Random random = new Random(row.ordinal() * 101L + dtype.ordinal());
        double[] values = new double[elementCount(UNARY_SHAPE)];
        for (int i = 0; i < values.length; i++) values[i] = low + random.nextDouble() * (high - low);
        System.arraycopy(edges, 0, values, 0, edges.length);
        return array(values, dtype, UNARY_SHAPE);
    }

    static Stream<Arguments> unaryCases() {
        List<Arguments> cases = new ArrayList<>();
        for (UnaryRow row : UnaryRow.values())
            for (DataType dtype : REGION_DTYPES) cases.add(Arguments.of(row, dtype));
        return cases.stream();
    }

    /**
     * sin, cos and lgamma against native through the declared-bound comparison. On a GPU class sin and cos are
     * the shared composition ({@code composeSinCos<32>}) over the lane's primitive map with fused multiply-add,
     * held to the {@code MLX_DEVICE} policy bound declared in {@code TranscendentalUlpBounds.h}. On the CPU
     * backend sin and cos are the exact libm leaf and lgamma is the composed body.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("unaryCases")
    void mlxSinCosAndLgammaMatchNative(UnaryRow row, DataType dtype) {
        String testName = MLX + " " + row + " " + dtype;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeFalse((dtype == DataType.DOUBLE || row == UnaryRow.LGAMMA) && deviceClassIsGpu() && metalHost(),
                METAL_DOUBLE_SCOPE);
        assumeTrue(KernelSpecContract.admits(row.spec, ENGINE, dtype),
                testName + ": the lane does not take this call, so native runs it");
        INDArray x = unaryOperand(row, dtype);

        INDArray expected;
        try (SameDiff eager = unaryGraph(row, dtype, UNARY_SHAPE)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = unaryGraph(row, dtype, UNARY_SHAPE)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", false);
        }
        assertLaneParity(testName, Collections.singletonList(row.spec), expected, actual);
    }

    // ── 8. igamma and igammac through the loop region ───────────────────────────────────────────

    private static SameDiff igammaGraph(boolean complementary, DataType dtype, long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", dtype, shape);
        SDVariable x = sd.placeHolder("x", dtype, shape);
        SDVariable out = complementary ? new Igammac(sd, a, x).outputVariable() : new Igamma(sd, a, x).outputVariable();
        out.rename("out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> igammaCases() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean complementary : new boolean[]{false, true})
            for (DataType dtype : REGION_DTYPES) cases.add(Arguments.of(complementary, dtype));
        return cases.stream();
    }

    /**
     * The regularized incomplete gamma functions through their bounded series and continued-fraction loops
     * (cap 2000, far above the unroll bound). The committed state of the last executed iteration is each element's
     * result and an element that never converges stops at the cap, whichever way the loop region realizes it: on a
     * GPU stream every element's iterations run in its own thread with a per-iteration early exit; on MLX's CPU
     * backend the loop runs in stages of the unroll bound, each stage's end realized by the host, with an early
     * exit as soon as no element is active. The operands cover the series/continued-fraction crossover, a tiny and
     * a huge shape parameter, x at zero, far below and far above a, a cap-bound pair (a = x = 1e6), and an
     * infinite and a NaN x. On Metal the DOUBLE-scope loop is the device lowering's.
     */
    @ParameterizedTest(name = "igammac={0}/{1}")
    @MethodSource("igammaCases")
    void mlxIgammaFamilyRunsThroughTheLoopRegion(boolean complementary, DataType dtype) {
        String row = complementary ? "igammac" : "igamma";
        String testName = MLX + " " + row + " " + dtype;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeFalse(metalHost(), METAL_DOUBLE_SCOPE);
        assumeTrue(KernelSpecContract.admits(row, ENGINE, dtype),
                testName + ": the lane does not take this call, so native runs it");

        double[] av = {1e-3, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 50.0, 1e6, 1.0, 1.0, 3.0, 10.0, 100.0, 1e3, 0.25,
                7.5, 20.0, 20.0};
        double[] xv = {0.0, 0.0, 0.0, 1.0, 0.5, 2.0, 5.0, 50.0, 25.0, 1e6, Double.POSITIVE_INFINITY, Double.NaN,
                3.0001, 9.5, 120.0, 1e3, 0.1, 30.0, 19.999, 20.001};
        long[] shape = {1, av.length};
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("a", array(av, dtype, shape));
        inputs.put("x", array(xv, dtype, shape));

        INDArray expected;
        try (SameDiff eager = igammaGraph(complementary, dtype, shape)) {
            expected = runEagerSingle(eager, inputs, "out");
        }
        INDArray actual;
        try (SameDiff sd = igammaGraph(complementary, dtype, shape)) {
            actual = runMlxPinned(testName, sd, inputs, "out", true);
        }
        assertLaneParity(testName, Collections.singletonList(row), expected, actual);
    }

    // ── 9. an integer-scope loop across the unroll bound: the vision-embedding merge ────────────

    private static SameDiff visionMergeGraph(DataType indexType, long target, int seqLen, int visionTokens,
                                             int hidden) {
        SameDiff sd = SameDiff.create();
        SDVariable text = sd.placeHolder("text", DataType.FLOAT, 1, seqLen, hidden);
        SDVariable vision = sd.placeHolder("vision", DataType.FLOAT, 1, visionTokens, hidden);
        SDVariable ids = sd.placeHolder("ids", indexType, 1, seqLen);
        DynamicCustomOp merge = new DynamicCustomOp("vision_embedding_merge", sd,
                new SDVariable[] {text, vision, ids}, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(DataType.FLOAT);
            }
        };
        merge.addIArgument(target);
        merge.outputVariables()[0].rename("out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> visionMergeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType indexType : new DataType[]{DataType.LONG, DataType.UINT64})
            for (int seqLen : new int[]{5, 16, 17, 40}) cases.add(Arguments.of(indexType, seqLen));
        return cases.stream();
    }

    /**
     * The vision-embedding merge numbers, for each position, the target tokens before it with a BOUNDED_LOOP over
     * the sequence axis that runs in an int64 scope and builds the full-width target id from two 32-bit words
     * with a shift and an or. A sequence up to the unroll bound builds one body copy per round; a longer one is
     * the loop kernel's int64 dialect on a GPU class and must give native's bytes all the same. The target is
     * above 2^53, so a lane that held an id in a float would merge the wrong rows, and only the first
     * three targets of a longer sequence take a vision row. The loop is the lane's own on every class (no native
     * supplier inside the segment): one body copy per round up to the bound, the staged host loop on MLX's CPU
     * backend and the loop kernel on a GPU stream beyond it.
     */
    @ParameterizedTest(name = "{0}/seq={1}")
    @MethodSource("visionMergeCases")
    void mlxVisionMergeLoopMatchesNativeAcrossTheUnrollBound(DataType indexType, int seqLen) {
        String testName = MLX + " vision_embedding_merge " + indexType + " seq=" + seqLen;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeTrue(KernelSpecContract.admits("vision_embedding_merge", ENGINE, DataType.FLOAT),
                testName + ": the lane does not take this call, so native runs it");
        runVisionMerge(testName, indexType, seqLen);
    }

    /** The merge graph at {@code seqLen} on native and on the pinned lane, bit for bit; returns the lane's output. */
    private static INDArray runVisionMerge(String testName, DataType indexType, int seqLen) {
        long target = (1L << 53) + 1;
        int hidden = 3;
        int visionTokens = 3;
        long[] tokens = new long[seqLen];
        for (int i = 0; i < seqLen; i++) tokens[i] = i % 3 == 1 ? target : target - 1 - (i % 2);
        INDArray text = Nd4j.linspace(1, seqLen * hidden, seqLen * hidden, DataType.DOUBLE)
                .castTo(DataType.FLOAT).reshape(1, seqLen, hidden);
        INDArray vision = Nd4j.createFromArray(1.5f, -2.25f, 3.125f, 4.0625f, -5.5f, 6.75f, 7.875f, -8.0f, 9.5f)
                .reshape(1, visionTokens, hidden);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("text", text);
        inputs.put("vision", vision);
        inputs.put("ids", Nd4j.createFromArray(tokens).castTo(indexType).reshape(1, seqLen));

        INDArray expected;
        try (SameDiff eager = visionMergeGraph(indexType, target, seqLen, visionTokens, hidden)) {
            expected = runEagerSingle(eager, inputs, "out");
        }
        INDArray actual;
        try (SameDiff sd = visionMergeGraph(indexType, target, seqLen, visionTokens, hidden)) {
            actual = runMlxPinned(testName, sd, inputs, "out", true);
        }
        assertBitExact(testName, expected, actual);
        return actual;
    }

    // ── 10. the staged host loop's own size report (MLX's CPU backend) ──────────────────────────

    /** MlxKernelRegion.h's kUnrollBound: a loop up to this cap is one body copy per round. */
    private static final int REGION_UNROLL_BOUND = 16;

    /**
     * On MLX's CPU backend a loop past the unroll bound runs in stages of {@value #REGION_UNROLL_BOUND} rounds, each
     * stage's end realized by the host, and stops as soon as no element is active. The vision merge's loop gives
     * every output position s its own count: position s stays open for s rounds, so after R rounds an element is
     * active exactly when s > R, and the largest position of a sequence of {@code seq} is {@code seq - 1}. The
     * stages that run are therefore {@code ceil((seq - 1) / 16)} -- the early exit makes a 17-long sequence one
     * stage although its cap needs two -- and the lane reports them through DSP diagnostics (category JIT, the
     * {@code mlx.region} event): the strategy, the cap, the stages and the most MLX nodes one stage held.
     *
     * <p>Every merge here is bit-exact with native, a cap at the bound is unrolled, and the nodes a staged loop
     * holds do not grow with the cap: the graph holds one stage whatever the cap, so a cap of 200 holds no more
     * than twice the nodes of a cap of 40 (unrolled, it would hold five times as many).
     */
    @Test
    void mlxHostLoopRunsInStagesAndStopsWhenNoElementIsActive() {
        String testName = MLX + " vision_embedding_merge staged host loop";
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeTrue(KernelSpecContract.admits("vision_embedding_merge", ENGINE, DataType.FLOAT),
                testName + ": the lane does not take this call, so native runs it");
        assumeFalse(deviceClassIsGpu(), HOST_CLASS_ONLY);

        long[] nodes = new long[SEQUENCES.length];
        for (int i = 0; i < SEQUENCES.length; i++) {
            int seq = SEQUENCES[i];
            String caseName = testName + " seq=" + seq;
            List<WholeSpaceLaneRun.MlxRegion> built = WholeSpaceLaneRun.recordMlxRegions("bounded_loop",
                    () -> runVisionMerge(caseName, DataType.LONG, seq));
            List<WholeSpaceLaneRun.MlxRegion> atCap = WholeSpaceLaneRun.regionsAtExtent(built, seq);
            assertFalse(atCap.isEmpty(), caseName + ": the lane reported no bounded loop of cap " + seq + ": " + built);
            if (seq <= REGION_UNROLL_BOUND) {
                for (WholeSpaceLaneRun.MlxRegion region : atCap)
                    assertEquals("UNROLL", region.strategy, caseName + ": a cap at the bound is one body copy per round");
                continue;
            }
            long expectedStages = (seq - 2) / REGION_UNROLL_BOUND + 1;
            WholeSpaceLaneRun.MlxRegion staged = null;
            for (WholeSpaceLaneRun.MlxRegion region : atCap) {
                assertEquals("HOST_STAGED", region.strategy, caseName + ": a cap past the bound is staged on the CPU class");
                if (region.stages == expectedStages) staged = region;
            }
            assertTrue(staged != null, caseName + ": no emission ran " + expectedStages + " stage(s) (ceil((seq - 1) / "
                    + REGION_UNROLL_BOUND + ")): " + atCap);
            nodes[i] = staged.nodes;
        }
        long nodesAt40 = nodes[indexOfSequence(40)];
        long nodesAt200 = nodes[indexOfSequence(200)];
        assertTrue(nodesAt200 <= 2 * nodesAt40, testName + ": a cap of 200 held " + nodesAt200
                + " nodes against " + nodesAt40 + " for a cap of 40: the staged loop must not grow with the cap");
    }

    /** Sequence lengths either side of the bound, and two long enough to need several stages. */
    private static final int[] SEQUENCES = {16, 17, 33, 40, 200};

    private static int indexOfSequence(int seq) {
        for (int i = 0; i < SEQUENCES.length; i++) if (SEQUENCES[i] == seq) return i;
        throw new IllegalArgumentException("no sequence of length " + seq);
    }

    // ── 11. the exact libm leaves of the CPU class ──────────────────────────────────────────────

    /**
     * The libm-backed unary ops the CPU-class table evaluates through the exact libm leaf rather than an MLX array
     * primitive: the set is the central predicate's (kernelspec::exprMathFunction) minus the ops the lane maps to an
     * MLX primitive that is libm on this class, so exp, erf and erfc here (sin and cos are
     * {@link UnaryRow#SIN}/{@link UnaryRow#COS}). MLX's own CPU kernels for them are not glibc (sincos, Cephes exp,
     * PyTorch-vec256 erf) and its erfc is composed from them, so a table built for the wrong class, or one that lost
     * the leaf, differs from native by ULPs at these operands.
     */
    private enum LibmLeafRow {
        EXP("transform_strict/Exp", (sd, x) -> sd.math().exp(x)),
        ERF("transform_strict/Erf", (sd, x) -> sd.math().erf(x)),
        ERFC("transform_strict/Erfc", (sd, x) -> sd.math().erfc(x));

        final String spec;
        final BiFunction<SameDiff, SDVariable, SDVariable> graph;

        LibmLeafRow(String spec, BiFunction<SameDiff, SDVariable, SDVariable> graph) {
            this.spec = spec;
            this.graph = graph;
        }
    }

    private static SameDiff libmLeafGraph(LibmLeafRow row, DataType dtype, long... shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape);
        row.graph.apply(sd, x).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /** Edges (zeros, infinities, NaN, the overflow and underflow ends) and a seeded sweep across each op's range. */
    private static INDArray libmLeafOperand(LibmLeafRow row, DataType dtype) {
        double[] edges;
        double low;
        double high;
        switch (row) {
            case EXP:
                edges = new double[]{0.0, -0.0, 1.0, -1.0, 0.5, 10.0, -10.0, 88.0, 88.7, 89.0, -87.0, -103.0, 709.0,
                        710.0, -745.0, -746.0, 1e-30, -1e-30, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                        Double.NaN};
                low = -100.0;
                high = 100.0;
                break;
            case ERF:
                edges = new double[]{0.0, -0.0, 1e-30, -1e-30, 1e-8, 0.25, -0.25, 0.84375, 1.0, -1.0, 1.25, 2.0, 3.0,
                        6.0, -6.0, 10.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};
                low = -6.0;
                high = 6.0;
                break;
            default:
                edges = new double[]{0.0, -0.0, 1e-30, 1e-8, 0.25, -0.25, 0.84375, 1.0, -1.0, 1.25, 2.0, 5.0, 9.0,
                        10.0, 20.0, 26.0, 27.2, -6.0, -10.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                        Double.NaN};
                low = -8.0;
                high = 28.0;
                break;
        }
        Random random = new Random(row.ordinal() * 211L + dtype.ordinal());
        double[] values = new double[elementCount(UNARY_SHAPE)];
        for (int i = 0; i < values.length; i++) values[i] = low + random.nextDouble() * (high - low);
        System.arraycopy(edges, 0, values, 0, edges.length);
        return array(values, dtype, UNARY_SHAPE);
    }

    static Stream<Arguments> libmLeafCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LibmLeafRow row : LibmLeafRow.values())
            for (DataType dtype : REGION_DTYPES) cases.add(Arguments.of(row, dtype));
        return cases.stream();
    }

    /**
     * exp, erf and erfc, at FLOAT and DOUBLE, through the exact libm leaf of the CPU class: bit-exact with native's
     * libm. The DOUBLE cases are DOUBLE slots held on the CPU class's own stream (MLX's CPU backend holds float64
     * natively), so they also state that such a slot is admitted and executed by this class's table, not
     * legalized, declined or supplied to a native region -- the segment must compile with no native supplier.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("libmLeafCases")
    void mlxHostClassLibmLeavesMatchNative(LibmLeafRow row, DataType dtype) {
        String testName = MLX + " " + row + " " + dtype;
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeFalse(deviceClassIsGpu(), HOST_CLASS_ONLY);
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row.spec, ENGINE, dtype);
        assertNotNull(cell, "the census carries no " + ENGINE + " cell for " + row.spec + "/" + dtype);
        assertEquals("CENTRAL_TYPED_ADMISSION", cell.getVerdict(),
                ENGINE + " " + row.spec + "/" + dtype + ": verdict=" + cell.getVerdict() + " cause=" + cell.getCause()
                        + " detail=" + cell.getDetail());
        INDArray x = libmLeafOperand(row, dtype);

        INDArray expected;
        try (SameDiff eager = libmLeafGraph(row, dtype, UNARY_SHAPE)) {
            expected = runEagerSingle(eager, feed(x), "out");
        }
        INDArray actual;
        try (SameDiff sd = libmLeafGraph(row, dtype, UNARY_SHAPE)) {
            actual = runMlxPinned(testName, sd, feed(x), "out", true);
        }
        assertBitExact(testName, expected, actual);
    }

    // ── 12. DOUBLE and FLOAT slots of one graph ─────────────────────────────────────────────────

    /**
     * One graph holding a DOUBLE slot (sin of a DOUBLE operand) and a FLOAT slot (exp of a FLOAT operand), each
     * with its own output. Both slots run on the process class: one device authority
     * ({@code mlxregion::processDeviceIsHost()}) decides the class and {@code mlxStreamForDevice} hands every slot
     * a stream of it, so the table, the slot's device profile and the emission all read that one class. On a
     * CPU-class process both slots are therefore admitted and emitted as CPU-class slots, and the graph runs
     * entirely in the lane (no native supplier) and bit-exact with native (the exact libm leaf of the CPU class);
     * on a GPU-class process both are admitted and emitted for the GPU class, and each result is held to the ULP
     * share the catalog declares for its row. Every pinned segment is checked, so a graph the planner splits per
     * type is covered too.
     *
     * <p>What this proves is that the DOUBLE slot and the FLOAT slot of one graph both match native on the process
     * class. It cannot tell a per-slot class from the process class, because no slot here is handed the other
     * class: the per-slot {@code hostClass} read from a slot's device profile, and the reject in
     * {@code emitMlxKernelExprSlot} of a profile whose class differs from its stream's, are exercised by no test
     * (ADR 0185, Validation).
     */
    @Test
    void mlxDoubleAndFloatSlotsOfOneGraphMatchNativeOnTheProcessClass() {
        String testName = MLX + " DOUBLE sin + FLOAT exp in one graph";
        assumeTrue(laneAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        assumeFalse(metalHost(), METAL_DOUBLE_SCOPE);
        assumeTrue(KernelSpecContract.admits("transform_strict/Sin", ENGINE, DataType.DOUBLE),
                testName + ": the lane does not take a DOUBLE sin, so native runs it");
        assumeTrue(KernelSpecContract.admits("transform_strict/Exp", ENGINE, DataType.FLOAT),
                testName + ": the lane does not take a FLOAT exp, so native runs it");
        long[] shape = {4, 32};
        INDArray xd = array(randomValues(shape, 1.0, 40.0, 17L), DataType.DOUBLE, shape);
        INDArray xf = array(randomValues(shape, 5.0, 60.0, 29L), DataType.FLOAT, shape);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("xd", xd);
        inputs.put("xf", xf);

        Map<String, INDArray> expected;
        try (SameDiff eager = mixedGraph(shape)) {
            expected = runEagerAll(eager, inputs, "sinD", "expF");
        }
        Map<String, INDArray> actual;
        try (SameDiff sd = mixedGraph(shape)) {
            actual = runMlxPinnedAllSegments(testName, sd, inputs, "sinD", "expF");
        }
        assertLaneParity(testName + " sinD", Collections.singletonList("transform_strict/Sin"), expected.get("sinD"),
                actual.get("sinD"));
        assertLaneParity(testName + " expF", Collections.singletonList("transform_strict/Exp"), expected.get("expF"),
                actual.get("expF"));
    }

    private static double[] randomValues(long[] shape, double low, double high, long seed) {
        Random random = new Random(seed);
        double[] values = new double[elementCount(shape)];
        for (int i = 0; i < values.length; i++) values[i] = low + random.nextDouble() * (high - low);
        return values;
    }

    private static SameDiff mixedGraph(long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable xd = sd.placeHolder("xd", DataType.DOUBLE, shape);
        SDVariable xf = sd.placeHolder("xf", DataType.FLOAT, shape);
        sd.math().sin(xd).rename("sinD");
        sd.math().exp(xf).rename("expF");
        sd.setOutputs("sinD", "expF");
        return sd;
    }

    /** Native's own result for every named output: the eager graph with DSP off. */
    private static Map<String, INDArray> runEagerAll(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            Map<String, INDArray> result = sd.output(inputs, outputs);
            Map<String, INDArray> copy = new LinkedHashMap<>();
            for (String name : outputs) copy.put(name, result.get(name).dup());
            return copy;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /**
     * Every compiled segment of the graph pinned to the MLX backend and executed until the lane ran all of them,
     * each compiled by the lane with no native supplier inside.
     */
    private static Map<String, INDArray> runMlxPinnedAllSegments(String testName, SameDiff sd,
                                                                 Map<String, INDArray> inputs, String... outputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, outputs);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
        assertTrue(handle.numSegments() > 0, testName + ": no DSP segment was compiled");
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, MLX);
            handle.invalidateSegmentCache(segment);
        }
        Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle, () -> {
            Map<String, INDArray> result = sd.output(inputs, outputs);
            Map<String, INDArray> copy = new LinkedHashMap<>();
            for (String name : outputs) copy.put(name, result.get(name).dup());
            return copy;
        }, testName + " settle after override");
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String compiled = handle.segmentCompiledBackend(segment);
            assertTrue(compiled != null && compiled.contains(MLX),
                    testName + ": segment " + segment + " was not compiled by " + MLX + ", was " + compiled);
            String audit = handle.segmentCompilationAudit(segment);
            assertTrue(audit != null && audit.contains("\"wasCompiled\":true"),
                    testName + ": the lane did not compile segment " + segment + ": " + audit);
            assertFalse(audit.contains("\"isNativeHandled\":true"),
                    testName + ": a native supplier ran inside segment " + segment + ": " + audit);
        }
        return actual;
    }

    // ── 13. the device class a slot's profile states ────────────────────────────────────────────

    /** "COVERAGE_LANE_PROFILES mlx <device id>...": the profiles the catalog evaluates the lane under. */
    private static final Pattern LANE_PROFILES_LINE =
            Pattern.compile("^COVERAGE_LANE_PROFILES " + Pattern.quote(ENGINE) + "(?: (.*))?$", Pattern.MULTILINE);

    /** The device ids the lane is evaluated under: its canonical samples and every device its backend registered. */
    private static List<String> laneProfileDevices() {
        Matcher line = LANE_PROFILES_LINE.matcher(TranscendentalUlp.inventoryReport());
        assertTrue(line.find(), "the catalog inventory has no COVERAGE_LANE_PROFILES line for " + ENGINE);
        String devices = line.group(1) == null ? "" : line.group(1).trim();
        return devices.isEmpty() ? new ArrayList<String>() : Arrays.asList(devices.split(" "));
    }

    /**
     * The class a slot is admitted for is the class of its device profile ({@code profileIsHostClass}): the
     * profile's own {@code hostMemory} fact when it names its device, the process's class when it restricts neither
     * engine nor device ({@code DeviceProfile::unrestricted}, a host lane or an offline sample whose
     * {@code hostMemory} is false only because nothing set it). The catalog evaluates the lane only under profiles
     * that name their device -- the canonical samples {@code mlx:apple-m} and {@code mlx:cpu}, and the devices the
     * backend registered -- so each of them states the class it computes in, and no entry point of this artifact
     * presents an unrestricted profile to the lane. The branch that gives such a profile the process's class is held
     * by {@code MlxDeviceClassSourceContractTest}.
     */
    @Test
    void mlxLaneIsEvaluatedOnlyUnderProfilesThatNameTheirDevice() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " is not built into this binary/host");
        List<String> devices = laneProfileDevices();
        assertTrue(devices.containsAll(Arrays.asList("mlx:apple-m", "mlx:cpu")),
                "the lane's canonical samples are missing from " + devices);
        for (String device : devices) {
            assertTrue(device.startsWith(ENGINE + ":"),
                    "the lane is evaluated under a profile that names no device: '" + device + "' in " + devices);
        }
    }

    /**
     * The device a backend registers states the class of the stream it chose for it: MLX's CPU backend registers
     * {@code mlx:CPU:<ordinal>}, a GPU backend {@code mlx:Metal:<ordinal>} or {@code mlx:CUDA:<ordinal>}. That is
     * the class every table is built for ({@code mlxregion::processDeviceIsHost()}, the class the catalog's
     * transcendental evaluator reports) and the class a profile that names no device takes, so a registered device,
     * the tables and an unrestricted profile agree on it on every host.
     */
    @Test
    void mlxRegisteredDeviceStatesTheClassTheTablesAreBuiltFor() {
        assumeTrue(laneAvailableOnThisHost(), MLX + " is not built into this binary/host");
        List<String> devices = laneProfileDevices();
        boolean registeredHost = false;
        for (String device : devices) {
            if (device.startsWith(ENGINE + ":CPU:")) registeredHost = true;
        }
        assertEquals(!deviceClassIsGpu(), registeredHost,
                "the registered MLX device states a class other than the process's (GPU class: " + deviceClassIsGpu()
                        + "): " + devices);
    }
}
