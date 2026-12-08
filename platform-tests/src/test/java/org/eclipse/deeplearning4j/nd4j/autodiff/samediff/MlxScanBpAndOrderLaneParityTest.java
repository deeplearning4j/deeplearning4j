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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBpScan;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The prefix-scan family and the top-k rows on the MLX lane: {@code cumsum}, {@code cumprod} and the three scan
 * gradients ({@code cumsum_bp}, {@code cumprod_bp}, {@code cumprod_bp_scan}), then {@code top_k} and {@code in_top_k}.
 *
 * <p>MLX is a whole-space lane. A scan folds each line of the scanned axis serially from the fold's identity, in the
 * order native's own loop visits it, so the lane runs the central serial scan over whole tensors; it never reassociates
 * a float sum or product. The top-k rows are the pair sort's own ranking taken to its first {@code k} positions: value
 * descending, NaN above every value, a tie to the lower index, so one index array answers the values, the indices and
 * {@code in_top_k}'s membership alike. Every output is compared to native's eager result bit for bit: a flipped zero
 * sign, a lost NaN or a reordered tie fails.
 *
 * <p>What runs where:
 * <ul>
 *   <li>Any host whose MLX lane is available, including nd4j-native on Linux with MLX's CPU backend: every case below,
 *       with the segment pinned to the lane and compiled with no native supplier inside.</li>
 *   <li>Any build whose artifact registers the StableHLO engine's tables: the census cells for the same rows. The
 *       StableHLO execution path needs a PJRT device and is covered with the TPU backend's own tests.</li>
 * </ul>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class MlxScanBpAndOrderLaneParityTest {

    private static final String MLX = WholeSpaceLaneRun.MLX;
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.DOUBLE};
    private static final DataType[] TARGET_TYPES = {DataType.INT32, DataType.INT64};
    private static final List<String> LANE_ROWS = Arrays.asList(
            "cumsum", "cumprod", "cumsum_bp", "cumprod_bp", "cumprod_bp_scan", "top_k", "in_top_k");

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

    // ── 1. what the lanes' tables declare ───────────────────────────────────────────────────────

    static Stream<Arguments> censusCells() {
        List<Arguments> cells = new ArrayList<>();
        for (String row : LANE_ROWS)
            for (DataType dtype : DTYPES) cells.add(Arguments.of(row, dtype));
        return cells.stream();
    }

    /** The scan and top-k rows are IMPLEMENTED by the MLX lane: the verdict is its own typed admission. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("censusCells")
    void mlxAdmitsTheScanAndOrderRowsCentrally(String row, DataType dtype) {
        WholeSpaceLaneRun.assertMlxAdmitsCentrally(row, dtype);
    }

    /** The same rows on the StableHLO lowering: serial scans and the sort statements, never a native region. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("censusCells")
    void stableHloAdmitsTheScanAndOrderRowsCentrally(String row, DataType dtype) {
        WholeSpaceLaneRun.assertStableHloAdmitsCentrally(row, dtype);
    }

    // ── running a graph against native ──────────────────────────────────────────────────────────

    /**
     * Native's eager result and the MLX lane's for the same graph, built twice so neither run sees the other's
     * state, compared bit for bit on every named output.
     */
    private static void assertLaneMatchesNative(String testName, Supplier<SameDiff> graph,
                                                Map<String, INDArray> inputs, String... outputs) {
        assumeTrue(WholeSpaceLaneRun.mlxAvailableOnThisHost(), testName + ": " + MLX + " is not built into this binary/host");
        Map<String, INDArray> expected;
        try (SameDiff eager = graph.get()) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), outputs);
        }
        Map<String, INDArray> actual;
        try (SameDiff sd = graph.get()) {
            actual = WholeSpaceLaneRun.runMlxPinned(testName, sd, inputs, WholeSpaceLaneRun.noGenerator(), outputs);
        }
        for (String name : outputs)
            WholeSpaceLaneRun.assertBitExact(testName + " " + name, expected.get(name), actual.get(name));
    }

    // ── 2. the scan gradients ───────────────────────────────────────────────────────────────────

    private enum BpKind {
        CUMSUM_BP("cumsum_bp"), CUMPROD_BP("cumprod_bp"), CUMPROD_BP_SCAN("cumprod_bp_scan");

        final String row;

        BpKind(String row) {
            this.row = row;
        }

        SDVariable build(SameDiff sd, SDVariable x, SDVariable g, boolean exclusive, boolean reverse, long[] axes) {
            switch (this) {
                case CUMSUM_BP:
                    return new CumSumBp(sd, x, g, exclusive, reverse, axes).outputVariable();
                case CUMPROD_BP:
                    return new CumProdBp(sd, x, g, exclusive, reverse, axes).outputVariable();
                default:
                    return new CumProdBpScan(sd, x, g, exclusive, reverse, axes).outputVariable();
            }
        }
    }

    /** Where a scan runs: the operand shapes and the scanned axes ({@code {}} is the whole flattened array). */
    private static final class BpLayout {
        final String name;
        final long[] shape;
        final long[] gradShape;
        final long[] axes;
        /** Whether DOUBLE also runs: the longer lines, where a different association shows up in the low bits. */
        final boolean doubleToo;
        /** A single-element gradient broadcast against every position: only the two product expansions read it so. */
        final boolean expansionsOnly;

        BpLayout(String name, long[] shape, long[] gradShape, long[] axes, boolean doubleToo, boolean expansionsOnly) {
            this.name = name;
            this.shape = shape;
            this.gradShape = gradShape;
            this.axes = axes;
            this.doubleToo = doubleToo;
            this.expansionsOnly = expansionsOnly;
        }
    }

    private static final class BpCase {
        final BpKind kind;
        final BpLayout layout;
        final boolean exclusive;
        final boolean reverse;
        final String pattern;

        BpCase(BpKind kind, BpLayout layout, boolean exclusive, boolean reverse, String pattern) {
            this.kind = kind;
            this.layout = layout;
            this.exclusive = exclusive;
            this.reverse = reverse;
            this.pattern = pattern;
        }

        long seed() {
            return toString().hashCode();
        }

        @Override
        public String toString() {
            return kind.row + " " + layout.name + (exclusive ? " exclusive" : " inclusive")
                    + (reverse ? " reverse" : " forward") + " " + pattern;
        }
    }

    private static List<BpLayout> bpLayouts() {
        List<BpLayout> layouts = new ArrayList<>();
        layouts.add(new BpLayout("single", new long[]{1}, new long[]{1}, new long[]{0}, false, false));
        layouts.add(new BpLayout("pair", new long[]{2}, new long[]{2}, new long[]{0}, false, false));
        layouts.add(new BpLayout("vector17", new long[]{17}, new long[]{17}, new long[]{0}, true, false));
        layouts.add(new BpLayout("vector40", new long[]{40}, new long[]{40}, new long[]{0}, true, false));
        layouts.add(new BpLayout("rows axis0", new long[]{3, 5}, new long[]{3, 5}, new long[]{0}, false, false));
        layouts.add(new BpLayout("rows axis1", new long[]{3, 5}, new long[]{3, 5}, new long[]{1}, false, false));
        layouts.add(new BpLayout("negative axis", new long[]{4, 17}, new long[]{4, 17}, new long[]{-1}, true, false));
        layouts.add(new BpLayout("whole array", new long[]{4, 17}, new long[]{4, 17}, new long[0], true, false));
        layouts.add(new BpLayout("scalar gradient", new long[]{4, 17}, new long[]{1}, new long[]{-1}, true, true));
        layouts.add(new BpLayout("scalar gradient whole", new long[]{4, 17}, new long[]{1}, new long[0], true, true));
        return layouts;
    }

    /** Every kind over every layout and every (exclusive, reverse) pair; the data pattern rotates across the pairs. */
    private static List<BpCase> bpCases() {
        final String[] patterns = {"regular", "zeros", "nan", "negative zeros"};
        List<BpCase> cases = new ArrayList<>();
        List<BpLayout> layouts = bpLayouts();
        for (BpKind kind : BpKind.values()) {
            for (int l = 0; l < layouts.size(); l++) {
                BpLayout layout = layouts.get(l);
                if (layout.expansionsOnly && kind == BpKind.CUMSUM_BP) continue;
                int pair = 0;
                for (boolean exclusive : new boolean[]{false, true}) {
                    for (boolean reverse : new boolean[]{false, true}) {
                        cases.add(new BpCase(kind, layout, exclusive, reverse, patterns[(l + pair) % patterns.length]));
                        pair++;
                    }
                }
            }
        }
        return cases;
    }

    static Stream<Arguments> bpArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (BpCase c : bpCases())
                if (dtype == DataType.FLOAT || c.layout.doubleToo) arguments.add(Arguments.of(dtype, c));
        return arguments.stream();
    }

    /**
     * The operand x of the pattern: well-conditioned for the sum (cumsum_bp reads only its shape), factors near one
     * for the products so the running product rounds at every step instead of overflowing, then zeros (a zero factor is
     * exact, never a division), a NaN inside, and a negative zero where the fold's identity seed decides the sign.
     */
    private static double[] xValues(BpCase c, int count) {
        double[] values = c.kind == BpKind.CUMSUM_BP ? WholeSpaceLaneRun.mixedMagnitudes(c.seed(), count)
                : WholeSpaceLaneRun.nearOne(c.seed(), count);
        switch (c.pattern) {
            case "zeros":
                for (int i = 2; i < count; i += 5) values[i] = 0.0;
                values[0] = -0.0;
                if (count > 3) values[count - 2] = 0.0;
                break;
            case "nan":
                values[count / 2] = Double.NaN;
                break;
            default:
                break;
        }
        return values;
    }

    /** The gradient of the pattern: signed values, a NaN at the last position, or negative zeros throughout. */
    private static double[] gradValues(BpCase c, int count) {
        double[] values = WholeSpaceLaneRun.signedUniform(c.seed() + 7L, count);
        switch (c.pattern) {
            case "zeros":
                values[0] = -0.0;
                break;
            case "nan":
                values[count - 1] = Double.NaN;
                break;
            case "negative zeros":
                Arrays.fill(values, -0.0);
                break;
            default:
                break;
        }
        return values;
    }

    private static SameDiff bpGraph(DataType dtype, BpCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, c.layout.shape);
        SDVariable g = sd.placeHolder("g", dtype, c.layout.gradShape);
        c.kind.build(sd, x, g, c.exclusive, c.reverse, c.layout.axes).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> bpInputs(DataType dtype, BpCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xValues(c, WholeSpaceLaneRun.elementCount(c.layout.shape)), dtype,
                c.layout.shape));
        inputs.put("g", WholeSpaceLaneRun.array(gradValues(c, WholeSpaceLaneRun.elementCount(c.layout.gradShape)),
                dtype, c.layout.gradShape));
        return inputs;
    }

    /**
     * The three scan gradients through the lane's serial scan: {@code cumsum_bp} is the opposite-direction sum of the
     * gradient, {@code cumprod_bp} multiplies the exclusive prefix product P by the affine recurrence S that never
     * divides by x, and {@code cumprod_bp_scan} is S alone. The cases span a single element, a pair, lines past one
     * vector's width, either axis of a matrix, a negative axis, the whole flattened array and a single-element gradient
     * broadcast over every position, in all four (exclusive, reverse) forms.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("bpArguments")
    void mlxScanGradientMatchesNative(DataType dtype, BpCase c) {
        assertLaneMatchesNative(MLX + " " + dtype + " " + c, () -> bpGraph(dtype, c), bpInputs(dtype, c), "out");
    }

    // ── 2b. the affine recurrence at a long extent ──────────────────────────────────────────────

    /** The scanned extents: the unroll bound itself, one past it, and far past it. */
    private static final int[] AFFINE_EXTENTS = {16, 17, 4096};
    /** MlxKernelRegion.h's kUnrollBound: a serial region up to this extent is one MLX node per step. */
    private static final int REGION_UNROLL_BOUND = 16;
    /**
     * The most MLX nodes a region past the unroll bound may hold: one host primitive (or one kernel launch) and the
     * layout nodes around it, whatever the extent. The per-position form this replaced held three statements for
     * each of the 4096 positions.
     */
    private static final long MAX_LONG_EXTENT_NODES = 32;

    static Stream<Arguments> affineExtentArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (BpKind kind : new BpKind[]{BpKind.CUMPROD_BP, BpKind.CUMPROD_BP_SCAN})
                for (boolean flipped : new boolean[]{false, true}) arguments.add(Arguments.of(dtype, kind, flipped));
        return arguments.stream();
    }

    /**
     * {@code cumprod_bp} and {@code cumprod_bp_scan} carry the affine recurrence S[k] = a[k] * S[k-1] + b[k] along
     * the scanned axis, the multiply rounded before the add. Their MLX realization is the ordered affine scan region
     * ({@code MlxKernelRegion.h}), whose strategy depends on the extent and the stream alone: unrolled up to the
     * bound, then one serial host primitive on MLX's CPU backend or one device thread per line on a GPU stream.
     *
     * <p>Each case runs a 3 x extent operand at the bound (16), one past it (17) and far past it (4096), in the
     * plain form and in the exclusive + reverse form (whose operands the hook lags and flips). Every result is
     * bit-exact with native's serial scan, and the size of what the region built is read back from the lane's own
     * report (DSP diagnostics, category JIT, the {@code mlx.region} event): the bound extent is unrolled, the longer
     * ones are never unrolled, and the longest holds exactly as many nodes as the shortest of them and no more than
     * {@link #MAX_LONG_EXTENT_NODES} -- independent of the scanned extent.
     */
    @ParameterizedTest(name = "{0}/{1}/flipped={2}")
    @MethodSource("affineExtentArguments")
    void mlxAffineScanIsBitExactAtLongExtentsInABoundedNumberOfNodes(DataType dtype, BpKind kind, boolean flipped) {
        assumeTrue(WholeSpaceLaneRun.mlxAvailableOnThisHost(), MLX + " is not built into this binary/host");
        Map<Integer, List<WholeSpaceLaneRun.MlxRegion>> builtByExtent = new LinkedHashMap<>();
        for (int extent : AFFINE_EXTENTS) {
            BpLayout layout = new BpLayout("extent " + extent, new long[]{3, extent}, new long[]{3, extent},
                    new long[]{1}, true, false);
            BpCase c = new BpCase(kind, layout, flipped, flipped, "regular");
            String testName = MLX + " " + dtype + " " + c;
            List<WholeSpaceLaneRun.MlxRegion> built = WholeSpaceLaneRun.recordMlxRegions("affine_scan",
                    () -> assertLaneMatchesNative(testName, () -> bpGraph(dtype, c), bpInputs(dtype, c), "out"));
            builtByExtent.put(extent, WholeSpaceLaneRun.regionsAtExtent(built, extent));
        }

        String name = MLX + " " + dtype + " " + kind.row + (flipped ? " exclusive reverse" : " inclusive forward");
        for (int extent : AFFINE_EXTENTS) {
            List<WholeSpaceLaneRun.MlxRegion> built = builtByExtent.get(extent);
            assertFalse(built.isEmpty(), name + ": the lane reported no affine scan region of extent " + extent
                    + " (the recurrence must reach the ordered affine scan region)");
            for (WholeSpaceLaneRun.MlxRegion region : built) {
                assertEquals(built.get(0).strategy, region.strategy,
                        name + ": extent " + extent + " was realized two ways: " + built);
                assertEquals(built.get(0).nodes, region.nodes,
                        name + ": extent " + extent + " held a different node count in two emissions: " + built);
            }
        }
        WholeSpaceLaneRun.MlxRegion atBound = builtByExtent.get(REGION_UNROLL_BOUND).get(0);
        WholeSpaceLaneRun.MlxRegion pastBound = builtByExtent.get(REGION_UNROLL_BOUND + 1).get(0);
        WholeSpaceLaneRun.MlxRegion longest = builtByExtent.get(4096).get(0);
        if (dtype == DataType.DOUBLE && WholeSpaceLaneRun.mlxIsMetalGpu()) {
            // Soft binary64 (FP64_SOFT_EXACT) on Metal GPU runs DEVICE_KERNEL at every extent rather than
            // unrolling 16 uint64 soft-arithmetic steps into hundreds of MLX nodes.
            assertEquals("DEVICE_KERNEL", atBound.strategy,
                    name + ": soft binary64 on Metal GPU uses DEVICE_KERNEL at the unroll bound");
            assertEquals(atBound.nodes, longest.nodes,
                    name + ": soft binary64 DEVICE_KERNEL node count must not grow with extent (" + atBound + " vs " + longest + ")");
        } else {
            assertEquals("UNROLL", atBound.strategy, name + ": an extent at the bound is one node per step");
        }
        assertNotEquals("UNROLL", pastBound.strategy, name + ": an extent past the bound must not unroll");
        assertEquals(pastBound.strategy, longest.strategy, name + ": the strategy follows the stream, not the extent");
        assertEquals(pastBound.nodes, longest.nodes,
                name + ": a longer extent must not build more nodes (" + pastBound + " vs " + longest + ")");
        assertTrue(longest.nodes <= MAX_LONG_EXTENT_NODES,
                name + ": the region built " + longest.nodes + " nodes for extent 4096, more than " + MAX_LONG_EXTENT_NODES);
    }

    // ── 3. top_k and in_top_k ───────────────────────────────────────────────────────────────────

    /**
     * {@code rows * width} keys (row-major) of the named pattern. Ties are the point of most of them: a tie goes to
     * the lower index, NaN ranks above every value (+infinity included), and +0.0 and -0.0 are equal keys.
     */
    private static double[] orderKeys(String pattern, int rows, int width, long seed) {
        Random random = new Random(seed);
        final double[] levels = {-1.0, 0.0, 0.5, 2.0};
        final double[] extremes = {Double.NaN, Double.POSITIVE_INFINITY, 5.0, Double.NEGATIVE_INFINITY, 0.0};
        double[] values = new double[rows * width];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < width; c++) {
                final int i = r * width + c;
                switch (pattern) {
                    case "distinct":
                        values[i] = random.nextGaussian() * 3.0;
                        break;
                    case "ties":
                        values[i] = levels[random.nextInt(levels.length)];
                        break;
                    case "two levels":
                        values[i] = random.nextBoolean() ? 1.0 : 0.0;
                        break;
                    case "all equal":
                        values[i] = 0.25;
                        break;
                    case "nan":
                        values[i] = (r + c) % 3 == 0 ? Double.NaN : levels[random.nextInt(levels.length)];
                        break;
                    case "all nan":
                        values[i] = Double.NaN;
                        break;
                    case "nan and infinity":
                        values[i] = extremes[random.nextInt(extremes.length)];
                        break;
                    case "signed zeros":
                        values[i] = random.nextBoolean() ? 0.0 : -0.0;
                        break;
                    case "descending":
                        values[i] = width - c;
                        break;
                    case "ascending":
                        values[i] = c;
                        break;
                    default:
                        throw new IllegalArgumentException("no key pattern named " + pattern);
                }
            }
        }
        return values;
    }

    private static final class TopKCase {
        final String name;
        final long[] shape;
        final int k;
        final boolean sorted;
        final String pattern;

        TopKCase(String name, long[] shape, int k, boolean sorted, String pattern) {
            this.name = name;
            this.shape = shape;
            this.k = k;
            this.sorted = sorted;
            this.pattern = pattern;
        }

        int width() {
            return Math.toIntExact(shape[shape.length - 1]);
        }

        int rows() {
            return WholeSpaceLaneRun.elementCount(shape) / width();
        }

        @Override
        public String toString() {
            return name + " " + (sorted ? "sorted" : "index order");
        }
    }

    private static List<TopKCase> topKCases() {
        final String[] patterns = {"distinct", "ties", "two levels", "all equal", "nan", "all nan",
                "nan and infinity", "signed zeros", "descending", "ascending"};
        List<TopKCase> cases = new ArrayList<>();
        for (String pattern : patterns) {
            cases.add(new TopKCase(pattern + " 3x8 k1", new long[]{3, 8}, 1, true, pattern));
            cases.add(new TopKCase(pattern + " 5x33 k1", new long[]{5, 33}, 1, true, pattern));
            for (boolean sorted : new boolean[]{true, false}) {
                cases.add(new TopKCase(pattern + " 3x8 k3", new long[]{3, 8}, 3, sorted, pattern));
                cases.add(new TopKCase(pattern + " 3x8 whole row", new long[]{3, 8}, 8, sorted, pattern));
                cases.add(new TopKCase(pattern + " 5x33 k5", new long[]{5, 33}, 5, sorted, pattern));
                cases.add(new TopKCase(pattern + " 5x33 whole row", new long[]{5, 33}, 33, sorted, pattern));
            }
        }
        cases.add(new TopKCase("distinct 1x1", new long[]{1, 1}, 1, true, "distinct"));
        cases.add(new TopKCase("all nan 1x1", new long[]{1, 1}, 1, true, "all nan"));
        for (String pattern : new String[]{"ties", "nan"}) {
            for (boolean sorted : new boolean[]{true, false}) {
                cases.add(new TopKCase(pattern + " rank 1", new long[]{9}, 4, sorted, pattern));
                cases.add(new TopKCase(pattern + " rank 3", new long[]{2, 3, 6}, 2, sorted, pattern));
            }
        }
        return cases;
    }

    static Stream<Arguments> topKArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (TopKCase c : topKCases()) arguments.add(Arguments.of(dtype, c));
        return arguments.stream();
    }

    private static SameDiff topKGraph(DataType dtype, TopKCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, c.shape);
        SDVariable[] outputs = new TopK(sd, x, c.k, c.sorted).outputVariables();
        outputs[0].rename("values");
        outputs[1].rename("indices");
        sd.setOutputs("values", "indices");
        return sd;
    }

    /**
     * {@code top_k}: the k highest-ranked elements of each row along the last axis, as values and as indices. With
     * {@code sorted} they come in rank order; without it the same selected set comes in ascending index order. Ties,
     * NaN above everything, infinities, signed zeros and a k from one up to the whole row.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("topKArguments")
    void mlxTopKMatchesNative(DataType dtype, TopKCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows(), c.width(), c.name.hashCode()), dtype,
                c.shape));
        assertLaneMatchesNative(MLX + " top_k " + dtype + " " + c, () -> topKGraph(dtype, c), inputs, "values",
                "indices");
    }

    private static final class InTopKCase {
        final String name;
        final int rows;
        final int width;
        final int k;
        final String pattern;
        /** "diagonal" (row r asks about column r), "spread" (a stride through the columns) or "out of range". */
        final String targets;

        InTopKCase(String name, int rows, int width, int k, String pattern, String targets) {
            this.name = name;
            this.rows = rows;
            this.width = width;
            this.k = k;
            this.pattern = pattern;
            this.targets = targets;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static List<InTopKCase> inTopKCases() {
        final String[] patterns = {"distinct", "ties", "two levels", "all equal", "nan", "nan and infinity",
                "signed zeros"};
        List<InTopKCase> cases = new ArrayList<>();
        for (String pattern : patterns)
            for (int k : new int[]{1, 3, 6})
                cases.add(new InTopKCase(pattern + " 6x6 k" + k, 6, 6, k, pattern, "diagonal"));
        for (String pattern : new String[]{"distinct", "ties"})
            for (int k : new int[]{1, 3})
                cases.add(new InTopKCase(pattern + " out of range k" + k, 5, 7, k, pattern, "out of range"));
        cases.add(new InTopKCase("ties spread 9x33 k4", 9, 33, 4, "ties", "spread"));
        return cases;
    }

    static Stream<Arguments> inTopKArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (DataType targetType : TARGET_TYPES)
                for (InTopKCase c : inTopKCases()) arguments.add(Arguments.of(dtype, targetType, c));
        return arguments.stream();
    }

    /** The column each row asks about; an out-of-range target is below zero, at the width or past it. */
    private static long[] targetColumns(InTopKCase c) {
        long[] targets = new long[c.rows];
        final long[] outOfRange = {-1L, c.width, c.width + 3L, 0L, c.width - 1L};
        for (int r = 0; r < c.rows; r++) {
            switch (c.targets) {
                case "out of range":
                    targets[r] = outOfRange[r % outOfRange.length];
                    break;
                case "spread":
                    targets[r] = (r * 5L + 1L) % c.width;
                    break;
                default:
                    targets[r] = r % c.width;
                    break;
            }
        }
        return targets;
    }

    private static SameDiff inTopKGraph(DataType dtype, DataType targetType, InTopKCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable predictions = sd.placeHolder("predictions", dtype, c.rows, c.width);
        SDVariable targets = sd.placeHolder("targets", targetType, c.rows);
        new InTopK(sd, predictions, targets, c.k).outputVariables()[0].rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * {@code in_top_k}: whether each row's target column is among the row's k highest-ranked elements, by the same
     * ranking {@code top_k} selects with. A tie at the k-th place goes to the lower index, a NaN prediction ranks above
     * every value, and a target below zero or at or past the width reads false.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("inTopKArguments")
    void mlxInTopKMatchesNative(DataType dtype, DataType targetType, InTopKCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("predictions", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows, c.width, c.name.hashCode()),
                dtype, c.rows, c.width));
        inputs.put("targets", Nd4j.createFromArray(targetColumns(c)).castTo(targetType));
        assertLaneMatchesNative(MLX + " in_top_k " + dtype + "/" + targetType + " " + c,
                () -> inTopKGraph(dtype, targetType, c), inputs, "out");
    }

    // ── 4. the TAD sorts over several dimensions ────────────────────────────────────────────────

    /**
     * A TAD sort's operand shape and the dimensions it sorts over. Native sorts each tensor along those dimensions as
     * one line, visiting the sorted dimensions in C order whatever order the list names them in, so a tie keeps that
     * logical order in either direction.
     */
    private static final class TadSortLayout {
        final String name;
        final long[] shape;
        final long[] dims;

        TadSortLayout(String name, long[] shape, long... dims) {
            this.name = name;
            this.shape = shape;
            this.dims = dims;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final TadSortLayout[] TAD_SORT_LAYOUTS = {
            new TadSortLayout("2x3x4 over 1,2", new long[]{2, 3, 4}, 1, 2),
            new TadSortLayout("2x3x4 over 0,2", new long[]{2, 3, 4}, 0, 2),
            new TadSortLayout("2x3x4 over 0,1", new long[]{2, 3, 4}, 0, 1),
            new TadSortLayout("2x3x4 over 2,1", new long[]{2, 3, 4}, 2, 1),
            new TadSortLayout("2x3x4 over all", new long[]{2, 3, 4}, 0, 1, 2),
            new TadSortLayout("2x3x2x5 over 1,3", new long[]{2, 3, 2, 5}, 1, 3)};

    static Stream<Arguments> tadSortArguments() {
        final String[] patterns = {"distinct", "ties", "nan", "nan and infinity", "signed zeros"};
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (TadSortLayout layout : TAD_SORT_LAYOUTS)
                for (String pattern : patterns)
                    for (boolean descending : new boolean[]{false, true})
                        arguments.add(Arguments.of(dtype, layout, pattern, descending));
        return arguments.stream();
    }

    private static SameDiff tadSortGraph(DataType dtype, TadSortLayout layout, boolean descending) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, layout.shape);
        new LegacySortTad(sd, x, descending, layout.dims).outputVariable().rename("sorted");
        sd.setOutputs("sorted");
        return sd;
    }

    /**
     * {@code legacy_sort_tad} over two or more dimensions: every tensor along them sorted as one line, the other
     * dimensions never mixed. Ties and signed zeros show whether the line's logical order survives the merge, NaN
     * ranks above every value in either direction.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}/descending={3}")
    @MethodSource("tadSortArguments")
    void mlxMultiAxisTadSortMatchesNative(DataType dtype, TadSortLayout layout, String pattern, boolean descending) {
        final int count = WholeSpaceLaneRun.elementCount(layout.shape);
        final String name = MLX + " legacy_sort_tad " + dtype + " " + layout + " " + pattern
                + (descending ? " descending" : " ascending");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(pattern, 1, count, name.hashCode()), dtype, layout.shape));
        assertLaneMatchesNative(name, () -> tadSortGraph(dtype, layout, descending), inputs, "sorted");
    }

    static Stream<Arguments> tadSortByKeyArguments() {
        final String[] patterns = {"distinct", "ties", "nan"};
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (DataType valueType : new DataType[]{dtype, DataType.INT64})
                for (TadSortLayout layout : TAD_SORT_LAYOUTS)
                    for (String pattern : patterns)
                        for (boolean descending : new boolean[]{false, true})
                            arguments.add(Arguments.of(dtype, valueType, layout, pattern, descending));
        return arguments.stream();
    }

    private static SameDiff tadSortByKeyGraph(DataType dtype, DataType valueType, TadSortLayout layout,
                                              boolean descending) {
        SameDiff sd = SameDiff.create();
        SDVariable keys = sd.placeHolder("keys", dtype, layout.shape);
        SDVariable values = sd.placeHolder("values", valueType, layout.shape);
        SDVariable[] outputs = new LegacySortTadByKey(sd, keys, values, descending, layout.dims).outputVariables();
        outputs[0].rename("sortedKeys");
        outputs[1].rename("sortedValues");
        sd.setOutputs("sortedKeys", "sortedValues");
        return sd;
    }

    /**
     * {@code legacy_sort_tad_by_key} over two or more dimensions: the values carry each element's own position, so
     * the companion must come back through the same merge and restore as the keys or the permutation shows it.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}/{3}/descending={4}")
    @MethodSource("tadSortByKeyArguments")
    void mlxMultiAxisTadSortByKeyMatchesNative(DataType dtype, DataType valueType, TadSortLayout layout,
                                               String pattern, boolean descending) {
        final int count = WholeSpaceLaneRun.elementCount(layout.shape);
        final String name = MLX + " legacy_sort_tad_by_key " + dtype + "/" + valueType + " " + layout + " " + pattern
                + (descending ? " descending" : " ascending");
        double[] positions = new double[count];
        for (int i = 0; i < count; i++) positions[i] = i;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("keys", WholeSpaceLaneRun.array(orderKeys(pattern, 1, count, name.hashCode()), dtype, layout.shape));
        inputs.put("values", Nd4j.createFromArray(positions).reshape(layout.shape).castTo(valueType));
        assertLaneMatchesNative(name, () -> tadSortByKeyGraph(dtype, valueType, layout, descending), inputs,
                "sortedKeys", "sortedValues");
    }
}
