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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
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
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The central ORDER/1 region (ADR-0159 G8) on the OpenVINO lane: {@code top_k} and the {@code legacy_sort} family
 * (whole line, along one axis, each single and paired with a companion) translated onto {@code
 * ov::op::v11::TopK} by {@code OpenVinoKernelExprLane.cpp}'s {@code openVinoOrderRegion} (ADR-0184: OpenVINO is a
 * delegation lane, its opset the vendor op list).
 *
 * <p>The order is the central contract's, not the plugin's: {@code top_k} ranks value descending with NaN above every
 * value and a tie to the LOWER index; a sort is ascending or descending with NaN the greatest value and a tie kept in
 * input order. {@code sortedOrder} states that permutation (a stable TopK, the NaN columns regrouped) and every element
 * then moves through GatherElements, so each case below is compared to native's eager result BIT FOR BIT: a flipped
 * zero sign, a lost NaN, a reordered tie or a rounded value fails.
 *
 * <p>Every case pins the segment to the OpenVINO backend, executes it until the lane ran it and requires the compile
 * audit to show the lane compiled the op itself ({@code wasCompiled}, not {@code isNativeHandled}): the lane has no
 * native region to supply an op. A row the translation does not state (in_top_k, a sort over several axes, an 8-byte
 * companion) is declined centrally and runs native elsewhere, so it has no case here.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=OpenVinoOrderParityTest \
 *       2&gt;&amp;1 | tee /tmp/openvino-order-parity.log
 * </pre>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class OpenVinoOrderParityTest {

    private static final String OPENVINO = "OpenVINO";
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.INT32};
    private static final String[] FLOAT_PATTERNS = {"distinct", "ties", "two levels", "all equal", "nan", "all nan",
            "nan and infinity", "signed zeros", "descending", "ascending"};
    private static final String[] INTEGER_PATTERNS = {"distinct", "ties", "two levels", "all equal", "descending",
            "ascending"};

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"),
                "HAVE_OPENVINO is not compiled into this build");
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    // ── running a graph against native ──────────────────────────────────────────────────────────

    private static Map<String, INDArray> duplicated(Map<String, INDArray> outputs, String... names) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (String name : names) {
            INDArray value = outputs.get(name);
            assertTrue(value != null, "the graph produced no output named " + name);
            copy.put(name, value.dup());
        }
        return copy;
    }

    /**
     * The graph's segment 0 pinned to the OpenVINO backend and executed until the lane ran it. The segment's compile
     * audit must show the lane compiled it with no native supplier inside.
     */
    private static Map<String, INDArray> runOpenVinoPinned(String testName, SameDiff sd, Map<String, INDArray> inputs,
                                                           String... outputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, outputs);

        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, testName + " warm-up");
        assertTrue(handle.availableBackends().contains(OPENVINO),
                testName + ": the OpenVINO lane is unavailable: " + handle.availableBackends());
        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, OPENVINO);
        handle.invalidateSegmentCache(0);

        Map<String, INDArray> actual = DspPlanCompilation.executeUntilLaneExecuted(handle, () -> { },
                () -> duplicated(sd.output(inputs, outputs), outputs), DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                testName + " settle after override");
        String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(OPENVINO),
                testName + ": segment 0 was not compiled by " + OPENVINO + ", was " + compiled);
        String audit = handle.segmentCompilationAudit(0);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true"),
                testName + ": the lane did not compile segment 0: " + audit);
        assertFalse(audit.contains("\"isNativeHandled\":true"),
                testName + ": a native supplier ran inside the OpenVINO segment: " + audit);
        return actual;
    }

    /** Native's eager result and the OpenVINO lane's for the same graph, built twice so neither run sees the other's
     *  state, compared bit for bit on every named output. */
    private static void assertLaneMatchesNative(String testName, Supplier<SameDiff> graph,
                                                Map<String, INDArray> inputs, String... outputs) {
        Map<String, INDArray> expected;
        try (SameDiff eager = graph.get()) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), outputs);
        }
        Map<String, INDArray> actual;
        try (SameDiff sd = graph.get()) {
            actual = runOpenVinoPinned(testName, sd, inputs, outputs);
        }
        for (String name : outputs)
            WholeSpaceLaneRun.assertBitExact(testName + " " + name, expected.get(name), actual.get(name));
    }

    // ── data ────────────────────────────────────────────────────────────────────────────────────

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
                        values[i] = Math.rint(random.nextGaussian() * 300.0) / 100.0;
                        break;
                    case "ties":
                        values[i] = levels[random.nextInt(levels.length)];
                        break;
                    case "two levels":
                        values[i] = random.nextBoolean() ? 1.0 : 0.0;
                        break;
                    case "all equal":
                        values[i] = 1.0;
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

    private static String[] patternsOf(DataType dtype) {
        return dtype.isFPType() ? FLOAT_PATTERNS : INTEGER_PATTERNS;
    }

    // ── top_k ───────────────────────────────────────────────────────────────────────────────────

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

    static Stream<Arguments> topKArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES) {
            for (String pattern : patternsOf(dtype)) {
                arguments.add(Arguments.of(dtype, new TopKCase(pattern + " 3x8 k1", new long[]{3, 8}, 1, true, pattern)));
                for (boolean sorted : new boolean[]{true, false}) {
                    arguments.add(Arguments.of(dtype,
                            new TopKCase(pattern + " 3x8 k3", new long[]{3, 8}, 3, sorted, pattern)));
                    arguments.add(Arguments.of(dtype,
                            new TopKCase(pattern + " 3x8 whole row", new long[]{3, 8}, 8, sorted, pattern)));
                    arguments.add(Arguments.of(dtype,
                            new TopKCase(pattern + " 5x33 k5", new long[]{5, 33}, 5, sorted, pattern)));
                }
            }
            for (String pattern : new String[]{"distinct", "ties"})
                for (boolean sorted : new boolean[]{true, false}) {
                    arguments.add(Arguments.of(dtype,
                            new TopKCase(pattern + " rank 1", new long[]{9}, 4, sorted, pattern)));
                    arguments.add(Arguments.of(dtype,
                            new TopKCase(pattern + " rank 3", new long[]{2, 3, 6}, 2, sorted, pattern)));
                }
        }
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
    void openVinoTopKMatchesNative(DataType dtype, TopKCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows(), c.width(), c.name.hashCode()), dtype,
                c.shape));
        assertLaneMatchesNative(OPENVINO + " top_k " + dtype + " " + c, () -> topKGraph(dtype, c), inputs, "values",
                "indices");
    }

    // ── the sort family ─────────────────────────────────────────────────────────────────────────

    private static final class SortCase {
        final String name;
        final long[] shape;
        final boolean descending;
        final String pattern;

        SortCase(String name, long[] shape, boolean descending, String pattern) {
            this.name = name;
            this.shape = shape;
            this.descending = descending;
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
            return name + (descending ? " descending" : " ascending");
        }
    }

    /**
     * The key patterns a VALUE sort is held to bit equality on: every pattern but the signed zeros. A value sort of
     * -0.0 beside +0.0 orders two equal keys by the implementation (the keys are values, not (key, index) pairs), so
     * only the paired sorts, whose companion pins the order of a tie, run that pattern.
     */
    private static List<String> valueSortPatterns(DataType dtype) {
        List<String> patterns = new ArrayList<>();
        for (String pattern : patternsOf(dtype))
            if (!"signed zeros".equals(pattern)) patterns.add(pattern);
        return patterns;
    }

    static Stream<Arguments> sortArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (String pattern : valueSortPatterns(dtype))
                for (boolean descending : new boolean[]{false, true}) {
                    arguments.add(Arguments.of(dtype,
                            new SortCase(pattern + " 37", new long[]{37}, descending, pattern)));
                    arguments.add(Arguments.of(dtype,
                            new SortCase(pattern + " 4x9", new long[]{4, 9}, descending, pattern)));
                }
        return arguments.stream();
    }

    /**
     * {@code legacy_sort}: the whole array sorted as one flattened line, ascending or descending, the shape kept.
     * NaN is the greatest value (last ascending, first descending).
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("sortArguments")
    void openVinoSortMatchesNative(DataType dtype, SortCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows(), c.width(), c.name.hashCode()), dtype,
                c.shape));
        assertLaneMatchesNative(OPENVINO + " legacy_sort " + dtype + " " + c, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", dtype, c.shape);
            new LegacySort(sd, x, c.descending).outputVariables()[0].rename("out");
            sd.setOutputs("out");
            return sd;
        }, inputs, "out");
    }

    static Stream<Arguments> sortTadArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (String pattern : valueSortPatterns(dtype))
                for (boolean descending : new boolean[]{false, true})
                    arguments.add(Arguments.of(dtype, new SortCase(pattern + " 5x11", new long[]{5, 11}, descending,
                            pattern)));
        return arguments.stream();
    }

    /** {@code legacy_sort_tad}: every row sorted on its own along axis 1, the rows never mixed. */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("sortTadArguments")
    void openVinoSortAlongAxisMatchesNative(DataType dtype, SortCase c) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows(), c.width(), c.name.hashCode()), dtype,
                c.shape));
        assertLaneMatchesNative(OPENVINO + " legacy_sort_tad " + dtype + " " + c, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", dtype, c.shape);
            new LegacySortTad(sd, x, c.descending, 1).outputVariables()[0].rename("out");
            sd.setOutputs("out");
            return sd;
        }, inputs, "out");
    }

    static Stream<Arguments> sortPairArguments() {
        List<Arguments> arguments = new ArrayList<>();
        for (DataType dtype : DTYPES)
            for (String pattern : new String[]{"distinct", "ties", "two levels", "all equal", "descending"})
                for (boolean descending : new boolean[]{false, true})
                    arguments.add(Arguments.of(dtype, new SortCase(pattern + " 3x10", new long[]{3, 10}, descending,
                            pattern)));
        return arguments.stream();
    }

    /**
     * {@code legacy_sort_by_key}: the keys sorted whole-array with a companion of the same dtype permuted by the SAME
     * stable permutation, so a tie keeps its input order in both outputs and the pair cannot disagree with itself.
     */
    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("sortPairArguments")
    void openVinoSortByKeyMatchesNative(DataType dtype, SortCase c) {
        final int count = WholeSpaceLaneRun.elementCount(c.shape);
        double[] companion = new double[count];
        for (int i = 0; i < count; i++) companion[i] = i + 1;
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(orderKeys(c.pattern, c.rows(), c.width(), c.name.hashCode()), dtype,
                c.shape));
        inputs.put("p", WholeSpaceLaneRun.array(companion, dtype, c.shape));
        assertLaneMatchesNative(OPENVINO + " legacy_sort_by_key " + dtype + " " + c, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", dtype, c.shape);
            SDVariable p = sd.placeHolder("p", dtype, c.shape);
            SDVariable[] outputs = new LegacySortByKey(sd, x, p, c.descending).outputVariables();
            outputs[0].rename("keys");
            outputs[1].rename("companion");
            sd.setOutputs("keys", "companion");
            return sd;
        }, inputs, "keys", "companion");
    }
}
