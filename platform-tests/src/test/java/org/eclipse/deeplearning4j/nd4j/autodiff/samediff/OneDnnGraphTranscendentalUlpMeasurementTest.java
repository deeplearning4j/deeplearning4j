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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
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
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * How far the oneDNN Graph lane's own {@code Exp} and {@code Log} partitions sit from native: the measurement a
 * per-function bound in {@code TranscendentalUlpBounds.h} is declared from (ADR-0184, the OpenVINO precedent in
 * {@link OpenVinoTranscendentalUlpMeasurementTest}). The lane maps EXP and LOG to {@code dnnl::graph::op::kind::Exp}
 * / {@code Log}, which oneDNN evaluates with its own JIT polynomials, so no ULP figure is evidence until this test has
 * measured it.
 *
 * <p>The reference is native's leaf <em>as built</em>, not a libm: the eager op with DSP off and helpers off, so
 * {@code sd_exp}'s clamp of the argument to [-88, 88] and {@code sd_log}'s zero handling are part of what the lane is
 * measured against. The target is native parity.
 *
 * <p>The domain is exhaustive:
 * <ul>
 *   <li>FLOAT: every one of the 2^32 bit patterns, chunked by binade so each run fits the fork's time limit. A
 *       binade is one (sign, biased exponent) pair, index {@code sign * 256 + exponent} in [0, 511], 2^23 patterns,
 *       run as two fixed blocks of 2^22 elements on one pinned plan. {@code -Donednn.transcendental.binades} selects
 *       the chunk: {@code <a>-<b>}, one index, or {@code all}. Without it the FLOAT probe runs the edge set only
 *       (the clamp points, the overflow and underflow thresholds, the subnormal boundaries, the specials).</li>
 *   <li>HALF and BFLOAT16: all 65,536 bit patterns, each as the exact value it holds.</li>
 * </ul>
 *
 * <p>Each chunk prints one {@code ONEDNN_GRAPH_TRANSCENDENTAL_ULP} line and appends it to
 * {@code -Donednn.transcendental.report} (default {@code target/onednn-graph-transcendental-ulp.txt}), the file a
 * declared figure cites:
 * <pre>
 *   probe=&lt;op&gt; dtype=&lt;T&gt; chunk=&lt;binade or domain&gt; elements=&lt;n&gt; ulpPairs=&lt;finite non-zero pairs&gt;
 *   maxUlpNormal=&lt;d&gt; (x, native, lane bits) maxUlpSubnormal=&lt;d&gt; (x, native, lane bits)
 *   histogram=&lt;0, 1, 2, 3, 4-8, 9-16, 17+&gt;
 *   special{nan,nanPayload,inf,flush,signedZero}=&lt;counts&gt;
 * </pre>
 * A special outcome (a NaN on one side, a different NaN payload, a different infinity, a value flushed to zero or a
 * zero of the other sign) is counted and itemised on {@code SPECIAL_PAIR} lines, never measured as a ULP: those
 * values must be native's exactly, by exact forms in the lane, never by a bound. A result native returns subnormal is
 * reported apart from the normal results, because the subnormal lattice carries fewer significant bits.
 *
 * <p>What is asserted: the lane admits each probe and runs it without a native supplier (it maps EXP and LOG, so a
 * refusal is a defect), and, once the central table declares a bound for the lane, no finite pair is farther from
 * native than that bound.
 *
 * <pre>
 *   bash tools/agent-workflow/run_test_batch.sh nd4j-native onednn-ulp-0 \
 *       --define onednn.transcendental.binades=0-127 -- OneDnnGraphTranscendentalUlpMeasurementTest
 * </pre>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class OneDnnGraphTranscendentalUlpMeasurementTest {

    private static final String TARGET = "OneDNN Graph";
    private static final String ENGINE = "onednn_graph";
    private static final String REPORT_MARKER = "ONEDNN_GRAPH_TRANSCENDENTAL_ULP";
    static final String BINADES_PROPERTY = "onednn.transcendental.binades";
    static final String REPORT_PROPERTY = "onednn.transcendental.report";
    private static final String DEFAULT_REPORT = "target/onednn-graph-transcendental-ulp.txt";
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};

    private static final int BINADE_COUNT = 512;
    private static final int MANTISSA_COUNT = 1 << 23;
    /** Two blocks per binade, one fixed length, so one pinned plan serves every block. */
    private static final int BLOCK = 1 << 22;
    private static final int SPECIAL_PAIR_LIMIT = 16;

    /**
     * The census causes (RouteVerdict.h RouteCause) of a decline the lane states from a fact measured on this build: the
     * primitive's own measured predicate, a dtype the primitive was measured not to carry exactly, a conversion the
     * lane's measured plan withholds, a vendor or device constraint. Such a probe is a truthful lane gap, reported as
     * {@code outcome=DECLINED_MEASURED_LIMIT} with the measured limit: never measured, never failed, never skipped
     * silently. Any other decline of a mapped op still fails at the pin as a defect.
     */
    private static final List<String> MEASURED_LIMIT_CAUSES = Arrays.asList("PRIMITIVE_ADMISSION", "PRIMITIVE_DTYPE",
            "LANE_TABLE_WIDEN", "LANE_TABLE_NARROW", "LIBRARY_LIMIT", "DEVICE_LIMIT");

    private static final float[] FLOAT_EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 10.0f, -10.0f,
            Float.MIN_VALUE, -Float.MIN_VALUE, Float.intBitsToFloat(0x007FFFFF), -Float.intBitsToFloat(0x007FFFFF),
            Float.MIN_NORMAL, -Float.MIN_NORMAL, 1e-30f, 1e-7f, 1e-3f, 0.1f, Float.MAX_VALUE, -Float.MAX_VALUE,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, Float.intBitsToFloat(0xFFC00000),
            Float.intBitsToFloat(0x7FC00001),
            // exp: native's clamp points and their neighbours, oneDNN's own range limits (ln FLT_MAX, ln FLT_MIN),
            // the subnormal-result range below ln FLT_MIN and the zero-result range.
            88.0f, Math.nextUp(88.0f), Math.nextDown(88.0f), -88.0f, Math.nextUp(-88.0f), Math.nextDown(-88.0f),
            87.0f, 88.5f, 88.72283f, 88.7229f, 89.0f, -87.0f, -87.33654f, -87.3366f, -90.0f, -100.0f, -103.97f,
            -104.0f, -110.0f,
            // log: one and its neighbours, where the result's relative error is unbounded
            Float.intBitsToFloat(0x3F800001), Float.intBitsToFloat(0x3F7FFFFF), 2.7182817f, 65504.0f};

    /** One op under measurement, under the op token {@link TranscendentalUlp} declares bounds by. */
    enum Probe {
        EXP("exp"),
        LOG("log");

        final String op;

        Probe(String op) {
            this.op = op;
        }

        SDVariable build(SameDiff sd, SDVariable x) {
            return this == EXP ? sd.math().exp(x) : sd.math().log(x);
        }

        @Override
        public String toString() {
            return op;
        }
    }

    private boolean prepared;
    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN");
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        prepared = true;
    }

    @AfterEach
    void tearDown() {
        if (!prepared) return;
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        prepared = false;
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (Probe probe : Probe.values()) {
            for (DataType dtype : DTYPES) cases.add(Arguments.of(probe, dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("cases")
    void measureAgainstNative(Probe probe, DataType dtype) {
        final String evaluator = TranscendentalUlp.evaluatorOf(ENGINE, inventoryReport());
        final TranscendentalUlp.Declared declared = TranscendentalUlp.declared(evaluator, probe.op, dtype,
                inventoryReport());
        final KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(probe.op, ENGINE, dtype);
        if (declinedForMeasuredLimit(cell)) {
            final String chunk = dtype != DataType.FLOAT ? "all65536" : binadeRange() == null ? "edges" : "binades";
            reportMeasuredLimit(probe, dtype, chunk, evaluator, cell);
            return;
        }
        if (dtype != DataType.FLOAT) {
            measureSixteenBit(probe, dtype, evaluator, declared);
            return;
        }
        final int[] range = binadeRange();
        if (range == null) {
            final float[] edges = FLOAT_EDGES.clone();
            final Tally tally = new Tally(DataType.FLOAT);
            try (PinnedLane lane = PinnedLane.pin(probe + "/FLOAT/edges",
                    () -> graph(probe, DataType.FLOAT, edges.length), floatInputs(edges))) {
                runFloatBlock(lane, edges, tally);
                lane.requireLaneRan();
            }
            report(probe, DataType.FLOAT, "edges", evaluator, declared, tally);
            return;
        }
        final float[] block = new float[BLOCK];
        fillBinadeBlock(range[0], 0, block);
        try (PinnedLane lane = PinnedLane.pin(probe + "/FLOAT/binade" + range[0],
                () -> graph(probe, DataType.FLOAT, BLOCK), floatInputs(block))) {
            for (int binade = range[0]; binade <= range[1]; binade++) {
                final Tally tally = new Tally(DataType.FLOAT);
                for (int start = 0; start < MANTISSA_COUNT; start += BLOCK) {
                    fillBinadeBlock(binade, start, block);
                    runFloatBlock(lane, block, tally);
                }
                lane.requireLaneRan();
                report(probe, DataType.FLOAT, binadeName(binade), evaluator, declared, tally);
            }
        }
    }

    // ── the pins ────────────────────────────────────────────────────────────────────────────────

    static Stream<Arguments> subnormalLogDomains() {
        return Stream.of(Arguments.of(DataType.FLOAT));
    }

    /**
     * The LOG leaf's subnormal form (OneDnnGraphKernelExprLane.cpp kexprLogLeaf). dnnl Log reads a subnormal's zero
     * exponent field as 2^-127 with an implied one, so it answered log(1.4e-45) = -88.0297 = -127 ln 2 where native
     * answers -103.28; that is no flush (a denormals-are-zero read answers Log(+0)). Below FLT_MIN the lane takes
     * Log(x * 2^24) - 24 ln 2, an exact scaling and one more rounding. Pinned: every positive subnormal input measured
     * is a finite result no farther from native than the normal inputs of the same run are, plus that one rounding.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("subnormalLogDomains")
    void logOfSubnormalIsNativeLog(DataType dtype) {
        // The baseline: positive normal inputs away from one, where log's relative error is unbounded (the results
        // there sit near zero, on a lattice no subnormal's log reaches).
        final List<Float> normals = new ArrayList<>();
        for (float x : FLOAT_EDGES) {
            if (x >= Float.MIN_NORMAL && x <= Float.MAX_VALUE && (x <= 0.5f || x >= 2.0f)) normals.add(x);
        }
        // A log-uniform sweep of the positive normal binades.
        for (int i = 0; i < 4096; i++) {
            final float x = (float) Math.scalb(1.0 + (i % 97) / 97.0, -126 + (i % 254));
            if (x <= 0.5f || x >= 2.0f) normals.add(x);
        }
        final List<Float> subnormals = new ArrayList<>();
        for (int bits : new int[] {0x00000001, 0x00000002, 0x00000003, 0x00012345, 0x00400000, 0x007FFFFF}) {
            subnormals.add(Float.intBitsToFloat(bits));
        }
        for (int bits = 1; bits <= 0x007FFFFF; bits += 2039) subnormals.add(Float.intBitsToFloat(bits));
        final float[] xs = new float[normals.size() + subnormals.size()];
        for (int i = 0; i < normals.size(); i++) xs[i] = normals.get(i);
        for (int i = 0; i < subnormals.size(); i++) xs[normals.size() + i] = subnormals.get(i);

        final float[] expected;
        final float[] actual;
        try (PinnedLane lane = PinnedLane.pin("log/" + dtype + "/subnormal", () -> graph(Probe.LOG, dtype, xs.length),
                floatInputs(xs))) {
            expected = lane.nativeResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            actual = lane.laneResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            lane.requireLaneRan();
        }
        long normalMax = 0;
        String normalAt = "";
        long subnormalMax = 0;
        String subnormalAt = "";
        final List<String> departures = new ArrayList<>();
        for (int i = 0; i < xs.length; i++) {
            final boolean subnormal = i >= normals.size();
            final int e = Float.floatToRawIntBits(expected[i]);
            final int a = Float.floatToRawIntBits(actual[i]);
            final String at = String.format("x=0x%08x native=0x%08x lane=0x%08x", Float.floatToRawIntBits(xs[i]), e, a);
            if (!Float.isFinite(expected[i]) || !Float.isFinite(actual[i])) {
                if (subnormal && departures.size() < SPECIAL_PAIR_LIMIT) departures.add(at);
                continue;
            }
            final long distance = Math.abs(signedOrdinal(e) - signedOrdinal(a));
            if (subnormal && distance > subnormalMax) {
                subnormalMax = distance;
                subnormalAt = at;
            } else if (!subnormal && distance > normalMax) {
                normalMax = distance;
                normalAt = at;
            }
        }
        System.out.println("ONEDNN_GRAPH_LOG_SUBNORMAL dtype=" + dtype + " normalInputs=" + normals.size()
                + " subnormalInputs=" + subnormals.size() + " maxUlpNormalInput=" + normalMax + " (" + normalAt + ")"
                + " maxUlpSubnormalInput=" + subnormalMax + " (" + subnormalAt + ")");
        assertTrue(departures.isEmpty(), "log/" + dtype + ": a positive subnormal's log must be finite, as native's "
                + "is: " + departures);
        assertTrue(subnormalMax <= normalMax + 1, "log/" + dtype + ": the lane's log of a subnormal is "
                + subnormalMax + " ULP from native (" + subnormalAt + "), farther than its " + normalMax
                + " ULP on normal inputs (" + normalAt + ") plus the one rounding the subnormal form's shift adds");
    }

    static Stream<Arguments> softmaxSpecialRows() {
        final float nan = Float.NaN;
        final float inf = Float.POSITIVE_INFINITY;
        return Stream.of(
                Arguments.of("nan", new float[] {nan, 1f, 2f, 3f}),
                Arguments.of("negativeNanBesideNegativeInfinity",
                        new float[] {1f, Float.intBitsToFloat(0xFFC00000), -inf, 2f}),
                Arguments.of("positiveInfinity", new float[] {inf, 1f, 2f, 3f}),
                Arguments.of("positiveInfinityBesideNegativeInfinity", new float[] {inf, -inf, 0f, 1f}),
                Arguments.of("twoPositiveInfinities", new float[] {inf, inf, 1f, 1f}),
                Arguments.of("onlyNegativeInfinity", new float[] {-inf, -inf, -inf, -inf}),
                Arguments.of("negativeInfinityInFiniteRow", new float[] {-inf, 0f, 1f, 2f}),
                Arguments.of("twoNegativeInfinitiesInFiniteRow", new float[] {3f, -inf, -inf, 2f}),
                Arguments.of("shiftBelowExpDomain", new float[] {0f, -100f, 1f, 2f}),
                Arguments.of("finite", new float[] {1f, 2f, 3f, 4f}));
    }

    /**
     * A softmax row holding a NaN or an infinity, against native's kernel (RowSoftmaxTemplates.h: a NaN-skipping row
     * maximum, softmaxWeightRule's 0 for a -inf or a shift below sd_exp's -88 domain and 1 at the maximum, the floored
     * sum). Every special outcome (a NaN, an infinity, a zero) must be native's bits; a finite weight's distance is
     * reported. The case the D2a Exp leaf's NaN completion keeps: a NaN anywhere in the row is NaN everywhere.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("softmaxSpecialRows")
    void softmaxSpecialRowIsNatives(String name, float[] row) {
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(new float[][] {row}));
        final float[] expected;
        final float[] actual;
        try (PinnedLane lane = PinnedLane.pin("softmax/" + name, () -> softmaxGraph(row.length), inputs)) {
            expected = lane.nativeResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
            actual = lane.laneResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
            lane.requireLaneRan();
        }
        long maxUlp = 0;
        final List<String> specials = new ArrayList<>();
        for (int i = 0; i < row.length; i++) {
            final int e = Float.floatToRawIntBits(expected[i]);
            final int a = Float.floatToRawIntBits(actual[i]);
            final String at = String.format("column %d x=0x%08x native=0x%08x lane=0x%08x", i,
                    Float.floatToRawIntBits(row[i]), e, a);
            final boolean special = !Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || expected[i] == 0.0f
                    || actual[i] == 0.0f;
            if (special) {
                final boolean same = Float.isNaN(expected[i]) ? Float.isNaN(actual[i]) : e == a;
                if (!same) specials.add(at);
                continue;
            }
            maxUlp = Math.max(maxUlp, Math.abs(signedOrdinal(e) - signedOrdinal(a)));
        }
        System.out.println("ONEDNN_GRAPH_SOFTMAX_SPECIAL_ROW row=" + name + " native=" + Arrays.toString(expected)
                + " lane=" + Arrays.toString(actual) + " maxUlpFinite=" + maxUlp);
        assertTrue(specials.isEmpty(), "softmax/" + name + ": every NaN, infinity and zero must be native's: "
                + specials);
    }

    private static SameDiff softmaxGraph(long columns) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, columns);
        sd.nn().softmax(x, 1).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> subnormalScalings() {
        return Stream.of(Arguments.of("subnormalOperand", 0x1.0p24f), Arguments.of("subnormalResult", 0x1.0p-24f));
    }

    /**
     * The lane's subnormal arithmetic (its DAZ / FTZ behaviour) on nd4j-native: a power-of-two scaling is one IEEE
     * rounding, so the lane owes native's bits. subnormalOperand reads every sampled subnormal of both signs (times
     * 2^24, a normal result: a denormals-are-zero read answers 0); subnormalResult scales small normals of both signs
     * into the subnormal range (times 2^-24: a flush-to-zero write answers 0). The LOG leaf's subnormal form rests on
     * the first (oneDnnMultiplyKeepsSubnormals measures it at probe time).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("subnormalScalings")
    void powerOfTwoScalingKeepsSubnormals(String name, float scale) {
        final List<Float> values = new ArrayList<>();
        final boolean operand = scale > 1.0f;
        // subnormalOperand: biased exponent 0; subnormalResult: biased exponents 1..24, which 2^-24 maps below 1.
        final int first = operand ? 0x00000001 : 0x00800000;
        final int last = operand ? 0x007FFFFF : 0x0C7FFFFF;
        for (int bits = first; bits <= last; bits += operand ? 4093 : 49157) {
            values.add(Float.intBitsToFloat(bits));
            values.add(-Float.intBitsToFloat(bits));
        }
        final float[] xs = new float[values.size()];
        for (int i = 0; i < xs.length; i++) xs[i] = values.get(i);
        final float[] expected;
        final float[] actual;
        try (PinnedLane lane = PinnedLane.pin("scale/" + name, () -> scalingGraph(xs.length, scale),
                floatInputs(xs))) {
            expected = lane.nativeResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            actual = lane.laneResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            lane.requireLaneRan();
        }
        final List<String> departures = new ArrayList<>();
        for (int i = 0; i < xs.length; i++) {
            final int e = Float.floatToRawIntBits(expected[i]);
            final int a = Float.floatToRawIntBits(actual[i]);
            if (e != a && departures.size() < SPECIAL_PAIR_LIMIT) {
                departures.add(String.format("x=0x%08x native=0x%08x lane=0x%08x", Float.floatToRawIntBits(xs[i]),
                        e, a));
            }
        }
        System.out.println("ONEDNN_GRAPH_SUBNORMAL_ARITHMETIC case=" + name + " elements=" + xs.length
                + " departures=" + departures);
        assertTrue(departures.isEmpty(), "scale/" + name + ": a power-of-two scaling must be native's bits: "
                + departures);
    }

    private static SameDiff scalingGraph(long length, float scale) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, length);
        x.mul(scale).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> expTailDomains() {
        return Stream.of(Arguments.of(DataType.FLOAT));
    }

    /**
     * The EXP leaf's subnormal tail (OneDnnGraphKernelExprLane.cpp kexprExpLeaf). Below ln FLT_MIN native's exp is a
     * subnormal (sd_exp clamps at -88, so down to exp(-88) = 6.05e-39), where dnnl Exp flushes to zero. The lane takes
     * Exp(x + c) * fl(exp(-c)) there, c = 64 ln 2 on the 2^-17 lattice so that x + c is exact. Pinned over EVERY float
     * in [-88, ln FLT_MIN), plus a sweep of the clamped range below -88: every result native returns non-zero is the
     * lane's finite, non-zero, same-signed value (no flush), every zero, NaN and infinity is native's bits, and no tail
     * result is farther from native than the normal-result inputs of the same run are, plus the one rounding the
     * rescaling multiply adds.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("expTailDomains")
    void expTailIsNativeExp(DataType dtype) {
        final float lnMinNormal = (float) Math.log(Float.MIN_NORMAL);
        final List<Float> normals = new ArrayList<>();
        for (int i = 0; i < 8192; i++) {
            final float x = lnMinNormal + (88.0f - lnMinNormal) * (i + 0.5f) / 8192.0f;
            if (x >= lnMinNormal && x <= 88.0f) normals.add(x);
        }
        final List<Float> tail = new ArrayList<>();
        for (float x = -88.0f; x < lnMinNormal; x = Math.nextUp(x)) tail.add(x);
        for (float x = -110.0f; x < -88.0f; x += 0.37f) tail.add(x);
        final float[] xs = new float[normals.size() + tail.size()];
        for (int i = 0; i < normals.size(); i++) xs[i] = normals.get(i);
        for (int i = 0; i < tail.size(); i++) xs[normals.size() + i] = tail.get(i);

        final float[] expected;
        final float[] actual;
        try (PinnedLane lane = PinnedLane.pin("exp/" + dtype + "/tail", () -> graph(Probe.EXP, dtype, xs.length),
                floatInputs(xs))) {
            expected = lane.nativeResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            actual = lane.laneResult(floatInputs(xs)).castTo(DataType.FLOAT).dup('c').data().asFloat();
            lane.requireLaneRan();
        }
        long normalMax = 0;
        String normalAt = "";
        long tailMax = 0;
        String tailAt = "";
        long tailExact = 0;
        final List<String> departures = new ArrayList<>();
        for (int i = 0; i < xs.length; i++) {
            final boolean inTail = i >= normals.size();
            final int e = Float.floatToRawIntBits(expected[i]);
            final int a = Float.floatToRawIntBits(actual[i]);
            final String at = String.format("x=0x%08x native=0x%08x lane=0x%08x", Float.floatToRawIntBits(xs[i]), e, a);
            final boolean special = !Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || expected[i] == 0.0f
                    || actual[i] == 0.0f || (e < 0) != (a < 0);
            if (special) {
                final boolean same = Float.isNaN(expected[i]) ? Float.isNaN(actual[i]) : e == a;
                if (!same && departures.size() < SPECIAL_PAIR_LIMIT) departures.add(at);
                continue;
            }
            final long distance = Math.abs(signedOrdinal(e) - signedOrdinal(a));
            if (inTail) {
                if (distance == 0) tailExact++;
                if (distance > tailMax) {
                    tailMax = distance;
                    tailAt = at;
                }
            } else if (distance > normalMax) {
                normalMax = distance;
                normalAt = at;
            }
        }
        System.out.println("ONEDNN_GRAPH_EXP_TAIL dtype=" + dtype + " normalInputs=" + normals.size()
                + " tailInputs=" + tail.size() + " exact=" + tailExact + " maxUlpNormalResult=" + normalMax + " ("
                + normalAt + ") maxUlpTail=" + tailMax + " (" + tailAt + ")");
        assertTrue(departures.isEmpty(), "exp/" + dtype + ": below ln FLT_MIN the lane must return native's "
                + "subnormal, never a flushed zero, and native's bits on every zero, NaN and infinity: " + departures);
        assertTrue(tailMax <= normalMax + 1, "exp/" + dtype + ": the lane's subnormal exp is " + tailMax
                + " ULP from native (" + tailAt + "), farther than its " + normalMax + " ULP on normal results ("
                + normalAt + ") plus the one rounding the tail form's rescaling adds");
    }

    // ── the domain ──────────────────────────────────────────────────────────────────────────────

    /** The selected binade range [from, to], or {@code null} when the property is unset (edges only). */
    private static int[] binadeRange() {
        final String value = System.getProperty(BINADES_PROPERTY, "").trim();
        if (value.isEmpty()) return null;
        if (value.equals("all")) return new int[] {0, BINADE_COUNT - 1};
        final int dash = value.indexOf('-');
        final int from = Integer.parseInt(dash < 0 ? value : value.substring(0, dash).trim());
        final int to = dash < 0 ? from : Integer.parseInt(value.substring(dash + 1).trim());
        if (from < 0 || to >= BINADE_COUNT || from > to) {
            fail(BINADES_PROPERTY + " must be <a>-<b>, <n> or all over [0, " + (BINADE_COUNT - 1) + "], got " + value);
        }
        return new int[] {from, to};
    }

    /** The patterns of binade {@code binade} whose mantissas are {@code [start, start + block.length)}. */
    private static void fillBinadeBlock(int binade, int start, float[] block) {
        final int sign = binade >>> 8;
        final int exponent = binade & 0xFF;
        final int head = (sign << 31) | (exponent << 23);
        for (int i = 0; i < block.length; i++) block[i] = Float.intBitsToFloat(head | (start + i));
    }

    private static String binadeName(int binade) {
        return "binade" + binade + "(sign=" + (binade >>> 8) + ",exponent=" + (binade & 0xFF) + ")";
    }

    private static Map<String, INDArray> floatInputs(float[] values) {
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(values));
        return inputs;
    }

    // ── the runs ────────────────────────────────────────────────────────────────────────────────

    private static void runFloatBlock(PinnedLane lane, float[] xs, Tally tally) {
        final Map<String, INDArray> inputs = floatInputs(xs);
        final float[] expected = lane.nativeResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
        final float[] actual = lane.laneResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < xs.length; i++) {
            tally.addFloat(Float.floatToRawIntBits(xs[i]), Float.floatToRawIntBits(expected[i]),
                    Float.floatToRawIntBits(actual[i]));
        }
    }

    private void measureSixteenBit(Probe probe, DataType dtype, String evaluator,
                                   TranscendentalUlp.Declared declared) {
        final boolean half = dtype == DataType.HALF;
        final double[] xs = new double[1 << 16];
        for (int pattern = 0; pattern < xs.length; pattern++) {
            xs[pattern] = half ? halfToFloat(pattern) : Float.intBitsToFloat(pattern << 16);
        }
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xs, dtype, xs.length));
        final Tally tally = new Tally(dtype);
        try (PinnedLane lane = PinnedLane.pin(probe + "/" + dtype, () -> graph(probe, dtype, xs.length), inputs)) {
            final float[] expected = lane.nativeResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
            final float[] actual = lane.laneResult(inputs).castTo(DataType.FLOAT).dup('c').data().asFloat();
            lane.requireLaneRan();
            for (int i = 0; i < xs.length; i++) tally.addSixteenBit(xs[i], expected[i], actual[i]);
        }
        report(probe, dtype, "all65536", evaluator, declared, tally);
    }

    /**
     * One probe graph pinned to the lane through the production admission, beside the same graph run eagerly for
     * native's result. The pin is made once for a fixed input length; every block of that length then runs on it.
     */
    private static final class PinnedLane implements AutoCloseable {
        private final String context;
        private final SameDiff lane;
        private final SameDiff eager;
        private final DspHandle handle;

        private PinnedLane(String context, SameDiff lane, SameDiff eager, DspHandle handle) {
            this.context = context;
            this.lane = lane;
            this.eager = eager;
            this.handle = handle;
        }

        static PinnedLane pin(String context, Supplier<SameDiff> graph, Map<String, INDArray> first) {
            final SameDiff eager = graph.get();
            final SameDiff lane = graph.get();
            InferenceSession.setDynamicShapePlanEnabled(true);
            lane.setGraphExecutionMode(GraphExecutionMode.AUTO);
            lane.setDspAutoCompileEnabled(true);
            lane.setDspNativeAutoCompileEnabled(true);
            lane.output(first, "out");
            final DspHandle handle = lane.dsp();
            DspPlanCompilation.requireCompiled(handle, context + " warm-up");
            assumeTrue(handle.availableBackends().contains(TARGET),
                    context + ": the oneDNN Graph lane is unavailable: " + handle.availableBackends());
            assertTrue(handle.numSegments() > 0, context + ": a segment is required");
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, TARGET);
            } catch (IllegalStateException refused) {
                lane.close();
                eager.close();
                fail(context + ": the lane maps this op, so it must admit it: " + refused.getMessage());
            }
            handle.invalidateSegmentCache(0);
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> { },
                    () -> lane.output(first, "out").get("out").dup(), DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                    context + " settle after override");
            return new PinnedLane(context, lane, eager, handle);
        }

        INDArray laneResult(Map<String, INDArray> inputs) {
            return lane.output(inputs, "out").get("out").dup();
        }

        INDArray nativeResult(Map<String, INDArray> inputs) {
            return WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out").get("out");
        }

        /** The lane compiled segment 0 itself, with no native supplier inside it. */
        void requireLaneRan() {
            final String compiled = handle.segmentCompiledBackend(0);
            assertTrue(compiled != null && compiled.contains(TARGET),
                    context + ": segment 0 was not compiled by " + TARGET + ", was " + compiled);
            final String audit = handle.segmentCompilationAudit(0);
            assertTrue(audit != null && audit.contains("\"wasCompiled\":true")
                            && !audit.contains("\"isNativeHandled\":true"),
                    context + ": the lane did not compile segment 0 without a native supplier: " + audit);
        }

        @Override
        public void close() {
            lane.close();
            eager.close();
        }
    }

    private static SameDiff graph(Probe probe, DataType dtype, long length) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", dtype, length);
        probe.build(sd, x).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    // ── the measurement ─────────────────────────────────────────────────────────────────────────

    private static final long[] HISTOGRAM_UPPER = {0, 1, 2, 3, 8, 16, Long.MAX_VALUE};
    private static final String[] HISTOGRAM_NAMES = {"0", "1", "2", "3", "4-8", "9-16", "17+"};

    /** One chunk's distances on the output dtype's lattice, with the specials kept apart. */
    private static final class Tally {
        final DataType dtype;
        long elements;
        long ulpPairs;
        final long[] histogram = new long[HISTOGRAM_UPPER.length];
        long maxNormal = -1;
        String maxNormalAt = "";
        long maxSubnormal = -1;
        String maxSubnormalAt = "";
        long nan;
        long nanPayload;
        long inf;
        long flush;
        long signedZero;
        final List<String> specialPairs = new ArrayList<>();

        Tally(DataType dtype) {
            this.dtype = dtype;
        }

        /** The special outcomes that are differences: a NaN's payload is not one (ADR-0154 Rule 1), so nanPayload
         *  is reported and itemised but not counted here. */
        long specials() {
            return nan + inf + flush + signedZero;
        }

        long maxUlp() {
            return Math.max(maxNormal, maxSubnormal);
        }

        /** FLOAT: the raw bits of the argument, native's result and the lane's. */
        void addFloat(int x, int e, int a) {
            elements++;
            final float ef = Float.intBitsToFloat(e);
            final float af = Float.intBitsToFloat(a);
            final String at = String.format("x=0x%08x native=0x%08x lane=0x%08x", x, e, a);
            if (special(ef, af, e != a, at)) return;
            final long distance = Math.abs(signedOrdinal(e) - signedOrdinal(a));
            record(distance, (e & 0x7F800000) == 0, at);
        }

        /** HALF / BFLOAT16: the argument and both results as the exact FLOAT values they hold. */
        void addSixteenBit(double x, float e, float a) {
            elements++;
            final int eBits = Float.floatToRawIntBits(e);
            final int aBits = Float.floatToRawIntBits(a);
            final String at = String.format("x=%s native=%s lane=%s", x, e, a);
            // NaN payloads do not survive the widening read, so only NaN-ness is compared here.
            if (special(e, a, !Float.isNaN(e) && eBits != aBits, at)) return;
            final double smallestNormal = dtype == DataType.HALF ? 0x1.0p-14 : Float.MIN_NORMAL;
            record(TranscendentalUlp.ulpDistance(e, a, dtype), Math.abs(e) < smallestNormal, at);
        }

        /** True when the pair is a special outcome (counted here, never a distance). */
        private boolean special(float e, float a, boolean bitsDiffer, String at) {
            final boolean en = Float.isNaN(e);
            final boolean an = Float.isNaN(a);
            if (en || an) {
                if (en != an) {
                    nan++;
                    itemise("nan", at);
                } else if (bitsDiffer) {
                    nanPayload++;
                    itemise("nanPayload", at);
                }
                return true;
            }
            if (Float.isInfinite(e) || Float.isInfinite(a)) {
                if (e != a) {
                    inf++;
                    itemise("inf", at);
                }
                return true;
            }
            final boolean ez = e == 0.0f;
            final boolean az = a == 0.0f;
            if (ez || az) {
                if (ez != az) {
                    flush++;
                    itemise("flush", at);
                } else if (bitsDiffer) {
                    signedZero++;
                    itemise("signedZero", at);
                }
                return true;
            }
            return false;
        }

        private void itemise(String kind, String at) {
            if (specialPairs.size() < SPECIAL_PAIR_LIMIT) specialPairs.add(kind + " " + at);
        }

        private void record(long distance, boolean subnormal, String at) {
            ulpPairs++;
            for (int bucket = 0; bucket < HISTOGRAM_UPPER.length; bucket++) {
                if (distance <= HISTOGRAM_UPPER[bucket]) {
                    histogram[bucket]++;
                    break;
                }
            }
            if (subnormal) {
                if (distance > maxSubnormal) {
                    maxSubnormal = distance;
                    maxSubnormalAt = at;
                }
            } else if (distance > maxNormal) {
                maxNormal = distance;
                maxNormalAt = at;
            }
        }

        @Override
        public String toString() {
            final StringBuilder hist = new StringBuilder();
            for (int bucket = 0; bucket < histogram.length; bucket++) {
                if (bucket > 0) hist.append(',');
                hist.append(HISTOGRAM_NAMES[bucket]).append(':').append(histogram[bucket]);
            }
            return "elements=" + elements + " ulpPairs=" + ulpPairs
                    + " maxUlpNormal=" + Math.max(0, maxNormal) + " (" + maxNormalAt + ")"
                    + " maxUlpSubnormal=" + Math.max(0, maxSubnormal) + " (" + maxSubnormalAt + ")"
                    + " histogram=" + hist
                    + " special{nan,nanPayload,inf,flush,signedZero}=" + nan + "," + nanPayload + "," + inf + ","
                    + flush + "," + signedZero;
        }
    }

    /** FLOAT bits as a signed lattice position: +0 and -0 both at the origin. */
    private static long signedOrdinal(int bits) {
        final long magnitude = bits & 0x7FFFFFFFL;
        return bits < 0 ? -magnitude : magnitude;
    }

    private static void report(Probe probe, DataType dtype, String chunk, String evaluator,
                               TranscendentalUlp.Declared declared, Tally tally) {
        final String line = REPORT_MARKER + " probe=" + probe.op + " dtype=" + dtype + " chunk=" + chunk
                + " evaluator=" + evaluator + " declared=" + (declared == null ? "none" : declared.toString()) + " "
                + tally;
        System.out.println(line);
        for (String pair : tally.specialPairs) {
            System.out.println("SPECIAL_PAIR onednn_graph " + probe.op + "/" + dtype + "/" + chunk + " " + pair);
        }
        appendReport(line);
        // A declared bound is the flat figure at FLOAT/HALF/BFLOAT16 the central table states for this lane: no
        // finite pair may sit farther from native than it. Specials are never inside a bound.
        if (declared != null) {
            assertTrue(!declared.inputDependent(), probe.op + "/" + dtype + ": a per-function oneDNN Graph bound is "
                    + "flat, got " + declared);
            assertEquals(true, tally.maxUlp() <= declared.at(0.0),
                    probe.op + "/" + dtype + "/" + chunk + ": a finite pair is farther from native than the declared "
                            + "bound " + declared + "; " + tally);
        }
    }

    /** True when the census declines the cell with a measured-limit cause ({@link #MEASURED_LIMIT_CAUSES}). */
    private static boolean declinedForMeasuredLimit(KernelSpecContract.CoverageCell cell) {
        if (cell == null || !"DECLINE".equals(cell.getVerdict())) return false;
        final String cause = cell.getCause();
        for (String token : MEASURED_LIMIT_CAUSES) {
            if (cause.startsWith(token)) return true;
        }
        return false;
    }

    /** The named outcome of a probe the lane declines for a measured limit: one report line carrying that limit. */
    private static void reportMeasuredLimit(Probe probe, DataType dtype, String chunk, String evaluator,
                                            KernelSpecContract.CoverageCell cell) {
        final String line = REPORT_MARKER + " probe=" + probe.op + " dtype=" + dtype + " chunk=" + chunk
                + " evaluator=" + evaluator + " outcome=DECLINED_MEASURED_LIMIT cause=" + cell.getCause()
                + " limit=" + cell.getDetail();
        System.out.println(line);
        appendReport(line);
    }

    private static void appendReport(String line) {
        final Path path = Paths.get(System.getProperty(REPORT_PROPERTY, DEFAULT_REPORT));
        try {
            final Path parent = path.toAbsolutePath().getParent();
            if (parent != null) Files.createDirectories(parent);
            Files.write(path, Collections.singletonList(line), StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                    StandardOpenOption.APPEND);
        } catch (IOException e) {
            throw new UncheckedIOException("could not append the measurement to " + path, e);
        }
    }

    private static volatile String inventory;

    private static String inventoryReport() {
        String report = inventory;
        if (report == null) {
            report = TranscendentalUlp.inventoryReport();
            inventory = report;
        }
        return report;
    }

    /** The IEEE binary16 value of the 16 bits {@code half}. */
    private static float halfToFloat(int half) {
        final int exponent = (half >>> 10) & 0x1F;
        final int mantissa = half & 0x3FF;
        final float magnitude;
        if (exponent == 0) {
            magnitude = mantissa * 0x1.0p-24f;
        } else if (exponent == 31) {
            magnitude = mantissa == 0 ? Float.POSITIVE_INFINITY : Float.NaN;
        } else {
            magnitude = (1.0f + mantissa / 1024.0f) * (float) Math.scalb(1.0, exponent - 15);
        }
        return ((half >>> 15) & 1) == 1 ? -magnitude : magnitude;
    }
}
