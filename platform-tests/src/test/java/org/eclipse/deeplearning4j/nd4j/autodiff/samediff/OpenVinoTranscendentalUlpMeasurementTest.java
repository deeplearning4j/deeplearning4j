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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.math.BigDecimal;
import java.math.MathContext;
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
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * How far OpenVINO's own {@code Exp}, {@code Tanh}, {@code Erf} and {@code Power} sit from native's libm
 * (ADR-0184, ADR-0179): the measurement a declared bound in {@code TranscendentalUlpBounds.h} (Java side
 * {@link TranscendentalUlp}) is read from. The OpenVINO lane evaluates these with the plugin's own JIT polynomials
 * (Exp, Tanh, Erf) and element-wise power kernels (Power), not native's {@code expf}/{@code tanhf}/{@code erff}/
 * {@code powf}, so until a bound is declared for the lane no ULP number is evidence the deviation is small: the lane
 * always admits Exp, Tanh and a constant-exponent Power (their accuracy is the declared bound, once one is), rejects
 * Erf (its emitter is the Abramowitz-Stegun 7.1.26 polynomial, an absolute-error approximation that returns 0 for a
 * tiny input, which no ULP bound covers), and admits a tensor-exponent Power (the plugin's host {@code powf} per
 * element, native's own function) bit-exact.
 * This test measures, and states what it measured.
 *
 * <p>Round and Mod are not transcendentals, so no ULP bound covers them: parity against native is bit-exact. The opset has an op for each and the plugin runs a formula that is not native's. {@code v5::Round}'s
 * half-away mode is oneDNN's floor(|x| + 0.5) with the sign put back, not {@code roundf}: it rounds the largest float
 * below one half up to 1, every odd integer of [2^23, 2^24) one too high, and returns +0 for -0. {@code v1::Mod} is
 * x - trunc(x / y) * y in float32, not {@code fmodf}: fmodf(3, 0.1f) is just under 0.1 where it gives 0. The lane
 * rejects both with that reason. Their probes record the refusal and (FLOAT) require it to state the vendor reason,
 * and if the lane admits either (ROUND is derived from the central composeRoundHalfAway), hold it to native's bits
 * over a domain that carries
 * the ties and their one-ULP neighbours, the integers around 2^23 and 2^24, the zeros and non-finite values (Round)
 * and the quotient-boundary pairs x = n * y (Mod).
 *
 * <p>Each probe is one op on one placeholder (two for the tensor-exponent Power), run for each of FLOAT, HALF,
 * BFLOAT16 and DOUBLE:
 * <ul>
 *   <li>native: the eager op, DSP off, helpers off (so no vendor helper stands in for libm);</li>
 *   <li>OpenVINO: the same graph with segment 0 pinned to the lane through the production admission. A refused pin
 *       is a lane that does not admit the op for that dtype: the line says so with the refusal, and nothing is
 *       measured.</li>
 * </ul>
 *
 * <p>The inputs are the full range of the dtype, not a convenient window: every one of the 65,536 bit patterns of
 * HALF and BFLOAT16 (so each subnormal, signed zero, infinity and NaN), and for FLOAT a bit-pattern stride over the
 * whole 2^32 lattice (a different exponent and mantissa almost every step), a dense sweep of [-12, 12], a log-uniform
 * sweep of magnitudes from the smallest subnormal to the largest finite value of both signs, and the edge values of
 * each function (the exp overflow and underflow thresholds, the Tanh and Erf saturation points, the smallest and
 * largest subnormals, the smallest normal, the largest finite value, plus and minus zero and infinity, NaN).
 *
 * <p>Every run of a probe other than exp prints one {@code OPENVINO_TRANSCENDENTAL_ULP} line, which is what a bound
 * is declared from (exp's is declared, and its methods assert it instead of printing):
 * <pre>
 *   probe=&lt;op&gt; dtype=&lt;T&gt; admitted=true|false
 *   evaluator=&lt;the lane's registered TranscendentalEvaluator&gt; declared=&lt;the declared bound or none&gt;
 *   elements=&lt;n&gt; ulpPairs=&lt;finite, non-zero pairs measured on the output dtype's lattice&gt;
 *   maxUlp=&lt;largest distance&gt; (at x, expected, actual) maxUlpNormalResults maxUlpSubnormalResults
 *   maxAbs=&lt;largest absolute error&gt; (at x, expected, actual)
 *   histogram=&lt;ULP distance 0, 1, 2, 3, 4-8, 9-16, 17+&gt;
 *   special{nan,inf,flush,signedZero}=&lt;pairs whose special-value outcome differs&gt;
 * </pre>
 * The {@code special} counts are never a ULP: a different NaN, infinity, signed zero or a flushed value is a
 * reported difference (a {@code REPORTED_DIFFERENCE} line), never a decline and never a failure here. The distance is on the OUTPUT dtype's lattice
 * ({@link TranscendentalUlp#ulpDistance}), the unit the central table declares. A result that is subnormal in the
 * output dtype is reported apart from the normal results because the subnormal lattice carries fewer significant
 * bits, so a flat bound over it states less than the same number of ULP over a normal result.
 *
 * <p>What is asserted, and nothing else:
 * <ul>
 *   <li>the tensor-exponent Power at FLOAT must be admitted and match native bit for bit;</li>
 *   <li>once the central table declares a bound for the lane (the line's {@code declared=} is not {@code none}), no
 *       finite pair is farther from native than that bound at its argument;</li>
 *   <li>a Round or Mod probe is refused (FLOAT: with the vendor reason the lane rejects it for) or, if the lane
 *       admits it, matches native's bits on every finite pair, because it is not an approximate evaluation;</li>
 *   <li>exp (the OPENVINO_JIT evaluator, {@code kOpenVinoExpMeasuredUlp}): over every one of the 2^32 FLOAT
 *       patterns, native's bits at NaN and at the clamp's pinned points (|x| &gt;= 88), and every other result within
 *       the FLOAT bound; the lane's subnormal tail form over the whole raw tail; every HALF and BFLOAT16 pattern
 *       within one ULP with the special values exact; DOUBLE declined.</li>
 * </ul>
 *
 * <p><b>Admit after measurement:</b> Exp, Tanh and the constant-exponent Power are the probes whose lines are the
 * evidence a bound can be declared from; Erf has no line of numbers because the lane rejects it (its probe records
 * the refusal and starts measuring if the lane ever maps it). The bound is declared once, in
 * {@code TranscendentalUlpBounds.h} for an evaluator registered by the lane's tables; this test then holds every
 * admitted finite element to it.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native \
 *       -Dtest=OpenVinoTranscendentalUlpMeasurementTest 2&gt;&amp;1 | tee /tmp/openvino-transcendental-ulp.log
 * </pre>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class OpenVinoTranscendentalUlpMeasurementTest {

    private static final String OPENVINO = "OpenVINO";
    private static final String ENGINE = "openvino";
    private static final String REPORT_MARKER = "OPENVINO_TRANSCENDENTAL_ULP";
    private static final DataType[] DTYPES = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};

    /** A stride over the 2^32 FLOAT bit patterns: odd, so the low mantissa bits vary, and 2^19 steps of it wrap the
     *  lattice once. */
    private static final int FLOAT_PATTERN_COUNT = 1 << 19;
    private static final int FLOAT_PATTERN_STRIDE = 8191;
    private static final int FLOAT_DENSE_COUNT = 1 << 16;
    private static final int FLOAT_LOG_UNIFORM_COUNT = 1 << 15;
    private static final int FLOAT_STRUCTURED_PAIR_COUNT = 1 << 16;
    /** The DOUBLE domain: the lane declines DOUBLE compute, so a short domain is enough to show the refusal. */
    private static final int DOUBLE_DOMAIN_LENGTH = 1 << 12;

    private static final float[] FLOAT_EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 3.0f, 10.0f, -10.0f,
            Float.MIN_VALUE, -Float.MIN_VALUE,
            Float.intBitsToFloat(0x007FFFFF), -Float.intBitsToFloat(0x007FFFFF),
            Float.MIN_NORMAL, -Float.MIN_NORMAL, 1e-30f, -1e-30f, 1e-20f, 1e-10f, 1e-7f, -1e-7f, 1e-5f, 1e-3f, 0.1f, -0.1f,
            Float.MAX_VALUE, -Float.MAX_VALUE, 1e30f, -1e30f, 3e38f, -3e38f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
            // exp: the overflow threshold (ln FLT_MAX = 88.72283...), the underflow-to-subnormal range and the
            // threshold below which the result is zero (about -103.97)
            87.0f, 88.0f, 88.5f, 88.72283f, 88.7229f, 88.8f, 89.0f, -87.0f, -88.0f, -100.0f, -103.0f, -103.97f, -104.0f,
            -110.0f, 710.0f, -745.0f,
            // tanh and erf saturation (tanh rounds to 1 near 9.01 in FLOAT, erf near 3.92)
            9.0f, -9.0f, 9.01f, 3.9f, -3.9f, 3.92f, 4.0f, 5.9f, 6.0f, 16.0f, 20.0f, -20.0f, 30.0f, 100.0f,
            65504.0f, 65520.0f, -65504.0f,
            Float.intBitsToFloat(0x3F800001), Float.intBitsToFloat(0x3F7FFFFF)};

    /** One op under measurement. {@code binary}: the exponent is a second placeholder, not a constant. */
    private enum Probe {
        EXP("exp", "exp", false, Double.NaN),
        TANH("tanh", "tanh", false, Double.NaN),
        ERF("erf", "erf", false, Double.NaN),
        POW_STATIC_2("pow(x, 2)", "pow", false, 2.0),
        POW_STATIC_3("pow(x, 3)", "pow", false, 3.0),
        POW_STATIC_MINUS_1("pow(x, -1)", "pow", false, -1.0),
        POW_STATIC_HALF("pow(x, 0.5)", "pow", false, 0.5),
        POW_STATIC_MINUS_HALF("pow(x, -0.5)", "pow", false, -0.5),
        POW_STATIC_1_5("pow(x, 1.5)", "pow", false, 1.5),
        POW_STATIC_2_5("pow(x, 2.5)", "pow", false, 2.5),
        POW_STATIC_7("pow(x, 7)", "pow", false, 7.0),
        POW_TENSOR("pow(x, y)", "pow", true, Double.NaN),
        /** Round-half-away-from-zero: not a transcendental, rejected for the formula the plugin runs for it. */
        ROUND("round", "round", false, Double.NaN, "ov::op::v5::Round"),
        /** The C remainder: not a transcendental, rejected for the formula the plugin runs for it. */
        FMOD("fmod(x, y)", "fmod", true, Double.NaN, "ov::op::v1::Mod");

        final String label;
        /** The op token {@link TranscendentalUlp} declares bounds under. */
        final String declaredOp;
        final boolean binary;
        final double exponent;
        /**
         * Set for an op that is not a transcendental (Round, Mod): it is not an approximate evaluation, so an admission
         * is native's bit for bit on every finite pair, and a FLOAT refusal must name this vendor op, the one the
         * lane's rejection states its reason for. {@code null} for a transcendental.
         */
        final String bitExactVendorOp;

        Probe(String label, String declaredOp, boolean binary, double exponent) {
            this(label, declaredOp, binary, exponent, null);
        }

        Probe(String label, String declaredOp, boolean binary, double exponent, String bitExactVendorOp) {
            this.label = label;
            this.declaredOp = declaredOp;
            this.binary = binary;
            this.exponent = exponent;
            this.bitExactVendorOp = bitExactVendorOp;
        }

        SDVariable build(SameDiff sd, SDVariable x, SDVariable y) {
            switch (this) {
                case EXP:
                    return sd.math().exp(x);
                case TANH:
                    return sd.math().tanh(x);
                case ERF:
                    return sd.math().erf(x);
                case POW_TENSOR:
                    return sd.math().pow(x, y);
                case ROUND:
                    return sd.math().round(x);
                case FMOD:
                    return new FModOp(sd, x, y).outputVariable();
                default:
                    return sd.math().pow(x, exponent);
            }
        }

        @Override
        public String toString() {
            return label;
        }
    }

    private boolean prepared;
    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"),
                "HAVE_OPENVINO is not compiled into this build");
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
            // exp's bound is declared: its own methods below assert it over the whole space.
            if (probe == Probe.EXP) continue;
            for (DataType dtype : DTYPES) cases.add(Arguments.of(probe, dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("cases")
    void measureAgainstNative(Probe probe, DataType dtype) {
        final String label = probe.label + "/" + dtype;
        final double[][] domain = domainOf(probe, dtype);
        final double[] xs = domain[0];
        final double[] ys = domain.length > 1 ? domain[1] : null;
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xs, dtype, xs.length));
        if (probe.binary) inputs.put("y", WholeSpaceLaneRun.array(ys, dtype, ys.length));

        final INDArray expected = nativeResult(() -> graph(probe, dtype, xs.length), inputs);
        final String evaluator = evaluatorOfLane();
        final TranscendentalUlp.Declared declared = declaredBound(evaluator, probe, dtype);

        final LaneRun run;
        try (SameDiff sd = graph(probe, dtype, xs.length)) {
            run = runOnOpenVino(label, sd, inputs);
        }
        final String head = REPORT_MARKER + " probe=" + probe.label + " dtype=" + dtype + " admitted=" + run.admitted
                + " evaluator=" + evaluator + " declared=" + (declared == null ? "none" : declared.toString());
        if (!run.admitted) {
            System.out.println(head + " refusal=" + run.refusal);
            // Round and Mod at FLOAT: the one reason the lane declines them is the vendor reason it states. (The
            // other dtypes can be declined first for a storage or compute-type reason of their own.)
            if (probe.bitExactVendorOp != null && dtype == DataType.FLOAT) {
                assertTrue(run.refusal.contains(probe.bitExactVendorOp),
                        label + ": the lane declines this op, and its refusal must state the vendor reason it"
                                + " rejects it for (" + probe.bitExactVendorOp + "): " + run.refusal);
            }
            return;
        }
        final Measurement m = measure(dtype, xs, ys, expected, run.actual, declared);
        System.out.println(head + " " + m);
        for (String pair : m.specialPairs) System.out.println("SPECIAL_PAIR openvino " + label + " " + pair);
        if (dtype == DataType.FLOAT && !probe.binary) printEdgePairs(label, xs, expected, run.actual);
        if (m.specialMismatches() != 0) {
            System.out.println("REPORTED_DIFFERENCE openvino " + label + ": " + m.specialMismatches()
                    + " special-value outcome(s) (NaN, infinity, flush or signed zero) differ from native; " + m);
        }

        // Round and Mod are not approximate evaluations: admitted, they are native's bit for bit on every finite pair
        // unless the central table declares a bound for them, which the check below then enforces.
        if (probe.bitExactVendorOp != null && declared == null) {
            assertEquals(0L, m.maxUlp,
                    label + ": the lane admits this op and no bound is declared for it, so every finite result must"
                            + " be native's bit for bit; measured " + m);
        }
        if (declared != null) {
            assertEquals(0L, m.outsideDeclared,
                    label + ": " + m.outsideDeclared + " finite pair(s) farther from native than the declared bound "
                            + declared + "; " + m);
        }
    }

    /**
     * The one admission the lane states bit-exact: the tensor-exponent power is the plugin's host {@code powf} per
     * element, native's own function. A FLOAT cell the lane refuses here is a regression of that admission, and the
     * refusal is the failure text.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("tensorExponentPowerFloat")
    void tensorExponentPowerIsAdmittedAndBitExact(DataType dtype) {
        final double[][] domain = domainOf(Probe.POW_TENSOR, dtype);
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(domain[0], dtype, domain[0].length));
        inputs.put("y", WholeSpaceLaneRun.array(domain[1], dtype, domain[1].length));
        final INDArray expected = nativeResult(() -> graph(Probe.POW_TENSOR, dtype, domain[0].length), inputs);
        final LaneRun run;
        try (SameDiff sd = graph(Probe.POW_TENSOR, dtype, domain[0].length)) {
            run = runOnOpenVino("pow(x, y)/" + dtype, sd, inputs);
        }
        assertTrue(run.admitted, "pow(x, y)/" + dtype + ": the lane must admit a tensor-exponent power: "
                + run.refusal);
        final Measurement m = measure(dtype, domain[0], domain[1], expected, run.actual, null);
        assertEquals(0L, m.maxUlp + m.specialMismatches(),
                "pow(x, y)/" + dtype + ": must be native's bit for bit; measured " + m);
    }

    static Stream<Arguments> tensorExponentPowerFloat() {
        return Stream.of(Arguments.of(DataType.FLOAT));
    }

    /**
     * Native's value beside the lane's at every FLOAT edge input (the first {@code FLOAT_EDGES.length} elements of
     * the unary FLOAT domain). The constant points (exp's clamp outputs, tanh's saturation, the signed zeros, the
     * infinities, NaN) must be native's bits exactly, so each one is printed whether it matches or not.
     */
    private static void printEdgePairs(String label, double[] xs, INDArray expected, INDArray actual) {
        final float[] e = expected.castTo(DataType.FLOAT).dup('c').data().asFloat();
        final float[] a = actual.castTo(DataType.FLOAT).dup('c').data().asFloat();
        for (int i = 0; i < FLOAT_EDGES.length; i++) {
            final int nativeBits = Float.floatToRawIntBits(e[i]);
            final int laneBits = Float.floatToRawIntBits(a[i]);
            System.out.println("EDGE_PAIR openvino " + label + " x=" + format(xs[i]) + " native=" + format(e[i])
                    + String.format(" [0x%08x]", nativeBits) + " lane=" + format(a[i])
                    + String.format(" [0x%08x]", laneBits) + (nativeBits == laneBits ? " same" : " DIFFERS"));
        }
    }

    // ── exp's subnormal tail: the candidate forms, measured before one is drafted ─────────────────

    /**
     * The FLOAT bound the lane's exp is held to: {@code kOpenVinoExpMeasuredUlp} (TranscendentalUlpBounds.h, the
     * OPENVINO_JIT evaluator) once the central table declares it, and until then the figure that declaration states.
     * {@link #floatExpBound()} fails when the two differ: they are one number.
     */
    private static final double OPENVINO_EXP_FLOAT_ULP = 5.0;
    /** HALF and BFLOAT16 exp: the central policy for a narrow output, one ULP of the output lattice. */
    private static final long NARROW_EXP_ULP = 1;
    /** sd_exp's clamp: every input at or beyond +-88 is evaluated at exactly +-88, a pinned point of the leaf. */
    private static final float EXP_CLAMP = 88.0f;
    /** ln(FLT_MIN) as a float: below it exp(x) is subnormal, the upper end of the exp tail domain. */
    private static final float LN_FLT_MIN = (float) Math.log(Float.MIN_NORMAL);
    /** Elements per execution of the exhaustive FLOAT sweep: the 2^32 patterns in 1024 executions. */
    private static final int SWEEP_CHUNK = 1 << 22;
    /** How many failing points one assertion itemises. */
    private static final int FAILURE_LIMIT = 32;
    /** The leaf's tail constant, fl(e^-64), as OpenVinoKernelExprLane.cpp's kexprExpLeaf forms it. */
    private static final double E_TO_MINUS_64 = (float) Math.exp(-64.0);
    /** Digits the correctly rounded exp is decided with (only where the double bracket straddles a float midpoint). */
    private static final MathContext EXP_PRECISION = new MathContext(80);

    private static double floatExpBound() {
        final TranscendentalUlp.Declared declared = declaredBound(evaluatorOfLane(), Probe.EXP, DataType.FLOAT);
        if (declared == null) return OPENVINO_EXP_FLOAT_ULP;
        final double at = declared.at(1.0);
        assertEquals(OPENVINO_EXP_FLOAT_ULP, at, "exp/FLOAT: the declared " + ENGINE + " bound " + declared
                + " is the figure this test holds the lane to");
        return at;
    }

    /** The distance between two finite FLOATs on the FLOAT lattice (subnormals included, +0 and -0 both ordinal 0). */
    private static long floatUlp(float a, float b) {
        return Math.abs(floatOrdinal(a) - floatOrdinal(b));
    }

    private static long floatOrdinal(float value) {
        final int bits = Float.floatToRawIntBits(value);
        return bits >= 0 ? bits : -(long) (bits & 0x7fffffff);
    }

    private static boolean sameBits(float a, float b) {
        return Float.floatToRawIntBits(a) == Float.floatToRawIntBits(b);
    }

    private static String floatAt(float x, float want, float got) {
        return " (x=" + format(x) + String.format(" [0x%08x]", Float.floatToRawIntBits(x)) + " native=" + format(want)
                + String.format(" [0x%08x]", Float.floatToRawIntBits(want)) + " lane=" + format(got)
                + String.format(" [0x%08x])", Float.floatToRawIntBits(got));
    }

    /** What the exhaustive FLOAT sweep found, by the region of native's own result. */
    private static final class ExpSweep {
        final double bound;
        String refusal;
        long elements;
        long interiorPairs;
        long interiorMaxUlp;
        String interiorMaxAt = "";
        long interiorOutside;
        long tailPairs;
        long tailMaxUlp;
        String tailMaxAt = "";
        long tailOutside;
        long pinned;
        long pinMismatches;
        long specialMismatches;
        final List<String> interiorFailures = new ArrayList<>();
        final List<String> failures = new ArrayList<>();

        ExpSweep(double bound) {
            this.bound = bound;
        }

        void fail(List<String> into, String kind, float x, float want, float got) {
            if (into.size() < FAILURE_LIMIT) into.add(kind + floatAt(x, want, got));
        }

        void add(float x, float want, float got) {
            ++elements;
            if (Float.isNaN(x) || Float.isNaN(want) || Float.isNaN(got)) {
                if (!(Float.isNaN(want) && Float.isNaN(got))) {
                    ++specialMismatches;
                    fail(failures, "nan", x, want, got);
                }
                return;
            }
            if (x >= EXP_CLAMP || x <= -EXP_CLAMP) {
                ++pinned;
                if (!sameBits(want, got)) {
                    ++pinMismatches;
                    fail(failures, "pinned", x, want, got);
                }
                return;
            }
            if (Float.isInfinite(want) || Float.isInfinite(got) || want == 0.0f || got == 0.0f) {
                if (!sameBits(want, got)) {
                    ++specialMismatches;
                    fail(failures, "special", x, want, got);
                }
                return;
            }
            final long distance = floatUlp(want, got);
            if (Math.abs(want) >= Float.MIN_NORMAL) {
                ++interiorPairs;
                if (distance > interiorMaxUlp) {
                    interiorMaxUlp = distance;
                    interiorMaxAt = floatAt(x, want, got);
                }
                if (distance > bound) {
                    ++interiorOutside;
                    fail(interiorFailures, "interior " + distance + " ULP", x, want, got);
                }
            } else {
                ++tailPairs;
                if (distance > tailMaxUlp) {
                    tailMaxUlp = distance;
                    tailMaxAt = floatAt(x, want, got);
                }
                if (distance > bound) {
                    ++tailOutside;
                    fail(failures, "tail " + distance + " ULP", x, want, got);
                }
            }
        }

        @Override
        public String toString() {
            return "elements=" + elements + " bound=" + bound + " interiorPairs=" + interiorPairs + " interiorMaxUlp="
                    + interiorMaxUlp + interiorMaxAt + " interiorOutside=" + interiorOutside + " tailPairs=" + tailPairs
                    + " tailMaxUlp=" + tailMaxUlp + tailMaxAt + " tailOutside=" + tailOutside + " pinned=" + pinned
                    + " pinMismatches=" + pinMismatches + " specialMismatches=" + specialMismatches;
        }
    }

    private static volatile ExpSweep exhaustiveFloatExp;

    /** The exhaustive FLOAT sweep, run once per JVM and read by every method that asserts on it. */
    private static ExpSweep exhaustiveFloatExpSweep() {
        final double bound = floatExpBound();
        ExpSweep sweep = exhaustiveFloatExp;
        if (sweep == null || sweep.bound != bound) {
            sweep = runExhaustiveFloatExpSweep(bound);
            exhaustiveFloatExp = sweep;
        }
        return sweep;
    }

    /**
     * Every FLOAT bit pattern through the exp op: native's eager result beside the lane's, the graph pinned once and
     * fed one chunk of patterns per execution.
     */
    private static ExpSweep runExhaustiveFloatExpSweep(double bound) {
        final ExpSweep sweep = new ExpSweep(bound);
        final float[] xs = new float[SWEEP_CHUNK];
        final long chunks = (1L << 32) / SWEEP_CHUNK;
        try (SameDiff eager = graph(Probe.EXP, DataType.FLOAT, SWEEP_CHUNK);
             SameDiff lane = graph(Probe.EXP, DataType.FLOAT, SWEEP_CHUNK)) {
            for (long chunk = 0; chunk < chunks; chunk++) {
                final long base = chunk * SWEEP_CHUNK;
                for (int i = 0; i < SWEEP_CHUNK; i++) xs[i] = Float.intBitsToFloat((int) (base + i));
                final Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", Nd4j.createFromArray(xs));
                final float[] want = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out")
                        .get("out").data().asFloat();
                final String context = "exp/FLOAT exhaustive chunk " + chunk;
                final LaneRun run = chunk == 0 ? runOnOpenVino(context, lane, inputs) : runPinned(context, lane, inputs);
                if (!run.admitted) {
                    sweep.refusal = run.refusal;
                    return sweep;
                }
                final float[] got = run.actual.data().asFloat();
                for (int i = 0; i < SWEEP_CHUNK; i++) sweep.add(xs[i], want[i], got[i]);
            }
        }
        return sweep;
    }

    /**
     * Every FLOAT input whose native result is a normal float, (-88, 88) less the subnormal tail: the leaf's emitter
     * arm, the plugin's Exp itself. Within the FLOAT bound. This holds before and after the leaf lands (the arm is the
     * same op), so it is the figure {@code kOpenVinoExpMeasuredUlp} is checked against.
     */
    @Test
    void expInteriorEveryFloatWithinMeasuredBound() {
        final ExpSweep sweep = exhaustiveFloatExpSweep();
        assertTrue(sweep.refusal == null, "exp/FLOAT: the lane must admit exp: " + sweep.refusal);
        assertEquals(0L, sweep.interiorOutside, "exp/FLOAT: " + sweep.interiorOutside + " input(s) whose native result"
                + " is a normal float are farther than " + sweep.bound + " ULP from it: " + sweep.interiorFailures
                + "; " + sweep);
    }

    /**
     * Every one of the 2^32 FLOAT patterns: NaN and the clamp's pinned points (|x| &gt;= 88, the infinities among them)
     * are native's bits, no other special-value outcome differs, and every finite result, the subnormal tail
     * included, is within the FLOAT bound.
     */
    @Test
    void expEveryFloatMatchesNativeAtThePinnedPointsAndWithinTheBound() {
        final ExpSweep sweep = exhaustiveFloatExpSweep();
        assertTrue(sweep.refusal == null, "exp/FLOAT: the lane must admit exp: " + sweep.refusal);
        assertEquals(1L << 32, sweep.elements, "exp/FLOAT: the sweep must cover every pattern; " + sweep);
        assertEquals(0L, sweep.pinMismatches + sweep.specialMismatches + sweep.tailOutside + sweep.interiorOutside,
                "exp/FLOAT: " + sweep.failures + sweep.interiorFailures + "; " + sweep);
    }

    /**
     * The leaf's tail, exp(x + 64) * fl(e^-64), over every FLOAT in [-110, -87]: the whole raw tail (a raw exp node
     * hands the leaf any x below -88; native expf is 0 below about -103.97) and the part of [-88, -87] whose native
     * result is subnormal. The graph exp(x + 64) * fl(e^-64) through the exp op is the leaf's tail bit for bit for x in
     * [-151.3, -88): x + 64 is exact, inside the clamp, and at or above the smallest x whose exp is normal, so the
     * leaf takes its emitter arm on it.
     * <ul>
     *   <li>x &gt;= -88: against native's own bits (the exp op is native's expf there), where native is subnormal;</li>
     *   <li>x &lt; -88: no op evaluates native's unclamped expf, so against e^x rounded once to FLOAT. glibc's expf is
     *       within 0.502 ULP of e^x, so native is that value or one of its neighbours (asserted on the observable
     *       part), and a lane d ULP from it is at most d + 1 from native: d + 1 must be within the bound.</li>
     * </ul>
     */
    @Test
    void expShift64TailOverTheWholeRawTail() {
        final double bound = floatExpBound();
        final float[] xs = rawTailDomain();
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.createFromArray(xs));
        final float[] nativeExp;
        try (SameDiff eager = graph(Probe.EXP, DataType.FLOAT, xs.length)) {
            nativeExp = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out").get("out")
                    .data().asFloat();
        }
        final LaneRun run;
        try (SameDiff sd = shift64TailGraph(xs.length)) {
            run = runOnOpenVino("exp tail exp(x+64)*fl(e^-64)", sd, inputs);
        }
        assertTrue(run.admitted, "exp tail: the lane must admit exp(x+64)*fl(e^-64): " + run.refusal);
        final float[] lane = run.actual.data().asFloat();

        long observable = 0;
        long observableNotCorrectlyRounded = 0;
        long raw = 0;
        long maxUlp = 0;
        String maxAt = "";
        final List<String> referenceFailures = new ArrayList<>();
        final List<String> failures = new ArrayList<>();
        long outside = 0;
        for (int i = 0; i < xs.length; i++) {
            final float x = xs[i];
            final float got = lane[i];
            final float rounded = correctlyRoundedExp(x);
            final long distance;
            final float reference;
            if (x >= -EXP_CLAMP) {
                final float want = nativeExp[i];
                if (Math.abs(want) >= Float.MIN_NORMAL) continue;
                ++observable;
                final long nativeFromRounded = floatUlp(want, rounded);
                if (nativeFromRounded != 0) ++observableNotCorrectlyRounded;
                if (nativeFromRounded > 1 && referenceFailures.size() < FAILURE_LIMIT) {
                    referenceFailures.add(floatAt(x, want, rounded));
                }
                distance = tailDistance(want, got);
                reference = want;
            } else {
                ++raw;
                final long fromRounded = tailDistance(rounded, got);
                distance = fromRounded == Long.MAX_VALUE ? fromRounded : fromRounded + 1;
                reference = rounded;
            }
            if (distance > maxUlp) {
                maxUlp = distance;
                maxAt = floatAt(x, reference, got);
            }
            if (distance > bound) {
                ++outside;
                if (failures.size() < FAILURE_LIMIT) failures.add(distance + " ULP" + floatAt(x, reference, got));
            }
        }
        final String summary = "observable=" + observable + " (native not correctly rounded at "
                + observableNotCorrectlyRounded + ") raw=" + raw + " maxUlp=" + maxUlp + maxAt + " bound=" + bound;
        assertTrue(observable > 0 && raw > 0, "exp tail: the domain must reach both parts; " + summary);
        assertTrue(referenceFailures.isEmpty(), "exp tail: native is more than one ULP from e^x correctly rounded at "
                + referenceFailures + ", so the raw part's reference argument does not hold; " + summary);
        assertEquals(0L, outside, "exp tail: " + outside + " point(s) beyond the bound (raw points: the distance to"
                + " e^x correctly rounded plus one; a flushed or invented zero is never within it): " + failures + "; "
                + summary);
    }

    /** A distance on the FLOAT lattice, where a zero against a non-zero is a significant deviation, never in bound. */
    private static long tailDistance(float reference, float got) {
        if ((reference == 0.0f) != (got == 0.0f)) return Long.MAX_VALUE;
        return floatUlp(reference, got);
    }

    /** Every FLOAT in [-110, -87], ascending in magnitude. */
    private static float[] rawTailDomain() {
        final int from = Float.floatToIntBits(87.0f);
        final int to = Float.floatToIntBits(110.0f);
        final float[] xs = new float[to - from + 1];
        for (int bits = from; bits <= to; bits++) xs[bits - from] = -Float.intBitsToFloat(bits);
        return xs;
    }

    private static SameDiff shift64TailGraph(long length) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, length);
        sd.math().exp(x.add(64.0)).mul(E_TO_MINUS_64).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * e^x rounded once to the nearest FLOAT. StrictMath's exp is within one ULP of e^x, so e^x lies between the
     * double's neighbours; when both round to one float that is the answer, otherwise e^x is decided against the
     * midpoint of the two floats at {@link #EXP_PRECISION} (no tie: e^x is irrational for every non-zero float x).
     */
    static float correctlyRoundedExp(float x) {
        final double d = StrictMath.exp(x);
        final float low = (float) Math.nextDown(d);
        final float high = (float) Math.nextUp(d);
        if (low == high) return low;
        final BigDecimal midpoint = new BigDecimal(low).add(new BigDecimal(high)).divide(BigDecimal.valueOf(2));
        return bigExp(new BigDecimal(x)).compareTo(midpoint) < 0 ? low : high;
    }

    /** e^y at {@link #EXP_PRECISION}: Taylor series of y / 2^10, squared ten times; e^-y as 1 / e^y. */
    private static BigDecimal bigExp(BigDecimal y) {
        if (y.signum() < 0) return BigDecimal.ONE.divide(bigExp(y.negate()), EXP_PRECISION);
        final int halvings = 10;
        final BigDecimal reduced = y.divide(BigDecimal.valueOf(1L << halvings), EXP_PRECISION);
        BigDecimal sum = BigDecimal.ONE;
        BigDecimal term = BigDecimal.ONE;
        for (int k = 1; k < 60; k++) {
            term = term.multiply(reduced, EXP_PRECISION).divide(BigDecimal.valueOf(k), EXP_PRECISION);
            sum = sum.add(term, EXP_PRECISION);
        }
        for (int i = 0; i < halvings; i++) sum = sum.multiply(sum, EXP_PRECISION);
        return sum;
    }

    static Stream<Arguments> narrowDtypes() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16));
    }

    /**
     * Every one of the 65,536 HALF / BFLOAT16 patterns: the special-value outcomes and the clamp's pinned points
     * (|x| &gt;= 88, where HALF's result is the 65504 cap) are native's bits, every other finite result within one
     * ULP of the output lattice (the central policy for a narrow output).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("narrowDtypes")
    void expEveryNarrowPatternWithinOneUlpAndSpecialsExact(DataType dtype) {
        final String label = "exp/" + dtype;
        final double[] xs = sixteenBitDomain(dtype == DataType.HALF);
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xs, dtype, xs.length));
        final INDArray expected = nativeResult(() -> graph(Probe.EXP, dtype, xs.length), inputs);
        final LaneRun run;
        try (SameDiff sd = graph(Probe.EXP, dtype, xs.length)) {
            run = runOnOpenVino(label, sd, inputs);
        }
        assertTrue(run.admitted, label + ": the lane must admit exp: " + run.refusal);
        final Measurement m = measure(dtype, xs, null, expected, run.actual, null);
        assertEquals(0L, m.specialMismatches(), label + ": special-value outcomes differ from native: " + m.specialPairs
                + "; " + m);
        assertTrue(m.maxUlp <= NARROW_EXP_ULP, label + ": farther than " + NARROW_EXP_ULP + " ULP from native; " + m);
        final double[] e = values(expected);
        final double[] a = values(run.actual);
        long pinMismatches = 0;
        final List<String> pins = new ArrayList<>();
        for (int i = 0; i < xs.length; i++) {
            if (!(Math.abs(xs[i]) >= EXP_CLAMP)) continue;
            if (Double.doubleToRawLongBits(e[i]) != Double.doubleToRawLongBits(a[i])) {
                ++pinMismatches;
                if (pins.size() < FAILURE_LIMIT) pins.add(at(xs, null, i, e[i], a[i]));
            }
        }
        assertEquals(0L, pinMismatches, label + ": the clamp's pinned points must be native's bits: " + pins);
    }

    /** No bound is declared for a DOUBLE exp on the lane (it computes in f32), so the lane declines it. */
    @Test
    void expDoubleIsDeclined() {
        final double[] xs = domainOf(Probe.EXP, DataType.DOUBLE)[0];
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xs, DataType.DOUBLE, xs.length));
        final LaneRun run;
        try (SameDiff sd = graph(Probe.EXP, DataType.DOUBLE, xs.length)) {
            run = runOnOpenVino("exp/DOUBLE", sd, inputs);
        }
        assertTrue(!run.admitted, "exp/DOUBLE: no bound is declared for a DOUBLE exp on " + ENGINE
                + ", so the lane must decline it, and it admitted it");
    }

    /**
     * The forms an exact-at-the-specials exp could take over [-88, ln(FLT_MIN)), where the plugin's own Exp returns
     * 0 and native returns a subnormal. Each is measured on the subnormal grid against native before one is drafted:
     * <ul>
     *   <li>{@code DIRECT}: the plugin's Exp as it is (the flush this sweep counts);</li>
     *   <li>{@code SQUARE_HALF}: Exp(0.5x) squared (0.5x is exact; the Exp error enters twice);</li>
     *   <li>{@code SHIFT_32} / {@code SHIFT_64}: Exp(x + c) times fl(e^-c). x + c is exact for x in [-88, -87.3], and
     *       the constant carries half an ULP of a normal float.</li>
     * </ul>
     */
    private enum ExpTail {
        DIRECT("exp(x)"),
        SQUARE_HALF("exp(0.5x)^2"),
        SHIFT_32("exp(x+32)*fl(e^-32)"),
        SHIFT_64("exp(x+64)*fl(e^-64)");

        final String label;

        ExpTail(String label) {
            this.label = label;
        }

        SDVariable build(SDVariable x) {
            final SameDiff sd = x.getSameDiff();
            switch (this) {
                case SQUARE_HALF: {
                    final SDVariable half = sd.math().exp(x.mul(0.5));
                    return half.mul(half);
                }
                case SHIFT_32:
                    return sd.math().exp(x.add(32.0)).mul((double) (float) Math.exp(-32.0));
                case SHIFT_64:
                    return sd.math().exp(x.add(64.0)).mul((double) (float) Math.exp(-64.0));
                default:
                    return sd.math().exp(x);
            }
        }

        @Override
        public String toString() {
            return label;
        }
    }

    static Stream<Arguments> expTails() {
        final List<Arguments> cases = new ArrayList<>();
        for (ExpTail tail : ExpTail.values()) cases.add(Arguments.of(tail));
        return cases.stream();
    }

    /**
     * Every FLOAT in [-88, ln(FLT_MIN)), against native's exp on the output's own (subnormal) lattice. One
     * {@code OPENVINO_EXP_TAIL} line per form gives the max ULP, the histogram, the special counts and
     * {@code notNative}, the number of points whose bits differ from native's. A form the lane refuses is reported
     * with its refusal. This measures; it asserts nothing about the distance.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("expTails")
    void expSubnormalTailFormsAgainstNative(ExpTail tail) {
        final double[] xs = expTailDomain();
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", WholeSpaceLaneRun.array(xs, DataType.FLOAT, xs.length));
        final INDArray expected = nativeResult(() -> graph(Probe.EXP, DataType.FLOAT, xs.length), inputs);
        final LaneRun run;
        try (SameDiff sd = tailGraph(tail, xs.length)) {
            run = runOnOpenVino("exp tail " + tail, sd, inputs);
        }
        final String head = "OPENVINO_EXP_TAIL form=" + tail.label + " points=" + xs.length + " admitted="
                + run.admitted;
        if (!run.admitted) {
            System.out.println(head + " refusal=" + run.refusal);
            return;
        }
        final Measurement m = measure(DataType.FLOAT, xs, null, expected, run.actual, null);
        System.out.println(head + " " + m);
        for (String pair : m.specialPairs) System.out.println("SPECIAL_PAIR openvino exp tail " + tail + " " + pair);
    }

    /** Every FLOAT in [-88, ln(FLT_MIN)), ascending: native's clamp floor up to where exp(x) turns normal. */
    private static double[] expTailDomain() {
        final List<Double> values = new ArrayList<>();
        for (int bits = Float.floatToIntBits(-88.0f); Float.intBitsToFloat(bits) < LN_FLT_MIN; bits--) {
            values.add((double) Float.intBitsToFloat(bits));
        }
        final double[] result = new double[values.size()];
        for (int i = 0; i < result.length; i++) result[i] = values.get(i);
        return result;
    }

    private static SameDiff tailGraph(ExpTail tail, long length) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", DataType.FLOAT, length);
        tail.build(x).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    // ── the lane, pinned ────────────────────────────────────────────────────────────────────────

    private static final class LaneRun {
        final boolean admitted;
        final INDArray actual;
        final String refusal;

        private LaneRun(boolean admitted, INDArray actual, String refusal) {
            this.admitted = admitted;
            this.actual = actual;
            this.refusal = refusal;
        }

        static LaneRun ran(INDArray actual) {
            return new LaneRun(true, actual, "");
        }

        static LaneRun refused(String refusal) {
            return new LaneRun(false, null, refusal);
        }
    }

    /**
     * The graph's segment 0 pinned to the OpenVINO backend through the production admission and executed until the
     * lane ran it. A pin the lane refuses ({@code IllegalStateException}: it does not admit the slot range) is the
     * answer "not admitted", with the refusal as its reason; a pin accepted but a segment the lane did not compile, or
     * one that ran a native supplier inside, is reported the same way (the lane stands in for no op).
     */
    private static LaneRun runOnOpenVino(String context, SameDiff sd, Map<String, INDArray> inputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, "out");

        final DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " warm-up");
        assumeTrue(handle.availableBackends().contains(OPENVINO),
                context + ": the OpenVINO lane is unavailable: " + handle.availableBackends());
        assertTrue(handle.numSegments() > 0, context + ": a segment is required");
        try {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, OPENVINO);
        } catch (IllegalStateException refused) {
            return LaneRun.refused(String.valueOf(refused.getMessage()));
        }
        handle.invalidateSegmentCache(0);

        final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle, () -> { },
                () -> sd.output(inputs, "out").get("out").dup(), DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                context + " settle after override");
        final String refusal = laneRefusal(handle);
        return refusal == null ? LaneRun.ran(actual) : LaneRun.refused(refusal);
    }

    /**
     * A further execution of a graph {@link #runOnOpenVino} already pinned, with new inputs of the same shape: run
     * until the lane executed, and held to the same verdict (compiled by the lane, no native supplier inside).
     */
    private static LaneRun runPinned(String context, SameDiff sd, Map<String, INDArray> inputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        final DspHandle handle = sd.dsp();
        final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> sd.output(inputs, "out").get("out").dup(), context);
        final String refusal = laneRefusal(handle);
        return refusal == null ? LaneRun.ran(actual) : LaneRun.refused(refusal);
    }

    /** Why segment 0's execution is not the lane's own, or {@code null} when it is. */
    private static String laneRefusal(DspHandle handle) {
        final String compiled = handle.segmentCompiledBackend(0);
        if (compiled == null || !compiled.contains(OPENVINO)) {
            return "segment 0 was not compiled by " + OPENVINO + ", was " + compiled;
        }
        final String audit = handle.segmentCompilationAudit(0);
        if (audit == null || !audit.contains("\"wasCompiled\":true") || audit.contains("\"isNativeHandled\":true")) {
            return "the lane did not compile segment 0 without a native supplier: " + audit;
        }
        return null;
    }

    /** Native's eager result: DSP off, helpers off, the graph built fresh so neither run sees the other's state. */
    private static INDArray nativeResult(Supplier<SameDiff> graph, Map<String, INDArray> inputs) {
        try (SameDiff eager = graph.get()) {
            return WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out").get("out");
        }
    }

    private static SameDiff graph(Probe probe, DataType dtype, long length) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", dtype, length);
        final SDVariable y = probe.binary ? sd.placeHolder("y", dtype, length) : null;
        probe.build(sd, x, y).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    // ── what the central table declares for this lane ───────────────────────────────────────────

    private static volatile String inventory;

    /** The catalog inventory every declared fact is read from; {@code ""} when this artifact cannot produce it. */
    private static String inventoryReport() {
        String report = inventory;
        if (report == null) {
            try {
                report = TranscendentalUlp.inventoryReport();
            } catch (Throwable unavailable) {
                report = "";
            }
            inventory = report;
        }
        return report;
    }

    /** The evaluator the lane's tables register ({@code EXACT} when none: nothing is declared for the lane). */
    private static String evaluatorOfLane() {
        return TranscendentalUlp.evaluatorOf(ENGINE, inventoryReport());
    }

    private static TranscendentalUlp.Declared declaredBound(String evaluator, Probe probe, DataType dtype) {
        return TranscendentalUlp.declared(evaluator, probe.declaredOp, dtype, inventoryReport());
    }

    // ── the measurement ─────────────────────────────────────────────────────────────────────────

    private static final long[] HISTOGRAM_UPPER = {0, 1, 2, 3, 8, 16, Long.MAX_VALUE};
    /** How many special-value pairs one measurement itemises (native beside the lane), after which it only counts. */
    private static final int SPECIAL_PAIR_LIMIT = 32;
    private static final String[] HISTOGRAM_NAMES = {"0", "1", "2", "3", "4-8", "9-16", "17+"};

    /** Everything one admitted run measured against native, on the output dtype's own value lattice. */
    private static final class Measurement {
        final int elements;
        long ulpPairs;
        long maxUlp;
        String maxUlpAt = "";
        long maxUlpNormalResults;
        long maxUlpSubnormalResults;
        double maxAbs;
        String maxAbsAt = "";
        final long[] histogram = new long[HISTOGRAM_UPPER.length];
        long nan;
        long inf;
        long flush;
        long signedZero;
        long outsideDeclared;
        /** Pairs whose bits differ from native's, a ULP distance or a special outcome, over every element. */
        long notNative;
        /** The first {@link #SPECIAL_PAIR_LIMIT} special-value pairs, each with its kind, input, native and lane. */
        final List<String> specialPairs = new ArrayList<>();
        final boolean declaredChecked;

        Measurement(int elements, boolean declaredChecked) {
            this.elements = elements;
            this.declaredChecked = declaredChecked;
        }

        long specialMismatches() {
            return nan + inf + flush + signedZero;
        }

        void special(String kind, String at) {
            ++notNative;
            if (specialPairs.size() < SPECIAL_PAIR_LIMIT) specialPairs.add(kind + at);
        }

        @Override
        public String toString() {
            final StringBuilder histogramText = new StringBuilder();
            for (int i = 0; i < histogram.length; i++) {
                if (i > 0) histogramText.append(',');
                histogramText.append(HISTOGRAM_NAMES[i]).append('=').append(histogram[i]);
            }
            return "elements=" + elements + " ulpPairs=" + ulpPairs + " maxUlp=" + maxUlp + maxUlpAt
                    + " maxUlpNormalResults=" + maxUlpNormalResults + " maxUlpSubnormalResults="
                    + maxUlpSubnormalResults + " maxAbs=" + format(maxAbs) + maxAbsAt + " histogram["
                    + histogramText + "] special{nan=" + nan + ",inf=" + inf + ",flush=" + flush + ",signedZero="
                    + signedZero + "} notNative=" + notNative
                    + (declaredChecked ? " outsideDeclared=" + outsideDeclared : "");
        }
    }

    private static String format(double value) {
        return String.format("%.9g", value);
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** The smallest positive normal value of {@code dtype}: a result below it is on the subnormal lattice. */
    private static double minNormal(DataType dtype) {
        switch (dtype) {
            case HALF:
                return 0x1.0p-14;
            case BFLOAT16:
                return 0x1.0p-126;
            case DOUBLE:
                return Double.MIN_NORMAL;
            default:
                return Float.MIN_NORMAL;
        }
    }

    private static int histogramBucket(long distance) {
        for (int i = 0; i < HISTOGRAM_UPPER.length; i++) {
            if (distance <= HISTOGRAM_UPPER[i]) return i;
        }
        return HISTOGRAM_UPPER.length - 1;
    }

    /**
     * {@code actual} against {@code expected} element by element. A pair whose special-value outcome differs (one NaN,
     * one infinity of another sign or magnitude, a flushed or invented zero, a signed zero of the other sign) is a
     * SIGNIFICANT deviation (NumericsPermission.h) and is counted by kind, never as a distance. Every other pair is a
     * finite, non-zero pair measured in ULP of {@code dtype}'s lattice and in absolute error.
     */
    private static Measurement measure(DataType dtype, double[] xs, double[] ys, INDArray expected, INDArray actual,
                                       TranscendentalUlp.Declared declared) {
        assertEquals(dtype, expected.dataType(), "the native result dtype");
        assertEquals(dtype, actual.dataType(), "the lane result dtype");
        final double[] e = values(expected);
        final double[] a = values(actual);
        assertEquals(e.length, a.length, "element count");
        final double minNormal = minNormal(dtype);
        final Measurement m = new Measurement(e.length, declared != null);
        for (int i = 0; i < e.length; i++) {
            final double want = e[i];
            final double got = a[i];
            if (Double.isNaN(want) || Double.isNaN(got)) {
                if (Double.isNaN(want) != Double.isNaN(got)) {
                    ++m.nan;
                    m.special("nan", at(xs, ys, i, want, got));
                }
                continue;
            }
            if (Double.isInfinite(want) || Double.isInfinite(got)) {
                if (want != got) {
                    ++m.inf;
                    m.special("inf", at(xs, ys, i, want, got));
                }
                continue;
            }
            if (want == 0.0 || got == 0.0) {
                if (Double.doubleToLongBits(want) != Double.doubleToLongBits(got)) {
                    if (want == 0.0 && got == 0.0) {
                        ++m.signedZero;
                        m.special("signedZero", at(xs, ys, i, want, got));
                    } else {
                        ++m.flush;
                        m.special("flush", at(xs, ys, i, want, got));
                    }
                }
                continue;
            }
            final long distance = TranscendentalUlp.ulpDistance(want, got, dtype);
            if (distance != 0) ++m.notNative;
            ++m.ulpPairs;
            ++m.histogram[histogramBucket(distance)];
            final double error = Math.abs(want - got);
            if (error > m.maxAbs) {
                m.maxAbs = error;
                m.maxAbsAt = at(xs, ys, i, want, got);
            }
            if (distance > m.maxUlp) {
                m.maxUlp = distance;
                m.maxUlpAt = at(xs, ys, i, want, got);
            }
            if (Math.abs(want) >= minNormal && Math.abs(got) >= minNormal) {
                m.maxUlpNormalResults = Math.max(m.maxUlpNormalResults, distance);
            } else {
                m.maxUlpSubnormalResults = Math.max(m.maxUlpSubnormalResults, distance);
            }
            if (declared != null && (double) distance > declared.at(Math.abs(xs[i]))) ++m.outsideDeclared;
        }
        return m;
    }

    private static String at(double[] xs, double[] ys, int index, double expected, double actual) {
        return " (x=" + format(xs[index]) + (ys == null ? "" : " y=" + format(ys[index])) + " expected="
                + format(expected) + " [" + Double.toHexString(expected) + "] actual=" + format(actual) + " ["
                + Double.toHexString(actual) + "])";
    }

    // ── the inputs: the full range of the dtype ─────────────────────────────────────────────────

    private static double[][] domainOf(Probe probe, DataType dtype) {
        switch (dtype) {
            case HALF:
            case BFLOAT16: {
                final double[] all = sixteenBitDomain(dtype == DataType.HALF);
                return probe.binary ? sixteenBitPairs(all) : new double[][] {all};
            }
            case DOUBLE: {
                final double[] wide = floatDomain();
                final double[] xs = new double[DOUBLE_DOMAIN_LENGTH];
                final double[] ys = new double[DOUBLE_DOMAIN_LENGTH];
                for (int i = 0; i < DOUBLE_DOMAIN_LENGTH; i++) {
                    xs[i] = wide[i];
                    ys[i] = wide[(int) ((i * 2654435761L) % wide.length)];
                }
                return probe.binary ? new double[][] {xs, ys} : new double[][] {xs};
            }
            default:
                return withBoundaryBlock(probe, probe.binary ? floatPairs() : new double[][] {floatDomain()});
        }
    }

    /**
     * {@code base} with the FLOAT values at which only Round's or Mod's deviation from native shows appended: a
     * stride over the bit patterns and a dense sweep land on almost none of them (no exact tie of the dense sweep, no
     * quotient that crosses an integer). The 16-bit domains hold every pattern already, so they need no block.
     */
    private static double[][] withBoundaryBlock(Probe probe, double[][] base) {
        final double[][] block;
        switch (probe) {
            case ROUND:
                block = new double[][] {roundBoundaryValues()};
                break;
            case FMOD:
                block = fmodQuotientBoundaryPairs();
                break;
            default:
                return base;
        }
        final double[][] joined = new double[base.length][];
        for (int operand = 0; operand < base.length; operand++) {
            joined[operand] = new double[base[operand].length + block[operand].length];
            System.arraycopy(base[operand], 0, joined[operand], 0, base[operand].length);
            System.arraycopy(block[operand], 0, joined[operand], base[operand].length, block[operand].length);
        }
        return joined;
    }

    /**
     * Round's boundary values (FLOAT): every k + 0.5 and its one-ULP neighbours for k below 4096, both signs (the
     * ties roundf sends away from zero and the neighbours it does not); the sixteen largest floats below one half,
     * both signs (floor(|x| + 0.5) rounds the largest of them up to 1); the integers on both sides of 2^23 and 2^24,
     * odd and even (|x| + 0.5 is a float32 tie there that rounds to even); the zeros of both signs, the smallest
     * subnormal, the infinities and NaN.
     */
    private static double[] roundBoundaryValues() {
        final List<Double> values = new ArrayList<>();
        for (int k = 0; k < 4096; k++) {
            final int tie = Float.floatToIntBits(k + 0.5f);
            for (int delta = -1; delta <= 1; delta++) {
                final double neighbour = Float.intBitsToFloat(tie + delta);
                values.add(neighbour);
                values.add(-neighbour);
            }
        }
        final int justBelowHalf = Float.floatToIntBits(0.5f) - 1;
        for (int i = 0; i < 16; i++) {
            final double below = Float.intBitsToFloat(justBelowHalf - i);
            values.add(below);
            values.add(-below);
        }
        for (final int centre : new int[] {1 << 23, 1 << 24}) {
            for (int offset = -8; offset <= 8; offset++) {
                final double integer = (float) (centre + offset);
                values.add(integer);
                values.add(-integer);
            }
        }
        for (final float edge : new float[] {0.0f, -0.0f, Float.MIN_VALUE, -Float.MIN_VALUE, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, Float.NaN}) {
            values.add((double) edge);
        }
        final double[] result = new double[values.size()];
        for (int i = 0; i < result.length; i++) result[i] = values.get(i);
        return result;
    }

    /**
     * Mod's quotient-boundary pairs (FLOAT): x = n * y rounded to FLOAT, and its one-ULP neighbours, for n up to 1500
     * and fourteen divisors that are not powers of two, both signs of x. There the float32 quotient x / y rounds up to
     * an integer the exact quotient is just below (or the reverse), so trunc(x / y) is one off and x - trunc(x / y) * y
     * is 0 or a value of the wrong sign where fmodf is just under y. Then the huge quotients (1e10 / 3, FLT_MAX / 3),
     * a divisor of zero and of infinity, an infinite dividend, NaN, the signed zeros and subnormals.
     */
    private static double[][] fmodQuotientBoundaryPairs() {
        final float[] divisors = {0.1f, 0.2f, 0.3f, 0.7f, 1.1f, 3.0f, 5.1f, 7.89f, 0.01f, 0.3333333f, 2.5f, 10.0f,
                0.6f, 1e-3f};
        final List<Double> xs = new ArrayList<>();
        final List<Double> ys = new ArrayList<>();
        for (final float divisor : divisors) {
            for (int n = 1; n <= 1500; n++) {
                final float multiple = (float) ((double) n * divisor);
                final int bits = Float.floatToIntBits(multiple);
                for (int delta = -1; delta <= 1; delta++) {
                    final double dividend = Float.intBitsToFloat(bits + delta);
                    xs.add(dividend);
                    ys.add((double) divisor);
                    xs.add(-dividend);
                    ys.add((double) divisor);
                }
            }
        }
        final float[][] specials = {
                {1e10f, 3.0f}, {-1e10f, 3.0f}, {16777216.0f, 3.0f}, {Float.MAX_VALUE, 3.0f}, {Float.MAX_VALUE, 1e-3f},
                {1.0f, 0.0f}, {0.0f, 1.0f}, {-0.0f, 1.0f}, {0.0f, -1.0f}, {-0.0f, -1.0f}, {3.0f, Float.POSITIVE_INFINITY},
                {3.0f, Float.NEGATIVE_INFINITY}, {-3.0f, Float.POSITIVE_INFINITY}, {Float.POSITIVE_INFINITY, 3.0f},
                {Float.NEGATIVE_INFINITY, 3.0f}, {Float.NaN, 1.0f}, {1.0f, Float.NaN}, {1e-30f, 3e-31f},
                {Float.MIN_VALUE, 3.0f}, {3.0f, Float.MIN_VALUE}, {7.0f, 2.0f}, {-7.0f, 2.0f}, {7.5f, 2.5f},
                {5.0f, 0.5f}, {-5.0f, 0.5f}};
        for (final float[] pair : specials) {
            xs.add((double) pair[0]);
            ys.add((double) pair[1]);
        }
        final double[][] pairs = new double[2][xs.size()];
        for (int i = 0; i < xs.size(); i++) {
            pairs[0][i] = xs.get(i);
            pairs[1][i] = ys.get(i);
        }
        return pairs;
    }

    /** Edge values, a stride over every FLOAT bit pattern, a dense sweep of [-12, 12] and a log-uniform sweep of
     *  magnitudes over the whole finite range, both signs. Every value is a FLOAT widened exactly. */
    private static double[] floatDomain() {
        final Random random = new Random(20261119L);
        final double[] values = new double[FLOAT_EDGES.length + FLOAT_PATTERN_COUNT + FLOAT_DENSE_COUNT
                + FLOAT_LOG_UNIFORM_COUNT];
        int k = 0;
        for (float edge : FLOAT_EDGES) values[k++] = edge;
        int bits = 0x01234567;
        for (int i = 0; i < FLOAT_PATTERN_COUNT; i++) {
            values[k++] = Float.intBitsToFloat(bits);
            bits += FLOAT_PATTERN_STRIDE;
        }
        for (int i = 0; i < FLOAT_DENSE_COUNT; i++) {
            values[k++] = (float) (-12.0 + 24.0 * i / (FLOAT_DENSE_COUNT - 1));
        }
        for (int i = 0; i < FLOAT_LOG_UNIFORM_COUNT; i++) {
            final double magnitude = Math.pow(2.0, -149.0 + 277.0 * random.nextDouble());
            values[k++] = (float) (random.nextBoolean() ? magnitude : -magnitude);
        }
        return values;
    }

    /** Pairs of the FLOAT domain for a two-operand op: the domain against a scrambled copy of itself (every exponent
     *  against every other), then a structured block of base in [-12, 12] against exponents in quarter steps. */
    private static double[][] floatPairs() {
        final double[] base = floatDomain();
        final int n = base.length;
        final double[] xs = new double[n + FLOAT_STRUCTURED_PAIR_COUNT];
        final double[] ys = new double[n + FLOAT_STRUCTURED_PAIR_COUNT];
        for (int i = 0; i < n; i++) {
            xs[i] = base[i];
            ys[i] = base[(int) ((i * 2654435761L) % n)];
        }
        for (int i = 0; i < FLOAT_STRUCTURED_PAIR_COUNT; i++) {
            xs[n + i] = (float) (-12.0 + 24.0 * i / (FLOAT_STRUCTURED_PAIR_COUNT - 1));
            ys[n + i] = (float) ((i % 29 - 14) * 0.25);
        }
        return new double[][] {xs, ys};
    }

    /** Every one of the 65,536 bit patterns of HALF or BFLOAT16, as the exactly representable value it holds. */
    private static double[] sixteenBitDomain(boolean half) {
        final double[] values = new double[1 << 16];
        for (int pattern = 0; pattern < values.length; pattern++) {
            values[pattern] = half ? halfToFloat(pattern) : Float.intBitsToFloat(pattern << 16);
        }
        return values;
    }

    /** Four pairings of the 16-bit domain against a permutation of itself (an odd multiplier is a bijection). */
    private static double[][] sixteenBitPairs(double[] all) {
        final int n = all.length;
        final int blocks = 4;
        final double[] xs = new double[n * blocks];
        final double[] ys = new double[n * blocks];
        for (int block = 0; block < blocks; block++) {
            for (int i = 0; i < n; i++) {
                xs[block * n + i] = all[i];
                ys[block * n + i] = all[(int) ((i * 40503L + block * 9973L) & (n - 1))];
            }
        }
        return new double[][] {xs, ys};
    }

    /** The IEEE binary16 value of the 16 bits {@code half} (java.lang.Float has no portable conversion before 20). */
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
