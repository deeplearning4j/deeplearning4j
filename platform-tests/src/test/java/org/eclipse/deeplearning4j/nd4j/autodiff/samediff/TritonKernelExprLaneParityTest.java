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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.core.JsonProcessingException;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of the Triton KernelExpr lane (Triton GPU on CUDA, Triton CPU on the CPU
 * artifact) against the eager native ops.
 *
 * <p>An elementwise slot whose KernelSpec admits it is generated from the spec body by the
 * one meta walk ({@code kernelspec::emitExpr}) through the Triton lane table: libdevice for
 * transcendentals, round-to-nearest arithmetic with a product and the sum it feeds rounded
 * separately (native CUDA is built with nvcc --fmad=false), and storage rounding exactly where
 * native rounds. Each case asserts that the op was compiled by Triton, that
 * its slot was generated from the expected KernelSpec (the central proof line,
 * RowDispatchTemplates.h:1116), and
 * that every element is bit-identical to the eager native op (any NaN matches any NaN,
 * signed zeros must match).
 *
 * <p>Inputs combine fixed edge values (signed zeros, the exp clamp at +-88, HALF overflow,
 * subnormals, infinities, NaN, rounding ties) with sweeps that change every iteration, so
 * a stale output from a previous iteration cannot match.
 */
class TritonKernelExprLaneParityTest {

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int REPORTED_MISMATCHES = 8;
    private static final Pattern LANE_GENERATED = LaneUnderTest.TRITON.laneGeneratedPattern();
    private static final Pattern COMPILE_DECISION = LaneUnderTest.TRITON.compileDecisionPattern();

    private static final float[] EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -2.5f, 2.0f, 3.0f,
            88.0f, -88.0f, 88.5f, -88.5f, 89.0f, -104.0f, 710.0f, -745.0f,
            1e-30f, -1e-30f, Float.MIN_NORMAL, 1e-40f, -1e-42f,
            65504.0f, -65504.0f, 65520.0f, 1e6f, -1e6f, 3e38f, -3e38f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
            0.1f, -0.7f, 20.0f, -20.0f, 7.0f, -9.0f, 3.1415927f, 1.5707964f, 6.0f, -6.0f
    };

    @FunctionalInterface
    interface LaneGraph {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    /** The op under test, the KernelSpec its slot must be generated from, and its operand count. */
    enum LaneOp {
        EXP("transform_strict/Exp", 1, (sd, x, y) -> sd.math().exp(x)),
        LOG("transform_strict/Log", 1, (sd, x, y) -> sd.math().log(x)),
        SIN("transform_strict/Sin", 1, (sd, x, y) -> sd.math().sin(x)),
        COS("transform_strict/Cosine", 1, (sd, x, y) -> sd.math().cos(x)),
        ERF("transform_strict/Erf", 1, (sd, x, y) -> sd.math().erf(x)),
        ERFC("transform_strict/Erfc", 1, (sd, x, y) -> sd.math().erfc(x)),
        LOG1P("transform_strict/Log1p", 1, (sd, x, y) -> sd.math().log1p(x)),
        SQRT("transform_float/Sqrt", 1, (sd, x, y) -> sd.math().sqrt(x)),
        RSQRT("transform_float/RSqrt", 1, (sd, x, y) -> sd.math().rsqrt(x)),
        ABS("transform_same/Abs", 1, (sd, x, y) -> sd.math().abs(x)),
        NEG("transform_same/Neg", 1, (sd, x, y) -> sd.math().neg(x)),
        SQUARE("transform_same/Square", 1, (sd, x, y) -> sd.math().square(x)),
        RECIPROCAL("transform_same/Reciprocal", 1, (sd, x, y) -> sd.math().reciprocal(x)),
        SIGN("transform_same/Sign", 1, (sd, x, y) -> sd.math().sign(x)),
        CEIL("transform_same/Ceiling", 1, (sd, x, y) -> sd.math().ceil(x)),
        FLOOR("transform_same/Floor", 1, (sd, x, y) -> sd.math().floor(x)),
        ROUND("transform_same/Round", 1, (sd, x, y) -> sd.math().round(x)),
        TANH("tanh", 1, (sd, x, y) -> sd.nn().tanh(x)),
        SIGMOID("sigmoid", 1, (sd, x, y) -> sd.nn().sigmoid(x)),
        HARD_SIGMOID("hardsigmoid", 1, (sd, x, y) -> sd.nn().hardSigmoid(x)),
        HARD_TANH("transform_strict/HardTanh", 1, (sd, x, y) -> sd.nn().hardTanh(x)),
        GELU("transform_strict/GELU", 1, (sd, x, y) -> sd.nn().gelu(x)),
        SWISH("transform_strict/Swish", 1, (sd, x, y) -> sd.nn().swish(x)),
        SILU("silu", 1, (sd, x, y) -> sd.nn().silu(x)),
        SELU("selu", 1, (sd, x, y) -> sd.nn().selu(x)),
        SOFTPLUS("softplus", 1, (sd, x, y) -> sd.nn().softplus(x)),
        SOFTSIGN("transform_strict/SoftSign", 1, (sd, x, y) -> sd.nn().softsign(x)),
        ELU("elu", 1, (sd, x, y) -> sd.nn().elu(x)),
        LEAKY_RELU("scalar/LeakyRELU", 1, (sd, x, y) -> sd.nn().leakyRelu(x, 0.01)),
        RELU6("scalar/RELU6", 1, (sd, x, y) -> sd.nn().relu6(x, 0.0)),
        CLIP_BY_VALUE("clipbyvalue", 1, (sd, x, y) -> sd.math().clipByValue(x, -0.75, 2.5)),
        ADD("add", 2, (sd, x, y) -> sd.math().add(x, y)),
        SUBTRACT("subtract", 2, (sd, x, y) -> sd.math().sub(x, y)),
        MULTIPLY("multiply", 2, (sd, x, y) -> sd.math().mul(x, y)),
        DIVIDE("divide", 2, (sd, x, y) -> sd.math().div(x, y)),
        MAXIMUM("maximum", 2, (sd, x, y) -> sd.math().max(x, y)),
        MINIMUM("minimum", 2, (sd, x, y) -> sd.math().min(x, y)),
        POW("Pow", 2, (sd, x, y) -> sd.math().pow(x, y)),
        MOD("mod", 2, (sd, x, y) -> sd.math().mod(x, y)),
        ATAN2("tf_atan2", 2, (sd, x, y) -> sd.math().atan2(x, y)),
        FLOOR_DIV("floordiv", 2, (sd, x, y) -> sd.math().floorDiv(x, y)),
        REVERSE_DIVIDE("reversedivide", 2, (sd, x, y) -> sd.math().rdiv(x, y)),
        REVERSE_SUBTRACT("reversesubtract", 2, (sd, x, y) -> sd.math().rsub(x, y)),
        SQUARED_DIFFERENCE("squaredsubtract", 2, (sd, x, y) -> sd.math().squaredDifference(x, y));

        final String spec;
        final int arity;
        final LaneGraph graph;

        LaneOp(String spec, int arity, LaneGraph graph) {
            this.spec = spec;
            this.arity = arity;
            this.graph = graph;
        }
    }

    static final class LaneCase {
        final LaneOp op;
        final DataType dtype;

        LaneCase(LaneOp op, DataType dtype) {
            this.op = op;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return op + "_" + dtype;
        }
    }

    static Stream<LaneCase> laneCases() {
        List<LaneCase> cases = new ArrayList<>();
        for (LaneOp op : LaneOp.values()) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
                cases.add(new LaneCase(op, dtype));
            }
        }
        return cases.stream();
    }

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("laneCases")
    void laneIsBitExact(LaneCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(operand(c.dtype, iteration, 0));
            ys.add(c.op.arity == 2 ? operand(c.dtype, iteration, 1) : null);
        }
        String opName = nativeReference(c, xs, ys, expected);

        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().allowHelpers(false);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildGraph(sd, c);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Triton is multi-target: "Triton GPU" on CUDA, "Triton CPU" on the CPU artifact.
            // The automatic chain prefers other lanes on CPU (OpenVINO first), so every segment
            // is pinned to the Triton lane under test; a lane decline fails here with its reason.
            sd.output(inputs(xs.get(0), ys.get(0)), "out");
            DspHandle pinned = sd.dsp();
            String tritonLane = Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
            pinned.setBackendPriority(tritonLane);
            assertTrue(pinned.numSegments() > 0, c + ": plan has no segments");
            for (int segment = 0; segment < pinned.numSegments(); segment++) {
                BackendPlanManager.setSegmentBackendOverride(pinned.getNativePlanHandle(), segment, tritonLane);
                pinned.invalidateSegmentCache(segment);
            }

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertBitExact(c, iteration, xs.get(iteration), ys.get(iteration), expected.get(iteration), actual);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            assertTritonExecution(sd.dsp(), c.toString(), opName, diagnostics);
            assertLaneGenerated(c, diagnostics);
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static void buildGraph(SameDiff sd, LaneCase c) {
        SDVariable x = sd.placeHolder("x", c.dtype, ROWS, COLS);
        SDVariable y = c.op.arity == 2 ? sd.placeHolder("y", c.dtype, ROWS, COLS) : null;
        c.op.graph.build(sd, x, y).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        if (y != null) placeholders.put("y", y);
        return placeholders;
    }

    /**
     * Runs the same graph eagerly (no DSP plan) to produce the native reference for every
     * iteration, and returns the name of the op that produces the output.
     */
    private static String nativeReference(LaneCase c, List<INDArray> xs, List<INDArray> ys, List<INDArray> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildGraph(reference, c);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                // The native kernels (helpers off): with helpers on, nd4j-native serves exp, sigmoid, gelu, swish,
                // silu, softplus and elu with oneDNN's eltwise polynomials.
                final int at = iteration;
                INDArray out = NativeKernelReference.compute(
                        () -> reference.output(inputs(xs.get(at), ys.get(at)), "out").get("out"));
                expected.add(out.dup());
            }
            return reference.getVariableOutputOp("out").opName();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A Triton segment can still route individual sections to native ordered execution,
     * so the op under test must have a compiled entry in a Triton segment's audit and no
     * native-handled one.
     */
    private static void assertTritonExecution(DspHandle handle, String context, String opUnderTest,
                                              String diagnosticJson) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":(true|false)");
        int compiledEntries = 0;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            if (handle.segmentCompiledBackend(i).contains("Triton"))
                assertCompleteTritonAudit281(audit, context + " segment " + i);
            audits.add(audit);
            Matcher matcher = auditEntry.matcher(audit);
            while (matcher.find()) {
                assertTrue(handle.segmentCompiledBackend(i).contains("Triton")
                                && Boolean.parseBoolean(matcher.group(1)),
                        context + ": " + opUnderTest + " in segment " + i + " was not compiled by Triton. Audit: "
                                + audit + " Compile decisions: " + compileDecisions(diagnosticJson));
                compiledEntries++;
            }
        }
        assertTrue(compiledEntries > 0, context + ": " + opUnderTest
                + " has no Triton compilation audit entry. Audits: " + audits
                + " Compile decisions: " + compileDecisions(diagnosticJson));
    }

    /** ADR-0141: every slot has exactly one owner and every native decision has a reason. */
    private static void assertCompleteTritonAudit281(String audit, String context) {
        final JsonNode root;
        try {
            root = new ObjectMapper().readTree(audit);
        } catch (JsonProcessingException e) {
            throw new AssertionError(context + ": malformed compilation audit: " + audit, e);
        }
        assertTrue(root.has("startSlot") && root.has("endSlot"), context + ": missing audit bounds");
        int first = root.get("startSlot").asInt();
        int last = root.get("endSlot").asInt();
        Set<Integer> covered = new LinkedHashSet<>();
        for (JsonNode entry : root.path("operations")) {
            int slot = entry.path("slotIndex").asInt(-1);
            assertTrue(slot >= first && slot <= last, context + ": out-of-range slot " + entry);
            assertTrue(covered.add(slot), context + ": duplicate audit slot " + entry);
            boolean compiled = entry.path("wasCompiled").asBoolean();
            boolean nativeOwned = entry.path("isNativeHandled").asBoolean();
            assertTrue(compiled != nativeOwned, context + ": slot must have exactly one execution owner: " + entry);
            if (nativeOwned)
                assertFalse(entry.path("reason").asText().isBlank(), context + ": native decision lacks a reason: " + entry);
        }
        for (int slot = first; slot <= last; slot++)
            assertTrue(covered.contains(slot), context + ": slot " + slot + " was routed without an audit entry: " + audit);
    }

    /** The slot must come from the KernelExpr lane, generated from the expected KernelSpec. */
    private static void assertLaneGenerated(LaneCase c, String diagnosticJson) {
        Set<String> generated = new LinkedHashSet<>();
        Matcher matcher = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            generated.add(matcher.group(1) + "<-" + matcher.group(2));
            if (matcher.group(2).equals(c.op.spec)) return;
        }
        fail(c + ": no slot was generated from KernelSpec " + c.op.spec + ". Lane-generated slots: " + generated
                + " Compile decisions: " + compileDecisions(diagnosticJson));
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        Set<String> decisions = new LinkedHashSet<>();
        if (diagnosticJson == null) return new ArrayList<>(decisions);
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return new ArrayList<>(decisions);
    }

    // ── Inputs ──────────────────────────────────────────────────────────────────

    /**
     * Edge values first (rotated per operand so binary ops pair different edges), then
     * three interleaved sweeps that move every iteration: a linear sweep whose range grows
     * with the iteration, a log-spaced sweep over 1e-6..1e6 of both signs, and a quarter
     * grid that hits the rounding ties of round/floor/ceil and the integer exponents of pow.
     */
    private static INDArray operand(DataType dtype, int iteration, int operand) {
        final int n = ROWS * COLS;
        final double[] linearRange = {1.0, 6.0, 30.0, 120.0};
        float[] values = new float[n];
        for (int i = 0; i < n; i++) {
            int step = (i * (37 + 16 * operand) + iteration * (13 + 16 * operand)) % 1009;
            double t = step / 1009.0;
            double v;
            switch (i % 3) {
                case 0:
                    v = (t * 2.0 - 1.0) * linearRange[(iteration + operand) % linearRange.length];
                    break;
                case 1:
                    v = ((i / 3 + iteration + operand) % 2 == 0 ? 1.0 : -1.0) * Math.pow(10.0, t * 12.0 - 6.0);
                    break;
                default:
                    v = ((i * 7 + iteration * 3 + operand * 5) % 41 - 20) * 0.25;
                    break;
            }
            values[i] = (float) v;
        }
        for (int e = 0; e < EDGES.length; e++) {
            values[e] = EDGES[(e + operand * 3) % EDGES.length];
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    // ── Comparison ──────────────────────────────────────────────────────────────

    private static void assertBitExact(LaneCase c, int iteration, INDArray x, INDArray y, INDArray expected,
                                       INDArray actual) {
        String context = c + " iteration=" + iteration;
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] yv = y == null ? null : y.castTo(DataType.DOUBLE).data().asDouble();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        if (expected.dataType() == DataType.DOUBLE) {
            double[] e = expected.data().asDouble();
            double[] a = actual.data().asDouble();
            for (int i = 0; i < e.length; i++) {
                if (Double.doubleToLongBits(e[i]) != Double.doubleToLongBits(a[i])) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] x=").append(xv[i])
                                .append(yv == null ? "" : " y=" + yv[i])
                                .append(" native=").append(e[i]).append(" (0x")
                                .append(Long.toHexString(Double.doubleToRawLongBits(e[i])))
                                .append(") compiled=").append(a[i]).append(" (0x")
                                .append(Long.toHexString(Double.doubleToRawLongBits(a[i]))).append(')');
                    }
                }
            }
        } else {
            // HALF and BFLOAT16 widen to float exactly, so a float bit comparison is a
            // storage bit comparison.
            float[] e = expected.data().asFloat();
            float[] a = actual.data().asFloat();
            for (int i = 0; i < e.length; i++) {
                if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] x=").append((float) xv[i])
                                .append(yv == null ? "" : " y=" + (float) yv[i])
                                .append(" native=").append(e[i]).append(" (0x")
                                .append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                                .append(") compiled=").append(a[i]).append(" (0x")
                                .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                    }
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": compiled output is not bit-exact with native in " + mismatches + "/"
                    + expected.length() + " elements:" + report);
        }
    }
}
