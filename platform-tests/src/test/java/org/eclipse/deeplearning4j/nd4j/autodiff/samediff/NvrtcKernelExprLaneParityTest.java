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
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity of the NVRTC KernelExpr lane (ADR-0141 M1, {@code NvrtcKernelExprLane})
 * against eager native CUDA, generalizing {@link TritonKernelExprLaneParityTest}'s op catalog
 * and edge-value harness over the NVRTC backend forced with {@code GraphExecutionMode.NVRTC_JIT}.
 *
 * <p>The central KernelSpec dispatcher picks every slot's program and drives its templates
 * through {@code NvrtcKernelExprLane}'s registered tables: CUDA C {@code expf}/{@code logf}/...
 * for transcendentals (NVRTC compiles with {@code --ftz=false --prec-div=true --prec-sqrt=true},
 * the same IEEE contract eager libnd4j assumes), round-to-nearest arithmetic, and storage
 * rounding exactly where native rounds. Every {@link LaneOp} must match eager bit for bit on
 * every iteration; whether the op runs in the NVRTC kernel is held to the registry's live
 * coverage verdict for its row ({@link LaneUnderTest#assertCoverageVerdict}): an EMIT row must
 * compile through NVRTC from its own KernelSpec, on its first attempt, and a DECLINE row must
 * run native.
 *
 * <p><b>Dtype coverage.</b> The lane's {@code bindTypes} resolves every load, store and
 * intermediate from each operand's own concrete storage type, and {@code nvWiden}/
 * {@code nvNarrow} convert between it and the program's compute type ({@code DOUBLE} storage
 * computes in {@code DOUBLE}; {@code FLOAT32}/{@code HALF}/{@code BFLOAT16} all compute in
 * {@code FLOAT32}) the same way eager does. The per-segment {@code JitSegmentCacheKey} folds a
 * binding fingerprint (and the device profile key) over every bound tensor so distinct dtype
 * combinations never collide in the compiled-kernel cache. This test sweeps FLOAT32; see
 * {@code KernelExprLaneDtypeParityTest} for the shared (lane, dtype, op) HALF/BFLOAT16/DOUBLE sweep.
 *
 * <p><b>{@code LaneOp.SQUARE} vs. {@code LaneOp.SCALAR_POW}.</b> {@code LaneOp.SQUARE} is the
 * legacy {@code transform_same/Square} row ({@code x*x}, ExprOp::MUL). {@code LaneOp.SCALAR_POW}
 * is the legacy {@code scalar/Pow} row with exponent 2 ({@code pow(x, 2.0)}, ExprOp::POW) — the
 * same math as the declarable {@code square} op ({@code square.cpp}:
 * {@code input->applyScalar(scalar::Pow, 2, output)}), which has no Java binding. This lane
 * compiles POW directly; so does the PTX lane, via {@code PtxLibmModule}'s spliced {@code powf}/
 * {@code pow} wrapper (see {@link PtxKernelExprLaneParityTest}'s class doc).
 */
class NvrtcKernelExprLaneParityTest {

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int REPORTED_MISMATCHES = 8;
    private static final DataType DTYPE = DataType.FLOAT;
    private static final LaneUnderTest LANE = LaneUnderTest.NVRTC;
    private static final Pattern LANE_GENERATED = LaneUnderTest.NVRTC.laneGeneratedPattern();
    private static final Pattern COMPILE_DECISION = Pattern.compile(
            "NvrtcGraphBackend: admitted segment[^\"]*failed[^\"]*");
    // compileSegment (NvrtcGraphBackend.cu) logs every failure of a segment central admission
    // already admitted through this exact format under DSP_DIAG(COMPILE, ...). Admission and
    // emission run the same tables, so any such failure anywhere in the run means some
    // iteration did not build what admission promised. A final
    // handle.segmentCompilationAudit() snapshot taken after all iterations ran cannot tell
    // that apart from a clean first-attempt compile, so check every failure this run recorded.
    private static final Pattern ADMITTED_SEGMENT_FAILED = Pattern.compile(
            "NvrtcGraphBackend: admitted segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)");

    private static final float[] EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -2.5f, 2.0f, 3.0f,
            88.0f, -88.0f, 88.5f, -88.5f, 89.0f, -104.0f, 710.0f, -745.0f,
            1e-30f, -1e-30f, Float.MIN_NORMAL, 1e-40f, -1e-42f,
            65504.0f, -65504.0f, 65520.0f, 1e6f, -1e6f, 3e38f, -3e38f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
            0.1f, -0.7f, 20.0f, -20.0f, 7.0f, -9.0f, 3.1415927f, 1.5707964f, 6.0f, -6.0f
    };

    // The op catalog (LaneOp) and its LaneGraph builder interface live in the shared,
    // lane-agnostic LaneOp.java, avoiding a byte-for-byte identical 44-entry enum duplicated
    // between NVRTC and PTX. See LaneUnderTest.NVRTC for this lane's diagnostics-pattern tokens.

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @EnumSource(LaneOp.class)
    void laneIsBitExactAndNvrtcCompiled(LaneOp op) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA NVRTC JIT backend");

        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(operand(iteration, 0));
            ys.add(op.arity == 2 ? operand(iteration, 1) : null);
        }
        String opName = nativeReference(op, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildGraph(sd, op);
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertBitExact(op, iteration, xs.get(iteration), ys.get(iteration), expected.get(iteration), actual);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            assertCentralVerdict(sd.dsp(), op, opName, diagnostics);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private static void buildGraph(SameDiff sd, LaneOp op) {
        SDVariable x = sd.placeHolder("x", DTYPE, ROWS, COLS);
        // Pad with an exact-identity scalar multiply so the op under test consumes an
        // in-segment intermediate (a chained range), not only a placeholder: 1.0 is a
        // multiplicative identity for every finite/NaN/Inf float32 value and preserves the sign
        // of zero, so it does not change the op-under-test's own math or inputs.
        SDVariable xPadded = x.mul(1.0);
        SDVariable y = op.arity == 2 ? sd.placeHolder("y", DTYPE, ROWS, COLS) : null;
        op.graph.build(sd, xPadded, y).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        if (y != null) {
            placeholders.put("y", y);
        }
        return placeholders;
    }

    /**
     * Runs the same graph eagerly (no DSP plan) to produce the native reference for every
     * iteration, and returns the name of the op that produces the output.
     */
    private static String nativeReference(LaneOp op, List<INDArray> xs, List<INDArray> ys, List<INDArray> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildGraph(reference, op);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray out = reference.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                expected.add(out.dup());
            }
            return reference.getVariableOutputOp("out").opName();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Holds the frozen, replayed plan to the central registry's verdict for {@code op}'s KernelSpec
     * row ({@code op.spec}): EMIT must have a compiled entry in an NVRTC segment's audit, generated from the op's
     * own KernelSpec; DECLINE must run native inside the same frozen plan with no NVRTC-compiled
     * audit entry for it. Either way, no segment admission accepted may have failed to build.
     */
    private static void assertCentralVerdict(DspHandle handle, LaneOp op, String opUnderTest, String diagnosticJson) {
        String verdict = LANE.coverageVerdict(op.spec, DTYPE);
        String context = LANE.coverageContext(op.toString(), op.spec, DTYPE, verdict);
        List<String> failures = new ArrayList<>();
        Matcher failureMatcher = ADMITTED_SEGMENT_FAILED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (failureMatcher.find()) {
            failures.add(failureMatcher.group(1));
        }
        assertTrue(failures.isEmpty(), context + ": the run recorded " + failures.size()
                + " admitted segment(s) NVRTC failed to build: " + failures);
        LANE.assertCoverageVerdict(handle, opUnderTest, verdict, null, new ArrayList<>(), diagnosticJson,
                context + " Compile decisions: " + compileDecisions(diagnosticJson));
        if ("CENTRAL_TYPED_ADMISSION".equals(verdict)) {
            assertLaneGenerated(op, diagnosticJson);
        }
    }

    /** The slot must come from the KernelExpr lane, generated from the expected KernelSpec. */
    private static void assertLaneGenerated(LaneOp op, String diagnosticJson) {
        Set<String> generated = new LinkedHashSet<>();
        Matcher matcher = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            generated.add(matcher.group(1) + "<-" + matcher.group(2));
            if (matcher.group(2).equals(op.spec)) return;
        }
        fail(op + ": no slot was generated from KernelSpec " + op.spec + ". Lane-generated slots: " + generated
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
    private static INDArray operand(int iteration, int operand) {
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
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(DTYPE);
    }

    // ── Comparison ──────────────────────────────────────────────────────────────

    private static void assertBitExact(LaneOp op, int iteration, INDArray x, INDArray y, INDArray expected,
                                        INDArray actual) {
        String context = op + " iteration=" + iteration;
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] yv = y == null ? null : y.castTo(DataType.DOUBLE).data().asDouble();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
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
        if (mismatches > 0) {
            fail(context + ": compiled output is not bit-exact with native in " + mismatches + "/"
                    + expected.length() + " elements:" + report);
        }
    }
}
