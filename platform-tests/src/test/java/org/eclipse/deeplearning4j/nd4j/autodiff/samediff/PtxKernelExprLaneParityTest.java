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

import org.junit.jupiter.api.Test;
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
import java.util.Arrays;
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
 * Bit-exact parity of the PTX KernelExpr lane (ADR-0141 M1, {@code PtxKernelExprLane}) against
 * eager native CUDA, generalizing {@link TritonKernelExprLaneParityTest}'s op catalog and
 * edge-value harness over the PTX backend forced with {@code GraphExecutionMode.PTX_JIT}.
 *
 * <p>The central KernelSpec dispatcher picks every slot's program and drives its templates
 * through {@code PtxKernelExprLane}'s registered tables. PTX text has only {@code .approx}
 * transcendental instructions (ex2/lg2/sin/cos/rsqrt/rcp), which are never used for a
 * correctly-rounded transcendental or POW/ATAN2/FMOD body: instead, {@code PtxLibmModule}
 * compiles a one-function-per-{@code (ExprOp, dtype, concrete sm)} CUDA-C wrapper via NVRTC
 * targeting the exact concrete {@code sm_XX} arch (never a virtual {@code compute_XX}, which
 * structurally caps the body to that arch's own minimum PTX ISA -- see {@code PtxLibmModule.h}'s
 * header comment), strips NVRTC's own module header, and {@code ptxModuleSource} splices the
 * remaining {@code .visible .func} body ahead of the module's stage entries under one shared
 * {@code jitPtxIsaForSm}-derived header; {@code ptxLibmCall} ({@code PtxKernelExprLane.h}) then
 * calls it per element through the standard PTX ABI (call-site-scoped {@code .param} block). The
 * result is bit-identical to NVRTC's own libdevice expansion because both compile the same libm
 * call under the same {@code --ftz=false --prec-div=true --prec-sqrt=true} IEEE contract
 * ({@code jitAppendIeeeCompileOptions}). Every {@link LaneOp} must match eager bit for bit on
 * every iteration; whether the op runs in the PTX kernel is held to the registry's live coverage
 * verdict for its row ({@link LaneUnderTest#assertCoverageVerdict}), the same as
 * {@link NvrtcKernelExprLaneParityTest}.
 *
 * <p><b>This test sweeps FLOAT32 only.</b> It is the FLOAT32-only sibling of the shared
 * {@code (lane, dtype, op)} harness ({@code KernelExprLaneDtypeParityTest}), which covers this
 * lane's {@code DOUBLE}/{@code HALF}/{@code BFLOAT16} coverage instead. The lane itself types
 * every storage its {@code bindTypes} accepts with its own address shift, {@code ld}/{@code st}
 * opcode and register class (FLOAT32: {@code .f32}, 4-byte stride; DOUBLE: {@code .f64}, 8-byte
 * stride; HALF/BFLOAT16: {@code .b16}, 2-byte stride, {@code cvt}'d to/from f32 compute via
 * {@code ptxWiden}/{@code ptxNarrow}; BOOL: 1-byte {@code ld.global.u8}/{@code st.global.u8}).
 */
class PtxKernelExprLaneParityTest {

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int REPORTED_MISMATCHES = 8;
    private static final DataType DTYPE = DataType.FLOAT;
    private static final String PTX = "PTX";
    private static final Pattern LANE_GENERATED = LaneUnderTest.PTX.laneGeneratedPattern();
    private static final Pattern COMPILE_DECISION = Pattern.compile(
            "PtxGraphBackend: admitted segment[^\"]*failed[^\"]*");
    // compileSegment (PtxGraphBackend.cu) logs every failure of a segment central admission
    // already admitted through this exact format under DSP_DIAG(COMPILE, ...). Admission and
    // emission run the same tables, so any such failure anywhere in the run means the segment
    // did not build what admission promised and only an eventual retry papered over it -- a
    // real regression, not just a guess from a passing handle.segmentCompilationAudit()
    // snapshot taken after all iterations ran.
    private static final Pattern ADMITTED_SEGMENT_FAILED = Pattern.compile(
            "PtxGraphBackend: admitted segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)");
    private static final LaneUnderTest LANE = LaneUnderTest.PTX;

    private static final float[] EDGES = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -2.5f, 2.0f, 3.0f,
            88.0f, -88.0f, 88.5f, -88.5f, 89.0f, -104.0f, 710.0f, -745.0f,
            1e-30f, -1e-30f, Float.MIN_NORMAL, 1e-40f, -1e-42f,
            65504.0f, -65504.0f, 65520.0f, 1e6f, -1e6f, 3e38f, -3e38f,
            Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
            0.1f, -0.7f, 20.0f, -20.0f, 7.0f, -9.0f, 3.1415927f, 1.5707964f, 6.0f, -6.0f
    };

    // The op catalog (LaneOp) and its LaneGraph builder interface live in the shared,
    // lane-agnostic LaneOp.java so NVRTC and PTX do not duplicate a
    // byte-for-byte identical 45-entry enum. See LaneUnderTest.PTX for this lane's
    // diagnostics-pattern tokens.

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @EnumSource(LaneOp.class)
    void laneIsBitExactAndPtxHandlesEveryOp(LaneOp op) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA PTX JIT backend");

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
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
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
     * row ({@code op.spec}): EMIT must have a compiled entry in a PTX segment's audit, generated from the op's own
     * KernelSpec; DECLINE must run native inside the same frozen plan with no PTX-compiled audit
     * entry for it. A snapshot of the final audit alone cannot tell a clean first-attempt PTX
     * compile from one that failed on an early iteration (e.g. at plan seal/precompile, before
     * outputSlots_ held live arrays) and only succeeded once retried, so every admitted-segment
     * failure this run ever recorded is walked as well: zero is required.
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
                + " admitted segment(s) PTX failed to build: " + failures);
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

    // ── Fusion-structure test ──────────────────────────────────────────────────

    /**
     * add and exp chained together must match native bit for bit. When the registry's verdict
     * admits both rows to this lane, they must compile as a single PTX segment (one chained
     * range), not split into one PTX segment plus a separate NativeSlotRegion for the other: a
     * split would mean central admission is true per op in isolation but false for composition,
     * a regression in range admission, not a correctness bug in either op's own KernelSpec.
     * Otherwise each op is held to its own verdict.
     */
    @Test
    void fusedAddThenExpCompilesAsOneSinglePtxSegmentNoNativeSplit() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA PTX JIT backend");

        INDArray x = operand(0, 0);
        INDArray y = operand(0, 1);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();

        INDArray expected;
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildAddExpGraph(reference);
            expected = reference.output(inputs(x, y), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildAddExpGraph(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray actual = null;
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                actual = sd.output(inputs(x, y), "out").get("out");
            }
            assertAddExpBitExact(expected, actual);

            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), "add+exp plan never compiled");
            assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), "add+exp plan never froze");
            assertTrue(handle.frozenExecCount() > 0, "add+exp: no post-freeze execution");
            assertEquals(0, handle.lastExecSegmentsFailed(), "add+exp");
            String addVerdict = LANE.coverageVerdict(LaneOp.ADD.spec, DTYPE);
            String expVerdict = LANE.coverageVerdict(LaneOp.EXP.spec, DTYPE);
            if (!"CENTRAL_TYPED_ADMISSION".equals(addVerdict) || !"CENTRAL_TYPED_ADMISSION".equals(expVerdict)) {
                String diagnostics = DspDiagnostics.getJsonReport();
                LANE.assertCoverageVerdict(handle, "add", addVerdict, null, new ArrayList<>(), diagnostics,
                        LANE.coverageContext("add+exp", LaneOp.ADD.spec, DTYPE, addVerdict));
                LANE.assertCoverageVerdict(handle, "exp", expVerdict, null, new ArrayList<>(), diagnostics,
                        LANE.coverageContext("add+exp", LaneOp.EXP.spec, DTYPE, expVerdict));
                return;
            }
            assertEquals(1, handle.numSegments(),
                    "add+exp must compile as exactly one PTX segment, not split into a PTX segment plus a "
                            + "NativeSlotRegion fallback for the other op: numSegments=" + handle.numSegments());
            assertFalse(handle.isSegmentCaptureFailed(0), "add+exp segment 0 capture failed");
            assertTrue(handle.segmentCompiledBackend(0).contains(PTX),
                    "add+exp's single segment must be compiled by PTX, got " + handle.segmentCompiledBackend(0));

            String audit = handle.segmentCompilationAudit(0);
            assertTrue(auditContainsCompiledOp(audit, "add"),
                    "add must be fused into the single PTX segment: " + audit);
            assertTrue(auditContainsCompiledOp(audit, "exp"),
                    "exp must be fused into the same single PTX segment as add (no NativeSlotRegion split): "
                            + audit);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildAddExpGraph(SameDiff sd) {
        SDVariable x = sd.placeHolder("x", DTYPE, ROWS, COLS);
        SDVariable y = sd.placeHolder("y", DTYPE, ROWS, COLS);
        SDVariable value = sd.math().exp(sd.math().add(x, y));
        value.rename("out");
        sd.setOutputs("out");
    }

    private static boolean auditContainsCompiledOp(String audit, String opName) {
        Pattern entry = Pattern.compile("\"opName\":\"" + Pattern.quote(opName) + "\",\"wasCompiled\":(true|false)");
        Matcher matcher = entry.matcher(audit);
        while (matcher.find()) {
            if (Boolean.parseBoolean(matcher.group(1))) {
                return true;
            }
        }
        return false;
    }

    private static void assertAddExpBitExact(INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), "add+exp: shape");
        float[] e = expected.data().asFloat();
        float[] a = actual.data().asFloat();
        int mismatches = 0;
        StringBuilder report = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                if (mismatches++ < REPORTED_MISMATCHES) {
                    report.append("\n  [").append(i).append("] native=").append(e[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(e[i])))
                            .append(") compiled=").append(a[i]).append(" (0x")
                            .append(Integer.toHexString(Float.floatToRawIntBits(a[i]))).append(')');
                }
            }
        }
        if (mismatches > 0) {
            fail("add+exp: compiled output is not bit-exact with native in " + mismatches + "/" + e.length
                    + " elements:" + report);
        }
    }
}
