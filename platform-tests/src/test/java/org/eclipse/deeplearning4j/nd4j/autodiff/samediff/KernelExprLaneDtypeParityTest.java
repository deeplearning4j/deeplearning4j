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

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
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

/**
 * Shared {@code (lane, dtype, op)} bit-exact parity harness (ADR-0141 M1) for every
 * CUDA JIT KernelExpr lane's non-FLOAT32 dtype coverage -- {@code DOUBLE}, {@code HALF},
 * {@code BFLOAT16} -- against eager native CUDA.
 *
 * <p>This is the shared sibling of {@link NvrtcKernelExprLaneParityTest} and
 * {@link PtxKernelExprLaneParityTest}, which each cover FLOAT32 only for their own lane. Which ops a
 * lane compiles at a dtype is the central registry's live coverage verdict
 * ({@link LaneUnderTest#coverageVerdict}) for the op's KernelSpec row at that dtype: an EMIT row
 * must compile in the lane's segment on its first attempt, generated from that row; a SUPPLY or
 * DECLINE row is held to {@link LaneUnderTest#assertCoverageVerdict}. Every case is bit-exact
 * against eager native CUDA either way.
 *
 * <p>Lane identity and diagnostics-pattern tokens are entirely contained in {@link LaneUnderTest};
 * the op catalog is the single shared {@link LaneOp} enum. This class itself contains no NVRTC- or
 * PTX-specific logic -- only the test body, the operand sweep, and the bit-exact comparison, all
 * parameterized over {@code (lane, dtype, op)}.
 */
class KernelExprLaneDtypeParityTest {

    /** ADR-0202 Decision 6: the lane reads (laneCoverageCells, LaneUnderTest's coverage()) answer from the batch's
     *  shared census when the batch shares one. The class flips no coverage-sweep input. */
    @BeforeAll
    static void installSharedCensus() {
        SharedCatalogReport.useSharedCoverageCensus();
        SharedCatalogReport.requireCensusInstalledExactlyWhenShared();
    }

    private static final int ITERATIONS = 8;
    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int REPORTED_MISMATCHES = 8;

    /** Same edge catalog as the FLOAT32-only parity tests, kept as double so it is exact at
     *  every target dtype's cast boundary (overflow to Infinity, underflow to 0/subnormal, NaN,
     *  signed zero) rather than only at FLOAT32's. */
    private static final double[] EDGES = {
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -2.5, 2.0, 3.0,
            88.0, -88.0, 88.5, -88.5, 89.0, -104.0, 710.0, -745.0,
            1e-30, -1e-30, 1.1754944e-38, 1e-40, -1e-42,
            65504.0, -65504.0, 65520.0, 1e6, -1e6, 3e38, -3e38,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN,
            0.1, -0.7, 20.0, -20.0, 7.0, -9.0, 3.1415927, 1.5707964, 6.0, -6.0
    };

    private static Stream<Object[]> lanesDtypesAndOps() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.legacyHandListLanes()) {
            for (DataType dtype : new DataType[] {DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
                for (LaneOp op : LaneOp.values()) {
                    cases.add(new Object[] {lane, dtype, op});
                }
            }
        }
        return cases.stream();
    }

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("lanesDtypesAndOps")
    void laneIsBitExactAtDtype(LaneUnderTest lane, DataType dtype, LaneOp op) {
        lane.requireRunnable();

        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(operand(dtype, iteration, 0));
            ys.add(op.arity == 2 ? operand(dtype, iteration, 1) : null);
        }
        String opName = nativeReference(dtype, op, xs, ys, expected);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildGraph(sd, dtype, op);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                assertBitExact(lane, dtype, op, iteration, xs.get(iteration), ys.get(iteration),
                        expected.get(iteration), actual);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            if (assertCoverage(lane, sd.dsp(), lane + "/" + dtype + "/" + op, opName, op.spec, dtype, null,
                    diagnostics)) {
                assertLaneGenerated(lane, dtype, op, diagnostics);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    private static void buildGraph(SameDiff sd, DataType dtype, LaneOp op) {
        SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        // Feed the op under test through an exact-identity scalar multiply so it reads a value the
        // segment itself produced rather than a bare placeholder: 1.0 is a multiplicative identity
        // for every finite/NaN/Inf value at every dtype this harness exercises and preserves the
        // sign of zero, so it does not change the op-under-test's own math or inputs.
        SDVariable xPadded = x.mul(1.0);
        SDVariable y = op.arity == 2 ? sd.placeHolder("y", dtype, ROWS, COLS) : null;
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

    private static String nativeReference(DataType dtype, LaneOp op, List<INDArray> xs, List<INDArray> ys,
                                           List<INDArray> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildGraph(reference, dtype, op);
            for (int iteration = 0; iteration < xs.size(); iteration++) {
                INDArray out = reference.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                expected.add(out.dup());
            }
            return reference.getVariableOutputOp("out").opName();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Holds {@code opUnderTest} to {@code lane}'s live coverage verdict for KernelSpec {@code row}
     * probed at {@code probe}; {@code unprobedDtype} is the call's output type when it differs from the
     * probe (a cast's destination), {@code null} when the probe is the only dtype involved. A keyed row
     * (ADR-0196: cast, whose output type is a call argument) has a census cell per (probe, destination)
     * pair, so its verdict is that pair's ({@link LaneUnderTest#callVerdict}) and an admitted pair must
     * compile; for any other row the destination is a dtype the registry never judged, and an EMIT row
     * the lane did not decline for it must compile. Either way an EMIT cell compiles in the lane on its
     * first attempt ({@link #assertCompiledFirstAttempt}); every other verdict is held to
     * {@link LaneUnderTest#assertCoverageVerdict}.
     *
     * @return true when the row was held to EMIT
     */
    private static boolean assertCoverage(LaneUnderTest lane, DspHandle handle, String context, String opUnderTest,
                                          String row, DataType probe, DataType unprobedDtype, String diagnosticJson) {
        boolean keyed = unprobedDtype != null && KernelSpecContract.coverageKeyed(row);
        String verdict = unprobedDtype == null ? lane.coverageVerdict(row, probe) : lane.callVerdict(row, probe, unprobedDtype);
        String cellContext = lane.coverageContext(context, row, probe, verdict)
                + (keyed ? " (keyed cell " + LaneUnderTest.callToken(row, probe, unprobedDtype) + ")" : "");
        boolean emit = "CENTRAL_TYPED_ADMISSION".equals(verdict) && (unprobedDtype == null || keyed
                || !lane.declinedForDtype(handle, opUnderTest, new ArrayList<>(), unprobedDtype));
        if (emit) {
            assertCompiledFirstAttempt(lane, handle, cellContext, opUnderTest, diagnosticJson);
        } else {
            lane.assertCoverageVerdict(handle, opUnderTest, verdict, unprobedDtype, new ArrayList<>(),
                    diagnosticJson, cellContext);
        }
        return emit;
    }

    /**
     * The plan compiled, froze and executed post-freeze, {@code opUnderTest} has a compiled entry in
     * a {@code lane}-tagged segment's audit, and the run recorded zero segment declines for this
     * lane ({@link LaneUnderTest#segmentDeclinedPattern}) -- a passing final audit snapshot cannot by
     * itself distinguish a clean first-attempt compile from one that silently retried after an
     * earlier decline.
     */
    private static void assertCompiledFirstAttempt(LaneUnderTest lane, DspHandle handle, String context,
                                                   String opUnderTest, String diagnosticJson) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern compiledEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":true");
        boolean compiledInLane = false;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            String backend = handle.segmentCompiledBackend(i);
            audits.add(audit);
            if (audit != null && backend != null && backend.contains(lane.tag)
                    && compiledEntry.matcher(audit).find()) {
                compiledInLane = true;
            }
        }
        assertTrue(compiledInLane, context + ": " + opUnderTest + " has no " + lane.tag
                + " compilation audit entry. Audits: " + audits
                + " Compile decisions: " + compileDecisions(lane, diagnosticJson));
        List<String> declines = new ArrayList<>();
        Matcher declineMatcher = lane.segmentDeclinedPattern().matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (declineMatcher.find()) {
            declines.add(declineMatcher.group(1));
        }
        assertTrue(declines.isEmpty(), context + ": " + opUnderTest + " is an EMIT row, so " + lane.tag
                + " must compile it on its first attempt, but the run recorded " + declines.size()
                + " segment decline(s): " + declines);
    }

    /** The slot must come from the lane's own KernelExpr table, generated from the expected KernelSpec. */
    private static void assertLaneGenerated(LaneUnderTest lane, DataType dtype, LaneOp op, String diagnosticJson) {
        Set<String> generated = new LinkedHashSet<>();
        Matcher matcher = lane.laneGeneratedPattern().matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            generated.add(matcher.group(1) + "<-" + matcher.group(2));
            if (matcher.group(2).equals(op.spec)) return;
        }
        fail(lane + "/" + dtype + "/" + op + ": no slot was generated from KernelSpec " + op.spec
                + ". Lane-generated slots: " + generated + " Compile decisions: "
                + compileDecisions(lane, diagnosticJson));
    }

    private static List<String> compileDecisions(LaneUnderTest lane, String diagnosticJson) {
        Set<String> decisions = new LinkedHashSet<>();
        if (diagnosticJson == null) return new ArrayList<>(decisions);
        Matcher matcher = lane.compileDecisionPattern().matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return new ArrayList<>(decisions);
    }

    // ── Inputs ──────────────────────────────────────────────────────────────────

    /** Same sweep formula as the FLOAT32-only parity tests' {@code operand}, generated in double
     *  precision and cast down to the target dtype so every dtype's own overflow/underflow/
     *  rounding boundary is exercised rather than only FLOAT32's. */
    private static INDArray operand(DataType dtype, int iteration, int operand) {
        final int n = ROWS * COLS;
        final double[] linearRange = {1.0, 6.0, 30.0, 120.0};
        double[] values = new double[n];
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
            values[i] = v;
        }
        for (int e = 0; e < EDGES.length; e++) {
            values[e] = EDGES[(e + operand * 3) % EDGES.length];
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    // ── Comparison ──────────────────────────────────────────────────────────────

    private static void assertBitExact(LaneUnderTest lane, DataType dtype, LaneOp op, int iteration,
                                        INDArray x, INDArray y, INDArray expected, INDArray actual) {
        String context = lane + "/" + dtype + "/" + op + " iteration=" + iteration;
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        double[] xv = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] yv = y == null ? null : y.castTo(DataType.DOUBLE).data().asDouble();
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        if (dtype == DataType.DOUBLE) {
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
            // HALF / BFLOAT16: widen to FLOAT32 first. The widen is lossless and bijective with
            // the original 16-bit pattern, so comparing widened bits is equivalent to comparing
            // the raw storage bits directly.
            float[] e = expected.castTo(DataType.FLOAT).data().asFloat();
            float[] a = actual.castTo(DataType.FLOAT).data().asFloat();
            for (int i = 0; i < e.length; i++) {
                if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] x=").append(xv[i])
                                .append(yv == null ? "" : " y=" + yv[i])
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

    // ── INTEGRAL-compute wrapping arithmetic/bitwise/shift (ADR-0141) ─────────────────────────────

    /**
     * Wrapping INTEGRAL-compute ops, local to this class rather than folded into the shared
     * {@link LaneOp} catalog: {@link #lanesDtypesAndOps} already sweeps every {@code LaneOp} at
     * {@code DOUBLE}/{@code HALF}/{@code BFLOAT16}, and a bitwise/shift op has no meaning at a
     * floating dtype, so it must not appear there. {@code spec} is the op's real native name
     * (verified against each op's {@code DECLARE_TYPES} in {@code ops/declarable/generic/
     * broadcastable} and {@code .../bitwise}), reused directly with {@link #assertCoverage}.
     *
     * <p>MUL_HI is deliberately absent: {@code NvrtcKernelExprLane.h}/{@code PtxKernelExprLane.h}
     * document it as never hand-emitted ("MUL_HI is never hand-emitted: it composes from
     * BIT_AND/SHR/MUL/ADD... via the shared width-generic composeMulHi"), reachable only through
     * the Philox RNG counter-mixing path (ADR-0126) with no direct SameDiff-level op. Its
     * components (BITWISE_AND, SHIFT_RIGHT, MULTIPLY, ADD below) are exercised individually; it is
     * not separately testable as its own op through the public SameDiff API.
     */
    private enum IntOp {
        ADD("add", (sd, x, y) -> sd.math().add(x, y)),
        SUBTRACT("subtract", (sd, x, y) -> sd.math().sub(x, y)),
        MULTIPLY("multiply", (sd, x, y) -> sd.math().mul(x, y)),
        DIVIDE("divide", (sd, x, y) -> sd.math().div(x, y)),
        BITWISE_AND("bitwise_and", (sd, x, y) -> sd.bitwise().and(x, y)),
        BITWISE_OR("bitwise_or", (sd, x, y) -> sd.bitwise().or(x, y)),
        BITWISE_XOR("bitwise_xor", (sd, x, y) -> sd.bitwise().xor(x, y)),
        SHIFT_LEFT("shift_bits", (sd, x, y) -> sd.bitwise().leftShift(x, y)),
        SHIFT_RIGHT("rshift_bits", (sd, x, y) -> sd.bitwise().rightShift(x, y)),
        // Cyclic/rotate variants of SHIFT_LEFT/SHIFT_RIGHT above: bitRotl/rightShiftCyclic wrap
        // the same ExprOp::ROTL/ROTR KernelSpec rows ("cyclic_shift_bits"/"cyclic_rshift_bits")
        // that compose from BIT_AND/SHL/SHR on every lane that maps (not supplies) those
        // primitives. Unlike SHIFT_LEFT/SHIFT_RIGHT, the count operand below is deliberately left
        // unclamped (see intOperand's dedicated branch for these two ops): sdRotateBits<T>
        // (platformmath.h) reads the count as an unsigned T masked to bits-1, so every count is
        // well-defined, never UB, including the out-of-[0,bits) values SHIFT_LEFT/SHIFT_RIGHT's
        // own clamp exists specifically to avoid.
        CYCLIC_SHIFT_LEFT("cyclic_shift_bits", (sd, x, y) -> sd.bitwise().bitRotl(x, y)),
        CYCLIC_SHIFT_RIGHT("cyclic_rshift_bits", (sd, x, y) -> sd.bitwise().rightShiftCyclic(x, y)),
        // Legacy PAIRWISE_TRANSFORM FMod/Remainder at integer storage: ExprOp::FMOD's and
        // ExprOp::REMAINDER's INTEGRAL compositions against platformmath.h's integral p_fmod /
        // p_remainder (x mod 0 = x, MIN mod -1 = 0, REMAINDER's quotient rounded to nearest with
        // ties to even). intOperand's divisor branch puts ties and the |MIN| / near-MAX cases in.
        FMOD("pairwise/FMod", (sd, x, y) -> new FModOp(sd, x, y).outputVariable()),
        REMAINDER("pairwise/Remainder", (sd, x, y) -> new RemainderOp(sd, x, y).outputVariable()),
        // PAIRWISE_TRANSFORM TruncateMod (opNum 36): truncateModEquation (KernelSpecOpTable.cpp)
        // -- ta - truncated(ta/tb)*tb -- the same equation scalar::TruncateMod's own
        // legacyIntConvertedRow body already states, restated here for the array-vs-array form
        // with no modern declarable to alias onto. No production Java class exists for this
        // opNum (unlike FMod/Remainder above), so TruncateModPairwiseOp below is test-scoped.
        // intOperand's TRUNCATE_MOD_PAIRWISE divisor branch never lands on zero or pairs MIN with
        // -1 -- this equation has no native "x mod 0 = x" guard the way ExprOp::FMOD/REMAINDER's
        // platformmath.h helpers do, so either would be a genuine integer-division trap, not a
        // parity case.
        TRUNCATE_MOD_PAIRWISE("pairwise/TruncateMod", (sd, x, y) -> new TruncateModPairwiseOp(sd, x, y).outputVariable()),
        // PAIRWISE_TRANSFORM LogicalOr/LogicalXor/LogicalAnd (opNums 27/28/30): (Z)((int)x OP
        // (int)y) -- bitOr/bitXor/bitAnd (KernelExpr.h), the same same-type (non-bool-output) body
        // the SCALAR and BROADCAST families already state for their own LogicalOr/Xor/And rows.
        // No production Java class exists for these opNums (pairwise.bool.Or/Xor/And are the
        // PAIRWISE_BOOL, bool-output forms -- a different family), so the three
        // Logical*PairwiseOp classes below are test-scoped. Pure bitwise ops need no dedicated
        // intOperand branch: the generic seed/hash sweep already exercises every bit position,
        // same as BITWISE_AND/OR/XOR above.
        LOGICAL_OR_PAIRWISE("pairwise/LogicalOr", (sd, x, y) -> new LogicalOrPairwiseOp(sd, x, y).outputVariable()),
        LOGICAL_XOR_PAIRWISE("pairwise/LogicalXor", (sd, x, y) -> new LogicalXorPairwiseOp(sd, x, y).outputVariable()),
        LOGICAL_AND_PAIRWISE("pairwise/LogicalAnd", (sd, x, y) -> new LogicalAndPairwiseOp(sd, x, y).outputVariable()),
        // Same-dtype IDENTITY forwards its operand's INTEGRAL container register (PTX: .b16 for
        // 8/16-bit, .b32, .b64) into the following op.
        IDENTITY("identity", (sd, x, y) -> sd.math().add(sd.identity(x), y));

        @FunctionalInterface
        interface IntGraph {
            SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
        }

        final String spec;
        final IntGraph graph;

        IntOp(String spec, IntGraph graph) {
            this.spec = spec;
            this.graph = graph;
        }
    }

    private static final DataType[] INT_DTYPES = {
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
            DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64
    };

    private static Stream<Object[]> lanesIntDtypesAndOps() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.legacyHandListLanes()) {
            for (DataType dtype : INT_DTYPES) {
                for (IntOp op : IntOp.values()) {
                    cases.add(new Object[] {lane, dtype, op});
                }
            }
        }
        return cases.stream();
    }

    /**
     * Pure INTEGRAL-compute segment (both operands and the output share {@code dtype}): exercises
     * two's-complement wraparound for ADD/SUBTRACT/MULTIPLY, the guarded-divide path, and every
     * bitwise/shift primitive, against native eager execution, at every promised integer storage
     * width. This does not exercise the WIDEN/NARROW fix itself (an all-integral segment never
     * crosses the INTEGRAL/FLOAT compute boundary) -- see {@link #laneWidenIntToFloatIsBitExact}
     * and {@link #laneNarrowToIntOrBoolIsBitExact} for that.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("lanesIntDtypesAndOps")
    void laneIsBitExactAtIntDtype(LaneUnderTest lane, DataType dtype, IntOp op) {
        lane.requireRunnable();

        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(intOperand(dtype, iteration, 0, op));
            ys.add(intOperand(dtype, iteration, 1, op));
        }

        List<INDArray> expected = new ArrayList<>();
        // The audit names the SameDiff op (FModOp is "fmod"), not its KernelSpec row
        // ("pairwise/FMod"); take it from the graph as nativeReference does.
        String opName;
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildIntGraph(reference, dtype, op);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                expected.add(reference.output(intInputs(xs.get(iteration), ys.get(iteration)), "out")
                        .get("out").dup());
            }
            opName = reference.getVariableOutputOp("out").opName();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildIntGraph(sd, dtype, op);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(intInputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                String context = lane + "/" + dtype + "/" + op + " iteration=" + iteration;
                assertArrayEquals(expected.get(iteration).shape(), actual.shape(), context + ": shape");
                assertEquals(expected.get(iteration).dataType(), actual.dataType(), context + ": dtype");
                long[] e = expected.get(iteration).castTo(DataType.INT64).data().asLong();
                long[] a = actual.castTo(DataType.INT64).data().asLong();
                assertArrayEquals(e, a, context
                        + ": compiled integer output does not wrap/compute identically to native eager");
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            // Held to the lane's live COVERAGE verdict for the row at this dtype, like every
            // catalog-driven case (LaneUnderTest#assertCoverageContract). The int-converted and
            // int-bitwise legacy rows (pairwise/TruncateMod, pairwise/LogicalOr/Xor/And) are
            // functors on operands converted to int; at the storage types int does not hold
            // (UINT32/INT64/UINT64 for TruncateMod, INT64/UINT64 for the bitwise rows) the
            // KernelSpec body does not describe them, so the lane declines them at admission and
            // native runs them -- still bit-exact against native eager above.
            assertCoverage(lane, sd.dsp(), lane + "/" + dtype + "/" + op, opName, op.spec, dtype, null, diagnostics);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildIntGraph(SameDiff sd, DataType dtype, IntOp op) {
        SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
        SDVariable y = sd.placeHolder("y", dtype, ROWS, COLS);
        // Identity-pad with the same INTEGRAL op family (add zero) -- same reasoning as
        // buildGraph's own padding above, kept in the INTEGRAL compute domain here so the padding
        // op itself never crosses the INTEGRAL/FLOAT boundary this test is not targeting.
        SDVariable zero = sd.constant(Nd4j.scalar(dtype, 0));
        SDVariable xPadded = sd.math().add(x, zero);
        op.graph.build(sd, xPadded, y).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> intInputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        placeholders.put("y", y);
        return placeholders;
    }

    private static void intDtypeShape(DataType dtype, int[] outBitsSigned) {
        switch (dtype) {
            case BYTE:   outBitsSigned[0] = 8;  outBitsSigned[1] = 1; break;
            case UBYTE:  outBitsSigned[0] = 8;  outBitsSigned[1] = 0; break;
            case SHORT:  outBitsSigned[0] = 16; outBitsSigned[1] = 1; break;
            case UINT16: outBitsSigned[0] = 16; outBitsSigned[1] = 0; break;
            case INT:  outBitsSigned[0] = 32; outBitsSigned[1] = 1; break;
            case UINT32: outBitsSigned[0] = 32; outBitsSigned[1] = 0; break;
            case LONG:  outBitsSigned[0] = 64; outBitsSigned[1] = 1; break;
            case UINT64: outBitsSigned[0] = 64; outBitsSigned[1] = 0; break;
            default: throw new IllegalArgumentException("not an integer dtype: " + dtype);
        }
    }

    private static long truncateToDtype(long v, int bits, boolean signed) {
        if (bits >= 64) return v;
        long mask = (1L << bits) - 1L;
        long t = v & mask;
        if (signed && (t & (1L << (bits - 1))) != 0L) {
            t |= ~mask;
        }
        return t;
    }

    /**
     * Deterministic int operand sweep covering both dtype bounds (to force genuine two's-
     * complement wraparound in ADD/SUBTRACT/MULTIPLY) and varied bit patterns (to exercise
     * BITWISE_AND/OR/XOR across every bit position). DIVIDE's divisor (operandIndex == 1) never
     * lands on zero -- replaced with 1 -- since "guarded div" (JitGraphBackendCommon.h) is a
     * defined-but-unspecified-by-this-test division-by-zero guard, not a contract this harness
     * pins down. SHIFT_LEFT/SHIFT_RIGHT's shift amount (operandIndex == 1) is clamped to
     * {@code [0, bits-1]}: an out-of-range shift amount is undefined in both C/CUDA and PTX, so
     * it is not a meaningful cross-lane parity case. {@code shift_bits}/{@code rshift_bits}
     * declare {@code setSameMode(true)}, so the shift amount must share {@code x}'s own dtype.
     */
    private static INDArray intOperand(DataType dtype, int iteration, int operandIndex, IntOp op) {
        int[] bitsSigned = new int[2];
        intDtypeShape(dtype, bitsSigned);
        int bits = bitsSigned[0];
        boolean signed = bitsSigned[1] != 0;
        long minV = signed ? -(1L << (bits - 1)) : 0L;
        long maxV = signed ? (bits >= 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1L)
                            : (bits >= 64 ? -1L /* bit pattern for UINT64_MAX */ : (1L << bits) - 1L);

        final int n = ROWS * COLS;
        long[] raw = new long[n];
        long[] seeds = {minV, maxV, minV + 1, maxV - 1, 0L, 1L, -1L,
                0xAAAAAAAAAAAAAAAAL, 0x5555555555555555L};
        for (int s = 0; s < seeds.length && s < n; s++) {
            raw[s] = truncateToDtype(seeds[s], bits, signed);
        }
        for (int i = seeds.length; i < n; i++) {
            long h = (long) i * 2654435761L + (long) iteration * 40503L + (long) operandIndex * 2246822519L
                    + 0x9E3779B97F4A7C15L;
            h ^= (h >>> 29);
            h *= 0xBF58476D1CE4E5B9L;
            h ^= (h >>> 27);
            raw[i] = truncateToDtype(h, bits, signed);
        }

        if (op == IntOp.DIVIDE && operandIndex == 1) {
            for (int i = 0; i < n; i++) {
                if (raw[i] == 0L) raw[i] = 1L;
            }
        }
        if ((op == IntOp.SHIFT_LEFT || op == IntOp.SHIFT_RIGHT) && operandIndex == 1) {
            for (int i = 0; i < n; i++) {
                raw[i] = truncateToDtype(Math.floorMod(raw[i], (long) bits), bits, signed);
            }
        }
        if ((op == IntOp.CYCLIC_SHIFT_LEFT || op == IntOp.CYCLIC_SHIFT_RIGHT) && operandIndex == 1) {
            // Required edge counts for sdRotateBits<T> (platformmath.h): the count is read as an
            // unsigned T and masked to bits-1, so count 0 is the identity and every one of these
            // is well-defined (never UB, unlike the ordinary SHIFT_LEFT/SHIFT_RIGHT clamp above).
            // 0/1/bits-1 cover the identity, single-bit and full-minus-one rotations; bits/bits+1
            // wrap back to the 0/1 case through the mask; -1 (all bits set, cast unsigned) masks
            // down to bits-1. Remaining elements keep the generic random hash above, left
            // deliberately unclamped so out-of-[0,bits) counts stay exercised broadly too.
            long[] edgeCounts = {0L, 1L, bits - 1L, bits, bits + 1L, -1L};
            for (int i = 0; i < edgeCounts.length && i < n; i++) {
                raw[i] = truncateToDtype(edgeCounts[i], bits, signed);
            }
        }
        if ((op == IntOp.FMOD || op == IntOp.REMAINDER) && operandIndex == 1) {
            // Divisors paired with the dividend seeds above (x = MIN, MAX, MIN+1, MAX-1, 0, 1, -1,
            // 0xAA.., 0x55..): MIN mod -1; MAX mod 2 (a tie with an odd quotient); MIN+1 mod MIN
            // (|r| far past |y|/2 with |y| = |MIN|); MAX-1 mod MAX (2|r| beyond MAX); 0 mod 0 and
            // 1 mod 0 (x mod 0 = x); -1 mod 2 (a tie with an even quotient). Unsigned widths read
            // the same bit patterns. Every third remaining divisor is a small even value, so
            // REMAINDER's ties to even land on both quotient parities across the random dividends.
            long[] divisors = {-1L, 2L, minV, maxV, 0L, 0L, 2L, 6L, -4L};
            for (int i = 0; i < divisors.length && i < n; i++) {
                raw[i] = truncateToDtype(divisors[i], bits, signed);
            }
            for (int i = divisors.length; i < n; i += 3) {
                long even = 2L * (1L + (i / 3) % 4);
                raw[i] = truncateToDtype(signed && (i / 3) % 2 == 1 ? -even : even, bits, signed);
            }
        }
        if (op == IntOp.TRUNCATE_MOD_PAIRWISE && operandIndex == 1) {
            // Paired with the dividend seeds above (x = MIN, MAX, MIN+1, MAX-1, 0, 1, -1, 0xAA..,
            // 0x55..). Never zero and never -1 paired with MIN: truncateModEquation
            // (KernelSpecOpTable.cpp) is a bare truncated(a)/truncated(b) with no native "x mod 0
            // = x" guard the way ExprOp::FMOD/REMAINDER's platformmath.h helpers state above, and
            // MIN/-1 is the one integer quotient that overflows the representable range -- neither
            // is a meaningful parity case this harness pins down (the same reason DIVIDE's own
            // divisor list above never lands on zero either).
            long[] divisors = {2L, maxV, 6L, -4L, 3L, -2L, 5L};
            for (int i = 0; i < divisors.length && i < n; i++) {
                raw[i] = truncateToDtype(divisors[i], bits, signed);
            }
            for (int i = divisors.length; i < n; i += 3) {
                long even = 2L * (1L + (i / 3) % 4);
                raw[i] = truncateToDtype(signed && (i / 3) % 2 == 1 ? -even : even, bits, signed);
            }
        }

        return Nd4j.createFromArray(raw).reshape(ROWS, COLS).castTo(dtype);
    }

    // ── WIDEN / NARROW via "cast" (ADR-0141) ──────────────────────────────────────────────────────

    /** The KernelSpec row the {@code "cast"} op's coverage verdict is keyed on. */
    private static final String CAST_ROW = "cast";
    private static final DataType[] FLOAT_COMPUTE_DTYPES = {DataType.FLOAT, DataType.DOUBLE};
    private static final DataType[] NARROW_SOURCE_DTYPES =
            {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] NARROW_DEST_DTYPES = {
            DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
            DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64, DataType.BOOL
    };

    private static Stream<Object[]> lanesIntWidenCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.legacyHandListLanes()) {
            for (DataType intDtype : INT_DTYPES) {
                for (DataType floatDtype : FLOAT_COMPUTE_DTYPES) {
                    cases.add(new Object[] {lane, intDtype, floatDtype});
                }
            }
        }
        return cases.stream();
    }

    private static Stream<Object[]> lanesNarrowCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.legacyHandListLanes()) {
            for (DataType srcDtype : NARROW_SOURCE_DTYPES) {
                for (DataType dstDtype : NARROW_DEST_DTYPES) {
                    cases.add(new Object[] {lane, srcDtype, dstDtype});
                }
            }
        }
        return cases.stream();
    }

    /**
     * WIDEN (ADR-0141): casting an INT8..UINT64 placeholder directly to
     * FLOAT32/DOUBLE is the one production SameDiff op (KernelSpec row {@code "cast"}) that reads
     * the int storage straight into the lane's FLOAT/DOUBLE compute register with no arithmetic
     * KernelSpec body of its own, so it exercises exactly the WIDEN translation covered here. It is
     * held to the lane's coverage verdict for the {@code "cast"} row at the source dtype; the
     * destination dtype is one the registry does not probe. The trailing add of zero leaves the
     * cast's own result unchanged. Values include ones
     * straddling FLOAT32's 2^24 exact-integer boundary (for every width wide enough to reach it)
     * and DOUBLE's 2^53 boundary (for INT64/UINT64), where round-to-nearest-even actually has
     * something to do.
     */
    @ParameterizedTest(name = "{0}/{1}->{2}")
    @MethodSource("lanesIntWidenCases")
    void laneWidenIntToFloatIsBitExact(LaneUnderTest lane, DataType intDtype, DataType floatDtype) {
        lane.requireRunnable();

        List<INDArray> xs = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(widenOperand(intDtype, iteration));
        }

        List<INDArray> expected = new ArrayList<>();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildWidenGraph(reference, intDtype, floatDtype);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                expected.add(reference.output(widenInputs(xs.get(iteration)), "out").get("out").dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildWidenGraph(sd, intDtype, floatDtype);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(widenInputs(xs.get(iteration)), "out").get("out");
                String context = lane + "/" + intDtype + "->" + floatDtype + " iteration=" + iteration;
                assertArrayEquals(expected.get(iteration).shape(), actual.shape(), context + ": shape");
                assertEquals(expected.get(iteration).dataType(), actual.dataType(), context + ": dtype");
                assertFloatBitExact(context, expected.get(iteration), actual, floatDtype);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            assertCoverage(lane, sd.dsp(), lane + "/" + intDtype + "->" + floatDtype, "cast", CAST_ROW, intDtype,
                    floatDtype, diagnostics);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * NARROW (ADR-0141): casting a FLOAT32/DOUBLE/HALF/BFLOAT16 placeholder to
     * INT8..UINT64 or BOOL is the "cast" op's mirror-image pass-through -- compute stays
     * FLOAT32/DOUBLE (HALF/BFLOAT16 widen to FLOAT32 first, same as every other op), and the
     * cast's own output write is exactly the saturating NARROW (or, for BOOL, the truthy store)
     * covered here. Edge set: NaN, +-Inf, +-0, +-0.5, +-0.999, and each destination int bound
     * +-1 and +-0.5 -- {@code types/saturating_cast.h}'s own NaN->0 / truncate-toward-zero /
     * clamp-to-[minInt,maxInt] / +-inf-saturate contract, and for BOOL the "x != 0, NaN -> true"
     * truthy contract (PTX's {@code setp.ne.f32} and NVRTC's plain float-to-bool C++ conversion,
     * both already correct in production and verified here).
     */
    @ParameterizedTest(name = "{0}/{1}->{2}")
    @MethodSource("lanesNarrowCases")
    void laneNarrowToIntOrBoolIsBitExact(LaneUnderTest lane, DataType srcDtype, DataType dstDtype) {
        lane.requireRunnable();

        List<INDArray> xs = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(narrowOperand(srcDtype, dstDtype, iteration));
        }

        List<INDArray> expected = new ArrayList<>();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildNarrowGraph(reference, srcDtype, dstDtype);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                expected.add(reference.output(widenInputs(xs.get(iteration)), "out").get("out").dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            buildNarrowGraph(sd, srcDtype, dstDtype);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(widenInputs(xs.get(iteration)), "out").get("out");
                String context = lane + "/" + srcDtype + "->" + dstDtype + " iteration=" + iteration;
                assertArrayEquals(expected.get(iteration).shape(), actual.shape(), context + ": shape");
                assertEquals(expected.get(iteration).dataType(), actual.dataType(), context + ": dtype");
                long[] e = expected.get(iteration).castTo(DataType.INT64).data().asLong();
                long[] a = actual.castTo(DataType.INT64).data().asLong();
                assertArrayEquals(e, a, context + ": compiled NARROW/truthy-store output does not match native");
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            assertCoverage(lane, sd.dsp(), lane + "/" + srcDtype + "->" + dstDtype, "cast", CAST_ROW, srcDtype,
                    dstDtype, diagnostics);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildWidenGraph(SameDiff sd, DataType intDtype, DataType floatDtype) {
        SDVariable x = sd.placeHolder("x", intDtype, ROWS, COLS);
        SDVariable widened = x.castTo(floatDtype);
        widened.add(0.0).rename("out");
        sd.setOutputs("out");
    }

    private static void buildNarrowGraph(SameDiff sd, DataType srcDtype, DataType dstDtype) {
        SDVariable x = sd.placeHolder("x", srcDtype, ROWS, COLS);
        SDVariable xPadded = x.add(0.0);
        xPadded.castTo(dstDtype).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> widenInputs(INDArray x) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        return placeholders;
    }

    private static boolean fitsInRange(long v, long minV, long maxV, int bits) {
        if (bits >= 64) return true; // minV/maxV already span the dtype's full 64-bit range.
        return v >= minV && v <= maxV;
    }

    private static INDArray widenOperand(DataType intDtype, int iteration) {
        int[] bitsSigned = new int[2];
        intDtypeShape(intDtype, bitsSigned);
        int bits = bitsSigned[0];
        boolean signed = bitsSigned[1] != 0;
        long minV = signed ? -(1L << (bits - 1)) : 0L;
        long maxV = signed ? (bits >= 64 ? Long.MAX_VALUE : (1L << (bits - 1)) - 1L)
                            : (bits >= 64 ? -1L : (1L << bits) - 1L);

        List<Long> seedList = new ArrayList<>();
        seedList.add(minV);
        seedList.add(maxV);
        seedList.add(minV + 1);
        seedList.add(maxV - 1);
        seedList.add(0L);
        seedList.add(1L);
        seedList.add(-1L);
        long twoPow24 = 1L << 24;
        long twoPow53 = 1L << 53;
        long[] boundarySeeds = {
                twoPow24 - 1, twoPow24, twoPow24 + 1, -(twoPow24 - 1), -twoPow24, -(twoPow24 + 1),
                twoPow53 - 1, twoPow53, twoPow53 + 1, -(twoPow53 - 1), -twoPow53, -(twoPow53 + 1)
        };
        for (long v : boundarySeeds) {
            if (fitsInRange(v, minV, maxV, bits)) seedList.add(v);
        }

        final int n = ROWS * COLS;
        long[] raw = new long[n];
        for (int s = 0; s < seedList.size() && s < n; s++) {
            raw[s] = truncateToDtype(seedList.get(s), bits, signed);
        }
        for (int i = seedList.size(); i < n; i++) {
            long h = (long) i * 2654435761L + (long) iteration * 40503L + 0x9E3779B97F4A7C15L;
            h ^= (h >>> 29);
            h *= 0xBF58476D1CE4E5B9L;
            h ^= (h >>> 27);
            raw[i] = truncateToDtype(h, bits, signed);
        }
        return Nd4j.createFromArray(raw).reshape(ROWS, COLS).castTo(intDtype);
    }

    private static double[] narrowBoundsFor(DataType dstDtype) {
        switch (dstDtype) {
            case BYTE:   return new double[] {-128.0, 127.0};
            case UBYTE:  return new double[] {0.0, 255.0};
            case SHORT:  return new double[] {-32768.0, 32767.0};
            case UINT16: return new double[] {0.0, 65535.0};
            case INT:  return new double[] {-2147483648.0, 2147483647.0};
            case UINT32: return new double[] {0.0, 4294967295.0};
            case LONG:  return new double[] {-9223372036854775808.0, 9223372036854775807.0};
            case UINT64: return new double[] {0.0, 18446744073709551615.0};
            default: return null; // BOOL: no numeric bound.
        }
    }

    /**
     * Required NARROW edge set: NaN, +-Inf, +-0, +-0.5, +-0.999, and (for every non-BOOL
     * destination) that destination's own min/max bound +-1 and +-0.5. For a HALF/BFLOAT16 source
     * combined with an INT64/UINT64 destination, the bound-relative seeds collapse to +-Infinity
     * once narrowed to the source's own tiny dynamic range -- that is itself a legitimate case
     * (confirms the infinity-saturate path holds for every source float family, not only
     * FLOAT32/DOUBLE), not a flaw in this generator.
     */
    private static INDArray narrowOperand(DataType srcDtype, DataType dstDtype, int iteration) {
        List<Double> seedList = new ArrayList<>();
        seedList.add(Double.NaN);
        seedList.add(Double.POSITIVE_INFINITY);
        seedList.add(Double.NEGATIVE_INFINITY);
        seedList.add(0.0);
        seedList.add(-0.0);
        seedList.add(0.5);
        seedList.add(-0.5);
        seedList.add(0.999);
        seedList.add(-0.999);
        double[] bounds = narrowBoundsFor(dstDtype);
        if (bounds != null) {
            for (double b : bounds) {
                seedList.add(b - 1.0);
                seedList.add(b + 1.0);
                seedList.add(b - 0.5);
                seedList.add(b + 0.5);
            }
        }

        final int n = ROWS * COLS;
        double[] values = new double[n];
        for (int s = 0; s < seedList.size() && s < n; s++) {
            values[s] = seedList.get(s);
        }
        double spread = bounds == null ? 2.0 : Math.max(Math.abs(bounds[0]), Math.abs(bounds[1])) + 8.0;
        for (int i = seedList.size(); i < n; i++) {
            int step = (i * 37 + iteration * 13) % 1009;
            double t = step / 1009.0;
            values[i] = (t * 2.0 - 1.0) * spread;
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(srcDtype);
    }

    private static void assertFloatBitExact(String context, INDArray expected, INDArray actual,
                                             DataType floatDtype) {
        int mismatches = 0;
        StringBuilder report = new StringBuilder();
        if (floatDtype == DataType.DOUBLE) {
            double[] e = expected.data().asDouble();
            double[] a = actual.data().asDouble();
            for (int i = 0; i < e.length; i++) {
                if (Double.doubleToLongBits(e[i]) != Double.doubleToLongBits(a[i])) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] native=").append(e[i])
                                .append(" compiled=").append(a[i]);
                    }
                }
            }
        } else {
            float[] e = expected.data().asFloat();
            float[] a = actual.data().asFloat();
            for (int i = 0; i < e.length; i++) {
                if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                    if (mismatches++ < REPORTED_MISMATCHES) {
                        report.append("\n  [").append(i).append("] native=").append(e[i])
                                .append(" compiled=").append(a[i]);
                    }
                }
            }
        }
        if (mismatches > 0) {
            fail(context + ": compiled output is not bit-exact with native in " + mismatches + " elements:"
                    + report);
        }
    }

    /**
     * Catalog-vs-hand-list diff. The hand-written {@link LaneOp} catalog above is maintained
     * separately from the catalog-driven {@code KernelSpecLaneRowParityTest} harness and
     * must stay a subset of what the live KernelSpec coverage registry reports as {@code EMIT} for
     * the NVRTC/PTX engines -- {@link LaneOp#spec} is, per that enum's own javadoc, "the KernelSpec
     * [row] its compiled slot must be generated from", so it is compared directly against {@code
     * COVERAGE <engine> <row> <dtype> EMIT} row names, not op names. This does not replace any
     * existing hand-written {@code graph.build(...)} test method in this file -- it only proves the
     * hand list was never wider than the catalog, and reports (without failing on) every row the
     * catalog now covers for these two engines that the hand list does not, i.e. the exact set
     * {@code KernelSpecLaneRowParityTest} already exercises generically that this file does not.
     */
    @Test
    void legacyHandListIsSubsetOfCatalog() {
        // NVRTC and PTX register coverage only on a CUDA backend; elsewhere the diff has no catalog side.
        if (!LaneUnderTest.NVRTC.available() && !LaneUnderTest.PTX.available()) LaneUnderTest.NVRTC.requireRunnable();
        // Each lane's own census cells (KernelSpecContract.laneCoverageCells): a lane the inventory does not
        // list (available() is false) registers no cells, so it contributes none.
        Set<String> nvrtcOrPtxEmitRows = new LinkedHashSet<>();
        Map<String, Integer> cellsPerEngine = new LinkedHashMap<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {LaneUnderTest.NVRTC, LaneUnderTest.PTX}) {
            if (!lane.available()) continue;
            int cells = 0;
            for (KernelSpecContract.CoverageCell cell : KernelSpecContract.laneCoverageCells(lane.coverageEngineName)) {
                ++cells;
                if ("CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict())) nvrtcOrPtxEmitRows.add(cell.getRow());
            }
            cellsPerEngine.put(lane.coverageEngineName, cells);
        }
        assertFalse(nvrtcOrPtxEmitRows.isEmpty(), "no NVRTC/PTX EMIT rows found in "
                + "the NVRTC/PTX lane census at all -- either the native backend loaded is not "
                + "nd4j-cuda-12.9 (NVRTC/PTX only register on CUDA) or the coverage registry is "
                + "broken; this check cannot run. Cells per engine: " + cellsPerEngine);

        Set<String> legacyRows = new LinkedHashSet<>();
        for (LaneOp op : LaneOp.values()) legacyRows.add(op.spec);

        Set<String> missing = new LinkedHashSet<>(legacyRows);
        missing.removeAll(nvrtcOrPtxEmitRows);

        Set<String> extra = new LinkedHashSet<>(nvrtcOrPtxEmitRows);
        extra.removeAll(legacyRows);

        StringBuilder diff = new StringBuilder();
        diff.append("LaneOp hand list vs catalog-reported NVRTC/PTX EMIT rows.\n");
        diff.append("Hand list size=").append(legacyRows.size())
                .append(" catalog NVRTC/PTX EMIT rows=").append(nvrtcOrPtxEmitRows.size()).append('\n');
        diff.append("In hand list but NOT EMIT-covered by the catalog (regression if non-empty): ")
                .append(missing).append('\n');
        diff.append("EMIT-covered by the catalog but NOT in the hand list (the catalog's extra "
                + "coverage -- already exercised generically by KernelSpecLaneRowParityTest): ")
                .append(extra).append('\n');
        System.out.println(diff);

        assertTrue(missing.isEmpty(), "KernelExprLaneDtypeParityTest's hand-written LaneOp catalog "
                + "references KernelSpec row(s) the live catalog does not report as NVRTC/PTX "
                + "EMIT -- this is a real regression (the row was dropped/renamed in the KernelSpec "
                + "catalog, or NVRTC/PTX does not emit it), not a harness bug:\n" + diff);
    }
}

/**
 * Test-only raw legacy PAIRWISE_TRANSFORM wrapper for TruncateMod (opNum 36, "pairwise/
 * TruncateMod"). Unlike TruncateDivOp ("truncatediv", a modern array-vs-array declarable), no
 * modern declarable wraps this legacy tuple -- KernelSpecOpTable.cpp registers it directly
 * (withIntConvertedSignatures(legacyRow(..., pairwise::TruncateMod, BINARY))), so there is no
 * production Java class to construct it the way {@code LaneOp}'s FMOD_PAIRWISE/
 * REMAINDER_PAIRWISE construct the real {@code FModOp}/{@code RemainderOp}. Mirrors FModOp's own
 * constructor shape exactly.
 */
final class TruncateModPairwiseOp extends BaseTransformSameOp {
    TruncateModPairwiseOp() {}

    TruncateModPairwiseOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    TruncateModPairwiseOp(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 36;
    }

    @Override
    public String opName() {
        return "truncatemod_pairwise";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("no onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("no tensorflow op opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new IllegalStateException(opName() + " has no registered gradient (test-only legacy op)");
    }
}

/**
 * Test-only raw legacy PAIRWISE_TRANSFORM wrapper for LogicalOr (opNum 27, "pairwise/
 * LogicalOr"): the same-type (non-bool-output) form, distinct from
 * {@code org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Or} (PAIRWISE_BOOL, bool output).
 * No production Java class exists for this opNum, so it lives here, test-scoped, mirroring
 * {@link TruncateModPairwiseOp}'s shape.
 */
final class LogicalOrPairwiseOp extends BaseTransformSameOp {
    LogicalOrPairwiseOp() {}

    LogicalOrPairwiseOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    LogicalOrPairwiseOp(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 27;
    }

    @Override
    public String opName() {
        return "logicalor_pairwise";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("no onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("no tensorflow op opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new IllegalStateException(opName() + " has no registered gradient (test-only legacy op)");
    }
}

/**
 * Test-only raw legacy PAIRWISE_TRANSFORM wrapper for LogicalXor (opNum 28, "pairwise/
 * LogicalXor"): the same-type (non-bool-output) form, distinct from
 * {@code org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Xor} (PAIRWISE_BOOL, bool
 * output). No production Java class exists for this opNum, so it lives here, test-scoped,
 * mirroring {@link TruncateModPairwiseOp}'s shape.
 */
final class LogicalXorPairwiseOp extends BaseTransformSameOp {
    LogicalXorPairwiseOp() {}

    LogicalXorPairwiseOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    LogicalXorPairwiseOp(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 28;
    }

    @Override
    public String opName() {
        return "logicalxor_pairwise";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("no onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("no tensorflow op opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new IllegalStateException(opName() + " has no registered gradient (test-only legacy op)");
    }
}

/**
 * Test-only raw legacy PAIRWISE_TRANSFORM wrapper for LogicalAnd (opNum 30, "pairwise/
 * LogicalAnd"): the same-type (non-bool-output) form, distinct from
 * {@code org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.And} (PAIRWISE_BOOL, bool
 * output). No production Java class exists for this opNum, so it lives here, test-scoped,
 * mirroring {@link TruncateModPairwiseOp}'s shape.
 */
final class LogicalAndPairwiseOp extends BaseTransformSameOp {
    LogicalAndPairwiseOp() {}

    LogicalAndPairwiseOp(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    LogicalAndPairwiseOp(INDArray x, INDArray y, INDArray z) {
        super(x, y, z);
    }

    @Override
    public int opNum() {
        return 30;
    }

    @Override
    public String opName() {
        return "logicaland_pairwise";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("no onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("no tensorflow op opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        throw new IllegalStateException(opName() + " has no registered gradient (test-only legacy op)");
    }
}
